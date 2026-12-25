"""Link-level OFDM system: transmitter, 3GPP channel and baseline receivers.

Baselines implemented here:
    - "perfect-csi": receiver knows the true channel (upper bound)
    - "lmmse":       LMMSE channel estimation (uses channel covariance statistics)
    - "ls":          LS estimation at pilots + linear interpolation
    - "neural-est":  LS estimate refined by a CNN (src/models.py)
    - "neural-rx":   CNN receiver: received grid -> LLRs (src/models.py)
All non-neural-rx methods use LMMSE equalization + APP demapping.
All methods use the same transmitter, channel and 5G LDPC decoder.

Run `python -m src.system` for a quick end-to-end shape check of every method.
"""
import numpy as np
import torch
import sionna.phy
from sionna.phy import Block
from sionna.phy.channel.tr38901 import Antenna, AntennaArray, CDL, UMi
from sionna.phy.channel import (OFDMChannel, GenerateOFDMChannel,
                                gen_single_sector_topology)
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (ResourceGrid, ResourceGridMapper, LSChannelEstimator,
                             LMMSEChannelEstimator, LMMSEEqualizer,
                             RemoveNulledSubcarriers, ResourceGridDemapper)
from sionna.phy.utils import ebnodb2no, expand_to_rank
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import Mapper, Demapper, BinarySource

DEFAULTS = {
    # Channel
    "carrier_frequency": 3.5e9,      # Hz
    "scenario": "cdl",               # "cdl" (link-level CDL) or "umi" (3GPP UMi street canyon)
    "delay_spread": 100e-9,          # s (CDL only)
    "cdl_model": "C",                # CDL only
    "speed": 0.0,                    # m/s (UT speed -> Doppler)
    "umi_los": None,                 # UMi only: None = 3GPP LOS probability,
                                     # True/False = force outdoor UTs in LOS/NLOS
    "umi_indoor_prob": None,         # UMi only: None = 3GPP default, 0 = all outdoor,
                                     # 1 = all indoor (outdoor-to-indoor channel)
    # OFDM grid (one 5G NR slot)
    "subcarrier_spacing": 30e3,      # Hz
    "fft_size": 76,                  # subcarriers
    "num_ofdm_symbols": 14,
    "pilot_ofdm_symbol_indices": [2, 11],
    # Antennas: 1 UT antenna -> num_rx_ant BS antennas (SIMO)
    "num_rx_ant": 2,
    # Modulation and coding
    "num_bits_per_symbol": 4,        # 16-QAM
    "coderate": 0.5,
}

METHODS = ("perfect-csi", "lmmse", "ls", "neural-est", "neural-rx")


class LinkSetup:
    """Shared, non-trainable configuration: resource grid, antennas, channel model."""

    def __init__(self, **overrides):
        unknown = set(overrides) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown link parameters: {unknown}")
        self.cfg = c = {**DEFAULTS, **overrides}
        fc = c["carrier_frequency"]

        self.rg = ResourceGrid(num_ofdm_symbols=c["num_ofdm_symbols"],
                               fft_size=c["fft_size"],
                               subcarrier_spacing=c["subcarrier_spacing"],
                               num_tx=1,
                               num_streams_per_tx=1,
                               cyclic_prefix_length=0,   # frequency-domain simulation
                               pilot_pattern="kronecker",
                               pilot_ofdm_symbol_indices=c["pilot_ofdm_symbol_indices"])
        # One transmitter (UT) served by one receiver (BS), one stream
        self.sm = StreamManagement(np.array([[1]]), 1)

        # Codeword length n = number of coded bits fitting in the data REs of one slot
        self.n = int(self.rg.num_data_symbols * c["num_bits_per_symbol"])
        self.k = int(self.n * c["coderate"])

        ut_antenna = Antenna(polarization="single", polarization_type="V",
                             antenna_pattern="38.901", carrier_frequency=fc)
        if c["num_rx_ant"] == 2:    # one dual-polarized element = 2 antenna ports
            pol, pol_type = "dual", "VH"
        elif c["num_rx_ant"] == 1:
            pol, pol_type = "single", "V"
        else:
            raise ValueError("num_rx_ant must be 1 or 2")
        bs_array = AntennaArray(num_rows=1, num_cols=1, polarization=pol,
                                polarization_type=pol_type, antenna_pattern="38.901",
                                carrier_frequency=fc)

        if c["scenario"] == "cdl":
            self.channel_model = CDL(c["cdl_model"], c["delay_spread"], fc,
                                     ut_antenna, bs_array, "uplink",
                                     min_speed=c["speed"])
        elif c["scenario"] == "umi":
            # System-level 3GPP UMi model: random UT position per slot. Path loss and
            # shadowing are off: the SNR is set by Eb/N0, as for CDL.
            self.channel_model = UMi(fc, "low", ut_antenna, bs_array, "uplink",
                                     enable_pathloss=False, enable_shadow_fading=False)
        else:
            raise ValueError("scenario must be 'cdl' or 'umi'")
        self._topology_batch_size = None

    def new_topology(self, batch_size):
        """UMi only: draw a new random UT position for every slot of the batch."""
        if self.cfg["scenario"] != "umi":
            return
        v = self.cfg["speed"]
        kw = ({} if self.cfg["umi_indoor_prob"] is None
              else {"indoor_probability": self.cfg["umi_indoor_prob"]})
        topology = gen_single_sector_topology(batch_size, 1, "umi",
                                              min_ut_velocity=v, max_ut_velocity=v, **kw)
        # Sionna fixes the batch size at the first set_topology(): reset it when the
        # batch size changes (e.g. covariance estimation -> evaluation)
        if self._topology_batch_size not in (None, batch_size):
            self.channel_model.reset_topology()
        self.channel_model.set_topology(*topology, los=self.cfg["umi_los"])
        self._topology_batch_size = batch_size


@torch.no_grad()
def estimate_covariances(setup, num_it=50, batch_size=256):
    """Empirical frequency / time / space covariance matrices of the channel.

    These second-order statistics are what the LMMSE estimator needs as prior.
    Returns numpy arrays (R_f [F,F], R_t [T,T], R_s [A,A]).
    """
    gen = GenerateOFDMChannel(setup.channel_model, setup.rg, normalize_channel=True)
    dev = sionna.phy.config.device
    T, F, A = (setup.cfg["num_ofdm_symbols"], setup.cfg["fft_size"],
               setup.cfg["num_rx_ant"])
    r_f = torch.zeros(F, F, dtype=torch.complex64, device=dev)
    r_t = torch.zeros(T, T, dtype=torch.complex64, device=dev)
    r_s = torch.zeros(A, A, dtype=torch.complex64, device=dev)
    for _ in range(num_it):
        setup.new_topology(batch_size)
        # [B, num_rx, num_rx_ant, num_tx, num_tx_ant, T, F] -> [B, A, T, F]
        h = gen(batch_size)[:, 0, :, 0, 0]
        hf = h.permute(0, 1, 3, 2)                  # [B, A, F, T]
        r_f += (hf @ hf.mH).mean(dim=(0, 1)) / T
        r_t += (h @ h.mH).mean(dim=(0, 1)) / F
        hs = h.permute(0, 2, 1, 3)                  # [B, T, A, F]
        r_s += (hs @ hs.mH).mean(dim=(0, 1)) / F
    return [(m / num_it).cpu().numpy() for m in (r_f, r_t, r_s)]


class E2ESystem(Block):
    """End-to-end link: bits -> LDPC -> QAM -> OFDM grid -> CDL -> receiver -> bits.

    method: one of METHODS. `cov` = (R_f, R_t, R_s) is required for "lmmse",
    `neural_est` (a trained NeuralChannelEstimator) for "neural-est",
    `neural_rx` (a trained NeuralReceiver) for "neural-rx".
    forward(batch_size, ebno_db) returns (b, b_hat) for BER/BLER computation.
    """

    def __init__(self, setup, method, cov=None, neural_est=None, neural_rx=None):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        c = setup.cfg
        self.method = method
        self.setup = setup
        self.k = setup.k
        self.num_bits_per_symbol = c["num_bits_per_symbol"]
        self.coderate = c["coderate"]

        # Transmitter
        self.source = BinarySource()
        self.encoder = LDPC5GEncoder(setup.k, setup.n)
        self.mapper = Mapper("qam", self.num_bits_per_symbol)
        self.rg_mapper = ResourceGridMapper(setup.rg)

        # Channel: new CDL realization at every call, frequency domain
        self.channel = OFDMChannel(setup.channel_model, setup.rg,
                                   normalize_channel=True, return_channel=True)

        # Receiver
        if method == "perfect-csi":
            self.remove_nulled = RemoveNulledSubcarriers(setup.rg)
        elif method in ("ls", "neural-est"):
            self.estimator = LSChannelEstimator(setup.rg, interpolation_type="lin")
            if method == "neural-est":
                if neural_est is None:
                    raise ValueError("neural-est needs a trained NeuralChannelEstimator")
                self.neural_est = neural_est
        elif method == "neural-rx":
            if neural_rx is None:
                raise ValueError("neural-rx needs a trained NeuralReceiver")
            self.neural_rx = neural_rx
            # keeps only the LLRs of data resource elements (drops pilots)
            self.rg_demapper = ResourceGridDemapper(setup.rg, setup.sm)
        else:  # lmmse
            if cov is None:
                raise ValueError("LMMSE estimation needs covariance matrices")
            dev = sionna.phy.config.device
            r_f, r_t, r_s = (torch.as_tensor(m, dtype=torch.complex64, device=dev)
                             for m in cov)
            self.estimator = LMMSEChannelEstimator(setup.rg, r_t, r_f, r_s,
                                                   order="t-f-s")
        self.equalizer = LMMSEEqualizer(setup.rg, setup.sm)
        self.demapper = Demapper("app", "qam", self.num_bits_per_symbol)
        self.decoder = LDPC5GDecoder(self.encoder, hard_out=True)

    def transmit(self, batch_size, ebno_db):
        """Transmitter + channel: returns info bits b, received grid y, channel h, N0."""
        if not torch.is_tensor(ebno_db):
            ebno_db = torch.tensor(ebno_db, dtype=torch.float32,
                                   device=sionna.phy.config.device)
        ebno_db = ebno_db.expand(batch_size)
        no = ebnodb2no(ebno_db, self.num_bits_per_symbol, self.coderate)

        b = self.source([batch_size, 1, 1, self.k])
        c = self.encoder(b)
        x_rg = self.rg_mapper(self.mapper(c))

        self.setup.new_topology(batch_size)                  # UMi only
        y, h = self.channel(x_rg, expand_to_rank(no, x_rg.ndim))
        return b, y, h, no

    def detect(self, y, h, no):
        """Receiver without the decoder: returns one LLR per coded bit [B, 1, 1, n].
        This is the part that differs between methods (timed in E4)."""
        if self.method == "neural-rx":
            # One CNN replaces estimation + equalization + demapping
            llr = self.neural_rx(y, no)                      # [B,1,1,T,F,nb]
            return self.rg_demapper(llr).reshape(y.shape[0], 1, 1, -1)

        # Channel estimation
        if self.method == "perfect-csi":
            h_hat, err_var = self.remove_nulled(h), 0.0
        else:
            h_hat, err_var = self.estimator(y, no)
            if self.method == "neural-est":
                # CNN refinement of LS. err_var of LS is kept: a conservative
                # (upper-bound) error variance for the LMMSE equalizer.
                h_hat = self.neural_est(h_hat, no)

        # Equalization -> soft demapping (LLRs)
        x_hat, no_eff = self.equalizer(y, h_hat, err_var, no)
        return self.demapper(x_hat, expand_to_rank(no_eff, x_hat.ndim))

    def forward(self, batch_size, ebno_db):
        b, y, h, no = self.transmit(batch_size, ebno_db)
        return b, self.decoder(self.detect(y, h, no))

if __name__ == "__main__":
    # Smoke test: one small batch through every method (untrained networks),
    # for each channel family used in the project
    from src.models import NeuralChannelEstimator, NeuralReceiver
    dev = sionna.phy.config.device
    nets = {"neural_est": NeuralChannelEstimator().to(dev),
            "neural_rx": NeuralReceiver().to(dev)}
    for link in ({"cdl_model": "C"}, {"cdl_model": "D"}, {"scenario": "umi"}):
        setup = LinkSetup(**link)
        cov = estimate_covariances(setup, num_it=2, batch_size=16)
        with torch.no_grad():
            for m in METHODS:
                b, b_hat = E2ESystem(setup, m, cov, **nets)(4, 5.0)
                assert b.shape == b_hat.shape == (4, 1, 1, setup.k), (m, b_hat.shape)
                print(f"OK {str(link):22s} {m:12s} b_hat shape {tuple(b_hat.shape)}")
