"""Neural models for the OFDM receiver.

NeuralChannelEstimator: a CNN that refines the LS channel estimate.
NeuralReceiver: a CNN that replaces channel estimation + equalization +
                demapping and outputs one LLR per coded bit.

Run `python -m src.models` for a quick shape / identity check.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Pre-activation residual block: [LayerNorm -> ReLU -> Conv3x3] x 2 + skip.

    Input/output: [batch, channels, num_ofdm_symbols, num_subcarriers].
    The 3x3 kernels mix neighbouring resource elements in time and frequency,
    which is where the channel correlation lives.
    """

    def __init__(self, num_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channels, num_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(num_channels, num_channels, 3, padding=1)

    def forward(self, x):
        # Parameter-free layer norm over (channels, time, frequency)
        z = self.conv1(F.relu(F.layer_norm(x, x.shape[1:])))
        z = self.conv2(F.relu(F.layer_norm(z, z.shape[1:])))
        return x + z


class NeuralChannelEstimator(nn.Module):
    """CNN that refines the LS channel estimate (residual learning).

        h_hat = h_ls + CNN([Re(h_ls), Im(h_ls), log10(N0)])

    Inputs
        h_ls: [B, 1, A, 1, 1, T, F] complex, output of sionna LSChannelEstimator
        no:   [B] noise variance
    Output
        h_hat: same shape as h_ls
    The last conv is zero-initialized, so the untrained network returns exactly
    the LS estimate: training can only start from LS and improve on it.
    """

    def __init__(self, num_rx_ant=2, num_channels=64, num_blocks=4):
        super().__init__()
        self.conv_in = nn.Conv2d(2 * num_rx_ant + 1, num_channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ResidualBlock(num_channels)
                                      for _ in range(num_blocks)])
        self.conv_out = nn.Conv2d(num_channels, 2 * num_rx_ant, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, h_ls, no):
        h = h_ls[:, 0, :, 0, 0]                                  # [B, A, T, F]
        b, a, t, f = h.shape
        log_no = torch.log10(no.expand(b)).reshape(b, 1, 1, 1).expand(b, 1, t, f)
        x = torch.cat([h.real, h.imag, log_no.to(h.real.dtype)], dim=1)
        z = self.conv_out(self.blocks(self.conv_in(x)))          # [B, 2A, T, F]
        h_hat = h + torch.complex(z[:, :a], z[:, a:])
        return h_hat[:, None, :, None, None]                     # [B, 1, A, 1, 1, T, F]


class NeuralReceiver(nn.Module):
    """Fully convolutional receiver: received grid -> LLRs (per resource element).

        LLR = CNN([Re(y), Im(y), log10(N0)])

    Inputs
        y:  [B, 1, A, T, F] complex, received grid (sionna OFDMChannel output)
        no: [B] noise variance
    Output
        llr: [B, 1, 1, T, F, num_bits_per_symbol], LLR = ln P(b=1)/P(b=0)
             for every resource element; pilots are dropped afterwards
             by sionna's ResourceGridDemapper.
    The network sees the pilots inside y, so it learns channel estimation,
    equalization and demapping jointly, end to end.
    """

    def __init__(self, num_rx_ant=2, num_bits_per_symbol=4,
                 num_channels=64, num_blocks=4):
        super().__init__()
        self.conv_in = nn.Conv2d(2 * num_rx_ant + 1, num_channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ResidualBlock(num_channels)
                                      for _ in range(num_blocks)])
        self.conv_out = nn.Conv2d(num_channels, num_bits_per_symbol, 3, padding=1)

    def forward(self, y, no):
        y = y[:, 0]                                              # [B, A, T, F]
        b, _, t, f = y.shape
        log_no = torch.log10(no.expand(b)).reshape(b, 1, 1, 1).expand(b, 1, t, f)
        x = torch.cat([y.real, y.imag, log_no.to(y.real.dtype)], dim=1)
        llr = self.conv_out(self.blocks(self.conv_in(x)))       # [B, nb, T, F]
        return llr.permute(0, 2, 3, 1)[:, None, None]            # [B, 1, 1, T, F, nb]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = NeuralChannelEstimator()
    h_ls = torch.randn(8, 1, 2, 1, 1, 14, 76, dtype=torch.complex64)
    no = torch.full([8], 0.1)
    h_hat = model(h_ls, no)
    assert h_hat.shape == h_ls.shape, h_hat.shape
    assert torch.allclose(h_hat, h_ls), "untrained model should return LS"
    print(f"OK NeuralChannelEstimator: output shape {tuple(h_hat.shape)}, "
          f"{count_parameters(model):,} trainable parameters")

    rx = NeuralReceiver()
    y = torch.randn(8, 1, 2, 14, 76, dtype=torch.complex64)
    llr = rx(y, no)
    assert llr.shape == (8, 1, 1, 14, 76, 4), llr.shape
    print(f"OK NeuralReceiver: output shape {tuple(llr.shape)}, "
          f"{count_parameters(rx):,} trainable parameters")
