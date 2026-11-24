"""Train the neural channel estimator (supervised: MSE to the true channel).

Usage:
    python -m src.train --config configs/e1_neural_est.yaml
Saves the weights (path in the config) and a training log CSV in results/.
"""
import argparse
import csv
import os
import time

import torch
import yaml
import sionna.phy
from sionna.phy.channel import OFDMChannel
from sionna.phy.mapping import Mapper, BinarySource
from sionna.phy.ofdm import (ResourceGridMapper, LSChannelEstimator,
                             RemoveNulledSubcarriers)
from sionna.phy.utils import ebnodb2no, expand_to_rank

from src.system import LinkSetup
from src.models import NeuralChannelEstimator, count_parameters


class EstimationDataGenerator:
    """Generates (LS estimate, true channel, N0) triplets on the fly.

    No channel coding is needed here: the estimator only sees pilots and
    random 16-QAM data, so uncoded random bits are enough.
    """

    def __init__(self, setup):
        c = setup.cfg
        self.n = setup.n
        self.num_bits_per_symbol = c["num_bits_per_symbol"]
        self.coderate = c["coderate"]
        self.source = BinarySource()
        self.mapper = Mapper("qam", self.num_bits_per_symbol)
        self.rg_mapper = ResourceGridMapper(setup.rg)
        self.channel = OFDMChannel(setup.channel_model, setup.rg,
                                   normalize_channel=True, return_channel=True)
        self.ls = LSChannelEstimator(setup.rg, interpolation_type="lin")
        self.remove_nulled = RemoveNulledSubcarriers(setup.rg)

    @torch.no_grad()
    def __call__(self, batch_size, ebno_db):
        no = ebnodb2no(ebno_db, self.num_bits_per_symbol, self.coderate)
        c = self.source([batch_size, 1, 1, self.n])
        x_rg = self.rg_mapper(self.mapper(c))
        y, h = self.channel(x_rg, expand_to_rank(no, x_rg.ndim))
        h_ls, _ = self.ls(y, no)
        return h_ls, self.remove_nulled(h), no


def mse(a, b):
    d = a - b
    return (d.real ** 2 + d.imag ** 2).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42)
    sionna.phy.config.seed = seed
    torch.manual_seed(seed)
    dev = sionna.phy.config.device

    setup = LinkSetup(**cfg["link"])
    tr = cfg["train"]
    gen = EstimationDataGenerator(setup)
    model = NeuralChannelEstimator(num_rx_ant=setup.cfg["num_rx_ant"],
                                   **cfg["neural_est"]["model"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
    print(f"Device: {dev} | {count_parameters(model):,} trainable parameters")

    log = []
    t0 = time.time()
    for it in range(1, tr["num_iterations"] + 1):
        # A different Eb/N0 for every example -> one model for all SNRs
        ebno_db = torch.empty(tr["batch_size"], device=dev).uniform_(
            tr["ebno_db_min"], tr["ebno_db_max"])
        h_ls, h, no = gen(tr["batch_size"], ebno_db)
        loss = mse(model(h_ls, no), h)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if it % 100 == 0 or it == 1:
            mse_ls = mse(h_ls, h).item()
            row = [it, loss.item(), mse_ls]
            log.append(row)
            print(f"it {it:5d} | MSE neural {row[1]:.4e} | MSE LS {mse_ls:.4e} "
                  f"| {time.time() - t0:.0f} s")

    weights = cfg["neural_est"]["weights"]
    os.makedirs(os.path.dirname(weights), exist_ok=True)
    torch.save(model.state_dict(), weights)
    os.makedirs("results", exist_ok=True)
    log_path = os.path.join("results", cfg["name"] + "_train_log.csv")
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "mse_neural", "mse_ls"])
        w.writerows(log)
    print(f"Saved {weights} and {log_path}")


if __name__ == "__main__":
    main()
