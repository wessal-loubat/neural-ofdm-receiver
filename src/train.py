"""Train a neural model of the project.

    train.target = "neural-est": NeuralChannelEstimator, MSE to the true channel
    train.target = "neural-rx":  NeuralReceiver, binary cross-entropy on coded bits

Usage:
    python -m src.train --config configs/e1_neural_est.yaml
    python -m src.train --config configs/e1_neural_rx.yaml [--ckpt PATH]
Saves the weights (path in the config) and a training log CSV in results/.
--ckpt: checkpoint file saved every `train.ckpt_every` iterations; if it exists,
training resumes from it (useful when a Colab session drops). Put it on
Google Drive so it survives the end of the session.
train.channels: optional list of channels to mix during training (see main).
train.mix: "per-batch" (default: one random channel per batch) or "per-example"
(every batch holds all channels).
"""
import argparse
import csv
import os
import time

import torch
import torch.nn.functional as F
import yaml
import sionna.phy
from sionna.phy.channel import OFDMChannel
from sionna.phy.mapping import Mapper, BinarySource
from sionna.phy.ofdm import (ResourceGridMapper, ResourceGridDemapper,
                             LSChannelEstimator, RemoveNulledSubcarriers)
from sionna.phy.utils import ebnodb2no, expand_to_rank

from src.system import LinkSetup
from src.models import NeuralChannelEstimator, NeuralReceiver, count_parameters


class LinkDataGenerator:
    """Generates training examples on the fly (a new channel every slot).

    No LDPC coding is needed for training: the networks only see coded bits,
    so random bits are statistically identical to LDPC codewords.
    """

    def __init__(self, setup):
        c = setup.cfg
        self.setup = setup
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
        c = self.source([batch_size, 1, 1, self.n])          # coded bits
        x_rg = self.rg_mapper(self.mapper(c))
        self.setup.new_topology(batch_size)                  # UMi only
        y, h = self.channel(x_rg, expand_to_rank(no, x_rg.ndim))
        h_ls, _ = self.ls(y, no)
        return {"c": c, "y": y, "h": self.remove_nulled(h), "h_ls": h_ls, "no": no}


def mse(a, b):
    d = a - b
    return (d.real ** 2 + d.imag ** 2).mean()


def build_model(cfg, setup, target):
    """Returns (model, config section) for the training target."""
    if target == "neural-est":
        sec = cfg["neural_est"]
        model = NeuralChannelEstimator(num_rx_ant=setup.cfg["num_rx_ant"],
                                       **sec["model"])
    elif target == "neural-rx":
        sec = cfg["neural_rx"]
        model = NeuralReceiver(num_rx_ant=setup.cfg["num_rx_ant"],
                               num_bits_per_symbol=setup.cfg["num_bits_per_symbol"],
                               **sec["model"])
    else:
        raise ValueError(f"Unknown train.target: {target}")
    return model, sec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", default=None, help="checkpoint file (resume if exists)")
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42)
    sionna.phy.config.seed = seed
    torch.manual_seed(seed)
    dev = sionna.phy.config.device

    tr = cfg["train"]
    target = tr.get("target", "neural-est")
    # train.channels (optional): list of overrides of the link section, e.g.
    # [{cdl_model: C}, {cdl_model: D}, {scenario: umi}]. A channel is drawn at
    # random for every batch -> one model trained on a mix of channels.
    channels = tr.get("channels") or [{}]
    setups = [LinkSetup(**{**cfg["link"], **ch}) for ch in channels]
    gens = [LinkDataGenerator(s) for s in setups]
    setup = setups[0]                       # same grid and link for all channels
    names = [", ".join(f"{k}={v}" for k, v in ch.items()) or "link" for ch in channels]
    print("Training channels: " + " | ".join(names)
          + f" | mix: {tr.get('mix', 'per-batch')}")
    model, sec = build_model(cfg, setup, target)
    model = model.to(dev)
    rg_demapper = ResourceGridDemapper(setup.rg, setup.sm)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
    num_it = tr["num_iterations"]
    # Cosine decay of the learning rate: large steps first, fine-tuning at the end
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_it,
                                                        eta_min=0.01 * tr["lr"])
             if tr.get("lr_schedule") == "cosine" else None)
    print(f"Device: {dev} | target {target} | "
          f"{count_parameters(model):,} trainable parameters")

    log, start = [], 1
    if args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if sched is not None and ck.get("sched") is not None:
            sched.load_state_dict(ck["sched"])
        log, start = ck["log"], ck["it"] + 1
        print(f"Resumed from {args.ckpt} at iteration {start}")

    t0 = time.time()
    for it in range(start, num_it + 1):
        # A different Eb/N0 for every example -> one model for all SNRs
        ebno_db = torch.empty(tr["batch_size"], device=dev).uniform_(
            tr["ebno_db_min"], tr["ebno_db_max"])
        if tr.get("mix") == "per-example" and len(gens) > 1:
            # Every batch holds all channels (about 1/3 each): one gradient step
            # sees the whole mix instead of alternating between channels.
            sizes = [len(i) for i in torch.tensor_split(torch.arange(tr["batch_size"]),
                                                       len(gens))]
            parts = [g(s, e) for g, s, e in zip(gens, sizes, torch.split(ebno_db, sizes))]
            d = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
        else:
            gen = gens[torch.randint(len(gens), (1,)).item()]  # random channel per batch
            d = gen(tr["batch_size"], ebno_db)

        if target == "neural-est":
            loss = mse(model(d["h_ls"], d["no"]), d["h"])
        else:
            # LLR = logit of P(bit = 1) -> binary cross-entropy with the true bits.
            # Minimizing it maximizes the achievable rate of the receiver (BMD rate).
            llr = model(d["y"], d["no"])
            llr = rg_demapper(llr).reshape(tr["batch_size"], 1, 1, -1)
            loss = F.binary_cross_entropy_with_logits(llr, d["c"])

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # avoids loss spikes
        opt.step()
        if sched is not None:
            sched.step()

        if it % 100 == 0 or it == start:
            elapsed = time.time() - t0
            eta = elapsed / (it - start + 1) * (num_it - it) / 60
            if target == "neural-est":
                ref = mse(d["h_ls"], d["h"]).item()
                print(f"it {it:5d} | MSE neural {loss.item():.4e} | MSE LS {ref:.4e} "
                      f"| {elapsed:.0f} s | ETA {eta:.0f} min")
            else:
                ref = 1.0 - loss.item() / torch.log(torch.tensor(2.0)).item()
                print(f"it {it:5d} | BCE {loss.item():.4f} | "
                      f"rate ~ {ref:.3f} bit/bit | {elapsed:.0f} s | ETA {eta:.0f} min")
            log.append([it, loss.item(), ref])

        if args.ckpt and it % tr.get("ckpt_every", 500) == 0:
            os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict() if sched else None,
                        "it": it, "log": log}, args.ckpt)

    weights = sec["weights"]
    os.makedirs(os.path.dirname(weights), exist_ok=True)
    torch.save(model.state_dict(), weights)
    os.makedirs("results", exist_ok=True)
    log_path = os.path.join("results", cfg["name"] + "_train_log.csv")
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "loss",
                    "mse_ls" if target == "neural-est" else "rate_bit_per_bit"])
        w.writerows(log)
    print(f"Saved {weights} and {log_path}")


if __name__ == "__main__":
    main()
