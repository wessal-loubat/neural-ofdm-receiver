"""Per-slot analysis of block errors (hypothesis H3).

Question: the neural receiver has an error floor near 1e-2 on CDL-C. Do the slots
where it fails also fail for the other receivers (hard channels), or only for it
(a weakness of the network)? And what do these channels look like?

Every receiver sees exactly the same slots (same bits, channel and noise).
Usage:
    python -m src.analyze_slots --config configs/h3_slots_cdlC.yaml
Writes results/<name>.csv (one row per slot) and prints a summary.
"""
import argparse
import csv
import os

import numpy as np
import torch
import yaml
import sionna.phy
from sionna.phy.ofdm import LSChannelEstimator

from src.system import LinkSetup, E2ESystem
from src.evaluate import lmmse_covariances, load_neural_est, load_neural_rx


def channel_features(h, h_ls):
    """Per-slot channel descriptors. h, h_ls: [B, A, T, F] complex."""
    g = (h.abs() ** 2).sum(dim=1)                            # [B, T, F] gain after MRC
    g_norm = g / g.mean(dim=(1, 2), keepdim=True)
    p_ant = (h.abs() ** 2).mean(dim=(2, 3))                  # [B, A]
    ls_err = ((h_ls - h).abs() ** 2).mean(dim=(1, 2, 3)) / (h.abs() ** 2).mean(dim=(1, 2, 3))
    return {
        # spread of the gain over subcarriers: frequency selectivity
        "freq_selectivity": (g.mean(dim=1).std(dim=1) / g.mean(dim=(1, 2))),
        # deepest fade of the slot, relative to its mean gain
        "min_gain_db": 10 * torch.log10(g_norm.amin(dim=(1, 2))),
        # fraction of resource elements more than 10 dB below the mean gain
        "deep_fade_frac": (g_norm < 0.1).float().mean(dim=(1, 2)),
        # power imbalance between the two receive antennas
        "ant_imbalance_db": (10 * torch.log10(p_ant[:, 0] / p_ant[:, -1])).abs(),
        # normalized MSE of the LS estimate
        "ls_nmse_db": 10 * torch.log10(ls_err),
    }


def summarize(rows, methods, feats):
    """Failure overlap between receivers and feature medians (failed vs. decoded)."""
    err = {m: np.array([r[f"err_{m}"] for r in rows], bool) for m in methods}
    n = len(rows)
    print(f"\n{n} slots")
    for m in methods:
        print(f"  {m:12s} block errors {err[m].sum():5d}  BLER {err[m].mean():.2e}")
    ref = "neural-rx" if "neural-rx" in methods else methods[-1]
    fails = err[ref]
    if fails.sum():
        print(f"\nAmong the {fails.sum()} slots where {ref} fails, share that also fail for:")
        for m in methods:
            if m != ref:
                print(f"  {m:12s} {err[m][fails].mean():.1%}")
    print(f"\nFeature medians: slots where {ref} fails vs. decodes")
    for f in feats:
        v = np.array([r[f] for r in rows])
        a = np.median(v[fails]) if fails.any() else float("nan")
        print(f"  {f:18s} failed {a:9.3f}   decoded {np.median(v[~fails]):9.3f}")


@torch.no_grad()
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
    methods = cfg["methods"]
    cov = lmmse_covariances(cfg, setup) if "lmmse" in methods else None
    ne = load_neural_est(cfg, setup) if "neural-est" in methods else None
    nr = load_neural_rx(cfg, setup) if "neural-rx" in methods else None
    systems = {m: E2ESystem(setup, m, cov, ne, nr) for m in methods}
    tx = systems[methods[0]]                       # shared transmitter + channel
    ls = LSChannelEstimator(setup.rg, interpolation_type="lin")
    an = cfg["analysis"]
    bs = an["batch_size"]

    rows = []
    for ebno_db in an["ebno_db"]:
        ebno = torch.tensor(float(ebno_db), device=dev)
        start = len(rows)
        for _ in range(an["num_batches"]):
            b, y, h, no = tx.transmit(bs, ebno)
            h_ls, _ = ls(y, no)
            feats = channel_features(h[:, 0, :, 0, 0], h_ls[:, 0, :, 0, 0])
            errs = {m: (b != s.decoder(s.detect(y, h, no))).any(dim=-1).flatten()
                    for m, s in systems.items()}
            for i in range(bs):
                r = {"ebno_db": float(ebno_db)}
                r.update({f"err_{m}": int(e[i]) for m, e in errs.items()})
                r.update({k: float(v[i]) for k, v in feats.items()})
                rows.append(r)
        print(f"\n===== Eb/N0 = {ebno_db} dB =====")
        summarize(rows[start:], methods, list(feats))

    os.makedirs("results", exist_ok=True)
    out = os.path.join("results", cfg["name"] + ".csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
