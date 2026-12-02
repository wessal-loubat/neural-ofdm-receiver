"""E4: receiver complexity -- trainable parameters and inference time per slot.

Only the part that differs between methods is timed: channel estimation +
equalization + demapping (E2ESystem.detect). Transmitter, channel and LDPC
decoder are identical for all methods and excluded. LMMSE covariances are
computed offline (before timing), as a real receiver would.

Usage:
    python -m src.complexity --config configs/e4_complexity.yaml
Saves results/e4_complexity.csv.
"""
import argparse
import csv
import os
import time

import torch
import yaml
import sionna.phy

from src.system import LinkSetup, E2ESystem
from src.evaluate import load_or_estimate_cov, load_neural_est, load_neural_rx
from src.models import count_parameters


@torch.no_grad()
def time_detect(model, batch_size, ebno_db, repeats, warmup=5):
    """Mean wall-clock time of model.detect() for one batch, in seconds."""
    _, y, h, no = model.transmit(batch_size, ebno_db)
    for _ in range(warmup):                  # CUDA kernels compiled / cached
        model.detect(y, h, no)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        model.detect(y, h, no)
    if torch.cuda.is_available():
        torch.cuda.synchronize()             # wait for the GPU before stopping the clock
    return (time.perf_counter() - t0) / repeats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    sionna.phy.config.seed = cfg.get("seed", 42)
    torch.manual_seed(cfg.get("seed", 42))
    dev = sionna.phy.config.device

    setup = LinkSetup(**cfg["link"])
    cov = load_or_estimate_cov(setup)
    nets = {"neural_est": load_neural_est(cfg, setup),
            "neural_rx": load_neural_rx(cfg, setup)}
    c = cfg["complexity"]
    print(f"Device: {dev} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    rows = []
    for m in cfg["methods"]:
        model = E2ESystem(setup, m, cov, **nets)
        params = (count_parameters(nets["neural_est"]) if m == "neural-est" else
                  count_parameters(nets["neural_rx"]) if m == "neural-rx" else 0)
        for bs in c["batch_sizes"]:
            t = time_detect(model, bs, c["ebno_db"], c["repeats"])
            rows.append([m, params, bs, t * 1e3, t * 1e3 / bs])
            print(f"{m:12s} | {params:9,d} params | batch {bs:4d} | "
                  f"{t * 1e3:8.2f} ms per batch | {t * 1e3 / bs:7.3f} ms per slot")

    os.makedirs("results", exist_ok=True)
    out = os.path.join("results", cfg["name"] + ".csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "trainable_params", "batch_size",
                    "ms_per_batch", "ms_per_slot"])
        w.writerows([[m, p_, bs, f"{tb:.4f}", f"{ts:.5f}"] for m, p_, bs, tb, ts in rows])
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
