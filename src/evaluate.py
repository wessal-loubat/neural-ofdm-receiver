"""Monte-Carlo BER/BLER evaluation. Saves raw results to results/<name>.csv.

Usage:
    python -m src.evaluate --config configs/e1_baselines.yaml [--quick]
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import yaml
import sionna.phy
from sionna.phy.utils import sim_ber

from src.system import LinkSetup, E2ESystem, estimate_covariances
from src.models import NeuralChannelEstimator, NeuralReceiver


def load_or_estimate_cov(setup, cache_dir="results/cov"):
    """Covariances depend on channel model, speed and antennas: cache per setting."""
    c = setup.cfg
    if c["scenario"] == "umi":
        chan = "umi"
        if c["umi_indoor_prob"] is not None:
            chan += f"_in{c['umi_indoor_prob']:g}"
        if c["umi_los"] is not None:
            chan += "_los" if c["umi_los"] else "_nlos"
    else:
        chan = f"cdl{c['cdl_model']}"
    path = os.path.join(cache_dir, f"cov_{chan}_{c['speed']:g}mps_"
                                   f"{c['num_rx_ant']}rx.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["r_f"], d["r_t"], d["r_s"]
    print("Estimating channel covariance matrices (one-off)...")
    r_f, r_t, r_s = estimate_covariances(setup)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(path, r_f=r_f, r_t=r_t, r_s=r_s)
    return r_f, r_t, r_s


def lmmse_covariances(cfg, setup):
    """Covariances given to LMMSE. Default: those of the test channel (genie prior).
    `cov_from` (list of link overrides): average covariances of other channels, i.e.
    an LMMSE that only knows the statistics of the channels it was designed for."""
    sources = cfg.get("cov_from")
    if not sources:
        print("LMMSE covariances: test channel (genie)")
        return load_or_estimate_cov(setup)
    covs = [load_or_estimate_cov(LinkSetup(**{**cfg["link"], **o})) for o in sources]
    print(f"LMMSE covariances: average of {sources}")
    return tuple(sum(m) / len(m) for m in zip(*covs))


def load_neural_est(cfg, setup):
    """Rebuild the trained CNN channel estimator from the weights file."""
    dev = sionna.phy.config.device
    ne = cfg["neural_est"]
    model = NeuralChannelEstimator(num_rx_ant=setup.cfg["num_rx_ant"], **ne["model"])
    model.load_state_dict(torch.load(ne["weights"], map_location=dev))
    return model.to(dev).eval()


def load_neural_rx(cfg, setup):
    """Rebuild the trained neural receiver from the weights file."""
    dev = sionna.phy.config.device
    nr = cfg["neural_rx"]
    model = NeuralReceiver(num_rx_ant=setup.cfg["num_rx_ant"],
                           num_bits_per_symbol=setup.cfg["num_bits_per_symbol"],
                           **nr["model"])
    model.load_state_dict(torch.load(nr["weights"], map_location=dev))
    return model.to(dev).eval()


# (better, worse) pairs that must hold, up to Monte-Carlo noise
EXPECTED_ORDER = [("perfect-csi", "lmmse"), ("lmmse", "ls"),
                  ("perfect-csi", "neural-est"), ("neural-est", "ls"),
                  ("perfect-csi", "neural-rx"), ("neural-rx", "ls")]


def load_results_csv(path, ebno):
    """Reads a results CSV; keeps the methods whose Eb/N0 grid matches `ebno`."""
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["method"], []).append(r)
    out = {}
    for m, rs in rows.items():
        grid = np.array([float(r["ebno_db"]) for r in rs])
        if grid.shape == ebno.shape and np.allclose(grid, ebno):
            out[m] = {"ber": np.array([float(r["ber"]) for r in rs]),
                      "bler": np.array([float(r["bler"]) for r in rs])}
    return out


def sanity_check(ebno, results):
    """BLER ordering check: e.g. perfect CSI <= LMMSE <= LS.
    Returns the number of method pairs actually compared."""
    ok, compared = True, 0
    for better, worse in EXPECTED_ORDER:
        if better not in results or worse not in results:
            continue
        compared += 1
        b, w = results[better]["bler"], results[worse]["bler"]
        region = (w > 1e-3) & (w < 0.9)          # informative region only
        bad = region & (b > 1.1 * w)              # 10 % tolerance for MC noise
        if bad.any():
            ok = False
            print(f"[WARNING] {better} worse than {worse} at Eb/N0 = {ebno[bad]} dB")
    if compared:
        print(f"[SANITY] {compared} pair(s) compared: "
              + ("ordering OK" if ok else "ordering violated -> debug"))
    return compared


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--quick", action="store_true",
                   help="few Monte-Carlo iterations (smoke test)")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seed = cfg.get("seed", 42)
    sionna.phy.config.seed = seed
    torch.manual_seed(seed)
    print(f"Device: {sionna.phy.config.device}")

    setup = LinkSetup(**cfg["link"])
    ev = cfg["eval"]
    ebno = np.arange(ev["ebno_db_min"], ev["ebno_db_max"] + 1e-9, ev["ebno_db_step"])
    ebno_t = torch.tensor(ebno, dtype=torch.float32, device=sionna.phy.config.device)
    max_mc_iter = 5 if args.quick else ev["max_mc_iter"]
    extra = {"target_bler": ev["target_bler"]} if "target_bler" in ev else {}
    print(f"n = {setup.n} coded bits, k = {setup.k} info bits per slot")

    cov = lmmse_covariances(cfg, setup) if "lmmse" in cfg["methods"] else None
    neural_est = load_neural_est(cfg, setup) if "neural-est" in cfg["methods"] else None
    neural_rx = load_neural_rx(cfg, setup) if "neural-rx" in cfg["methods"] else None

    results = {}
    for method in cfg["methods"]:
        print(f"\n=== {method} ===")
        model = E2ESystem(setup, method, cov, neural_est, neural_rx)
        t0 = time.time()
        with torch.no_grad():
            ber, bler = sim_ber(model, ebno_t,
                                batch_size=ev["batch_size"],
                                num_target_block_errors=ev["num_target_block_errors"],
                                max_mc_iter=max_mc_iter, verbose=True, **extra)
        results[method] = {"ber": ber.cpu().numpy(), "bler": bler.cpu().numpy()}
        print(f"{method}: {time.time() - t0:.0f} s")

    os.makedirs("results", exist_ok=True)
    out = os.path.join("results", cfg["name"] + ("_quick" if args.quick else "") + ".csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "ebno_db", "ber", "bler"])
        for m, r in results.items():
            for e, b, bl in zip(ebno, r["ber"], r["bler"]):
                w.writerow([m, f"{e:.2f}", f"{b:.6e}", f"{bl:.6e}"])
    print(f"\nSaved {out}")

    # Reference curves (e.g. baselines simulated earlier on the same Eb/N0 grid)
    checked = dict(results)
    for path in cfg.get("reference_csv", []):
        for m, r in load_results_csv(path, ebno).items():
            checked.setdefault(m, r)
    compared = sanity_check(ebno, checked)
    if compared == 0:
        print("[SANITY] nothing to compare: add methods or a reference_csv")


if __name__ == "__main__":
    main()
