"""Required Eb/N0 to reach a target BLER, per method and per scenario.

Used for E2 (scenario = UT speed), E3 (scenario = channel model) and
E5 (scenario = network depth). Numeric scenario labels give a numeric x axis,
text labels a categorical one.

Reads result CSVs only (never re-simulates). For each method, the Eb/N0 at the
target BLER is interpolated linearly in log10(BLER) between the two simulated
points that bracket the target.

Usage:
    python -m src.summarize --target 0.1 \
        --scenario 0 results/e1_baselines.csv results/e1_neural_est.csv results/e1_neural_rx.csv \
        --scenario 10 results/e2_speed10.csv \
        --scenario 30 results/e2_speed30.csv \
        --out results/e2_summary.csv --fig figures/e2_mobility --xlabel "UT speed [m/s]"
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.plots import STYLE


def load(paths):
    """{method: [(ebno, bler), ...]}; a method in several files is taken from the first."""
    data = defaultdict(list)
    for path in paths:
        seen_before = set(data)
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["method"] not in seen_before:
                    data[row["method"]].append((float(row["ebno_db"]), float(row["bler"])))
    return data


def required_ebno(points, target):
    """Eb/N0 [dB] at which BLER crosses `target`, or None if it never does."""
    pts = sorted(p for p in points if p[1] > 0)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= target > y1:
            return x0 + (math.log10(target) - math.log10(y0)) \
                / (math.log10(y1) - math.log10(y0)) * (x1 - x0)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=float, default=0.1)
    p.add_argument("--scenario", nargs="+", action="append", required=True,
                   metavar=("LABEL", "CSV"), help="scenario label followed by its CSV files")
    p.add_argument("--out", required=True)
    p.add_argument("--fig", required=True)
    p.add_argument("--xlabel", default="UT speed [m/s]")
    a = p.parse_args()

    table = {}                                   # (method, label) -> Eb/N0
    speeds = []                                  # scenario labels, in the given order
    for sc in a.scenario:
        label, paths = sc[0], sc[1:]
        speeds.append(label)
        for m, pts in load(paths).items():
            table[(m, label)] = required_ebno(pts, a.target)
    try:
        xpos = {s: float(s) for s in speeds}     # numeric axis (speed, depth)
    except ValueError:
        xpos = {s: i for i, s in enumerate(speeds)}   # categorical axis (channel)

    methods = [m for m in STYLE if any((m, s) in table for s in speeds)]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + [f"ebno_db_at_bler_{a.target:g}_{s}" for s in speeds])
        for m in methods:
            w.writerow([m] + [("" if table.get((m, s)) is None else f"{table[(m, s)]:.2f}")
                              for s in speeds])
    print(f"Saved {a.out}")
    for m in methods:
        print(f"{m:12s} " + " | ".join(
            f"{s}: " + ("n/a" if table.get((m, s)) is None else f"{table[(m, s)]:.2f} dB")
            for s in speeds))

    fig, ax = plt.subplots(figsize=(5, 3.8))
    for m in methods:
        xs = [s for s in speeds if table.get((m, s)) is not None]
        label, color, marker, ls = STYLE[m]
        ax.plot([xpos[s] for s in xs], [table[(m, s)] for s in xs], color=color, marker=marker,
                linestyle=ls, linewidth=1.5, markersize=5, label=label)
    ax.set_xlabel(a.xlabel)
    ax.set_ylabel(f"Required $E_b/N_0$ at BLER = {a.target:g} [dB]")
    ax.set_xticks([xpos[s] for s in speeds], speeds)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.fig) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.fig}.{ext}", dpi=200)
    print(f"Saved {a.fig}.pdf / .png")


if __name__ == "__main__":
    main()
