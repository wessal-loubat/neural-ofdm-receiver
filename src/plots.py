"""Plot BER/BLER curves from a results CSV (never re-simulates).

Usage:
    python -m src.plots --csv results/e1_baselines.csv [more.csv ...] --metric bler \
        --out figures/e1_baselines_bler
With several CSVs, a method present in more than one file is taken from the first.
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Same label / color / marker per method in every figure of the project
# (colorblind-safe Okabe-Ito colors + distinct markers as secondary encoding)
STYLE = {
    "perfect-csi": ("Perfect CSI", "#000000", "o", "--"),
    "lmmse":       ("LMMSE estimation", "#0072B2", "s", "-"),
    "ls":          ("LS + lin. interp.", "#E69F00", "^", "-"),
    "neural-est":  ("Neural channel est.", "#009E73", "D", "-"),
    "neural-rx":   ("Neural receiver", "#D55E00", "v", "-"),
}


def plot_curves(csv_paths, metric, out_stem, title=None):
    if isinstance(csv_paths, str):
        csv_paths = [csv_paths]
    data = defaultdict(lambda: ([], []))
    for path in csv_paths:
        seen_before = set(data)
        with open(path) as f:
            for row in csv.DictReader(f):
                v = float(row[metric])
                # zero = no error observed, cannot be shown on a log scale
                if v > 0 and row["method"] not in seen_before:
                    data[row["method"]][0].append(float(row["ebno_db"]))
                    data[row["method"]][1].append(v)

    fig, ax = plt.subplots(figsize=(5, 3.8))
    for m in STYLE:            # fixed order, independent of CSV order
        if m in data:
            label, color, marker, ls = STYLE[m]
            ax.semilogy(*data[m], color=color, marker=marker, linestyle=ls,
                        linewidth=1.5, markersize=5, label=label)
    ax.set_xlabel(r"$E_b/N_0$ [dB]")
    ax.set_ylabel(metric.upper())
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    if title:
        ax.set_title(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_stem) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=200)
    print(f"Saved {out_stem}.pdf / .png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, nargs="+")
    p.add_argument("--metric", choices=["ber", "bler"], default="bler")
    p.add_argument("--out", required=True)
    p.add_argument("--title", default=None)
    a = p.parse_args()
    plot_curves(a.csv, a.metric, a.out, a.title)
