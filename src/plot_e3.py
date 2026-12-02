"""Plot E3 (generalization CDL-C -> CDL-D / UMi) from saved CSVs.

Usage:  python src/plot_e3.py            (reads results/e3_<channel>_<method>.csv)
Output: figures/e3_generalization.pdf / .png  +  results/e3_summary.csv

Never re-simulates: reads only the CSVs in results/.
"""
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
FIG_DIR = "figures"
CHANNELS = {"cdlD": "CDL-D", "umi": "UMi"}
TARGET_BLER = 1e-1
MIN_BLOCK_ERRORS = 100  # below this, the point is flagged as low-confidence

# Same color / marker per method in every figure of the project
METHODS = {
    "perfect-csi": ("Perfect CSI", "black", "o", "--"),
    "lmmse": ("LMMSE", "tab:blue", "s", "-"),
    "ls": ("LS", "tab:orange", "^", "-"),
    "neural-est": ("Neural estimator", "tab:green", "D", "-"),
    "neural-rx": ("Neural receiver", "tab:red", "v", "-"),
}


def find_col(df, *keys):
    """Return the first column whose lower-cased name contains one of keys."""
    for k in keys:
        for c in df.columns:
            if k in c.lower().replace(" ", "").replace("_", ""):
                return c
    return None


def load(path):
    df = pd.read_csv(path)
    ebno = find_col(df, "ebno", "snr")
    bler = find_col(df, "bler")
    blk = find_col(df, "blockerr", "blkerr", "nblockerr")
    if ebno is None or bler is None:
        raise ValueError(f"{path}: columns not found in {list(df.columns)}")
    out = pd.DataFrame({"ebno": df[ebno].astype(float), "bler": df[bler].astype(float)})
    out["block_errors"] = df[blk].astype(float) if blk else np.nan
    return out.sort_values("ebno")


def ebno_at(df, target):
    """Eb/N0 where BLER first crosses target (log-linear interpolation)."""
    x, y = df["ebno"].to_numpy(), df["bler"].to_numpy()
    idx = np.where(y <= target)[0]
    if len(idx) == 0 or idx[0] == 0:
        return np.nan
    j = idx[0]
    l0, l1 = np.log10(max(y[j - 1], 1e-12)), np.log10(max(y[j], 1e-12))
    return x[j - 1] + (np.log10(target) - l0) / (l1 - l0) * (x[j] - x[j - 1])


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, len(CHANNELS), figsize=(10, 4), sharey=True)
    summary = []

    for ax, (ch_key, ch_name) in zip(axes, CHANNELS.items()):
        for m_key, (label, color, marker, ls) in METHODS.items():
            path = os.path.join(RESULTS_DIR, f"e3_{ch_key}_{m_key}.csv")
            if not os.path.exists(path):
                print(f"[skip] {path} not found")
                continue
            df = load(path)
            df = df[df["bler"] > 0]  # log scale
            ax.semilogy(df["ebno"], df["bler"], ls, color=color, marker=marker,
                        markersize=4, label=label)
            # hollow marker on points with < MIN_BLOCK_ERRORS block errors
            low = df[df["block_errors"] < MIN_BLOCK_ERRORS]
            ax.semilogy(low["ebno"], low["bler"], linestyle="none", marker=marker,
                        markersize=9, markerfacecolor="none", markeredgecolor=color)
            summary.append({"channel": ch_name, "method": label,
                            f"ebno_at_bler_{TARGET_BLER:g}_dB": round(ebno_at(df, TARGET_BLER), 2),
                            "min_bler": df["bler"].min(),
                            "low_conf_points": int(len(low))})

        ax.axhline(TARGET_BLER, color="gray", linewidth=0.8, linestyle=":")
        ax.set_title(f"Test on {ch_name} (trained on CDL-C)")
        ax.set_xlabel(r"$E_b/N_0$ [dB]")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_ylim(1e-5, 1.5)
    axes[0].set_ylabel("BLER")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8,
               bbox_to_anchor=(0.5, -0.08))
    fig.text(0.5, -0.12, f"Hollow markers: < {MIN_BLOCK_ERRORS} block errors (stopped at max iterations)",
             ha="center", fontsize=8)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"e3_generalization.{ext}"), bbox_inches="tight", dpi=200)
    pd.DataFrame(summary).to_csv(os.path.join(RESULTS_DIR, "e3_summary.csv"), index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
