"""Plot E5 (ablation: depth of the neural channel estimator) from saved CSVs.

Usage:  python src/plot_e5.py
Reads:  results/e5_est_blocks{1,2,4,8}.csv  (+ results/e1_baselines.csv for LS / LMMSE / perfect CSI)
Output: figures/e5_depth.pdf / .png  +  results/e5_summary.csv
Never re-simulates.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR, FIG_DIR = "results", "figures"
TARGET_BLER = 1e-1
BLOCKS = [1, 2, 4, 8]
# Trainable parameters per depth (printed by the E5 training runs, see journal, session 9)
PARAMS = {1: 79_108, 2: 152_964, 4: 300_676, 8: 596_100}
BASELINES = {"perfect-csi": ("Perfect CSI", "black", "--"),
             "lmmse": ("LMMSE", "tab:blue", "-"),
             "ls": ("LS", "tab:orange", "-")}
DEPTH_COLORS = plt.cm.Greens(np.linspace(0.45, 0.95, len(BLOCKS)))


def load(path, method=None):
    """Return (ebno, bler) for one method of a results CSV (method, ebno_db, ber, bler)."""
    df = pd.read_csv(path)
    if "method" in df.columns:
        if method is None:  # E5 files: keep the neural estimator rows
            df = df[df["method"].str.contains("neural", case=False)]
        else:
            df = df[df["method"] == method]
    df = df.sort_values("ebno_db")
    return df["ebno_db"].to_numpy(float), df["bler"].to_numpy(float)


def ebno_at(x, y, target=TARGET_BLER):
    """Eb/N0 where BLER first crosses target (log-linear interpolation)."""
    idx = np.where(y <= target)[0]
    if len(idx) == 0 or idx[0] == 0:
        return np.nan
    j = idx[0]
    l0, l1 = np.log10(max(y[j - 1], 1e-12)), np.log10(max(y[j], 1e-12))
    return x[j - 1] + (np.log10(target) - l0) / (l1 - l0) * (x[j] - x[j - 1])


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    summary = []

    # Left: BLER curves
    base_path = os.path.join(RESULTS_DIR, "e1_baselines.csv")
    ebno_ls = np.nan
    if os.path.exists(base_path):
        for m, (label, color, ls) in BASELINES.items():
            x, y = load(base_path, m)
            if len(x) == 0:
                continue
            keep = y > 0
            ax1.semilogy(x[keep], y[keep], ls, color=color, marker="o", markersize=3, label=label)
            if m == "ls":
                ebno_ls = ebno_at(x, y)
    for b, color in zip(BLOCKS, DEPTH_COLORS):
        path = os.path.join(RESULTS_DIR, f"e5_est_blocks{b}.csv")
        if not os.path.exists(path):
            print(f"[skip] {path} not found")
            continue
        x, y = load(path)
        keep = y > 0
        ax1.semilogy(x[keep], y[keep], "-", color=color, marker="D", markersize=3,
                     label=f"Neural est., {b} block{'s' if b > 1 else ''}")
        e = ebno_at(x, y)
        summary.append({"blocks": b, "params": PARAMS.get(b),
                        f"ebno_at_bler_{TARGET_BLER:g}_dB": round(e, 2),
                        "gain_vs_ls_dB": round(ebno_ls - e, 2) if not np.isnan(ebno_ls) else None})

    ax1.axhline(TARGET_BLER, color="gray", linewidth=0.8, linestyle=":")
    ax1.set_xlabel(r"$E_b/N_0$ [dB]")
    ax1.set_ylabel("BLER")
    ax1.set_title("BLER vs Eb/N0 (CDL-C, 0 m/s)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=7, loc="lower left")

    # Right: required Eb/N0 vs depth
    s = pd.DataFrame(summary)
    if not s.empty:
        col = f"ebno_at_bler_{TARGET_BLER:g}_dB"
        ax2.plot(s["blocks"], s[col], "D-", color="tab:green")
        for _, r in s.iterrows():
            ax2.annotate(f"{r[col]:.2f} dB\n{int(r['params']) // 1000}k params",
                         (r["blocks"], r[col]), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=7)
        ax2.set_xscale("log", base=2)
        ax2.set_xticks(BLOCKS)
        ax2.set_xticklabels([str(b) for b in BLOCKS])
        ax2.set_xlim(0.7, 11.5)
        lo, hi = s[col].min(), s[col].max()
        ax2.set_ylim(lo - 0.1, hi + 0.15)
    ax2.set_xlabel("Residual blocks")
    ax2.set_ylabel(r"$E_b/N_0$ at BLER = $10^{-1}$ [dB]")
    ax2.set_title("Required Eb/N0 vs depth")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"e5_depth.{ext}"), bbox_inches="tight", dpi=200)
    s.to_csv(os.path.join(RESULTS_DIR, "e5_summary.csv"), index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
