# tools/benchplots.py
"""
Plot heatmaps and rankings from bench_results.csv.

For a fixed dataset (dedup|raw) and zcut (off|30), we produce:
  - heat_{dataset}_z{zcut}_{autoscale}.png  : chi2_red over grid a × cap
  - top20_{dataset}_z{zcut}.csv             : top-20 rows by smallest chi2_red
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def heatmap(ax, data, xlabels, ylabels, title):
    im = ax.imshow(data, aspect="auto", origin="lower")
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels(xlabels, rotation=45, ha="right")
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels(ylabels)
    ax.set_title(title)
    # annotate cells
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench_csv", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--dataset", choices=["dedup", "raw"], default="dedup")
    ap.add_argument("--zcut", default="off")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.bench_csv)
    df = df[(df["dataset"] == args.dataset) & (df["zcut"].astype(str) == str(args.zcut))].copy()
    # Clean numeric columns
    for col in ["chi2_red", "a", "cap"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    caps = sorted(df["cap"].dropna().unique())
    As = sorted(df["a"].dropna().unique())

    # One heatmap per autoscale mode
    for mode in df["autoscale"].dropna().unique():
        sub = df[df["autoscale"] == mode]
        grid = np.full((len(As), len(caps)), np.nan)
        for i, a in enumerate(As):
            for j, c in enumerate(caps):
                m = sub[(sub["a"] == a) & (sub["cap"] == c)]
                if not m.empty:
                    grid[i, j] = float(m["chi2_red"].iloc[0])

        fig, ax = plt.subplots(figsize=(1.2 + 0.6 * len(caps), 1.2 + 0.5 * len(As)))
        im = heatmap(ax, grid, [str(c) for c in caps], [str(a) for a in As],
                     f"{args.dataset}, zcut={args.zcut}, autoscale={mode}")
        fig.colorbar(im, ax=ax, label="chi2_red")
        plt.tight_layout()
        out_png = os.path.join(args.outdir, f"heat_{args.dataset}_z{args.zcut}_{mode}.png")
        plt.savefig(out_png, dpi=180)
        plt.close(fig)

    # Top-20 by smallest chi2_red
    top = df.sort_values("chi2_red", ascending=True).head(20)
    top.to_csv(os.path.join(args.outdir, f"top20_{args.dataset}_z{args.zcut}.csv"), index=False)
    print("✅ Plots/tables written to:", args.outdir)


if __name__ == "__main__":
    main()
