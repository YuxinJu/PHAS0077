# tools/loo.py
"""
Bootstrap-style leave-one-out (actually, leave-k%-out) stability check.

For each iteration:
  - randomly drop a small fraction of lines (default 1%) from the network
  - re-run marvel1 with the same hyper-parameters
  - align levels with the baseline run and compute |ΔE| median and 95th percentile

Outputs in --outdir:
  - baseline energies CSV from the baseline run (label 'base')
  - one energies CSV per iteration (labels 'loo1', 'loo2', ...)
  - loo_summary.csv with per-iteration median/95%(|ΔE|)
"""

import os
import argparse
import random
import subprocess
import sys
import pandas as pd
import numpy as np


def read_edges_only(path):
    """
    Return (edges, lines, cut_index):
      edges: list of (line_idx, text) for edge lines
      lines: all lines of the file
      cut_index: index where "# ==== LEVEL ID MAP" starts
    """
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    cut = len(lines)
    for i, ln in enumerate(lines):
        if ln.startswith("# ==== LEVEL ID MAP"):
            cut = i
            break

    edges = []
    for i in range(cut):
        if not lines[i].strip() or lines[i].startswith("#"):
            continue
        edges.append((i, lines[i]))
    return edges, lines, cut


def find_output_csv(dirpath, label):
    """Find the first energies CSV that contains the label."""
    for name in os.listdir(dirpath):
        if name.endswith("_energies_marvel1.csv") and label in name:
            return os.path.join(dirpath, name)
    return None


def run_marvel1(py, script, network, ref, a, autoscale, autoscale_cap, outdir, label):
    cmd = [
        py, script,
        "--network", network,
        "--ref", ref,
        "--a", str(a),
        "--autoscale", autoscale,
        "--autoscale-cap", str(autoscale_cap),
        "--outdir", outdir,
        "--label", label,
    ]
    subprocess.run(cmd, check=True)
    csv_path = find_output_csv(outdir, label)
    if not csv_path:
        raise RuntimeError(f"Could not find energies CSV for label='{label}' in {outdir}")
    return csv_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--marvel1", default="src/marvel1/marvel1.py")
    ap.add_argument("--network", required=True)
    ap.add_argument("--ref", default="0 0 0 0 0 1 e")
    ap.add_argument("--a", type=float, default=0.1)
    ap.add_argument("--autoscale", default="tag")
    ap.add_argument("--autoscale_cap", type=float, default=30000)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--drop_frac", type=float, default=0.01)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    PY = sys.executable

    # Baseline
    base_csv = run_marvel1(PY, args.marvel1, args.network, args.ref,
                           args.a, args.autoscale, args.autoscale_cap,
                           args.outdir, "base")
    df_base = pd.read_csv(base_csv)
    E0 = dict(zip(df_base["level_id"], df_base["energy_cm-1"]))

    edges, lines, cut = read_edges_only(args.network)
    m = len(edges)
    k = max(int(round(m * args.drop_frac)), 1)

    stats = []
    for it in range(1, args.iters + 1):
        pick = set(idx for idx, _ in random.sample(edges, k))
        tmp_net = os.path.join(args.outdir, f"tmp_{it}.net")

        # Write a temporary network with the selected lines removed
        with open(tmp_net, "w", encoding="utf-8") as f:
            for idx, ln in edges:
                if idx in pick:
                    continue
                f.write(ln)
            # copy the level map verbatim
            for i in range(cut, len(lines)):
                f.write(lines[i])

        label = f"loo{it}"
        csv_i = run_marvel1(PY, args.marvel1, tmp_net, args.ref,
                            args.a, args.autoscale, args.autoscale_cap,
                            args.outdir, label)
        df_i = pd.read_csv(csv_i)
        Em = dict(zip(df_i["level_id"], df_i["energy_cm-1"]))

        # Compare energies on common levels
        common = sorted(set(E0) & set(Em))
        diffs = np.array([Em[i] - E0[i] for i in common], dtype=float)
        med = float(np.median(np.abs(diffs))) if diffs.size else np.nan
        q95 = float(np.quantile(np.abs(diffs), 0.95)) if diffs.size else np.nan
        stats.append((it, med, q95, len(common)))
        print(f"iter {it}: median |ΔE|={med:.3e}, q95 |ΔE|={q95:.3e}, common={len(common)}")

    # Summary table
    out_csv = os.path.join(args.outdir, "loo_summary.csv")
    pd.DataFrame(stats, columns=["iter", "abs_dE_median", "abs_dE_q95", "N_common"]).to_csv(out_csv, index=False)
    print("✅ LOO summary written to:", out_csv)


if __name__ == "__main__":
    main()
