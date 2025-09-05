# tools/diagnostics.py
# -*- coding: utf-8 -*-
"""
Diagnostics for a MARVEL-1 run.

Inputs:
  --energies     path to "..._energies_marvel1.csv" (level energies)
  --network_rew  path to "..._network_reweighted.txt" (final per-line σ_eff)

Default outputs (basic mode, in --outdir):
  - line_diagnostics.csv   (per-line Δ, z, weight, influence)
  - z_abs_hist.png         (histogram of |z|)
  - z_signed_hist.png      (histogram of signed z, clipped to [-4,4])
  - z_qq.png               (QQ plot of z vs N(0,1))
  - per_tag_stats.csv      (per-tag mean(z), std(z), 95th percentile of |z|)
  - influence_top100.csv   (top 100 lines by w * Δ^2)
  - weights_hist.png       (histogram of log10(w))
  - fit_report.txt         (recomputed dof and χ²_red)

Subcommands:
  per_tag     -> per-tag_stats.csv + per_tag_q95.png
  influence   -> influence.csv + influence_top.png
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# ----------------- helpers to read files -----------------

def read_reweighted_network(path):
    """Read the reweighted network up to (but not including) the level map."""
    edges = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            if ln.startswith("#"):  # level map begins; stop
                break
            u, v, nu, deff, tag = ln.split()[:5]
            edges.append((int(u), int(v), float(nu), float(deff), tag))
    return edges

def qqplot(z, out_png):
    """QQ plot of standardized residuals against N(0,1)."""
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return
    z = np.sort(z)
    n = z.size
    probs = (np.arange(1, n + 1) - 0.5) / n
    theo = norm.ppf(probs)

    plt.figure()
    plt.scatter(theo, z, s=6, alpha=0.6)
    lim = float(max(np.max(np.abs(theo)), np.max(np.abs(z))))
    plt.plot([-lim, lim], [-lim, lim], lw=1)
    plt.xlabel("Theoretical N(0,1) quantiles")
    plt.ylabel("Sample z quantiles")
    plt.title("QQ plot of standardized residuals z")
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()

# ----------------- extended loaders / merges -----------------

def load_edges_reweighted(net_path):
    """Read reweighted network -> DataFrame with columns u,v,freq,d_eff,tag."""
    rows = []
    with open(net_path, encoding="utf-8") as f:
        for L in f:
            if not L.strip() or L.startswith("#"):
                continue
            u, v, freq, d_eff, tag = L.split()[:5]
            rows.append({
                "u": int(u), "v": int(v),
                "freq": float(freq),
                "d_eff": float(d_eff),
                "tag": tag
            })
    return pd.DataFrame(rows)

def compute_signed_residuals(df_edges, energies_csv):
    """
    Merge energies -> residuals, standardized residuals.
    Energies CSV needs: level_id, energy_cm-1, unc_e1_sd (SD from Eq. 5).
    Residual convention: Delta = nu - (E_u - E_v) (observed - predicted).
    """
    E = pd.read_csv(energies_csv)
    E = E[["level_id", "energy_cm-1", "unc_e1_sd"]].rename(
        columns={"energy_cm-1":"E", "unc_e1_sd":"sd1"}
    )
    m = df_edges.merge(E, left_on="u", right_on="level_id", how="left") \
                .rename(columns={"E":"E_u", "sd1":"sd1_u"}).drop(columns=["level_id"])
    m = m.merge(E, left_on="v", right_on="level_id", how="left") \
         .rename(columns={"E":"E_v", "sd1":"sd1_v"}).drop(columns=["level_id"])

    # Δ = ν - (E_u - E_v); z = Δ / σ_eff
    m["delta"] = m["freq"] - (m["E_u"] - m["E_v"])
    m["z_signed"] = m["delta"] / m["d_eff"]
    m["z_abs"] = np.abs(m["z_signed"])

    # weights / proxies
    m["w"] = 1.0 / (m["d_eff"]**2)
    m["influence_proxy"] = m["w"] * (m["delta"]**2)
    # leverage proxy (ignore covariance): Var(Eu-Ev) ≈ sd1_u^2 + sd1_v^2
    m["var_line_proxy"] = (m["sd1_u"]**2 + m["sd1_v"]**2)
    m["leverage_proxy"] = m["w"] * m["var_line_proxy"]
    return m

# ----------------- per-tag & influence tables -----------------

def per_tag_stats(df, out_csv, out_png=None, top_k=30):
    g = df.groupby("tag")
    stats = g["z_signed"].agg(mean="mean", std="std").reset_index()
    q95 = g["z_abs"].quantile(0.95).rename("q95_absz")
    frac3 = (g["z_abs"].apply(lambda s: (s > 3).mean())
             .rename("frac_gt3"))
    N = g.size().rename("N").reset_index()
    T = stats.merge(q95, on="tag").merge(frac3, on="tag").merge(N, on="tag")
    T = T.sort_values(["q95_absz", "std", "N"], ascending=[False, False, False])
    T.to_csv(out_csv, index=False)

    if out_png:
        Tk = T.head(top_k).sort_values("q95_absz")
        fig = plt.figure(figsize=(8, 6))
        plt.barh(Tk["tag"], Tk["q95_absz"])
        plt.xlabel("95th percentile of |z|")
        plt.ylabel("Tag")
        plt.title("Per-tag residual scale (lower is better)")
        plt.tight_layout()
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
    return T

def influence_tables(df, out_csv, out_png=None, top_k=30):
    T = df[["u","v","tag","freq","d_eff","delta","z_signed",
            "influence_proxy","leverage_proxy"]].copy()
    T["abs_influence"] = np.abs(T["influence_proxy"])
    T = T.sort_values("abs_influence", ascending=False)
    T.to_csv(out_csv, index=False)

    if out_png:
        Tk = T.head(top_k)
        fig = plt.figure(figsize=(9, 6))
        plt.barh(range(len(Tk)), Tk["abs_influence"][::-1])
        yt = (Tk["tag"] + "  (z=" + Tk["z_signed"].round(2).astype(str) + ")")[::-1]
        plt.yticks(range(len(Tk)), yt)
        plt.xlabel(r"Influence proxy  $w\,\Delta^2$")
        plt.title("Top transitions by influence (tag and signed z shown)")
        plt.tight_layout()
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
    return T

# ----------------- BASIC DIAGNOSTICS PIPELINE -----------------

def run_basic(energies, network_rew, outdir):
    os.makedirs(outdir, exist_ok=True)

    # energies
    dfE = pd.read_csv(energies)
    E = dict(zip(dfE["level_id"].values, dfE["energy_cm-1"].values))
    n_levels = len(E)

    # edges
    edges = read_reweighted_network(network_rew)
    m = len(edges)

    # per-line metrics (Δ, z, w, influence)
    rows = []
    for u, v, nu, deff, tag in edges:
        Eu, Ev = E.get(u, np.nan), E.get(v, np.nan)
        if np.isnan(Eu) or np.isnan(Ev) or deff <= 0:
            continue
        Delta = nu - (Eu - Ev)         # observed - predicted
        z = Delta / deff
        w = 1.0 / (deff ** 2)
        infl = w * (Delta ** 2)
        rows.append((u, v, tag, nu, deff, Delta, z, abs(z), w, infl))

    df = pd.DataFrame(rows, columns=[
        "u", "v", "tag", "nu", "d_eff", "Delta", "z", "absz", "w", "influence"
    ])
    df.to_csv(os.path.join(outdir, "line_diagnostics.csv"), index=False)

    # |z| histogram
    plt.figure()
    plt.hist(df["absz"].values, bins=80, alpha=0.85)
    plt.xlabel("|z| = |Δ| / σ_eff")
    plt.ylabel("Count")
    plt.title("|z| histogram")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "z_abs_hist.png"), dpi=180)
    plt.close()

    # signed z histogram (clipped)
    z_signed = np.clip(df["z"].values.astype(float), -4.0, 4.0)
    plt.figure()
    plt.hist(z_signed, bins=80, range=(-4, 4), alpha=0.9)
    plt.axvline(0.0, lw=1)
    plt.axvline(-3.0, lw=1, linestyle="--")
    plt.axvline(+3.0, lw=1, linestyle="--")
    plt.xlabel("Standardized residual z (clipped to [-4, 4])")
    plt.ylabel("Count")
    plt.title("Transition standardized residuals (clipped to [-4, 4])")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "z_signed_hist.png"), dpi=180)
    plt.close()

    # QQ plot (clip for robustness)
    qqplot(np.clip(df["z"].values, -10, 10), os.path.join(outdir, "z_qq.png"))

    # per-tag summary
    g = df.groupby("tag")
    stat = pd.DataFrame({
        "N": g.size(),
        "mean_z": g["z"].mean(),
        "std_z": g["z"].std(ddof=1),
        "q95_absz": g["absz"].quantile(0.95),
    }).sort_values("N", ascending=False)
    stat.to_csv(os.path.join(outdir, "per_tag_stats.csv"))

    # influence top-100
    df.sort_values("influence", ascending=False).head(100)\
      .to_csv(os.path.join(outdir, "influence_top100.csv"), index=False)

    # weight distribution
    plt.figure()
    plt.hist(np.log10(df["w"].values + 1e-300), bins=80, alpha=0.85)
    plt.xlabel("log10(weight)")
    plt.ylabel("Count")
    plt.title("Final weight distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "weights_hist.png"), dpi=180)
    plt.close()

    # fit report
    dof = max(m - n_levels, 1)  # Nt - Nl
    chi2_red = float(np.sum(df["w"].values * df["Delta"].values ** 2) / dof)
    with open(os.path.join(outdir, "fit_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"lines (m) = {m}\nlevels (n) = {n_levels}\ndof = {dof}\n")
        f.write(f"chi2_red (recomputed) = {chi2_red:.6f}\n")
    n_gt2 = int((np.abs(df["z"].values) > 2.0).sum())
    n_gt3 = int((np.abs(df["z"].values) > 3.0).sum())
    with open(os.path.join(outdir, "fit_report.txt"), "a", encoding="utf-8") as f:
        f.write(f"tails: N(|z|>2) = {n_gt2}, N(|z|>3) = {n_gt3}\n")

    print("✅ Diagnostics written to:", outdir)

# ----------------- CLI (simple & clear) -----------------

def cli():
    """
    Two ways to use:
    1) BASIC (no subcommand):
         python tools/diagnostics.py --energies ECSV --network_rew ENET --outdir OUTD
    2) SUBCOMMANDS:
         python tools/diagnostics.py per_tag --energies ECSV --network_rew ENET --outdir OUTD
         python tools/diagnostics.py influence --energies ECSV --network_rew ENET --outdir OUTD
    """
    if len(sys.argv) > 1 and sys.argv[1] in ("per_tag", "influence"):
        # subcommand mode
        sub = sys.argv[1]
        ap = argparse.ArgumentParser(prog=f"{sys.argv[0]} {sub}")
        ap.add_argument("--energies", required=True, help="..._energies_marvel1.csv")
        ap.add_argument("--network_rew", required=True, help="..._network_reweighted.txt")
        ap.add_argument("--outdir", required=True)
        ap.add_argument("--top_k", type=int, default=30)
        args = ap.parse_args(sys.argv[2:])
        os.makedirs(args.outdir, exist_ok=True)

        edges = load_edges_reweighted(args.network_rew)
        df = compute_signed_residuals(edges, args.energies)

        if sub == "per_tag":
            csv_path = os.path.join(args.outdir, "per_tag_stats.csv")
            png_path = os.path.join(args.outdir, "per_tag_q95.png")
            per_tag_stats(df, csv_path, png_path, top_k=args.top_k)
            print("✅ per-tag CSV ->", csv_path)
            print("✅ per-tag plot ->", png_path)
        elif sub == "influence":
            csv_path = os.path.join(args.outdir, "influence.csv")
            png_path = os.path.join(args.outdir, "influence_top.png")
            influence_tables(df, csv_path, png_path, top_k=args.top_k)
            print("✅ influence CSV ->", csv_path)
            print("✅ influence plot ->", png_path)
    else:
        # basic mode
        ap = argparse.ArgumentParser(description="MARVEL-1 diagnostics (basic)")
        ap.add_argument("--energies", required=True, help="..._energies_marvel1.csv")
        ap.add_argument("--network_rew", required=True, help="..._network_reweighted.txt")
        ap.add_argument("--outdir", required=True)
        args = ap.parse_args()
        run_basic(args.energies, args.network_rew, args.outdir)

if __name__ == "__main__":
    cli()
