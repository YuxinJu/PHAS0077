# tools/analyze_marvel2.py
import argparse, os, math
import pandas as pd
import numpy as np

def baseline_numbers(res_path, ene_path):
    res = pd.read_csv(res_path)
    ene = pd.read_csv(ene_path)
    Nt = len(res); Nl = len(ene); dof = max(Nt - Nl, 1)
    z = res["z_standardized"].astype(float)
    chi2_red = float((z**2).sum()/dof)
    e1_med = float(ene["unc_e1_95"].median())
    e2_med = float(ene["unc_e2_95"].median())
    return {"Nt":Nt,"Nl":Nl,"dof":dof,"chi2_red":chi2_red,"e1_med":e1_med,"e2_med":e2_med}

def tag_diagnostics(res_path, out_csv):
    res = pd.read_csv(res_path)
    res["abs_z"] = res["z_standardized"].abs().astype(float)
    res["delta"] = res["delta_cm-1"].astype(float)
    g = res.groupby("tag").agg(
        n=("tag","size"),
        mean_delta=("delta","mean"),
        rms_delta=("delta", lambda x: float(np.sqrt((x**2).mean()))),
        frac_z_gt5=("abs_z", lambda x: float((x>5).mean())),
        max_abs_z=("abs_z","max"),
    ).reset_index().sort_values(["frac_z_gt5","max_abs_z","n"], ascending=False)
    g.to_csv(out_csv, index=False)
    return g

def outlier_list(res_path, z_thresh, out_csv):
    res = pd.read_csv(res_path)
    res["abs_z"] = res["z_standardized"].abs().astype(float)
    sus = res[res["abs_z"]>z_thresh].copy().sort_values("abs_z", ascending=False)
    sus.to_csv(out_csv, index=False)
    return sus

def save_plots(res_path, ene_path, outdir, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # |z| histogram
    res = pd.read_csv(res_path)
    z = res["z_standardized"].astype(float)
    absz = z.abs()
    plt.figure()
    plt.hist(absz, bins=60, density=True)
    plt.xlabel("|z|"); plt.ylabel("density"); plt.title(f"{prefix}: Histogram of |z|")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{prefix}_hist_absz.png")); plt.close()
    # QQ plot (approx without scipy)
    s = np.sort(z.values)
    n = len(s)
    # theoretical quantiles for N(0,1)
    q = np.linspace(0.5/n, (n-0.5)/n, n)
    theo = np.sqrt(2)*erfinv(2*q-1)
    plt.figure()
    plt.scatter(theo, s, s=6)
    lo, hi = float(min(theo.min(), s.min())), float(max(theo.max(), s.max()))
    plt.plot([lo,hi],[lo,hi])
    plt.xlabel("Theoretical quantiles N(0,1)"); plt.ylabel("Sample quantiles z")
    plt.title(f"{prefix}: QQ plot of z")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{prefix}_qq.png")); plt.close()
    # degree vs e1_95
    ene = pd.read_csv(ene_path)
    plt.figure()
    plt.scatter(ene["degree"].astype(float), ene["unc_e1_95"].astype(float), s=6)
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("degree"); plt.ylabel("e1_95 (cm^-1)"); plt.title(f"{prefix}: Degree vs e1_95")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{prefix}_deg_vs_e1.png")); plt.close()

def erfinv(x):
    # rational approximation (sufficient for QQ plot)
    # source: Winitzki approximation
    a = 0.147
    s = np.sign(x)
    ln = np.log(1 - x*x)
    first = 2/(np.pi*a) + ln/2
    second = ln/a
    return s*np.sqrt(np.sqrt(first*first - second) - first)

def compare_energies(dedup_ene, raw_ene, out_png=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(dedup_ene); r = pd.read_csv(raw_ene)
    m = d.merge(r, on="level_id", suffixes=("_dedup","_raw"))
    m["dE"] = m["energy_cm-1_raw"].astype(float) - m["energy_cm-1_dedup"].astype(float)
    stats = {
        "dE_median": float(m["dE"].median()),
        "dE_q05": float(m["dE"].quantile(0.05)),
        "dE_q95": float(m["dE"].quantile(0.95)),
        "e1_med_dedup": float(d["unc_e1_95"].median()),
        "e1_med_raw": float(r["unc_e1_95"].median()),
        "e2_med_dedup": float(d["unc_e2_95"].median()),
        "e2_med_raw": float(r["unc_e2_95"].median()),
    }
    if out_png:
        plt.figure()
        plt.hist(m["dE"], bins=120)
        plt.title("ΔE (raw - dedup)")
        plt.xlabel("cm^-1"); plt.ylabel("count")
        plt.tight_layout(); plt.savefig(out_png); plt.close()
    return stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dedup_res", required=True)
    ap.add_argument("--dedup_ene", required=True)
    ap.add_argument("--raw_res", required=False)
    ap.add_argument("--raw_ene", required=False)
    ap.add_argument("--outdir", default="output/analysis")
    ap.add_argument("--z_thresh", type=float, default=8.0)
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("== Dedup baseline ==")
    base_d = baseline_numbers(args.dedup_res, args.dedup_ene)
    print(base_d)
    bad_tags_d = tag_diagnostics(args.dedup_res, os.path.join(args.outdir,"dedup_bad_tags.csv"))
    sus_d = outlier_list(args.dedup_res, args.z_thresh, os.path.join(args.outdir,"dedup_outliers_zgt.csv"))
    if args.plots:
        save_plots(args.dedup_res, args.dedup_ene, args.outdir, "dedup")

    if args.raw_res and args.raw_ene:
        print("\n== Raw baseline ==")
        base_r = baseline_numbers(args.raw_res, args.raw_ene)
        print(base_r)
        bad_tags_r = tag_diagnostics(args.raw_res, os.path.join(args.outdir,"raw_bad_tags.csv"))
        sus_r = outlier_list(args.raw_res, args.z_thresh, os.path.join(args.outdir,"raw_outliers_zgt.csv"))
        if args.plots:
            save_plots(args.raw_res, args.raw_ene, args.outdir, "raw")
        comp = compare_energies(args.dedup_ene, args.raw_ene, out_png=os.path.join(args.outdir,"deltaE_raw_minus_dedup.png") if args.plots else None)
        print("\n== Energy comparison (raw - dedup) ==")
        print(comp)

    print("\nArtifacts written under:", args.outdir)

if __name__ == "__main__":
    main()
