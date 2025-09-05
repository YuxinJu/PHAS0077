# analyze_beats_marvel2.py
# -*- coding: utf-8 -*-
import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_RAW_EN = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2/636_transitions_network_raw_energies_marvel2.csv"
BASE_CLEAN_EN = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2/636_transitions_network_raw_cleaned_curated_energies_marvel2.csv"
BASE_RAW_RES = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2/636_transitions_network_raw_residuals.csv" 
BASE_CLEAN_RES = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2/636_transitions_network_raw_cleaned_curated_residuals.csv"

B41_DIR = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2_adding_bf"
B41_RAW_EN = os.path.join(B41_DIR, "636_transitions_network_raw_beats_raw_energies_marvel2_beats.csv")
B41_RAW_RT = os.path.join(B41_DIR, "636_transitions_network_raw_beats_raw_residuals_transitions.csv")
B41_RAW_RB = os.path.join(B41_DIR, "636_transitions_network_raw_beats_raw_residuals_beats.csv")

B41_CLEAN_EN = os.path.join(B41_DIR, "636_transitions_network_raw_cleaned_beats_curated_energies_marvel2_beats.csv")
B41_CLEAN_RT = os.path.join(B41_DIR, "636_transitions_network_raw_cleaned_beats_curated_residuals_transitions.csv")
B41_CLEAN_RB = os.path.join(B41_DIR, "636_transitions_network_raw_cleaned_beats_curated_residuals_beats.csv")

OUTDIR = os.path.join(B41_DIR, "Figures")
os.makedirs(OUTDIR, exist_ok=True)

# ---------- helpers ----------
def load_csv(path):
    return pd.read_csv(path) if path and os.path.exists(path) else None

def median_safe(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float('nan')

def qq_data(z, nq=200):
    z = np.asarray(z)
    z = z[np.isfinite(z)]
    z.sort()
    if z.size == 0:
        return np.array([]), np.array([])
    u = (np.arange(1, z.size+1)-0.5)/z.size
    theo = np.sqrt(2)*erfinv(2*u-1)
    return theo, z

def erfinv(y):
    # scipy-free approximation for inverse error function
    # Source: numerical recipe style
    a = 0.147  # approximation constant
    s = np.sign(y)
    ln = np.log(1 - y*y)
    first = 2/(np.pi*a) + ln/2
    second = ln/a
    return s * np.sqrt( np.sqrt(first*first - second) - first )

def plot_qq_compare(z0, z1, title, outpath):
    # overlay QQ: baseline vs beats
    def _prep(z): 
        z = np.asarray(z); z = z[np.isfinite(z)]
        return z
    z0 = _prep(z0); z1 = _prep(z1)
    if z0.size == 0 or z1.size == 0:
        print(f"[warn] empty z for {title}")
        return
    # quantiles
    q = np.linspace(0.01, 0.99, 199)
    theo = np.sqrt(2)*erfinv(2*q-1)
    emp0 = np.quantile(z0, q)
    emp1 = np.quantile(z1, q)
    plt.figure(figsize=(6,5))
    plt.plot(theo, emp0, '.', label='K=0 (baseline)', alpha=0.7)
    plt.plot(theo, emp1, '.', label='K=41 (beats)', alpha=0.7)
    lim = np.nanmax(np.abs([theo, emp0, emp1]))
    lim = max(3, float(lim))
    xs = np.linspace(-lim, lim, 200)
    plt.plot(xs, xs, '-', lw=1)
    plt.xlabel("Theoretical quantiles N(0,1)")
    plt.ylabel("Sample quantiles z")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()

def summarize_beats(rb, name):
    # rb: residuals_beats.csv
    if rb is None or rb.empty:
        return {"name": name}
    z = rb["z_standardized"].to_numpy()
    absz = np.abs(z[np.isfinite(z)])
    out = {
        "name": name,
        "beats_n": int(absz.size),
        "beats_med_absz": float(np.median(absz)) if absz.size else float('nan'),
        "beats_frac_|z|>3": float(np.mean(absz>3)) if absz.size else float('nan'),
        "beats_frac_|z|>5": float(np.mean(absz>5)) if absz.size else float('nan'),
        "beats_frac_|z|>8": float(np.mean(absz>8)) if absz.size else float('nan'),
        "beats_max_|z|": float(np.max(absz)) if absz.size else float('nan'),
    }
    return out

def join_levels(en0, en1, label0="K0", label1="K41"):
    # join by level_id; return df with degree, e1/e2 both, and deltas
    cols = ["level_id","degree","unc_e1_95","unc_e2_95"]
    a = en0[cols].rename(columns={
        "degree": f"degree_{label0}",
        "unc_e1_95": f"e1_{label0}",
        "unc_e2_95": f"e2_{label0}"
    })
    b = en1[cols].rename(columns={
        "degree": f"degree_{label1}",
        "unc_e1_95": f"e1_{label1}",
        "unc_e2_95": f"e2_{label1}"
    })
    df = pd.merge(a, b, on="level_id", how="inner")
    df["deg"] = df[[f"degree_{label0}", f"degree_{label1}"]].max(axis=1)
    df["de1"] = df[f"e1_{label1}"] - df[f"e1_{label0}"]
    df["de2"] = df[f"e2_{label1}"] - df[f"e2_{label0}"]
    return df

# ---------- load ----------
en_raw0   = load_csv(BASE_RAW_EN)
en_clean0 = load_csv(BASE_CLEAN_EN)
rt_raw0   = load_csv(BASE_RAW_RES)
rt_clean0 = load_csv(BASE_CLEAN_RES)

en_raw41   = load_csv(B41_RAW_EN)
rt_raw41   = load_csv(B41_RAW_RT)
rb_raw41   = load_csv(B41_RAW_RB)

en_clean41 = load_csv(B41_CLEAN_EN)
rt_clean41 = load_csv(B41_CLEAN_RT)
rb_clean41 = load_csv(B41_CLEAN_RB)

# ---------- sanity prints ----------
for p in [BASE_RAW_EN, BASE_CLEAN_EN, B41_RAW_EN, B41_CLEAN_EN, B41_RAW_RT, B41_CLEAN_RT, B41_RAW_RB, B41_CLEAN_RB]:
    print(("✓" if os.path.exists(p) else "✗"), p)

# ---------- 1) QQ: transitions z (raw & cleaned) ----------
if rt_raw0 is not None and rt_raw41 is not None:
    plot_qq_compare(rt_raw0["z_standardized"], rt_raw41["z_standardized"],
                    "RAW: QQ of transition z (K=0 vs K=41)", os.path.join(OUTDIR, "qq_raw.png"))

if rt_clean0 is not None and rt_clean41 is not None:
    plot_qq_compare(rt_clean0["z_standardized"], rt_clean41["z_standardized"],
                    "CLEANED: QQ of transition z (K=0 vs K=41)", os.path.join(OUTDIR, "qq_cleaned.png"))

# ---------- 2) beats |z| hist ----------
plt.figure(figsize=(10,4))
for i,(name, rb) in enumerate([("RAW", rb_raw41), ("CLEANED", rb_clean41)], 1):
    plt.subplot(1,2,i)
    if rb is not None:
        absz = np.abs(rb["z_standardized"].to_numpy())
        absz = absz[np.isfinite(absz)]
        plt.hist(absz, bins=30, density=True)
        plt.xlabel("|z| (beats)")
        plt.ylabel("density")
        plt.title(f"{name}: beats |z|")
        plt.axvline(3, ls="--", lw=1); plt.axvline(5, ls="--", lw=1); plt.axvline(8, ls="--", lw=1)
    else:
        plt.text(0.5,0.5,"missing", ha="center")
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR, "beats_hist.png"), dpi=180); plt.close()

# ---------- 3) Δe1_95 distributions & 4) degree vs Δe1 ----------
def delta_plots(en0, en1, title_stub):
    if en0 is None or en1 is None:
        return None
    df = join_levels(en0, en1, "K0", "K41")
    # histogram of delta e1
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.hist(df["de1"], bins=60)
    plt.title(f"{title_stub}: Δe1_95 (K41-K0)")
    plt.xlabel("Δe1_95 (cm^-1)"); plt.ylabel("count")
    # degree vs delta e1
    plt.subplot(1,2,2)
    plt.scatter(df["deg"], df["de1"], s=6, alpha=0.5)
    plt.xscale("log")
    plt.axhline(0, ls="--", lw=1)
    plt.title(f"{title_stub}: degree vs Δe1_95")
    plt.xlabel("degree"); plt.ylabel("Δe1_95 (cm^-1)")
    plt.tight_layout()
    fn = title_stub.lower().replace(" ","_")
    plt.savefig(os.path.join(OUTDIR, f"{fn}_delta_e1.png"), dpi=180)
    plt.close()
    return df

df_raw = delta_plots(en_raw0, en_raw41, "RAW")
df_cln = delta_plots(en_clean0, en_clean41, "CLEANED")

# ---------- 5) summary table ----------
rows = []
def summarize_energy(en, tag):
    if en is None: 
        return {"run": tag}
    e1 = en["unc_e1_95"].to_numpy()
    e2 = en["unc_e2_95"].to_numpy()
    return {
        "run": tag,
        "median_e1_95": median_safe(e1),
        "median_e2_95": median_safe(e2),
        "ratio_e2_over_e1": median_safe(e2)/median_safe(e1) if np.isfinite(median_safe(e1)) else np.nan
    }

rows.append(summarize_energy(en_raw0,   "RAW K=0"))
rows.append(summarize_energy(en_raw41,  "RAW K=41"))
rows.append(summarize_energy(en_clean0, "CLEANED K=0"))
rows.append(summarize_energy(en_clean41,"CLEANED K=41"))

rows.append(summarize_beats(rb_raw41,   "RAW beats"))
rows.append(summarize_beats(rb_clean41, "CLEANED beats"))

pd.DataFrame(rows).to_csv(os.path.join(OUTDIR, "beats_summary.csv"), index=False)
print("✓ Wrote figures to:", OUTDIR)
