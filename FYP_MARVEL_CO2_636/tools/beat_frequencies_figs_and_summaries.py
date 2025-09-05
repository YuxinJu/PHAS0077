# /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/tools/prepare_figs_and_summaries.py
import os, glob, re, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

# -------- paths (改这里即可) --------
ROOT = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/sweep"
STRICT_DIR  = os.path.join(ROOT, "strict")
VANILLA_DIR = os.path.join(ROOT, "vanilla")
FIGDIR = os.path.join(ROOT, "figs")
os.makedirs(FIGDIR, exist_ok=True)

# -------- regex（兼容两种写法，科学计数法也支持） --------
RE_INIT  = re.compile(r"(?:init|Init)\s*(?:χ²_red|chi2_red)\s*=\s*([0-9.eE+\-]+)")
RE_LINE  = re.compile(r"iter\s+(\d+):\s*(?:χ²_red|chi2_red)\s*=\s*([0-9.eE+\-]+)")
RE_FINAL = re.compile(r"final\s*(?:χ²_red|chi2_red)\s*=\s*([0-9.eE+\-]+)")

def first_csv(k_dir):
    files = glob.glob(os.path.join(k_dir, "*energies*_beats.csv"))
    return files[0] if files else None

def parse_log(log_path):
    info = dict(init=None, final=None, best=None, best_iter=None, curve=[])
    if not os.path.exists(log_path):
        return info
    txt = open(log_path, "r", encoding="utf-8", errors="ignore").read()
    m0 = RE_INIT.search(txt)
    if m0:
        info["init"] = float(m0.group(1))
    mF = RE_FINAL.findall(txt)
    if mF:
        info["final"] = float(mF[-1])
    curve = []
    for it, val in RE_LINE.findall(txt):
        it = int(it); val = float(val)
        curve.append((it, val))
    curve.sort()
    info["curve"] = curve
    if curve:
        # best-of：离 1 最近
        best_it, best_val = min(curve, key=lambda p: abs(p[1] - 1.0))
        info["best"] = best_val
        info["best_iter"] = best_it
    return info

def collect_series(root_solver):
    rows = []
    for k_dir in sorted(glob.glob(os.path.join(root_solver, "K??"))):
        K = int(os.path.basename(k_dir)[1:])
        csv_path = first_csv(k_dir)
        if not csv_path:
            continue
        df = pd.read_csv(csv_path)
        e1_med = float(df["unc_e1_95"].median())
        e2_med = float(df["unc_e2_95"].median())
        e2_p90 = float(np.percentile(df["unc_e2_95"].values, 90))

        logf = os.path.join(k_dir, "run.log")
        lg = parse_log(logf)
        rows.append(dict(
            K=K,
            median_e1_95=e1_med,
            median_e2_95=e2_med,
            p90_e2_95=e2_p90,
            init_chi2=lg["init"],
            final_chi2=lg["final"],
            chi2_best=lg["best"],
            best_iter=lg["best_iter"],
            csv=csv_path, log=logf
        ))

    cols = ["K","median_e1_95","median_e2_95","p90_e2_95","init_chi2","final_chi2","chi2_best","best_iter","csv","log"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values("K")[cols]

def pct_clip(values, lo=5, hi=95):
    v = np.asarray(values)
    if v.size == 0:
        return None, None
    a = float(np.nanpercentile(v, lo))
    b = float(np.nanpercentile(v, hi))
    if not np.isfinite(a) or not np.isfinite(b) or a == b:
        return None, None
    pad = 0.10 * (b - a)
    return a - pad, b + pad

def annotate_outliers(ax, x, y, y_top):
    # 把超过 y_top 的点用三角标注在顶端，并写上 K
    for xi, yi in zip(x, y):
        if yi > y_top:
            ax.plot([xi], [y_top], marker="v", ms=6)
            ax.text(xi, y_top, f"K={int(xi)}", ha="center", va="bottom", fontsize=8, rotation=0)

def safe_savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()

# -------- 收集并写 CSV --------
strict_df  = collect_series(STRICT_DIR)
vanilla_df = collect_series(VANILLA_DIR)

strict_sum_csv  = os.path.join(ROOT, "strict_inc_summary.csv")
vanilla_sum_csv = os.path.join(ROOT, "vanilla_inc_summary.csv")
strict_df.to_csv(strict_sum_csv, index=False)
vanilla_df.to_csv(vanilla_sum_csv, index=False)
print("Wrote:", strict_sum_csv)
print("Wrote:", vanilla_sum_csv)

# 也合并一份总表，方便论文引用
both = []
if not strict_df.empty:  both.append(strict_df.assign(solver="strict"))
if not vanilla_df.empty: both.append(vanilla_df.assign(solver="vanilla"))
if both:
    both_df = pd.concat(both, ignore_index=True)
    both_df.to_csv(os.path.join(ROOT, "beats_sweep_summary.csv"), index=False)
    print("Wrote:", os.path.join(ROOT, "beats_sweep_summary.csv"))

# -------- Fig 1: chi²red (best-of) vs K --------
plt.figure()
if not strict_df.empty and strict_df["chi2_best"].notna().any():
    plt.plot(strict_df["K"], strict_df["chi2_best"], "-o", lw=1.4, ms=4, label="strict: best-of χ²_red")
if not vanilla_df.empty and vanilla_df["chi2_best"].notna().any():
    plt.plot(vanilla_df["K"], vanilla_df["chi2_best"], "-s", lw=1.4, ms=4, label="vanilla: best-of χ²_red")
plt.yscale("log")
plt.xlabel("Number of beat-frequency constraints K")
plt.ylabel(r"$\chi^2_{\rm red}$ (best-of)")
plt.legend()
safe_savefig(os.path.join(FIGDIR, "chi2_best_vs_K_both.png"))

# -------- Fig 2: median e(1) vs K（分位截断+异常箭头） --------
plt.figure()
# 先确定合适的 y 轴范围
y_all = []
if not strict_df.empty:  y_all += strict_df["median_e1_95"].tolist()
if not vanilla_df.empty: y_all += vanilla_df["median_e1_95"].tolist()
yl, yh = pct_clip(y_all, 5, 95)
if yl is None:
    yl, yh = 0.0, max(1.0, np.max(y_all)) * 1.1
if not strict_df.empty:
    plt.plot(strict_df["K"], strict_df["median_e1_95"], "-o", lw=1.4, ms=4, label="strict: median e(1)")
if not vanilla_df.empty:
    plt.plot(vanilla_df["K"], vanilla_df["median_e1_95"], "-s", lw=1.4, ms=4, label="vanilla: median e(1)")
plt.xlabel("Number of beat-frequency constraints K")
plt.ylabel("Median e(1) 95% (cm$^{-1}$)")
plt.ylim(yl, yh)
# 超界点标注（以 95% 分位为顶）
if not vanilla_df.empty:
    annotate_outliers(plt.gca(), vanilla_df["K"], vanilla_df["median_e1_95"], yh)
if not strict_df.empty:
    annotate_outliers(plt.gca(), strict_df["K"], strict_df["median_e1_95"], yh)
plt.legend()
safe_savefig(os.path.join(FIGDIR, "e1_median_vs_K_both.png"))

# -------- Fig 3: median e(2) vs K（分位截断+异常箭头） --------
plt.figure()
y_all = []
if not strict_df.empty:  y_all += strict_df["median_e2_95"].tolist()
if not vanilla_df.empty: y_all += vanilla_df["median_e2_95"].tolist()
yl, yh = pct_clip(y_all, 5, 95)
if yl is None:
    yl, yh = 0.0, max(1.0, np.max(y_all)) * 1.1
if not strict_df.empty:
    plt.plot(strict_df["K"], strict_df["median_e2_95"], "-o", lw=1.4, ms=4, label="strict: median e(2)")
if not vanilla_df.empty:
    plt.plot(vanilla_df["K"], vanilla_df["median_e2_95"], "-s", lw=1.4, ms=4, label="vanilla: median e(2)")
plt.xlabel("Number of beat-frequency constraints K")
plt.ylabel("Median e(2) 95% (cm$^{-1}$)")
plt.ylim(yl, yh)
if not vanilla_df.empty:
    annotate_outliers(plt.gca(), vanilla_df["K"], vanilla_df["median_e2_95"], yh)
if not strict_df.empty:
    annotate_outliers(plt.gca(), strict_df["K"], strict_df["median_e2_95"], yh)
plt.legend()
safe_savefig(os.path.join(FIGDIR, "e2_median_vs_K_both.png"))

# -------- K=0 vs K=Kmax: per-level diffs & 直方图（截断展示） --------
def load_k_pair(root_solver, k0=0, k1=None):
    if k1 is None:
        # 自动取最大 K
        k_dirs = sorted(glob.glob(os.path.join(root_solver, "K??")))
        if not k_dirs: return None, None, None
        k1 = int(os.path.basename(k_dirs[-1])[1:])
    d0 = os.path.join(root_solver, f"K{int(k0):02d}")
    d1 = os.path.join(root_solver, f"K{int(k1):02d}")
    c0 = first_csv(d0); c1 = first_csv(d1)
    if not (c0 and c1): return None, None, None
    A = pd.read_csv(c0); B = pd.read_csv(c1)
    cols = ["level_id","quantum","energy_cm-1","unc_e1_95","unc_e2_95"]
    A = A[cols].rename(columns={"energy_cm-1":"E_before","unc_e1_95":"e1_before","unc_e2_95":"e2_before"})
    B = B[cols].rename(columns={"energy_cm-1":"E_after", "unc_e1_95":"e1_after",  "unc_e2_95":"e2_after"})
    M = pd.merge(A, B, on=["level_id","quantum"], how="inner")
    M["de1"] = M["e1_after"] - M["e1_before"]
    M["de2"] = M["e2_after"] - M["e2_before"]
    with np.errstate(divide='ignore', invalid='ignore'):
        M["de2_rel_%"] = 100.0 * M["de2"] / M["e2_before"]
    return M, d0, d1

def plot_de2_hist(M, figpath, title_prefix):
    # Δe(2) = e2_after - e2_before
    x = M["de2"].to_numpy()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return

    # —— 对称分位截断（以 1% 和 99% 的绝对值最大者为界）——
    p1, p99 = np.percentile(x, [1, 99])
    span = max(abs(p1), abs(p99))
    lo, hi = -span, span
    mask = (x >= lo) & (x <= hi)
    left_out  = int((x < lo).sum())
    right_out = int((x > hi).sum())
    xw = x[mask]

    # —— 自适应分箱（Freedman–Diaconis），并限制在 80–400 个 bin —— 
    if xw.size > 1:
        q75, q25 = np.percentile(xw, [75, 25])
        iqr = q75 - q25
        bw = 2 * iqr / (xw.size ** (1.0 / 3.0)) if iqr > 0 else (hi - lo) / 200.0
        bw = max(bw, (hi - lo) / 400.0)   # 下限，避免过细
        nbins = int(np.clip((hi - lo) / bw, 80, 400))
    else:
        nbins = 100

    # —— 作图：密度+对数 y 轴，标出 0 与中位数 —— 
    plt.figure()
    plt.hist(xw, bins=nbins, density=True)
    plt.yscale("log")                     # 压缩中央尖峰
    plt.axvline(0.0, color="k", ls="--", lw=1)
    med = float(np.median(x))
    plt.axvline(med, color="k", ls="-", lw=1)

    plt.xlabel(r"$\Delta e(2)=e(2)_{\rm after}-e(2)_{\rm before}$ (cm$^{-1}$)")
    plt.ylabel("Density (log scale)")
    plt.title(f"{title_prefix}  (outside left={left_out}, right={right_out})", fontsize=10)

    # 角落标注改善比例，读图更直观
    frac_improved = (x < 0).mean() * 100.0
    plt.text(0.02, 0.95, f"{frac_improved:.1f}% improved", transform=plt.gca().transAxes,
             ha="left", va="top", fontsize=9)

    safe_savefig(figpath)


# strict
M, d0, d1 = load_k_pair(STRICT_DIR, 0, None)
if M is not None:
    out_csv = os.path.join(ROOT, "strict_k0_vs_kmax_diffs.csv")
    M.to_csv(out_csv, index=False); print("Wrote:", out_csv)
    improved = int((M["de2"] < 0).sum()); total = int(len(M))
    med_bef = float(M["e2_before"].median()); med_aft = float(M["e2_after"].median())
    print(f"Strict K0→Kmax: improved {improved}/{total} ({100.0*improved/total:.1f}%), "
          f"median e(2): {med_bef:.3e} → {med_aft:.3e}")
    plot_de2_hist(M, os.path.join(FIGDIR, "strict_de2_hist_K0vKmax.png"),
                  f"Strict Δe(2) @ {os.path.basename(d0)} → {os.path.basename(d1)}")
    # top-10 
    M.sort_values("de2", inplace=True)
    M.head(10)[["level_id","quantum","e2_before","e2_after","de2","de2_rel_%"]].to_csv(
        os.path.join(ROOT, "strict_top10_improved.csv"), index=False)
    

# vanilla
M, d0, d1 = load_k_pair(VANILLA_DIR, 0, None)
if M is not None:
    out_csv = os.path.join(ROOT, "vanilla_k0_vs_kmax_diffs.csv")
    M.to_csv(out_csv, index=False); print("Wrote:", out_csv)
    improved = int((M["de2"] < 0).sum()); total = int(len(M))
    med_bef = float(M["e2_before"].median()); med_aft = float(M["e2_after"].median())
    print(f"Vanilla K0→Kmax: improved {improved}/{total} ({100.0*improved/total:.1f}%), "
          f"median e(2): {med_bef:.3e} → {med_aft:.3e}")
    plot_de2_hist(M, os.path.join(FIGDIR, "vanilla_de2_hist_K0vKmax.png"),
                  f"Vanilla Δe(2) @ {os.path.basename(d0)} → {os.path.basename(d1)}")
    M.sort_values("de2", inplace=True)
    M.head(10)[["level_id","quantum","e2_before","e2_after","de2","de2_rel_%"]].to_csv(
        os.path.join(ROOT, "vanilla_top10_improved.csv"), index=False)
   

print("All done. Figures ->", FIGDIR)
