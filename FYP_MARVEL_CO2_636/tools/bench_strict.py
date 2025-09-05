# tools/bench_strict.py
import os, re, csv, itertools, subprocess, sys, pathlib

# === 路径（按需改） ===
NETWORK_DEDUP = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_network.txt"
NETWORK_RAW   = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_network_raw.txt"

MARVEL_STRICT = "src/marvel1/marvel_strict.py"
OUTDIR = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/bench_strict"

# a 的候选（严格法常用 a=1/3；你也可以顺便对比 a=0.1）
A_LIST = [0.333333333333, 0.1]
MAX_ITER = 50
TOL = 1e-3

PY = sys.executable  # 用当前解释器

def run_one(dataset_name, network_path, a):
    """
    跑一次 marvel_strict.py，保存原始日志，并解析：
    - init χ²_red
    - 每轮 iter 的 χ²_red，选择最小者（best_iter, best_chi2_red）
    - final χ²_red
    以及基本统计（unique_TRs, levels, dof）与输出文件路径。
    """
    label = f"{dataset_name}_strict_a{a}"
    cmd = [
        PY, MARVEL_STRICT,
        "--network", network_path,
        "--ref", "0 0 0 0 0 1 e",
        "--a", str(a),
        "--max_iter", str(MAX_ITER),
        "--tol", str(TOL),
        "--outdir", OUTDIR,
        "--label", label,
    ]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = proc.stdout

    # 保存完整日志
    logdir = pathlib.Path(OUTDIR) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / f"{label}.log").write_text(out, encoding="utf-8")

    def find(pattern, default=""):
        m = re.search(pattern, out)
        return m.group(1) if m else default

    # 解析关键数值
    init_chi2   = find(r"init χ²_red = ([0-9.eE+-]+)")
    final_chi2  = find(r"final χ²_red = ([0-9.eE+-]+)")
    uTRs        = find(r"unique TRs = (\d+)")
    levels      = find(r"levels = (\d+)")
    dof         = find(r"dof = (\d+)") or find(r"dof ≈ (\d+)")  # 两种可能格式
    energies_p  = find(r"energies -> (.+)")
    netrew_p    = find(r"reweighted network -> (.+)")

    # 每轮迭代行：iter XX: χ²_red = YYY
    iters = re.findall(r"iter\s+(\d+):\s+χ²_red\s*=\s*([0-9.eE+-]+)", out)
    if iters:
        # 选 χ²_red 最小的一轮
        k, v = min(((int(i), float(x)) for i, x in iters), key=lambda t: t[1])
        best_iter, best_chi2 = str(k), f"{v}"
    else:
        best_iter, best_chi2 = "", ""

    return {
        "dataset": dataset_name,
        "network": network_path,
        "a": a,
        "max_iter": MAX_ITER,
        "unique_TRs": uTRs,
        "levels": levels,
        "dof": dof,
        "init_chi2_red": init_chi2,
        "best_iter": best_iter,
        "best_chi2_red": best_chi2,
        "final_chi2_red": final_chi2,
        "energies_csv": energies_p,
        "reweighted_net": netrew_p,
        "label": label,
    }

def main():
    pathlib.Path(OUTDIR).mkdir(parents=True, exist_ok=True)
    rows = []

    # 两个数据集都测（如果 raw 不存在则只跑 dedup）
    datasets = [("dedup", NETWORK_DEDUP)]
    if os.path.exists(NETWORK_RAW):
        datasets.append(("raw", NETWORK_RAW))

    jobs = list(itertools.product(datasets, A_LIST))
    print(f"Total runs: {len(jobs)}")
    for j, ((name, net), a) in enumerate(jobs, 1):
        print(f"[{j}/{len(jobs)}] {name} a={a}")
        rows.append(run_one(name, net, a))

    # CSV
    csv_path = os.path.join(OUTDIR, "bench_strict_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fields = ["dataset","a","max_iter","unique_TRs","levels","dof",
                  "init_chi2_red","best_iter","best_chi2_red","final_chi2_red",
                  "energies_csv","reweighted_net","label","network"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    print("✅ CSV ->", csv_path)

    # Markdown（按 dataset、best_chi2_red 排序）
    md_path = os.path.join(OUTDIR, "bench_strict_results.md")
    def f2(x):
        try: return float(x) if x not in ("", None) else float("inf")
        except: return float("inf")
    rows_sorted = sorted(rows, key=lambda r: (r["dataset"], f2(r["best_chi2_red"])))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("|dataset|a|max_iter|unique_TRs|levels|dof|init_chi2_red|best_iter|best_chi2_red|final_chi2_red|label|\n")
        f.write("|-|-|-|-|-|-|-|-|-|-|-|\n")
        for r in rows_sorted:
            f.write("|{dataset}|{a}|{max_iter}|{unique_TRs}|{levels}|{dof}|{init_chi2_red}|{best_iter}|{best_chi2_red}|{final_chi2_red}|{label}|\n".format(**r))
    print("✅ MD ->", md_path)

if __name__ == "__main__":
    main()
