# tools/bench.py
import os, re, csv, itertools, subprocess, sys, datetime, shlex, pathlib

# === EDIT ME: paths to the two networks ===
NETWORK_DEDUP = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_network.txt"
NETWORK_RAW   = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_network_raw.txt"


OUTDIR = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/bench"

# Hyper-parameter grids
A_LIST       = [0.01, 0.1, 0.33]
ZCUT_LIST    = [None, 30]               # None = disabled
AS_MODE_LIST = ["none", "robust", "tag"]  # "tag" means per-tag robust autoscale (your code then applies a second global robust pass)
CAP_LIST     = [20, 300, 3000, 30000]

MARVEL1 = "src/marvel1/marvel1.py"
PY = sys.executable  # use the current Python interpreter

def run_one(dataset_name, network_path, a, zcut, autoscale, cap):
    """
    Run a single configuration of marvel1.py, save the raw log,
    and parse key metrics from stdout.
    """
    label = f"{dataset_name}_a{a}_z{zcut if zcut is not None else 'off'}_as{autoscale}_cap{cap}"
    cmd = [
        PY, MARVEL1,
        "--network", network_path,
        "--ref", "0 0 0 0 0 1 e",
        "--a", str(a),
        "--autoscale", autoscale,
        "--autoscale-cap", str(cap),
        "--outdir", OUTDIR,
        "--label", label,
    ]
    if zcut is not None:
        cmd += ["--zcut", str(zcut)]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = proc.stdout

    # Save full raw log for reproducibility
    logdir = pathlib.Path(OUTDIR) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / f"{label}.log").write_text(out, encoding="utf-8")

    # Simple helper to extract a single regex group
    def find(pattern, default=""):
        m = re.search(pattern, out)
        return m.group(1) if m else default

    # Parse metrics from stdout
    chi2    = find(r"final χ²_red = ([\d\.]+)")
    uTRs    = find(r"unique TRs = (\d+)")
    levels  = find(r"levels = (\d+)")
    dof     = find(r"dof ≈ (\d+)")

    # If a second global robust autoscale ran, capture its multiplier (e.g., "autoscale(robust): x1.442")
    as_rob  = find(r"autoscale\(robust\): x([\d\.]+)")

    # For autoscale=tag: count how many tags hit the cap (we look for printed lines like "x3000.00")
    tags_capped = len(re.findall(rf"x\s*{cap:.2f}", out)) if autoscale == "tag" else 0

    return {
        "dataset": dataset_name,
        "network": network_path,
        "a": a,
        "zcut": zcut if zcut is not None else "off",
        "autoscale": "tag->robust" if autoscale == "tag" else autoscale,
        "cap": cap,
        "unique_TRs": uTRs,
        "levels": levels,
        "dof": dof,
        "chi2_red": chi2,
        "robust_scale2": as_rob,
        "tags_capped": tags_capped,
        "label": label,
    }

def main():
    pathlib.Path(OUTDIR).mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = []

    # Datasets: always dedup; include raw only if the path exists
    datasets = [("dedup", NETWORK_DEDUP)]
    if os.path.exists(NETWORK_RAW):
        datasets.append(("raw", NETWORK_RAW))

    # Build the cartesian product of settings
    for (name, net) in datasets:
        for a, zcut, asmode, cap in itertools.product(A_LIST, ZCUT_LIST, AS_MODE_LIST, CAP_LIST):
            # Optional: skip extra caps for autoscale="none" (cap has no effect there)
            if asmode == "none" and cap != CAP_LIST[0]:
                continue
            jobs.append((name, net, a, zcut, asmode, cap))

    print(f"Total runs: {len(jobs)}")
    for j, (name, net, a, zcut, asmode, cap) in enumerate(jobs, 1):
        print(f"[{j}/{len(jobs)}] {name} a={a} zcut={zcut} autoscale={asmode} cap={cap}")
        row = run_one(name, net, a, zcut, asmode, cap)
        rows.append(row)

    # Write CSV summary
    csv_path = os.path.join(OUTDIR, "bench_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("✅ CSV ->", csv_path)

    # Write Markdown summary (sorted by dataset then χ²_red)
    md_path = os.path.join(OUTDIR, "bench_results.md")
    rows_sorted = sorted(rows, key=lambda r: (r["dataset"], float(r["chi2_red"] or "1e99")))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("|dataset|a|zcut|autoscale|cap|unique_TRs|levels|dof|chi2_red|robust_scale2|tags_capped|label|\n")
        f.write("|-|-|-|-|-|-|-|-|-|-|-|-|\n")
        for r in rows_sorted:
            f.write("|{dataset}|{a}|{zcut}|{autoscale}|{cap}|{unique_TRs}|{levels}|{dof}|{chi2_red}|{robust_scale2}|{tags_capped}|{label}|\n".format(**r))
    print("✅ MD ->", md_path)

if __name__ == "__main__":
    main()