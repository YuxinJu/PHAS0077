# Project: FYP\_MARVEL\_H2O — MARVEL Integrated Pipeline for Energy‑Level Inversion (with optional beat‑frequency constraints)

> This repository contains an integrated pipeline for MARVEL‑style energy‑level inversion for H₂O, including utilities for splitting transitions, incremental set construction, a minimal end‑to‑end solve, and a small verification script that compares against a reference MARVEL level list.

---

## Table of Contents

* [Quick Start](#quick-start)
* [Environment & Dependencies](#environment--dependencies)
* [Installation](#installation)
* [Data & Sample Inputs](#data--sample-inputs)
* [Usage Examples](#usage-examples)
* [Reproducibility](#reproducibility)
* [Outputs](#outputs)
* [Testing & Validation](#testing--validation)
* [FAQ](#faq)
* [Citations & Acknowledgements](#citations--acknowledgements)
* [License](#license)

---

## Quick Start

If you only need to confirm the code runs end‑to‑end:

1. Complete the steps in **Installation**.
2. Ensure the sample inputs under `Input_data/` are present.
3. Run the **minimal solve** below (from the repository root):

```bash
python marvel_integrated_pipeline.py solve \
  --input    Input_data/mini_sample_3_2.txt \
  --work-dir work/proof_mini \
  --out-base work/proof_mini/mini_energies.csv \
  --ref-qnums 0 0 0 0 0 0
```

On success, the file `work/proof_mini/mini_energies.csv` will be created.

---

## Environment & Dependencies

* OS: Windows / macOS / Linux
* Python: **3.12+** (use the same version as development if possible)
* Python packages (trim as needed based on your code): `numpy`, `scipy`, `pandas`, `tqdm`, `matplotlib`

> Prefer a virtual environment (`venv` or Conda). If a `requirements.txt` is provided, install from it; otherwise use the commands below and remove packages you don’t need.

---

## Installation

```bash
# 1) Create & activate a virtual environment (pick one)
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS / Linux
source .venv/bin/activate

# 2) Install dependencies
# If requirements.txt exists:
pip install -r requirements.txt
# Otherwise, install a minimal set (adjust as needed):
pip install numpy scipy pandas tqdm matplotlib
```

> If your project includes C/C++/OpenMP/MPI components, add build steps here (e.g., `cmake .. && make -j` or `mpicc`).

---

## Data & Sample Inputs

Provide **minimal runnable** sample data so assessors can reproduce a small result:

* `Input_data/000s.txt`: raw transitions (mixed; will be split into para/ortho).
* `Input_data/mini_sample_3_2.txt`: **minimal sample** used by the `solve` step and comparisons.
* `Input_data/MARVEL_full.txt`: the full reference MARVEL level list used for verification.

---

## Usage Examples

All commands can be executed from the **repository root**. If you prefer absolute paths, adapt accordingly.

### 1) Split into para / ortho

```bash
python marvel_integrated_pipeline.py split \
  --transitions Input_data/000s.txt \
  --out-dir work/para_ortho
```

**Expected output (example):**

```
[split] para=2765, ortho=3370
  → work/para_ortho/transitions_para.txt
  → work/para_ortho/transitions_ortho.txt
```

### 2) Incremental build (without beats)

```bash
python marvel_integrated_pipeline.py incremental \
  --base-sample Input_data/mini_sample_3_2.txt \
  --candidates  work/para_ortho/transitions_para.txt \
  --marvel-full Input_data/MARVEL_full.txt \
  --out-dir     work/iter_para \
  --batch-step  10 \
  --stop-at     100
```

### 3) Incremental build (with beats)

```bash
python marvel_integrated_pipeline.py incremental \
  --base-sample Input_data/mini_sample_3_2.txt \
  --candidates  work/para_ortho/transitions_para.txt \
  --marvel-full Input_data/MARVEL_full.txt \
  --out-dir     work/iter_para \
  --batch-step  10 \
  --stop-at     100 \
  --beat-pairs  0-1
```

> `--beat-pairs 0-1`: enables a specific beat‑pair constraint (edit to match your paper/config).

### 4) Minimal end‑to‑end solve

```bash
python marvel_integrated_pipeline.py solve \
  --input    Input_data/mini_sample_3_2.txt \
  --work-dir work/proof_mini \
  --out-base work/proof_mini/mini_energies.csv \
  --ref-qnums 0 0 0 0 0 0
```

### 5) Post‑run verification (compare with MARVEL\_full)

```bash
python - << 'PY'
import pandas as pd, numpy as np

mini_csv   = "work/proof_mini/mini_energies.csv"
marvel_txt = "Input_data/MARVEL_full.txt"
out_csv    = "work/proof_mini/mini_vs_marvel_by_marvel_tol.csv"

mini = pd.read_csv(mini_csv)
qcols = ["vt","v1","v2","J","Ka","Kc"]
m_q = mini["vt v1 v2 J Ka Kc"].str.split(expand=True).astype(int)
m_q.columns = qcols
mini = pd.concat([mini, m_q], axis=1)
mini = mini[qcols + ["energy_cm-1","uncertainty_cm-1"]]

rows = []
with open(marvel_txt, "r", encoding="utf-8") as f:
    for L in f:
        p = L.split()
        if len(p) < 8:
            continue
        vt, v1, v2, J, Ka, Kc = map(int, p[:6])
        E  = float(p[6]); s = float(p[7])
        rows.append(dict(vt=vt, v1=v1, v2=v2, J=J, Ka=Ka, Kc=Kc,
                         energy_m=E, uncertainty_m=s))
mar = pd.DataFrame(rows)

df = pd.merge(mini, mar, on=qcols, how="inner")
df["dE"] = (df["energy_cm-1"] - df["energy_m"]).abs()

df["within_marvel"] = np.where(df["uncertainty_m"] > 0,
                               df["dE"] <= df["uncertainty_m"],
                               df["dE"] == 0.0)

df["sigma_ratio"] = np.where(df["uncertainty_m"] > 0,
                             df["dE"] / df["uncertainty_m"],
                             np.nan)

mask_pos = df["uncertainty_m"] > 0
df_pos = df[mask_pos].copy()

summary = {
    "common_levels": int(len(df)),
    "with_pos_sigma": int(len(df_pos)),
    "within_marvel_count": int(df_pos["within_marvel"].sum()),
    "within_marvel_pct(%)": float(100.0 * df_pos["within_marvel"].mean()) if len(df_pos) else 0.0,
    "max_abs_dE(cm^-1)": float(df["dE"].max()) if len(df) else None,
    "mean_abs_dE(cm^-1)": float(df["dE"].mean()) if len(df) else None,
    "max_sigma_ratio": float(np.nanmax(df_pos["sigma_ratio"])) if len(df_pos) else np.nan
}
print(summary)

cols = qcols + ["energy_cm-1","energy_m","dE","uncertainty_cm-1","uncertainty_m","sigma_ratio","within_marvel"]
df.sort_values(["within_marvel","sigma_ratio"], ascending=[True, False])[cols].to_csv(out_csv, index=False)
print("wrote:", out_csv)

bad = df_pos[~df_pos["within_marvel"]].sort_values("sigma_ratio", ascending=False)
if not bad.empty:
    print("\nNot within MARVEL tolerance (top 10 by sigma_ratio):")
    print(bad[cols].head(10).to_string(index=False))
PY
```

**Expected output:** The console prints the `summary` dictionary and writes `work/proof_mini/mini_vs_marvel_by_marvel_tol.csv`.

---

## Reproducibility

**Goal:** Using the minimal `solve` example, generate `mini_energies.csv` and check alignment with `Input_data/MARVEL_full.txt`.

**One‑click steps:**

```bash
# 1) Minimal solve
python marvel_integrated_pipeline.py solve \
  --input    Input_data/mini_sample_3_2.txt \
  --work-dir work/proof_mini \
  --out-base work/proof_mini/mini_energies.csv \
  --ref-qnums 0 0 0 0 0 0
# 2) Verification (run the Python snippet above)
```

**Output directory:** `work/proof_mini/`

---

## Outputs

* `work/para_ortho/transitions_para.txt` / `transitions_ortho.txt`: transitions split by nuclear‑spin statistics.
* `work/iter_para/`: intermediate/final artifacts from the incremental procedure (logs, selected sets, etc.).
* `work/proof_mini/mini_energies.csv`: inverted energy levels for the minimal sample (with uncertainties).
* `work/proof_mini/mini_vs_marvel_by_marvel_tol.csv`: alignment vs `MARVEL_full.txt` with differences/tolerance checks.
* Console `summary`: quick glance at key reproducibility metrics.

---

## Testing & Validation

**Self‑check flow:**

```bash
# Split
a) python marvel_integrated_pipeline.py split \
     --transitions Input_data/000s.txt \
     --out-dir work/para_ortho
# Minimal solve
b) python marvel_integrated_pipeline.py solve \
     --input    Input_data/mini_sample_3_2.txt \
     --work-dir work/proof_mini \
     --out-base work/proof_mini/mini_energies.csv \
     --ref-qnums 0 0 0 0 0 0
# Compare against MARVEL_full
c) Run the Python verification script in Usage step 5
```

**Pass criteria:** the two CSV files above are produced, and `within_marvel_pct(%)` is non‑negative and reasonable (for a minimal sample it will typically be near 100%).

---

## FAQ

* **Slow or failed installs**: try switching to a closer PyPI mirror or use `pip --no-cache-dir`.
* **BLAS/LAPACK issues**: prefer official prebuilt wheels for `numpy/scipy`.
* **Windows long paths**: enable long paths or shorten the working directory.
* **Encoding issues**: ensure sample data are UTF‑8 or explicitly set the encoding.

---

## Citations & Acknowledgements

If your thesis/report cites the MARVEL method and H₂O studies, list those references here (BibTeX or plain entries are fine).

---

## License

State your license here (e.g., MIT/Apache‑2.0/CC‑BY‑4.0), or specify that it is for academic assessment only.
