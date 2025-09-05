# Project: FYP\_MARVEL\_CO2\_636 — MARVEL-1/2 Pipeline with Beat-Frequency Sweeps

> End-to-end CO₂ (636) workflow: convert/verify transitions, preprocess to cm⁻¹, deduplicate & prune, build networks, run MARVEL-1 (vanilla/strict) and MARVEL-2, generate diagnostics, sweep beat-frequency constraints (K=0…41), and optionally clean the raw network using residuals.

---

## Quick Start (minimal demo)

```bash
# Create venv (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# Install minimal deps (adjust if you have requirements.txt)
pip install numpy scipy pandas tqdm matplotlib

# Preprocess and run MARVEL-1 (dedup network → energies)
python src/marvel/common.py prep \
  --input data/raw/636_transitions.txt \
  --unit_map data/raw/Segment_363.txt \
  --outdir output/marvel

python src/marvel1/marvel1.py \
  --network output/marvel/636_transitions_network.txt \
  --ref "0 0 0 0 0 1 e" \
  --a 0.10 \
  --autoscale tag \
  --autoscale-cap 30000 \
  --outdir output/marvel1 \
  --label dedup_default
```

Expected key artifacts:

* `output/marvel/636_transitions_network.txt` (ELs≈6318, TRs≈13993)
* `output/marvel1/636_transitions_network_dedup_default_energies_marvel1.csv`
* `output/marvel1/636_transitions_network_dedup_default_network_reweighted.txt`

---

## Environment

* OS: Windows / macOS / Linux
* Python: 3.12+
* Suggested Python packages: `numpy`, `scipy`, `pandas`, `tqdm`, `matplotlib`
* For module-style scripts under `tools/` and `src/`: set `PYTHONPATH=.` when needed

---

## Data Layout (inputs & important outputs)

**Inputs**

* `data/raw/636_transitions.txt` — raw transitions (CO₂ 636)
* `data/raw/Segment_363.txt` — unit/segment map
* (Optional) `data/processed/TRs_in_compenent_0_cm1.txt` — reference TRs (cm⁻¹)

**Key outputs**

* `output/marvel/**` — cm⁻¹ converted, deduped/pruned/networked files
* `output/marvel1/**` — MARVEL-1 results (energies & reweighted network)
* `output/marvel1_strict/**` — MARVEL-1 (strict) results on raw network
* `output/marvel2/**` — MARVEL-2 energies/residuals
* `output/bench/diag/**` — diagnostics (global, per-tag, influence)
* `output/sweep/**` — beat-frequency sweep artifacts
* `output/analysis/**` — MARVEL-2 analysis summaries/plots (if `--plots`)

---

## Full Workflow (relative-path variants)

### 1) Convert reference transitions to cm⁻¹ (optional sanity file)

```bash
python tools/convert_reference_trs_to_cm1.py
# Example output:
# data/processed/TRs_in_compenent_0_cm1.txt (kept=20641)
```

### 2) Preprocess → cm⁻¹ / dedup / prune / network

```bash
python src/marvel/common.py prep \
  --input data/raw/636_transitions.txt \
  --unit_map data/raw/Segment_363.txt \
  --outdir output/marvel

# Console (example):
#  cm1:          output/marvel/636_transitions_cm1.txt
#  dedup:        output/marvel/636_transitions_dedup.txt
#  pruned PC:    output/marvel/636_transitions_dedup_pruned.txt
#  raw PC:       output/marvel/636_transitions_raw_pc.txt (20641)
#  network:      output/marvel/636_transitions_network.txt (ELs=6318, TRs=13993)
```

### 3) Verify transitions equivalence (A vs B, normalized)

```bash
python tools/verify_transitions_equivalence.py

# Example:
# ✅ EXACT MATCH after normalization (content and multiplicities).
# SHA256(A_norm) = 8b346543efbd11b34a51312ab1c0b0ca00b48187fef33a67b0e9a80df0103a4e
# SHA256(B_norm) = 8b346543efbd11b34a51312ab1c0b0ca00b48187fef33a67b0e9a80df0103a4e
```

### 4) Generate summary tables

```bash
PYTHONPATH=. python tools/make_summary_table.py \
  --input data/raw/636_transitions.txt \
  --unit_map data/raw/Segment_363.txt \
  --outdir output/marvel

# Writes:
# CSV  : output/marvel/636_transitions_summary_counts.csv
# MD   : output/marvel/636_transitions_summary_counts.md
# LaTeX: output/marvel/636_transitions_summary_counts.tex

# Quick counts and hashes (optional)
wc -l output/marvel/636_transitions_raw_pc.txt
wc -l output/marvel/636_transitions_*.txt

shasum -a 256 \
  data/processed/TRs_in_compenent_0_cm1.norm.txt \
  data/processed/636_transitions_raw_pc.norm.txt
```

### 5) MARVEL-1 (dedup network) + Diagnostics

```bash
python src/marvel1/marvel1.py \
  --network output/marvel/636_transitions_network.txt \
  --ref "0 0 0 0 0 1 e" \
  --a 0.10 \
  --autoscale tag \
  --autoscale-cap 30000 \
  --outdir output/marvel1 \
  --label dedup_default
```

Example console excerpt (will vary):

```
Levels: 6318, Transitions (unique): 13993
Reference level id = 114, q = (0, 0, 0, 0, 0, 1, 'e')
...
final χ²_red = 0.915
✅ energies -> output/marvel1/636_transitions_network_dedup_default_energies_marvel1.csv
✅ reweighted network -> output/marvel1/636_transitions_network_dedup_default_network_reweighted.txt
```

Run diagnostics:

```bash
BEST_LABEL="dedup_default"
ECSV="output/marvel1/636_transitions_network_${BEST_LABEL}_energies_marvel1.csv"
ENET="output/marvel1/636_transitions_network_${BEST_LABEL}_network_reweighted.txt"
OUTD="output/bench/diag/${BEST_LABEL}"
mkdir -p "$OUTD"

python tools/diagnostics.py \
  --energies "$ECSV" \
  --network_rew "$ENET" \
  --outdir "$OUTD"

python tools/diagnostics.py per_tag \
  --energies "$ECSV" \
  --network_rew "$ENET" \
  --outdir "$OUTD" \
  --top_k 30

python tools/diagnostics.py influence \
  --energies "$ECSV" \
  --network_rew "$ENET" \
  --outdir "$OUTD" \
  --top_k 30
```

### 6) MARVEL-1 (paper-style quick check on raw network)

```bash
python src/marvel1/marvel1.py \
  --network output/marvel/636_transitions_network_raw.txt \
  --ref "0 0 0 0 0 1 e" \
  --autoscale none \
  --a 0 \
  --max_iter 1 \
  --outdir output/marvel1_paperstyle
```

### 7) MARVEL-1 (strict mode on raw network)

```bash
python src/marvel1/marvel1_strict.py \
  --network output/marvel/636_transitions_network_raw.txt \
  --ref "0 0 0 0 0 1 e" \
  --a 0.333333333333 \
  --max_iter 22 \
  --tol 1e-3 \
  --outdir output/marvel1_strict \
  --label strict_raw

# Example outputs:
# ✅ energies -> output/marvel1_strict/636_transitions_network_raw_strict_raw_energies_marvel1.csv
# ✅ reweighted network -> output/marvel1_strict/636_transitions_network_raw_strict_raw_network_reweighted.txt
```

### 8) MARVEL-2 (dedup & raw) + Analysis

```bash
python -u src/marvel2/marvel2.py \
  --network "output/marvel/636_transitions_network.txt" \
  --a 0.10 --cg_tol 1e-6 --export_residuals --verbose

python -u src/marvel2/marvel2.py \
  --network "output/marvel/636_transitions_network_raw.txt" \
  --a 0.10 --cg_tol 1e-6 --export_residuals --verbose

python tools/analyze_marvel2.py \
  --dedup_res "output/marvel2/636_transitions_network_residuals.csv" \
  --dedup_ene "output/marvel2/636_transitions_network_energies_marvel2.csv" \
  --raw_res   "output/marvel2/636_transitions_network_raw_residuals.csv" \
  --raw_ene   "output/marvel2/636_transitions_network_raw_energies_marvel2.csv" \
  --outdir "output/analysis" \
  --z_thresh 8 --plots
```

### 9) Export beat frequencies (JSON)

```bash
python - <<'PY'
from dataclasses import asdict
import json, os
from src.marvel.common import load_unit_mapping, parse_beat_frequencies

inp   = "data/raw/636_transitions.txt"
units = "data/raw/Segment_363.txt"
out   = "output/marvel/636_beats.json"

beats = parse_beat_frequencies(inp, load_unit_mapping(units))
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump([asdict(b) for b in beats], open(out, "w"), ensure_ascii=False, indent=2)
print(f"wrote {out}  (beats: {len(beats)})")
PY
```

### 10) Beat-frequency sweeps (strict & vanilla, K=0…41)

```bash
NET="output/marvel/636_transitions_network_raw.txt"
BEATS="output/marvel/636_beats.json"
REF="0 0 0 0 0 1 e"

# Strict sweep
OUT_S="output/sweep/strict"
mkdir -p "$OUT_S"
for K in {0..41}; do
  D="$OUT_S/K$(printf "%02d" "$K")"; mkdir -p "$D"
  python src/adding_beat_frequency/adding_beat_frequency_strict.py \
    --network "$NET" --beats "$BEATS" --ref "$REF" \
    --a 0.01 --max_iter 50 --t95 1.0 \
    --beats-limit "$K" --outdir "$D" --label "strict_k$K" \
    > "$D/run.log" 2>&1
  echo "strict K=$K -> $D/run.log"
done

# Vanilla sweep
OUT_V="output/sweep/vanilla"
mkdir -p "$OUT_V"
for K in {0..41}; do
  D="$OUT_V/K$(printf "%02d" "$K")"; mkdir -p "$D"
  python src/adding_beat_frequency/adding_beat_frequency_vanilla.py \
    --network "$NET" --beats "$BEATS" --ref "$REF" \
    --a 0.01 --max_iter 50 --t95 1.0 \
    --beats-limit "$K" --outdir "$D" --label "vanilla_k$K" \
    > "$D/run.log" 2>&1
  echo "vanilla K=$K -> $D/run.log"
done
```

### 11) Clean the raw network using MARVEL-2 residuals (|z|>ZTH)

```bash
python - <<'PY'
import csv, os
from collections import defaultdict

RAW_NET = "output/marvel/636_transitions_network_raw.txt"
RES_CSV = "output/marvel2/636_transitions_network_raw_residuals.csv"
OUT_NET = "output/marvel/636_transitions_network_raw_cleaned.txt"
ZTH = 8.0

drop_triples = set()                # {(u,v,tag)}
edge_to_tags = defaultdict(set)     # (u,v) -> {tag,...}
edge_to_maxz = defaultdict(float)   # (u,v) -> max |z|

with open(RES_CSV, newline='', encoding='utf-8') as f:
    r = csv.DictReader(f)
    for row in r:
        try:
            u = int(row["u"]); v = int(row["v"]); tag = row["tag"]
            abz = abs(float(row.get("abs_z", row["z_standardized"])))
        except Exception:
            continue
        if abz > ZTH:
            drop_triples.add((u, v, tag))
        edge_to_tags[(u, v)].add(tag)
        edge_to_maxz[(u, v)] = max(edge_to_maxz[(u, v)], abz)

consensus_edges = { (u,v) for (u,v), tags in edge_to_tags.items()
                    if len(tags) >= 2 and edge_to_maxz[(u,v)] > ZTH }
CONS_SET = { frozenset((u,v)) for (u,v) in consensus_edges }

kept_lines, drop_z, drop_cons = [], 0, 0
tail = []
seen_tail = False

with open(RAW_NET, encoding='utf-8') as f:
    for L in f:
        if seen_tail:
            tail.append(L); continue
        if "==== LEVEL ID MAP" in L:
            seen_tail = True; tail.append(L); continue
        if not L.strip() or L.lstrip().startswith("#"):
            kept_lines.append(L); continue
        toks = L.split()
        if len(toks) < 5:
            kept_lines.append(L); continue
        try:
            u = int(toks[0]); v = int(toks[1]); tag = toks[4]
        except Exception:
            kept_lines.append(L); continue
        if (u, v, tag) in drop_triples:
            drop_z += 1; continue
        if frozenset((u, v)) in CONS_SET:
            drop_cons += 1; continue
        kept_lines.append(L)

os.makedirs(os.path.dirname(OUT_NET), exist_ok=True)
with open(OUT_NET, "w", encoding="utf-8") as f:
    f.writelines(kept_lines)
    f.writelines(tail)

def count_transitions(lines):
    c = 0
    for L in lines:
        if L.strip() and not L.lstrip().startswith('#') and "LEVEL ID MAP" not in L:
            toks = L.split()
            if len(toks) >= 5 and toks[0].isdigit() and toks[1].isdigit():
                c += 1
    return c

print("=== CLEAN SUMMARY ===")
print("raw file   :", RAW_NET)
print("residuals  :", RES_CSV)
print("out file   :", OUT_NET)
print("drop by |z|>", ZTH, ":", drop_z)
print("drop by consensus     :", drop_cons)
print("kept transitions      :", count_transitions(kept_lines))
PY
```

---

## Absolute-Path Variants 

> Use these if you prefer to run with absolute paths on your Mac. Otherwise, stick to the relative-path commands above.

```bash
python tools/convert_reference_trs_to_cm1.py

data/processed/TRs_in_compenent_0_cm1.txt

python src/marvel/common.py prep \
  --input /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/raw/636_transitions.txt \
  --unit_map /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/raw/Segment_363.txt \
  --outdir /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel

python tools/verify_transitions_equivalence.py

PYTHONPATH=. python tools/make_summary_table.py \
  --input /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/raw/636_transitions.txt \
  --unit_map /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/raw/Segment_363.txt \
  --outdir /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel

BEST_LABEL="dedup_default"
ECSV="/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel1/636_transitions_network_${BEST_LABEL}_energies_marvel1.csv"
ENET="/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel1/636_transitions_network_${BEST_LABEL}_network_reweighted.txt"
OUTD="/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/bench/diag/${BEST_LABEL}"
mkdir -p "$OUTD"

python /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/tools/diagnostics.py \
  --energies "$ECSV" \
  --network_rew "$ENET" \
  --outdir "$OUTD"

python /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/src/marvel1/marvel1.py \
  --network /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_network.txt \
  --ref "0 0 0 0 0 1 e" \
  --a 0.10 \
  --autoscale tag \
  --autoscale-cap 30000 \
  --outdir /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel1 \
  --label dedup_default

python /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/src/marvel1/marvel1.py \
  --network "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_network_raw.txt" \
  --ref "0 0 0 0 0 1 e" \
  --autoscale none \
  --a 0 \
  --max_iter 1 \
  --outdir "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel1_paperstyle"

python /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/src/marvel1/marvel1_strict.py \
  --network "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_network_raw.txt" \
  --ref "0 0 0 0 0 1 e" \
  --a 0.333333333333 \
  --max_iter 22 \
  --tol 1e-3 \
  --outdir "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel1_strict" \
  --label strict_raw

python -u /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/src/marvel2/marvel2.py \
  --network "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_network.txt" \
  --a 0.10 --cg_tol 1e-6 --export_residuals --verbose

python -u /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/src/marvel2/marvel2.py \
  --network "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_network_raw.txt" \
  --a 0.10 --cg_tol 1e-6 --export_residuals --verbose

python /Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/tools/analyze_marvel2.py \
  --dedup_res "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2/636_transitions_network_residuals.csv" \
  --dedup_ene "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2/636_transitions_network_energies_marvel2.csv" \
  --raw_res   "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2/636_transitions_network_raw_residuals.csv" \
  --raw_ene   "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2/636_transitions_network_raw_energies_marvel2.csv" \
  --outdir "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/analysis" \
  --z_thresh 8 --plots
```

---

## Notes & Tips

* **Line continuation**: in bash, a trailing `\` must be the last character on the line (no spaces after it).
* **PYTHONPATH**: when running `tools/*.py` that import local modules, use `PYTHONPATH=.` (or activate your venv in the repo root).
* **Reproducibility**: Numbers like χ²\_red and medians will change slightly with data edits; the file names/locations in this README match the commands.

---

## License

State your license (e.g., MIT/Apache-2.0/CC-BY-4.0) or indicate “for academic assessment only”.
