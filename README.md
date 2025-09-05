# PHAS0077 – MARVEL Pipelines

This repo contains two independent projects:

* **FYP_MARVEL_CO2_636** — CO₂ (636) pipeline: `src/marvel/common.py` (prep/network) ➜ `src/marvel1/marvel1.py` / `src/marvel1/marvel1_strict.py` / `src/marvel2/marvel2.py` (solve).
  See: [`FYP_MARVEL_CO2_636/README.md`](FYP_MARVEL_CO2_636/README.md)

* **FYP_MARVEL_H2O** — H₂O integrated pipeline: `marvel_integrated_pipeline.py` (`split`, `incremental`, `solve`).
  See: [`FYP_MARVEL_H2O/README.md`](FYP_MARVEL_H2O/README.md)

---

## Quick Start

### CO₂ (636)

```bash
cd FYP_MARVEL_CO2_636
# Preprocess / build network
python src/marvel/common.py prep --help
# MARVEL-1 (vanilla)
python src/marvel1/marvel1.py --help
# MARVEL-1 (strict)
python src/marvel1/marvel1_strict.py --help
# MARVEL-2
python src/marvel2/marvel2.py --help
```

### H₂O

```bash
cd FYP_MARVEL_H2O
python marvel_integrated_pipeline.py --help
# Subcommands:
#   split        (para/ortho separation)
#   incremental  (batch-wise build; optional --beat-pairs)
#   solve        (minimal end-to-end run)
```

---

## Environment

Python **3.12+**. It’s recommended to use a virtual environment.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
# Install per each subproject's README
pip install -r requirements.txt  # if provided
```

Each subproject has its own `README.md` with exact commands, sample inputs, and expected outputs.
