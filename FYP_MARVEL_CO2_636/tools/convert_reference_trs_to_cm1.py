#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert a 17-column MARVEL transitions file to cm^-1 using Segment_*.txt mapping.

Input format (strict 17 tokens per data line):
  0: freq
  1: uncertainty
  2..8 : upper (J v1 v2 l2 v3 r p)
  9..15: lower (J v1 v2 l2 v3 r p)
  16: tag (e.g. CDSD.7)

- Skips blank lines and lines starting with '#'
- Uses tag→unit mapping from Segment_*.txt
- Writes: freq_cm-1  unc_cm-1  (tokens 2..15 unchanged)  base_tag(lowercased)
"""

import os
import sys

# === edit your default paths here ===
INPUT  = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/reference/TRs_in_compenent_0.txt"
UNITMAP= "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/raw/Segment_363.txt"
OUTPUT = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/processed/TRs_in_compenent_0_cm1.txt"

C_MHZ_PER_CM1 = 29979.2458  # MHz per cm^-1

def to_cm1(value, unit):
    u = unit.strip().lower()
    if u in ("cm-1", "cm^-1", "cm"): return float(value)
    if u == "mhz": return float(value) / C_MHZ_PER_CM1
    if u == "khz": return float(value) / (C_MHZ_PER_CM1 * 1_000)
    raise ValueError(f"Unknown unit {unit}")

def load_unit_mapping(unit_file):
    m = {}
    with open(unit_file, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip() or ln.lstrip().startswith("#"): continue
            toks = ln.split()
            if len(toks) < 2: continue
            raw_tag, unit = toks[0], toks[1]
            base = raw_tag.split(".")[0].lower()
            m[base] = unit.strip().lower()
    return m

def main(input_path=INPUT, unit_file=UNITMAP, output_path=OUTPUT):
    umap = load_unit_mapping(unit_file)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    kept = skipped = miss = 0
    missing_tags = {}

    with open(input_path, encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for ln in fin:
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            parts = ln.strip().split()
            if len(parts) != 17:
                skipped += 1
                continue

            try:
                f_raw = float(parts[0].replace("D", "E"))
                u_raw = float(parts[1].replace("D", "E"))
            except Exception:
                skipped += 1
                continue

            base_tag = parts[16].split(".")[0].lower()
            unit = umap.get(base_tag)
            if not unit:
                miss += 1
                missing_tags[base_tag] = missing_tags.get(base_tag, 0) + 1
                continue

            try:
                f_cm1 = to_cm1(f_raw, unit)
                u_cm1 = to_cm1(u_raw, unit)
            except Exception:
                skipped += 1
                continue

            # The quantum number remains unchanged (2..) 15), tag is normalized to the lowercase base_tag
            middle = " ".join(parts[2:16])
            fout.write(f"{f_cm1:.8f} {u_cm1:.7f} {middle} {base_tag}\n")
            kept += 1

    print(f"✅ Wrote cm^-1 file: {output_path}")
    print(f"   kept={kept}, skipped_bad_format_or_parse={skipped}, missing_tag_map={miss}")
    if missing_tags:
        top = ", ".join(f"{k}:{v}" for k,v in sorted(missing_tags.items(), key=lambda x:-x[1])[:8])
        print(f"   Missing tags (top): {top}")

if __name__ == "__main__":
    if len(sys.argv) >= 2: INPUT   = sys.argv[1]
    if len(sys.argv) >= 3: UNITMAP = sys.argv[2]
    if len(sys.argv) >= 4: OUTPUT  = sys.argv[3]
    main(INPUT, UNITMAP, OUTPUT)
