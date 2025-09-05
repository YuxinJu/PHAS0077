#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare two 17-column transition files as multisets (content + multiplicity).

17 columns per data line:
  0: freq
  1: uncertainty
  2..8:   upper (J v1 v2 l2 v3 r p)
  9..15:  lower (J v1 v2 l2 v3 r p)
  16: tag (e.g., CDSD.7 -> cdsd)

Normalization:
- freq -> 8 decimals; unc -> 7 decimals (strip trailing zeros)
- qnums: first 6 -> int strings; p -> lowercase (e/f)
- tag   -> prefix before '.' + lowercase
- skip blank/# lines; require exactly 17 tokens
"""

import sys, os, re, argparse, hashlib
from collections import Counter

# ====== DEFAULT PATHS (edit these to your actual files) ======
DEFAULT_A      = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/processed/TRs_in_compenent_0_cm1.txt"
DEFAULT_B      = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel/636_transitions_raw_pc.txt"
DEFAULT_OUTDIR = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/processed"
# =============================================================

PUNCT_TAIL = re.compile(r"[,\];:)\]}]+$")

def parse_f(x: str) -> float:
    return float(x.replace("D", "E"))

def fmt_float(x: float, digits: int) -> str:
    s = f"{x:.{digits}f}"
    return s.rstrip("0").rstrip(".")

def normalize_tag(tok: str) -> str:
    t = PUNCT_TAIL.sub("", tok).strip()
    # if numeric-like, keep as-is lower
    try:
        float(t.replace("D", "E"))
        return t.lower()
    except Exception:
        pass
    if "." in t:
        t = t.split(".", 1)[0]
    return t.lower()

def norm_q7(q7):
    """Normalize 7 tokens as [J v1 v2 l2 v3 r p]."""
    try:
        J  = str(int(q7[0])); v1 = str(int(q7[1])); v2 = str(int(q7[2]))
        l2 = str(int(q7[3])); v3 = str(int(q7[4])); r  = str(int(q7[5]))
        p  = q7[6].lower()
        return [J, v1, v2, l2, v3, r, p]
    except Exception:
        # fallback: clean + lower
        return [PUNCT_TAIL.sub("", t).strip().lower() for t in q7]

def normalize_line_17(parts):
    """Return canonical line string from 17-token list; None if fail."""
    if len(parts) != 17:
        return None
    try:
        freq_s = fmt_float(parse_f(parts[0]), 8)
        unc_s  = fmt_float(parse_f(parts[1]), 7)
    except Exception:
        return None
    up7 = norm_q7(parts[2:9])
    lo7 = norm_q7(parts[9:16])
    tag = normalize_tag(parts[16])
    return " ".join([freq_s, unc_s] + up7 + lo7 + [tag])

def normalize_file_17(src_path: str, out_path: str):
    kept = 0
    skipped_blank = 0
    skipped_bad = 0
    with open(src_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for ln in fin:
            if not ln.strip() or ln.lstrip().startswith("#"):
                skipped_blank += 1
                continue
            parts = ln.strip().split()
            if len(parts) != 17:
                skipped_bad += 1
                continue
            s = normalize_line_17(parts)
            if s is None:
                skipped_bad += 1
                continue
            fout.write(s + "\n")
            kept += 1
    return kept, skipped_blank, skipped_bad

def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def compare_norm_files(a_norm: str, b_norm: str, show=10) -> int:
    with open(a_norm, "r", encoding="utf-8") as fa:
        ca = Counter(l.strip() for l in fa if l.strip())
    with open(b_norm, "r", encoding="utf-8") as fb:
        cb = Counter(l.strip() for l in fb if l.strip())

    only_a, only_b = [], []
    for k in set(ca) | set(cb):
        da, db = ca.get(k, 0), cb.get(k, 0)
        if da > db:
            only_a.append((k, da - db))
        elif db > da:
            only_b.append((k, db - da))

    print(f"\nA_norm lines (with multiplicity): {sum(ca.values())}")
    print(f"B_norm lines (with multiplicity): {sum(cb.values())}")
    print(f"A−B mismatch unique lines: {len(only_a)}")
    print(f"B−A mismatch unique lines: {len(only_b)}")

    if not only_a and not only_b:
        print("\n✅EXACT MATCH after normalization (content and multiplicities).")
        print(f"SHA256(A_norm) = {sha256_of_file(a_norm)}")
        print(f"SHA256(B_norm) = {sha256_of_file(b_norm)}")
        return 0

    print("\n⚠ Differences (showing up to first %d of each):" % show)
    for k, c in only_a[:show]:
        print(f"  Only A (+{c}): {k}")
    for k, c in only_b[:show]:
        print(f"  Only B (+{c}): {k}")
    return 1

def main():
    parser = argparse.ArgumentParser(
        description="Compare two 17-column transition files (multiset). "
                    "If no args given, uses defaults embedded in the script."
    )
    parser.add_argument("A", nargs="?", default=DEFAULT_A, help="Path to file A (17 columns)")
    parser.add_argument("B", nargs="?", default=DEFAULT_B, help="Path to file B (17 columns)")
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR,
                        help="Directory to write normalized copies (*.norm.txt)")
    parser.add_argument("--show", type=int, default=10, help="Max mismatches printed for each side")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    a_base = os.path.splitext(os.path.basename(args.A))[0]
    b_base = os.path.splitext(os.path.basename(args.B))[0]
    a_norm = os.path.join(args.outdir, f"{a_base}.norm.txt")
    b_norm = os.path.join(args.outdir, f"{b_base}.norm.txt")

    print(f"Normalizing A: {args.A} -> {a_norm}")
    a_kept, a_skip_blank, a_skip_bad = normalize_file_17(args.A, a_norm)
    print(f"  kept={a_kept}, skipped_blank={a_skip_blank}, skipped_non17_or_bad={a_skip_bad}")

    print(f"Normalizing B: {args.B} -> {b_norm}")
    b_kept, b_skip_blank, b_skip_bad = normalize_file_17(args.B, b_norm)
    print(f"  kept={b_kept}, skipped_blank={b_skip_blank}, skipped_non17_or_bad={b_skip_bad}")

    rc = compare_norm_files(a_norm, b_norm, show=args.show)
    sys.exit(rc)

if __name__ == "__main__":
    main()
