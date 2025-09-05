# -*- coding: utf-8 -*-
"""
Add beat-frequency equations to MARVEL-1 (strict) and solve.
Now supports an incremental mode to add beats one-by-one and log chi2 evolution.

This script reuses the solver and uncertainty calculation from your
`src/marvel1/marvel1_strict.py`. It ONLY extends the design matrix A by
appending extra rows for beats, each with four non-zeros:
   (E_a - E_b) - (E_c - E_d) = nu_beat   =>  +1 at a, -1 at b, -1 at c, +1 at d.

Important:
- Beats are NOT mixed into the output "reweighted network" of ordinary transitions.
  A separate file for beats' effective uncertainties is written.
- Units: beats.json is assumed already converted to cm^-1 (as produced by your
  parse_beat_frequencies). No unit conversion is done here.

Inputs:
- --network <path> : transitions network "u v freq_cm-1 unc_cm-1 tag" + tail "# ==== LEVEL ID MAP ===="
- --beats   <path> : JSON list of beats. We accept either schema:
    (A) keys: beat_cm1 / nu_cm1 / nu, unc_cm1 / sigma_cm1 / unc,
        up_a, lo_b, up_c, lo_d  (each is [J v1 v2 l2 v3 r p]), base_tag/tag
    (B) keys: nu_cm1 (or nu), unc_cm1 (or sigma_cm1), q1..q4, tag
- --ref "J v1 v2 l2 v3 r p"

Outputs (under --outdir):
- <base>_<label>energies_marvel1_beats.csv          (sorted by energy)
- <base>_<label>network_reweighted.txt              (ordinary transitions only)
- <base>_<label>beats_reweighted.txt                (beats only, with d_eff)
- (if --incremental) <base>_<label>incremental_summary.csv
    Columns: k, chi2_red, med_e1_95, med_e2_95, beat info, residuals, z-scores

Example:
python src/adding_beat_frequency/adding_beat_frequency.py \
  --network "/.../636_transitions_network_raw.txt" \
  --beats   "/.../636_beats.json" \
  --ref "0 0 0 0 0 1 e" \
  --a 0.2 --max_iter 80 --t95 1.0 \
  --incremental \
  --outdir "/.../beat_frequencies" \
  --label "strict_plusbeats_inc"
"""

import os, json, argparse, math, sys
from collections import defaultdict, Counter, deque
from typing import List, Tuple, Dict, Any

import numpy as np
from scipy.sparse import lil_matrix

# Make "src" importable when running as `python src/...`
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from marvel1.marvel1_strict import (
    robust_reweight_marvel1, compute_uncertainties
)

Edge = Tuple[int, int, float, float, str]  # (u, v, freq, unc, tag)

# ---------- basic I/O (compatible with your marvel1.py) ----------

def load_level_id_map(network_file: str) -> Dict[int, tuple]:
    """Parse '# ==== LEVEL ID MAP ====' -> {level_id: (J v1 v2 l2 v3 r p)}."""
    level_map, reading = {}, False
    with open(network_file, encoding="utf-8") as f:
        for L in f:
            if L.startswith("# ==== LEVEL ID MAP"):
                reading = True
                continue
            if reading and L.startswith("#"):
                parts = L.strip("# \n").split()
                if len(parts) >= 8:
                    lid = int(parts[0])
                    q = tuple(int(x) if i < 6 else x for i, x in enumerate(parts[1:8]))
                    level_map[lid] = q
    return level_map

def read_network_edges(network_file: str) -> Tuple[List[Edge], List[int], List[str]]:
    """
    Read transitions (skip blank/comment lines) and keep the tail lines
    starting from '# ==== LEVEL ID MAP ===='.
    """
    edges, level_ids, tail_lines = [], set(), []
    seen_tail = False
    with open(network_file, encoding="utf-8") as f:
        for L in f:
            if seen_tail:
                tail_lines.append(L.rstrip("\n"))
                continue
            if "==== LEVEL ID MAP" in L:
                seen_tail = True
                tail_lines.append(L.rstrip("\n"))
                continue
            if not L.strip() or L.lstrip().startswith("#"):
                continue
            toks = L.split()
            if len(toks) < 5:
                continue
            u, v = int(toks[0]), int(toks[1])
            freq, unc, tag = float(toks[2]), float(toks[3]), toks[4]
            edges.append((u, v, freq, unc, tag))
            level_ids.update((u, v))
    return edges, sorted(level_ids), tail_lines

# ---------- helpers for beats ----------

def _as_qtuple(q) -> tuple:
    """Normalize a quantum label sequence to (J, v1, v2, l2, v3, r, p)."""
    if isinstance(q, str):
        parts = q.split()
    else:
        parts = list(q)
    if len(parts) != 7:
        raise ValueError(f"Quantum label must have 7 fields, got: {q}")
    out = []
    for i, x in enumerate(parts):
        out.append(int(x) if i < 6 else str(x))
    return tuple(out)

def load_beats_json(path: str) -> List[Dict[str, Any]]:
    """
    Load beats JSON and normalize keys.
    Accepts both formats described in the module docstring.
    Returns list of dicts: {nu, sig, q1..q4, tag}
    """
    data = json.load(open(path, "r", encoding="utf-8"))
    beats = []
    for rec in data:
        # frequency key variants
        nu = rec.get("beat_cm1", rec.get("nu_cm1", rec.get("nu")))
        sig = rec.get("unc_cm1", rec.get("sigma_cm1", rec.get("unc")))
        # quantum labels variants
        if all(k in rec for k in ("q1", "q2", "q3", "q4")):
            q1 = _as_qtuple(rec["q1"]); q2 = _as_qtuple(rec["q2"])
            q3 = _as_qtuple(rec["q3"]); q4 = _as_qtuple(rec["q4"])
        else:
            # up_a, lo_b, up_c, lo_d
            q1 = _as_qtuple(rec["up_a"])
            q2 = _as_qtuple(rec["lo_b"])
            q3 = _as_qtuple(rec["up_c"])
            q4 = _as_qtuple(rec["lo_d"])
        tag = rec.get("tag", rec.get("base_tag", "beat"))
        if nu is None or sig is None:
            continue
        beats.append(dict(nu=float(nu), sig=float(sig), q1=q1, q2=q2, q3=q3, q4=q4, tag=str(tag)))
    return beats

def invert_level_map(level_map: Dict[int, tuple]) -> Dict[tuple, int]:
    """Build reverse dict: quantum tuple -> level_id."""
    inv = {}
    for lid, q in level_map.items():
        inv[q] = lid
    return inv

def keep_ref_component(edges: List[Edge], ref_id: int) -> Tuple[List[Edge], List[int]]:
    """Keep only the connected component that contains the reference level."""
    adj: Dict[int, List[int]] = defaultdict(list)
    for u, v, *_ in edges:
        adj[u].append(v); adj[v].append(u)
    if ref_id not in adj:
        return [], []
    seen = set([ref_id]); dq = deque([ref_id])
    while dq:
        x = dq.popleft()
        for y in adj.get(x, []):
            if y not in seen:
                seen.add(y); dq.append(y)
    comp = sorted(seen)
    edges_cc = [e for e in edges if e[0] in seen and e[1] in seen]
    return edges_cc, comp

# ---------- design assembly with beats ----------

def build_design_with_beats(
    level_ids: List[int],
    ref_id: int,
    trans_edges: List[Edge],
    beat_rows: List[Tuple[int,int,int,int,float,float,str]]  # (a,b,c,d, nu, sig, tag)
):
    """
    Build sparse A, right-hand side b, and sigma0 for both transitions and beats.
    - Transition row: +1 at u, -1 at v, b = s_uv
    - Beat row:       +1 at a, -1 at b, -1 at c, +1 at d, b = nu_beat
    Then drop the reference column (E_ref = 0).
    """
    idx = {lid: i for i, lid in enumerate(level_ids)}
    n = len(level_ids)
    m = len(trans_edges) + len(beat_rows)

    A = lil_matrix((m, n), dtype=float)
    b = np.zeros(m, dtype=float)
    sigma0 = np.zeros(m, dtype=float)

    # Transitions
    row = 0
    for (u, v, freq, unc, _tag) in trans_edges:
        A[row, idx[u]] = +1.0
        A[row, idx[v]] = -1.0
        b[row] = freq
        sigma0[row] = unc
        row += 1

    # Beats (+1, -1, -1, +1)
    for (a, bL, c, d, nu, sig, _tag) in beat_rows:
        A[row, idx[a]] = +1.0
        A[row, idx[bL]] = -1.0
        A[row, idx[c]] = -1.0
        A[row, idx[d]] = +1.0
        b[row] = nu
        sigma0[row] = sig
        row += 1

    # Remove reference column
    ref_col = idx[ref_id]
    mask_cols = [j for j in range(n) if j != ref_col]
    A_r = A[:, mask_cols].tocsr()
    return A_r, b, sigma0, mask_cols

# ---------- main pipeline ----------

def main():
    ap = argparse.ArgumentParser(description="Add beat-frequency equations and solve via MARVEL-1 strict.")
    ap.add_argument("--network", required=True, help="Transitions network file (u v ν σ tag + level map tail).")
    ap.add_argument("--beats", required=True, help="Beats JSON (cm^-1), see docstring for accepted schema.")
    ap.add_argument("--ref", default="0 0 0 0 0 1 e", help="Reference level 'J v1 v2 l2 v3 r p'.")
    ap.add_argument("--outdir", default="output/marvel1", help="Output directory.")
    ap.add_argument("--label", default="", help="Optional label to splice into output filenames.")
    ap.add_argument("--beats-limit", type=int, default=None, help="Use only the first K beats after filtering.")
    ap.add_argument("--incremental", action="store_true", help="Add beats one-by-one and log chi2 trajectory.")
    ap.add_argument("--a", type=float, default=0.01, help="Watson robust parameter a (<= 1/3 recommended).")
    ap.add_argument("--max_iter", type=int, default=20, help="Max robust iterations.")
    ap.add_argument("--tol", type=float, default=1e-3, help="Stop when |chi2_red-1| < tol.")
    ap.add_argument("--t95", type=float, default=2.0, help="t ~ 95% CI multiplier for e(1), e(2).")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Read transitions and level map
    trans_edges, level_ids, tail_lines = read_network_edges(args.network)
    level_map = load_level_id_map(args.network)
    if not trans_edges:
        raise SystemExit("Empty transitions network.")

    # Resolve reference id
    ref_q = tuple(int(x) if i < 6 else x for i, x in enumerate(args.ref.split()))
    try:
        ref_id = next(lid for lid, q in level_map.items() if q == ref_q)
    except StopIteration:
        raise SystemExit(f"Reference level {ref_q} not found in level map of {args.network}")

    # Keep only the ref component (safety)
    trans_edges, comp_levels = keep_ref_component(trans_edges, ref_id)
    if not trans_edges:
        raise SystemExit("Reference component is empty after filtering transitions.")

    # Load beats and resolve to level ids
    beats_raw = load_beats_json(args.beats)
    q2id = invert_level_map(level_map)
    beat_rows_all = []
    unmatched = 0
    outside = 0
    comp_set = set(comp_levels)
    for rec in beats_raw:
        a = q2id.get(rec["q1"]); bL = q2id.get(rec["q2"])
        c = q2id.get(rec["q3"]); d = q2id.get(rec["q4"])
        if None in (a, bL, c, d):
            unmatched += 1
            continue
        if not ({a, bL, c, d} <= comp_set):
            outside += 1
            continue
        beat_rows_all.append((a, bL, c, d, float(rec["nu"]), float(rec["sig"]), rec.get("tag", "beat")))

    if args.beats_limit is not None:
        beat_rows_all = beat_rows_all[: max(0, int(args.beats_limit))]

    print(f"Transitions: {len(trans_edges)}, Levels in ref-CC: {len(comp_levels)}")
    print(f"Beats usable: {len(beat_rows_all)}  (unmatched {unmatched}, outside-CC {outside})")
    print(f"Reference level id = {ref_id}, q = {level_map[ref_id]}")

    # Incremental mode: add beats one-by-one and log metrics
    base = os.path.splitext(os.path.basename(args.network))[0]
    label = (args.label + "_") if args.label else ""
    csv_inc = os.path.join(args.outdir, f"{base}_{label}incremental_summary.csv")

    if args.incremental and beat_rows_all:
        import csv
        with open(csv_inc, "w", newline="", encoding="utf-8") as fcsv:
            wcsv = csv.writer(fcsv)
            wcsv.writerow([
                "k","chi2_red","med_e1_95","med_e2_95",
                "a_id","b_id","c_id","d_id","nu_cm-1","sigma_cm-1","tag",
                "resid_cm-1","z_orig","d_eff_cm-1","z_eff"
            ])

            for k in range(1, len(beat_rows_all) + 1):
                beats_k = beat_rows_all[:k]
                A_r, b_vec, sigma0, _ = build_design_with_beats(
                    level_ids=comp_levels,
                    ref_id=ref_id,
                    trans_edges=trans_edges,
                    beat_rows=beats_k
                )
                x_r, resid, w, M, chi2 = robust_reweight_marvel1(
                    A_r, b_vec, sigma0, max_iter=args.max_iter, a=args.a, tol=args.tol
                )
                # uncertainties for medians
                e1_95, e2_95, _sd1 = compute_uncertainties(M, resid, w, t95=args.t95)
                med_e1 = float(np.median(np.concatenate(([0.0], e1_95))))  # include ref slot
                med_e2 = float(np.median(np.concatenate(([0.0], e2_95))))

                # The last beat row index
                n_trans = len(trans_edges)
                idx_last = n_trans + (k - 1)
                resid_last = float(resid[idx_last])
                d0_last = float(sigma0[idx_last])
                d_eff_last = float(math.sqrt(1.0 / max(w[idx_last], 1e-300)))
                z_orig = (resid_last / d0_last) if d0_last > 0 else float("nan")
                z_eff  = (resid_last / d_eff_last) if d_eff_last > 0 else float("nan")

                a,bL,c,d,nu,sig,tag = beats_k[-1]
                wcsv.writerow([
                    k, f"{chi2:.6f}", f"{med_e1:.6e}", f"{med_e2:.6e}",
                    a,bL,c,d, f"{nu:.10f}", f"{sig:.6e}", tag,
                    f"{resid_last:.6e}", f"{z_orig:.3f}", f"{d_eff_last:.6e}", f"{z_eff:.3f}"
                ])
        print(f"✓ incremental summary -> {csv_inc}")

    # ----- Full solve with all selected beats (like before) -----
    A_r, b_vec, sigma0, _ = build_design_with_beats(
        level_ids=comp_levels,
        ref_id=ref_id,
        trans_edges=trans_edges,
        beat_rows=beat_rows_all
    )
    x_r, resid, w, M, chi2 = robust_reweight_marvel1(
        A_r, b_vec, sigma0, max_iter=args.max_iter, a=args.a, tol=args.tol
    )

    # Reconstruct full energy vector with E_ref = 0
    n = len(comp_levels)
    ref_pos = comp_levels.index(ref_id)
    x_full = np.zeros(n)
    j = 0
    for col in range(n):
        if col == ref_pos: x_full[col] = 0.0
        else: x_full[col] = x_r[j]; j += 1

    # Uncertainties
    e1_95, e2_95, sd1 = compute_uncertainties(M, resid, w, t95=args.t95)
    def _insert_ref(arr):
        out = np.zeros(n); j = 0
        for col in range(n):
            if col == ref_pos: out[col] = 0.0
            else: out[col] = arr[j]; j += 1
        return out
    e1_all = _insert_ref(e1_95)
    e2_all = _insert_ref(e2_95)
    sd1_all = _insert_ref(sd1)

    # Degree from transitions only (for info)
    deg = Counter()
    for u, v, *_ in trans_edges:
        deg[u] += 1; deg[v] += 1
    labels = [" ".join(map(str, level_map[lid])) for lid in comp_levels]

    # ----- write outputs (energies sorted by energy) -----
    import pandas as pd
    csv_out   = os.path.join(args.outdir, f"{base}_{label}energies_marvel1_beats.csv")
    trans_out = os.path.join(args.outdir, f"{base}_{label}network_reweighted.txt")
    beats_out = os.path.join(args.outdir, f"{base}_{label}beats_reweighted.txt")

    df = pd.DataFrame({
        "level_id": comp_levels,
        "quantum": labels,
        "degree": [deg[lid] for lid in comp_levels],
        "energy_cm-1": x_full,
        "unc_e1_sd": sd1_all,
        "unc_e1_95": e1_all,
        "unc_e2_95": e2_all
    }).sort_values("energy_cm-1", kind="mergesort")
    df.to_csv(csv_out, index=False)
    print(f"✓ energies -> {csv_out}")

    # reweighted transitions (first rows)
    d_eff = np.sqrt(1.0 / np.maximum(w, 1e-300))
    n_trans = len(trans_edges)
    with open(trans_out, "w", encoding="utf-8") as f:
        for i, (u, v, freq, _d0, tag) in enumerate(trans_edges):
            f.write(f"{u} {v} {freq:.10f} {d_eff[i]:.7f} {tag}\n")
        # tail
        edges, _, tail_lines = read_network_edges(args.network)
        if tail_lines:
            for L in tail_lines:
                f.write(L + "\n")
        else:
            f.write("\n# ==== LEVEL ID MAP ====\n")
            for lid in sorted(level_map):
                q = " ".join(map(str, level_map[lid]))
                f.write(f"# {lid} {q}\n")
    print(f"✓ reweighted transitions -> {trans_out}")

    # reweighted beats (separate)
    with open(beats_out, "w", encoding="utf-8") as f:
        f.write("# a b c d  nu_cm-1  d_eff_cm-1  tag\n")
        for k, (a, bL, c, d, nu, _sig, tag) in enumerate(beat_rows_all):
            idx = n_trans + k
            f.write(f"{a} {bL} {c} {d} {nu:.10f} {d_eff[idx]:.7f} {tag}\n")
    print(f"✓ reweighted beats -> {beats_out}")

    # Console summary
    dof = max(len(b_vec) - A_r.shape[1], 1)
    print("\n---- MARVEL-1 strict + beats summary ----")
    print(f"transitions = {len(trans_edges)}, beats = {len(beat_rows_all)}, levels = {len(comp_levels)}, dof = {dof}")
    print(f"final χ²_red = {chi2:.3f}  (target ≈ 1)")
    print(f"uncertainty medians (cm^-1): e1_95 = {np.median(e1_all):.3e}, e2_95 = {np.median(e2_all):.3e}")
    print("Reference energy fixed to 0 by construction.")
    print("------------------------------------------")

if __name__ == "__main__":
    main()
