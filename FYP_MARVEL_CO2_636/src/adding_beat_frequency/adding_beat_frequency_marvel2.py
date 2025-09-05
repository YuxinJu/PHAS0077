# src/marvel2/adding_beat_frequency_marvel2.py
# -*- coding: utf-8 -*-
"""
MARVEL-2 + Beat Frequencies: add 4-point linear equations with coefficients (+1, -1, -1, +1)
directly into the matrix-free normal equations, and solve with Watson reweighting.

This extends your MARVEL-2 pipeline by appending extra rows (beats) of the form:
  (E_a - E_b) - (E_c - E_d) = nu_beat   ==>  +1 at a, -1 at b, -1 at c, +1 at d
Beats are *real* constraints (no pseudo-edges), mixed with transitions in the solver.
Outputs keep transitions' reweighted network separate from beats'.

I/O is aligned with marvel2.py:
- Input network: lines "u v freq_cm-1 unc_cm-1 tag", then tail "# ==== LEVEL ID MAP ====" with
  mapping 'level_id -> (J v1 v2 l2 v3 r p)'. Reference is specified by --ref.
- Beats JSON schema: flexible; accepts either
  A) keys: beat_cm1/nu_cm1/nu, unc_cm1/sigma_cm1/unc, and q1..q4 (each a 7-tuple or string),
     or up_a, lo_b, up_c, lo_d; optional tag/base_tag.
  B) (see your previous beats script for details).
  Units are assumed cm^-1 already.

Outputs (under --outdir, default: output/marvel2):
- <base>_<label>energies_marvel2_beats.csv     (energies with uncertainties, sorted by energy)
- <base>_<label>network_reweighted.txt         (reweighted transitions only)
- <base>_<label>beats_reweighted.txt           (reweighted beats only)
- If --export_residuals:
    <base>_<label>residuals_transitions.csv    (per-transition residuals/z)
    <base>_<label>residuals_beats.csv          (per-beat residuals/z)

Console summary mirrors marvel2.py (unique TRs, levels, dof, final χ²_red, medians).

Notes:
- Reference energy E_ref = 0 is enforced by dropping the reference column (same as MARVEL-2).
- Uncertainty mode "approx" uses the fast diagonal approximation; Hutchinson is also available.
- The global-anchor term for variance approximation counts *any row that touches the reference*,
  including beats that involve the reference level.
"""

from __future__ import annotations
import argparse, json, math, os
from collections import defaultdict, Counter, deque
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Any
import numpy as np

Edge = Tuple[int, int, float, float, str]  # (u,v,freq,unc,tag)

# ---------- I/O helpers (same as marvel2.py) ----------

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
    """Read edges (skip empty/comment lines) -> edges, sorted(level_ids), tail_lines."""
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

def keep_ref_component(edges: List[Edge], ref_id: int) -> Tuple[List[Edge], List[int]]:
    """Keep only the connected component (by transitions) that contains the reference."""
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

# ---------- Beats I/O ----------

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

def invert_level_map(level_map: Dict[int, tuple]) -> Dict[tuple, int]:
    """Build reverse dict: quantum tuple -> level_id."""
    inv = {}
    for lid, q in level_map.items():
        inv[q] = lid
    return inv

def load_beats_json(path: str) -> List[Dict[str, Any]]:
    """
    Load beats JSON and normalize keys into list:
      {nu: float, sig: float, q1..q4: tuple, tag: str}
    Accepts keys: beat_cm1/nu_cm1/nu, unc_cm1/sigma_cm1/unc,
                  q1..q4 OR up_a/lo_b/up_c/lo_d, and tag/base_tag.
    """
    data = json.load(open(path, "r", encoding="utf-8"))
    beats = []
    for rec in data:
        nu = rec.get("beat_cm1", rec.get("nu_cm1", rec.get("nu")))
        sig = rec.get("unc_cm1", rec.get("sigma_cm1", rec.get("unc")))
        if nu is None or sig is None:  # skip malformed
            continue
        if all(k in rec for k in ("q1","q2","q3","q4")):
            q1 = _as_qtuple(rec["q1"]); q2 = _as_qtuple(rec["q2"])
            q3 = _as_qtuple(rec["q3"]); q4 = _as_qtuple(rec["q4"])
        else:
            q1 = _as_qtuple(rec["up_a"])
            q2 = _as_qtuple(rec["lo_b"])
            q3 = _as_qtuple(rec["up_c"])
            q4 = _as_qtuple(rec["lo_d"])
        tag = rec.get("tag", rec.get("base_tag", "beat"))
        beats.append(dict(nu=float(nu), sig=float(sig), q1=q1, q2=q2, q3=q3, q4=q4, tag=str(tag)))
    return beats

# ---------- Generalized design (rows can have up to 4 nonzeros) ----------

@dataclass
class Design4:
    n_var: int                 # number of unknown energies (excluding the reference)
    m_eq: int                  # number of equations (transitions + beats)
    idx1: np.ndarray           # per-row variable indices (or -1 if ref/absent)
    idx2: np.ndarray
    idx3: np.ndarray
    idx4: np.ndarray
    c1: np.ndarray             # per-row coefficients (±1 or 0)
    c2: np.ndarray
    c3: np.ndarray
    c4: np.ndarray
    y: np.ndarray              # RHS observations (cm^-1): s_ij or nu_beat
    sigma0: np.ndarray         # nominal uncertainties for each row
    row_type: np.ndarray       # 0=transition, 1=beat
    tags: List[str]            # tag per row
    ref_incident_mask: np.ndarray  # rows that *contain* the reference level (pre-elimination)

def build_design_with_beats(
    comp_levels: List[int],
    ref_id: int,
    trans_edges: List[Edge],
    beat_rows: List[Tuple[int,int,int,int,float,float,str]]  # (a,b,c,d, nu, sig, tag)
) -> Tuple[Design4, int]:
    """
    Assemble a generalized design with up to 4 non-zeros per row.
    Transitions: (+1 at u, -1 at v)
    Beats:       (+1 at a, -1 at b, -1 at c, +1 at d)
    The reference column is eliminated by setting indices to -1 wherever the var==ref_id.
    Returns (Design4, n_transitions).
    """
    idx_map: Dict[int, int] = {}
    k = 0
    for lid in comp_levels:
        if lid == ref_id: continue
        idx_map[lid] = k; k += 1
    n_var = k

    n_trans = len(trans_edges)
    n_beats = len(beat_rows)
    m = n_trans + n_beats

    idx1 = np.full(m, -1, dtype=np.int64)
    idx2 = np.full(m, -1, dtype=np.int64)
    idx3 = np.full(m, -1, dtype=np.int64)
    idx4 = np.full(m, -1, dtype=np.int64)
    c1 = np.zeros(m, dtype=np.float64)
    c2 = np.zeros(m, dtype=np.float64)
    c3 = np.zeros(m, dtype=np.float64)
    c4 = np.zeros(m, dtype=np.float64)
    y = np.zeros(m, dtype=np.float64)
    sigma0 = np.zeros(m, dtype=np.float64)
    row_type = np.zeros(m, dtype=np.int8)
    tags: List[str] = []
    ref_touch = np.zeros(m, dtype=bool)

    # Fill transitions
    t = 0
    for (u, v, freq, unc, tag) in trans_edges:
        if u != ref_id: idx1[t] = idx_map[u]
        if v != ref_id: idx2[t] = idx_map[v]
        c1[t] = +1.0; c2[t] = -1.0
        y[t] = freq; sigma0[t] = unc
        row_type[t] = 0
        tags.append(tag)
        if u == ref_id or v == ref_id: ref_touch[t] = True
        t += 1

    # Fill beats
    for (a, b, c, d, nu, sig, tag) in beat_rows:
        if a != ref_id: idx1[t] = idx_map[a]
        if b != ref_id: idx2[t] = idx_map[b]
        if c != ref_id: idx3[t] = idx_map[c]
        if d != ref_id: idx4[t] = idx_map[d]
        c1[t] = +1.0; c2[t] = -1.0; c3[t] = -1.0; c4[t] = +1.0
        y[t] = nu; sigma0[t] = sig
        row_type[t] = 1
        tags.append(tag)
        if (a==ref_id) or (b==ref_id) or (c==ref_id) or (d==ref_id):
            ref_touch[t] = True
        t += 1

    D = Design4(n_var, m, idx1, idx2, idx3, idx4, c1, c2, c3, c4, y, sigma0, row_type, tags, ref_touch)
    return D, n_trans

# ---------- Matrix-free ops (generalized) ----------

def residuals(E_red: np.ndarray, D: Design4) -> np.ndarray:
    """
    Row residual: r = (A E) - y. E_ref=0 is already enforced by dropping its column.
    """
    m = D.m_eq
    r = np.zeros(m, dtype=np.float64)
    if D.n_var == 0:
        return -D.y.copy()
    # z = A * E
    if True:
        if (D.idx1 >= 0).any(): r[D.idx1 >= 0] += D.c1[D.idx1 >= 0] * E_red[D.idx1[D.idx1 >= 0]]
        if (D.idx2 >= 0).any(): r[D.idx2 >= 0] += D.c2[D.idx2 >= 0] * E_red[D.idx2[D.idx2 >= 0]]
        if (D.idx3 >= 0).any(): r[D.idx3 >= 0] += D.c3[D.idx3 >= 0] * E_red[D.idx3[D.idx3 >= 0]]
        if (D.idx4 >= 0).any(): r[D.idx4 >= 0] += D.c4[D.idx4 >= 0] * E_red[D.idx4[D.idx4 >= 0]]
    r -= D.y
    return r

def matvec_M(v: np.ndarray, w: np.ndarray, D: Design4) -> np.ndarray:
    """
    Matrix-free product: (A^T W A) v  without forming A or M.
    Steps: z = A v; s = w * z; out = A^T s.
    """
    m = D.m_eq
    if D.n_var == 0:
        return np.zeros(0, dtype=np.float64)
    z = np.zeros(m, dtype=np.float64)
    # z = A v
    mask = D.idx1 >= 0
    if mask.any(): z[mask] += D.c1[mask] * v[D.idx1[mask]]
    mask = D.idx2 >= 0
    if mask.any(): z[mask] += D.c2[mask] * v[D.idx2[mask]]
    mask = D.idx3 >= 0
    if mask.any(): z[mask] += D.c3[mask] * v[D.idx3[mask]]
    mask = D.idx4 >= 0
    if mask.any(): z[mask] += D.c4[mask] * v[D.idx4[mask]]

    s = w * z  # length m

    # out = A^T s
    out = np.zeros(D.n_var, dtype=np.float64)
    mask = D.idx1 >= 0
    if mask.any(): np.add.at(out, D.idx1[mask], D.c1[mask] * s[mask])
    mask = D.idx2 >= 0
    if mask.any(): np.add.at(out, D.idx2[mask], D.c2[mask] * s[mask])
    mask = D.idx3 >= 0
    if mask.any(): np.add.at(out, D.idx3[mask], D.c3[mask] * s[mask])
    mask = D.idx4 >= 0
    if mask.any(): np.add.at(out, D.idx4[mask], D.c4[mask] * s[mask])
    return out

def build_rhs(w: np.ndarray, D: Design4) -> np.ndarray:
    """b = A^T W y."""
    s = w * D.y
    b = np.zeros(D.n_var, dtype=np.float64)
    mask = D.idx1 >= 0
    if mask.any(): np.add.at(b, D.idx1[mask], D.c1[mask] * s[mask])
    mask = D.idx2 >= 0
    if mask.any(): np.add.at(b, D.idx2[mask], D.c2[mask] * s[mask])
    mask = D.idx3 >= 0
    if mask.any(): np.add.at(b, D.idx3[mask], D.c3[mask] * s[mask])
    mask = D.idx4 >= 0
    if mask.any(): np.add.at(b, D.idx4[mask], D.c4[mask] * s[mask])
    return b

def cg_solve(matvec, b: np.ndarray, tol: float = 1e-10, maxiter: int = 20000, x0: Optional[np.ndarray] = None):
    """Conjugate Gradient for SPD operator (matrix-free). Returns (x, iters_used)."""
    n = b.shape[0]
    x = np.zeros(n, dtype=np.float64) if x0 is None else x0.copy()
    r = b - matvec(x); p = r.copy()
    rsold = float(np.dot(r, r))
    if rsold == 0.0: return x, 0
    for _it in range(1, maxiter + 1):
        Ap = matvec(p)
        alpha = rsold / float(np.dot(p, Ap))
        x += alpha * p
        r -= alpha * Ap
        rsnew = float(np.dot(r, r))
        if math.sqrt(rsnew) < tol: return x, _it
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x, maxiter

# ---------- Uncertainties ----------

def diag_inv_hutchinson(matvec, n: int, n_probe: int = 64, tol: float = 1e-10, maxiter: int = 20000, seed: int = 1234):
    """Hutchinson estimator for diag(M^{-1}) with Rademacher probes."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(n, dtype=np.float64)
    for _ in range(n_probe):
        z = rng.choice([-1.0, 1.0], size=n).astype(np.float64)
        x, _ = cg_solve(matvec, z, tol=tol, maxiter=maxiter)
        acc += z * x
    return acc / float(n_probe)

def approx_variance_diagonal(w: np.ndarray, D: Design4) -> Tuple[np.ndarray, float]:
    """
    Fast diagonal approximation (MARVEL-II style) generalized to 4-coeff rows:
      diag(M)_j = sum of weights over all rows that include variable j (coeff^2 == 1).
      a_sum      = sum of weights of rows that *touch the reference* (for global anchor).
      Approx: (M^{-1})_{jj} ≈ 1/diag(M)_j + 1/a_sum.
    """
    diag = np.zeros(D.n_var, dtype=np.float64)

    # accumulate per variable: sum_t w[t] for rows that contain the variable
    mask = D.idx1 >= 0
    if mask.any(): np.add.at(diag, D.idx1[mask], w[mask])
    mask = D.idx2 >= 0
    if mask.any(): np.add.at(diag, D.idx2[mask], w[mask])
    mask = D.idx3 >= 0
    if mask.any(): np.add.at(diag, D.idx3[mask], w[mask])
    mask = D.idx4 >= 0
    if mask.any(): np.add.at(diag, D.idx4[mask], w[mask])

    a_sum = float(w[D.ref_incident_mask].sum())
    eps = 1e-30
    var_diag = 1.0 / (diag + eps) + (0.0 if a_sum <= 0.0 else (1.0 / a_sum))
    return var_diag, a_sum

# ---------- Main pipeline ----------

def run(
    network_file: str,
    beats_file: str,
    outdir: str,
    ref_q: tuple,
    robust_a: float = 0.01,
    tol: float = 1e-3,
    max_iter: int = 20,
    t95: float = 1.96,
    unc_mode: str = "approx",
    n_probe: int = 64,
    recheck_component_each_iter: bool = False,
    cg_tol: float = 1e-10,
    cg_maxiter: int = 20000,
    seed: int = 1234,
    label: str = "",
    export_residuals: bool = False,
    verbose: bool = False,
    beats_limit: Optional[int] = None
):
    np.random.seed(seed)
    os.makedirs(outdir, exist_ok=True)

    # 1) Read transitions + level map
    edges, level_ids, tail_lines = read_network_edges(network_file)
    level_map = load_level_id_map(network_file)
    if not edges:
        raise SystemExit("Empty network.")

    # 2) Reference id from quantum numbers
    try:
        ref_id = next(lid for lid, q in level_map.items() if q == ref_q)
    except StopIteration:
        raise SystemExit(f"Reference level {ref_q} not found in level map of {network_file}")

    # 3) Keep only the transitions' ref component
    edges, comp_levels = keep_ref_component(edges, ref_id)
    if not edges:
        raise SystemExit("Reference component is empty after filtering transitions.")

    # 4) Load beats and resolve to level IDs (only beats fully inside the ref-CC are used)
    beats_raw = load_beats_json(beats_file)
    q2id = invert_level_map(level_map)
    comp_set = set(comp_levels)
    beat_rows_all = []
    unmatched, outside = 0, 0
    for rec in beats_raw:
        a = q2id.get(rec["q1"]); b = q2id.get(rec["q2"])
        c = q2id.get(rec["q3"]); d = q2id.get(rec["q4"])
        if None in (a, b, c, d):
            unmatched += 1; continue
        if not ({a, b, c, d} <= comp_set):
            outside += 1; continue
        beat_rows_all.append((a, b, c, d, float(rec["nu"]), float(rec["sig"]), rec.get("tag","beat")))
    if beats_limit is not None:
        beat_rows_all = beat_rows_all[: max(0, int(beats_limit))]

    # 5) Build generalized design (transitions + beats)
    D, n_trans = build_design_with_beats(comp_levels, ref_id, edges, beat_rows_all)

    # 6) Initial solve
    w = 1.0 / np.maximum(D.sigma0**2, 1e-30)
    b = build_rhs(w, D)
    Mv = lambda v: matvec_M(v, w, D)
    x_red, _ = cg_solve(Mv, b, tol=cg_tol, maxiter=cg_maxiter)
    r = residuals(x_red, D)

    # dof = m - n_levels (including the fixed reference)
    dof = max(D.m_eq - (D.n_var + 1), 1)
    chi2 = float((w * r * r).sum() / dof)

    # Progress header (marvel1-like)
    print(f"unique TRs = {n_trans}", flush=True)
    print(f"beats = {D.m_eq - n_trans}", flush=True)
    print(f"levels = {D.n_var + 1}", flush=True)
    print(f"dof ≈ {dof}", flush=True)
    if verbose:
        print(f"[init] χ²_red = {chi2:.6f}", flush=True)

    best = dict(x=x_red.copy(), w=w.copy(), r=r.copy(), chi2=chi2, it=0)
    patience, stall = 3, 0

    # 7) Robust reweighting loop (Watson)
    for it in range(1, max_iter + 1):
        eff_var = D.sigma0**2 + robust_a * (r * r)
        w = 1.0 / np.maximum(eff_var, 1e-30)
        b = build_rhs(w, D)
        Mv = lambda v, _w=w: matvec_M(v, _w, D)
        x_red, _ = cg_solve(Mv, b, tol=cg_tol, maxiter=cg_maxiter)
        r = residuals(x_red, D)
        chi2 = float((w * r * r).sum() / dof)

        if verbose:
            print(f"[iter {it:02d}] χ²_red = {chi2:.6f}", flush=True)

        if abs(chi2 - 1.0) < abs(best["chi2"] - 1.0):
            best.update(x=x_red.copy(), w=w.copy(), r=r.copy(), chi2=chi2, it=it)
            stall = 0
        else:
            stall += 1

        if abs(chi2 - 1.0) < tol: break
        if stall >= patience: break

        if recheck_component_each_iter:
            # Optional safety: if reweighting fractures transitions, rebuild ref component there (beats are re-filtered)
            new_edges = []
            for trow, (u, v, freq, _d0, tag) in enumerate(edges):
                d_eff = math.sqrt(1.0 / w[trow])  # effective sigma from current weights
                new_edges.append((u, v, freq, d_eff, tag))
            edges2, comp2 = keep_ref_component(new_edges, ref_id)
            if len(edges2) != len(edges):  # ref component changed; rebuild D
                edges = edges2
                comp_levels = comp2
                comp_set = set(comp_levels)
                # re-filter beats inside new CC
                beats_new = [(a,b,c,d,nu,sig,tag) for (a,b,c,d,nu,sig,tag) in beat_rows_all
                             if {a,b,c,d} <= comp_set]
                D, n_trans = build_design_with_beats(comp_levels, ref_id, edges, beats_new)
                w = 1.0 / np.maximum(D.sigma0**2, 1e-30)
                b = build_rhs(w, D)
                Mv = lambda v: matvec_M(v, w, D)
                x_red, _ = cg_solve(Mv, b, tol=cg_tol, maxiter=cg_maxiter)
                r = residuals(x_red, D)
                dof = max(D.m_eq - (D.n_var + 1), 1)
                chi2 = float((w * r * r).sum() / dof)
                if verbose:
                    print(f"[rebuild] TRs={n_trans}, beats={D.m_eq-n_trans}, levels={D.n_var+1}, dof={dof}, χ²_red={chi2:.6f}", flush=True)
                best = dict(x=x_red.copy(), w=w.copy(), r=r.copy(), chi2=chi2, it=it)
                stall = 0

    # Use best iteration
    x_red, w, r, chi2 = best["x"], best["w"], best["r"], best["chi2"]

    # 8) Uncertainties
    if unc_mode.lower() == "approx":
        var_diag, a_sum = approx_variance_diagonal(w, D)
    elif unc_mode.lower() == "hutch":
        Mv_final = lambda v: matvec_M(v, w, D)
        var_diag = diag_inv_hutchinson(Mv_final, D.n_var, n_probe=n_probe, tol=cg_tol, maxiter=cg_maxiter, seed=seed)
        a_sum = float("nan")
    else:
        raise SystemExit("unc_mode must be one of: approx, hutch")

    # 9) Reconstruct energies with E_ref=0
    energies: Dict[int, float] = {}
    back_map: Dict[int, int] = {}
    k = 0
    for lid in comp_levels:
        if lid == ref_id: continue
        back_map[lid] = k; k += 1
    for lid in comp_levels:
        energies[lid] = 0.0 if lid == ref_id else float(x_red[back_map[lid]])

    sd1 = np.sqrt(np.maximum(var_diag, 0.0))
    e1_95 = float(t95) * sd1
    e2_95 = float(t95) * sd1 * math.sqrt(max(chi2, 1.0))

    # Degree from transitions only (for CSV)
    deg = Counter()
    for u, v, *_ in edges:
        deg[u] += 1; deg[v] += 1

    # 10) Write outputs
    base = os.path.splitext(os.path.basename(network_file))[0]
    label_prefix = (label + "_") if label else ""
    import csv

    # energies (sorted by energy)
    csv_out = os.path.join(outdir, f"{base}_{label_prefix}energies_marvel2_beats.csv")
    rows = []
    for lid in comp_levels:
        q = " ".join(map(str, level_map.get(lid, ())))
        if lid == ref_id:
            rows.append([lid, q, deg[lid], 0.0, 0.0, 0.0, 0.0])
        else:
            j = back_map[lid]
            rows.append([lid, q, deg[lid], energies[lid], sd1[j], e1_95[j], e2_95[j]])
    rows.sort(key=lambda r: r[3])
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["level_id","quantum","degree","energy_cm-1","unc_e1_sd","unc_e1_95","unc_e2_95"])
        wcsv.writerows(rows)

    # reweighted transitions (first n_trans rows of weights)
    net_w_out = os.path.join(outdir, f"{base}_{label_prefix}network_reweighted.txt")
    with open(net_w_out, "w", encoding="utf-8") as f:
        for trow, (u, v, freq, _d0, tag) in enumerate(edges):
            d_eff = math.sqrt(1.0 / w[trow])
            f.write(f"{u} {v} {freq:.10f} {d_eff:.7f} {tag}\n")
        # tail
        if tail_lines:
            for L in tail_lines:
                f.write(L + "\n")
        else:
            f.write("\n# ==== LEVEL ID MAP ====\n")
            for lid in sorted(level_map):
                q = " ".join(map(str, level_map[lid]))
                f.write(f"# {lid} {q}\n")

    # reweighted beats (separate)
    beats_out = os.path.join(outdir, f"{base}_{label_prefix}beats_reweighted.txt")
    with open(beats_out, "w", encoding="utf-8") as f:
        f.write("# a b c d  nu_cm-1  d_eff_cm-1  tag\n")
        for krow, (a, b, c, d, nu, _sig, tag) in enumerate(beat_rows_all):
            idx = n_trans + krow
            d_eff = math.sqrt(1.0 / w[idx])
            f.write(f"{a} {b} {c} {d} {nu:.10f} {d_eff:.7f} {tag}\n")

    # residual exports (optional)
    res_trans_out = res_beats_out = None
    if export_residuals:
        # transitions
        res_trans_out = os.path.join(outdir, f"{base}_{label_prefix}residuals_transitions.csv")
        with open(res_trans_out, "w", newline="", encoding="utf-8") as f:
            wcsv = csv.writer(f)
            wcsv.writerow([
                "u","v","tag","obs_cm-1","model_cm-1","delta_cm-1",
                "sigma_eff_cm-1","sigma_nominal_cm-1","z_standardized",
                "is_ref_u","is_ref_v","quantum_u","quantum_v"
            ])
            for trow, (u, v, freq, _unc, tag) in enumerate(edges):
                Eu = energies[u]; Ev = energies[v]
                model = Eu - Ev
                delta = freq - model
                d_eff = math.sqrt(max(1.0 / w[trow], 0.0))
                z = delta / d_eff if d_eff > 0 else float("inf")
                qu = " ".join(map(str, level_map.get(u, ())))
                qv = " ".join(map(str, level_map.get(v, ())))
                wcsv.writerow([u, v, tag,
                               f"{freq:.10f}", f"{model:.10f}", f"{delta:.10f}",
                               f"{d_eff:.7f}", f"{D.sigma0[trow]:.7f}",
                               f"{z:.5f}", int(u==ref_id), int(v==ref_id),
                               qu, qv])
        # beats
        res_beats_out = os.path.join(outdir, f"{base}_{label_prefix}residuals_beats.csv")
        with open(res_beats_out, "w", newline="", encoding="utf-8") as f:
            wcsv = csv.writer(f)
            wcsv.writerow([
                "a","b","c","d","tag","nu_cm-1",
                "model_cm-1","delta_cm-1",
                "sigma_eff_cm-1","sigma_nominal_cm-1","z_standardized",
                "quantum_a","quantum_b","quantum_c","quantum_d"
            ])
            for krow, (a, b, c, d, nu, _sig, tag) in enumerate(beat_rows_all):
                idx = n_trans + krow
                model = (energies[a] - energies[b]) - (energies[c] - energies[d])
                delta = nu - model
                d_eff = math.sqrt(max(1.0 / w[idx], 0.0))
                z = delta / d_eff if d_eff > 0 else float("inf")
                qa = " ".join(map(str, level_map.get(a, ())))
                qb = " ".join(map(str, level_map.get(b, ())))
                qc = " ".join(map(str, level_map.get(c, ())))
                qd = " ".join(map(str, level_map.get(d, ())))
                wcsv.writerow([
                    a,b,c,d, tag, f"{nu:.10f}",
                    f"{model:.10f}", f"{delta:.10f}",
                    f"{d_eff:.7f}", f"{D.sigma0[idx]:.7f}", f"{z:.5f}",
                    qa,qb,qc,qd
                ])

    # 11) Summary
    e1_med = float(np.median(e1_95)) if e1_95.size else 0.0
    e2_med = float(np.median(e2_95)) if e2_95.size else 0.0
    print("---- MARVEL-2 + beats run summary ----")
    print(f"transitions = {n_trans}, beats = {D.m_eq - n_trans}, levels = {D.n_var+1}, dof = {dof}")
    print(f"final χ²_red = {chi2:.6f}")
    if unc_mode.lower() == "approx":
        print("uncertainty mode = approx (1/diag + 1/a_sum)")
    else:
        print(f"uncertainty mode = hutch (n_probe={n_probe})")
    print(f"uncertainty stats (cm^-1): median e1_95 = {e1_med:.3e}, median e2_95 = {e2_med:.3e}")
    print(f"✓ energies -> {csv_out}")
    print(f"✓ reweighted transitions -> {net_w_out}")
    print(f"✓ reweighted beats -> {beats_out}")
    if export_residuals:
        print(f"✓ residuals (transitions) -> {res_trans_out}")
        print(f"✓ residuals (beats) -> {res_beats_out}")
    print("--------------------------------------")
    if unmatched or outside:
        print(f"(beats note) skipped: unmatched={unmatched}, outside_ref_component={outside}")

def main():
    ap = argparse.ArgumentParser(description="MARVEL-2 + Beat frequencies (matrix-free + Watson).")
    ap.add_argument("--network", required=True, help="Transitions network file (u v ν σ tag + level map).")
    ap.add_argument("--beats", required=True, help="Beats JSON (cm^-1). See header for accepted schema.")
    ap.add_argument("--ref", default="0 0 0 0 0 1 e",
                    help="Reference level 'J v1 v2 l2 v3 r p' (string).")
    ap.add_argument("--outdir", default="output/marvel2", help="Output directory.")
    ap.add_argument("--label", default="", help="Optional label for output filenames.")
    # Solver / robust params
    ap.add_argument("--a", type=float, default=0.01, help="Watson robust parameter a.")
    ap.add_argument("--max_iter", type=int, default=20, help="Max robust iterations.")
    ap.add_argument("--tol", type=float, default=1e-3, help="Stop when |chi2_red - 1| < tol.")
    ap.add_argument("--t95", type=float, default=1.96, help="~95% CI multiplier for e(1), e(2).")
    ap.add_argument("--unc_mode", choices=["approx","hutch"], default="approx", help="Uncertainty mode.")
    ap.add_argument("--n_probe", type=int, default=64, help="Hutchinson probes if unc_mode=hutch.")
    ap.add_argument("--recheck-component-each-iter", action="store_true", help="Re-DFS transitions per iter (optional).")
    ap.add_argument("--cg_tol", type=float, default=1e-10, help="CG tolerance.")
    ap.add_argument("--cg_maxiter", type=int, default=20000, help="CG max iterations.")
    ap.add_argument("--seed", type=int, default=1234, help="Random seed (Hutchinson).")
    ap.add_argument("--export_residuals", action="store_true", help="Export per-row residual CSVs.")
    ap.add_argument("--verbose", action="store_true", help="Print χ²_red per iteration.")
    ap.add_argument("--beats_limit", type=int, default=None, help="Use only first K beats after filtering.")
    args = ap.parse_args()

    ref_q = tuple(int(x) if i < 6 else x for i, x in enumerate(args.ref.split()))
    run(network_file=args.network, beats_file=args.beats, outdir=args.outdir, ref_q=ref_q,
        robust_a=args.a, tol=args.tol, max_iter=args.max_iter, t95=args.t95,
        unc_mode=args.unc_mode, n_probe=args.n_probe,
        recheck_component_each_iter=args.recheck_component_each_iter,
        cg_tol=args.cg_tol, cg_maxiter=args.cg_maxiter, seed=args.seed,
        label=args.label, export_residuals=args.export_residuals, verbose=args.verbose,
        beats_limit=args.beats_limit)

if __name__ == "__main__":
    main()
