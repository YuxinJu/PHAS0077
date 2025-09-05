# src/marvel2/marvel2.py
# -*- coding: utf-8 -*-
"""
MARVEL-2 solver (faithful to the paper): matrix-free CG + Watson robust reweighting + fast variance approximation.
No global autoscale/Birge factor is used.

Compatibility with your marvel1.py:
- Input network format: lines "u v freq_cm-1 unc_cm-1 tag", optional tail "# ==== LEVEL ID MAP ====".
- Reference level chosen via --ref "J v1 v2 l2 v3 r p" matched against the level map in the tail.
- Outputs under --outdir; energies CSV columns EXACTLY match marvel1.py:
  ["level_id","quantum","degree","energy_cm-1","unc_e1_sd","unc_e1_95","unc_e2_95"]
  and are sorted by "energy_cm-1" ascending.

Console output style is aligned with marvel1:
- Separate lines for "unique TRs", "levels", "dof ≈".
- Final line uses Unicode: "final χ²_red = ...".
"""

from __future__ import annotations
import argparse, math, os
from collections import defaultdict, Counter
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np

Edge = Tuple[int, int, float, float, str]  # (u,v,freq,unc,tag)

# ---------- I/O helpers (same structure as marvel1.py) ----------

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
                    # first 6 are ints, 7th is parity symbol
                    q = tuple(int(x) if i < 6 else x for i, x in enumerate(parts[1:8]))
                    level_map[lid] = q
    return level_map

def read_network_edges(network_file: str) -> Tuple[List[Edge], List[int], List[str]]:
    """Read edges (skip empty/comment lines) -> (edges, sorted(level_ids), tail_lines)."""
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
    """Keep only the connected component that contains the reference (DFS)."""
    adj: Dict[int, List[int]] = defaultdict(list)
    for u, v, *_ in edges:
        adj[u].append(v); adj[v].append(u)
    if ref_id not in adj:
        return [], []
    seen = set([ref_id]); stack = [ref_id]
    while stack:
        x = stack.pop()
        for y in adj.get(x, []):
            if y not in seen:
                seen.add(y); stack.append(y)
    comp = set(seen)
    return [e for e in edges if e[0] in comp and e[1] in comp], sorted(comp)

# ---------- Sparse design (do not materialize A or M=A^T W A) ----------

@dataclass
class Design:
    n_var: int                 # number of unknown energies (excluding the reference)
    m_eq: int                  # number of transitions
    u_idx: np.ndarray          # for each row t, column index of upper endpoint (or -1 if ref)
    v_idx: np.ndarray          # for each row t, column index of lower endpoint (or -1 if ref)
    y: np.ndarray              # observed wavenumbers s_ij (cm^-1)
    sigma0: np.ndarray         # nominal uncertainties d_ij (cm^-1)
    is_ref_u: np.ndarray
    is_ref_v: np.ndarray
    tags: List[str]
    deg_mask_u: List[List[int]]  # incident rows when var appears as 'u'
    deg_mask_v: List[List[int]]  # incident rows when var appears as 'v'
    ref_incident_mask: np.ndarray # rows incident to the reference node

def build_design(edges: List[Edge], levels: List[int], ref_id: int) -> Design:
    # Map level id -> reduced column index (reference excluded)
    idx_map: Dict[int, int] = {}
    k = 0
    for lid in levels:
        if lid == ref_id: continue
        idx_map[lid] = k; k += 1
    n_var, m = k, len(edges)

    u_idx = np.full(m, -1, dtype=np.int64)
    v_idx = np.full(m, -1, dtype=np.int64)
    y = np.zeros(m, dtype=np.float64)
    sigma0 = np.zeros(m, dtype=np.float64)
    is_ref_u = np.zeros(m, dtype=bool)
    is_ref_v = np.zeros(m, dtype=bool)
    tags: List[str] = []

    for t, (u, v, freq, unc, tag) in enumerate(edges):
        if u == ref_id: is_ref_u[t] = True
        else: u_idx[t] = idx_map[u]
        if v == ref_id: is_ref_v[t] = True
        else: v_idx[t] = idx_map[v]
        y[t] = freq; sigma0[t] = unc; tags.append(tag)

    deg_mask_u: List[List[int]] = [[] for _ in range(n_var)]
    deg_mask_v: List[List[int]] = [[] for _ in range(n_var)]
    for t in range(m):
        if u_idx[t] != -1: deg_mask_u[u_idx[t]].append(t)
        if v_idx[t] != -1: deg_mask_v[v_idx[t]].append(t)

    ref_incident_mask = (is_ref_u | is_ref_v)
    return Design(n_var, m, u_idx, v_idx, y, sigma0, is_ref_u, is_ref_v,
                  tags, deg_mask_u, deg_mask_v, ref_incident_mask)

# ---------- Linear algebra: matrix-free CG, residuals, RHS ----------

def residuals(E_red: np.ndarray, D: Design) -> np.ndarray:
    """
    Residual per transition: r_t = (E_u - E_v) - s_ij  with E_ref = 0.
    MARVEL-II defines Δ_ij = s_ij - (E_u - E_v) = -r_t, so Δ^2 == r^2.
    """
    m = D.m_eq
    r = np.empty(m, dtype=np.float64)
    Eu = np.zeros(m, dtype=np.float64)
    Ev = np.zeros(m, dtype=np.float64)
    m_u = D.u_idx != -1; m_v = D.v_idx != -1
    Eu[m_u] = E_red[D.u_idx[m_u]]
    Ev[m_v] = E_red[D.v_idx[m_v]]
    r[:] = (Eu - Ev) - D.y
    return r

def matvec_M(v: np.ndarray, w: np.ndarray, D: Design) -> np.ndarray:
    """Matrix-free product: M v = (A^T W A) v."""
    m = D.m_eq
    z = np.zeros(m, dtype=np.float64)
    m_u = D.u_idx != -1; m_v = D.v_idx != -1
    z[m_u] += v[D.u_idx[m_u]]
    z[m_v] -= v[D.v_idx[m_v]]
    z *= w
    out = np.zeros_like(v)
    for i in range(D.n_var):
        s = 0.0
        for t in D.deg_mask_u[i]: s += z[t]
        for t in D.deg_mask_v[i]: s -= z[t]
        out[i] = s
    return out

def build_rhs(w: np.ndarray, D: Design) -> np.ndarray:
    """Right-hand side b = A^T W y."""
    by = D.y * w
    b = np.zeros(D.n_var, dtype=np.float64)
    for t in range(D.m_eq):
        if D.u_idx[t] != -1: b[D.u_idx[t]] += by[t]
        if D.v_idx[t] != -1: b[D.v_idx[t]] -= by[t]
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

# ---------- Uncertainties: Hutchinson and MARVEL-II diagonal approx ----------

def diag_inv_hutchinson(matvec, n: int, n_probe: int = 64, tol: float = 1e-10, maxiter: int = 20000, seed: int = 1234):
    """Hutchinson estimator for diag(M^{-1}) with Rademacher z."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(n, dtype=np.float64)
    for _ in range(n_probe):
        z = rng.choice([-1.0, 1.0], size=n).astype(np.float64)
        x, _ = cg_solve(matvec, z, tol=tol, maxiter=maxiter)
        acc += z * x
    return acc / float(n_probe)

def approx_variance_diagonal(w: np.ndarray, D: Design) -> Tuple[np.ndarray, float]:
    """
    Fast diagonal approximation (MARVEL-II style):
      diag(M)_j = total weight of transitions incident to variable j,
      a_sum      = sum of weights of edges incident to the reference,
      Approx: (M^{-1})_{jj} ≈ 1/diag(M)_j + 1/a_sum.
    """
    diag = np.zeros(D.n_var, dtype=np.float64)
    if D.n_var > 0:
        m_u = D.u_idx != -1; m_v = D.v_idx != -1
        np.add.at(diag, D.u_idx[m_u], w[m_u])
        np.add.at(diag, D.v_idx[m_v], w[m_v])
    a_sum = float(w[D.ref_incident_mask].sum())
    eps = 1e-30
    var_diag = 1.0 / (diag + eps) + (0.0 if a_sum <= 0.0 else (1.0 / a_sum))
    return var_diag, a_sum

# ---------- Main pipeline ----------

def run(
    network_file: str,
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
):
    np.random.seed(seed)

    os.makedirs(outdir, exist_ok=True)
    edges, level_ids, tail_lines = read_network_edges(network_file)
    level_map = load_level_id_map(network_file)
    if not edges:
        raise SystemExit("Empty network.")

    # Resolve reference level id from quantum numbers
    try:
        ref_id = next(lid for lid, q in level_map.items() if q == ref_q)
    except StopIteration:
        raise SystemExit(f"Reference level {ref_q} not found in level map of {network_file}")

    # Keep only the component containing the reference
    edges, comp_levels = keep_ref_component(edges, ref_id)
    if not edges:
        raise SystemExit("Reference component is empty after filtering.")

    D = build_design(edges, comp_levels, ref_id)

    # Initial weights and solve
    w = 1.0 / np.maximum(D.sigma0**2, 1e-30)
    b = build_rhs(w, D)
    Mv = lambda v: matvec_M(v, w, D)

    x_red, _ = cg_solve(Mv, b, tol=cg_tol, maxiter=cg_maxiter)
    r = residuals(x_red, D)

    # Per MARVEL-II, dof = N_t - N_ℓ where N_ℓ counts the fixed reference
    dof = max(D.m_eq - (D.n_var + 1), 1)
    chi2 = float((w * r * r).sum() / dof)

    # --------- progress lines mimicking marvel1 style ----------
    print(f"unique TRs = {D.m_eq}", flush=True)
    print(f"levels = {D.n_var + 1}", flush=True)
    print(f"dof ≈ {dof}", flush=True)
    if verbose:
        print(f"[init] χ²_red = {chi2:.6f}", flush=True)

    best = dict(x=x_red.copy(), w=w.copy(), r=r.copy(), chi2=chi2, it=0)
    patience, stall = 3, 0

    # Robust reweighting loop (Watson-style)
    for it in range(1, max_iter + 1):
        eff_var = D.sigma0**2 + robust_a * (r * r)  # Δ^2 == r^2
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
            # Optional: if reweighting fractures the graph, rebuild the ref-component and restart this iteration
            new_edges = []
            for t, (u, v, freq, _, tag) in enumerate(edges):
                d_eff = math.sqrt(1.0 / w[t])  # effective sigma
                new_edges.append((u, v, freq, d_eff, tag))
            edges2, comp2 = keep_ref_component(new_edges, ref_id)
            if len(edges2) != len(edges):
                edges = edges2
                D = build_design(edges, comp2, ref_id)
                w = 1.0 / np.maximum(D.sigma0**2, 1e-30)
                b = build_rhs(w, D)
                Mv = lambda v: matvec_M(v, w, D)
                x_red, _ = cg_solve(Mv, b, tol=cg_tol, maxiter=cg_maxiter)
                r = residuals(x_red, D)
                dof = max(D.m_eq - (D.n_var + 1), 1)
                chi2 = float((w * r * r).sum() / dof)
                if verbose:
                    print(f"[rebuild] Nt={D.m_eq}, Nl={D.n_var+1}, dof={dof}, χ²_red={chi2:.6f}", flush=True)
                best = dict(x=x_red.copy(), w=w.copy(), r=r.copy(), chi2=chi2, it=it)
                stall = 0

    # Use the best iteration
    x_red, w, r, chi2 = best["x"], best["w"], best["r"], best["chi2"]

    # Uncertainty modes
    if unc_mode.lower() == "approx":
        var_diag, a_sum = approx_variance_diagonal(w, D)
    elif unc_mode.lower() == "hutch":
        Mv_final = lambda v: matvec_M(v, w, D)
        var_diag = diag_inv_hutchinson(Mv_final, D.n_var, n_probe=n_probe, tol=cg_tol, maxiter=cg_maxiter, seed=seed)
        a_sum = float("nan")
    else:
        raise SystemExit("unc_mode must be one of: approx, hutch")

    # Reconstruct full energies with E_ref = 0
    energies: Dict[int, float] = {ref_id: 0.0}
    back_map: Dict[int, int] = {}
    k = 0
    for lid in comp_levels:
        if lid == ref_id: continue
        back_map[lid] = k; k += 1
    for lid, j in back_map.items():
        energies[lid] = float(x_red[j])

    # e(1) 1-sigma (sd1), and 95% intervals e1_95, e2_95 (inflate by sqrt(chi2_red) if >1)
    sd1 = np.sqrt(np.maximum(var_diag, 0.0))
    e1_95 = float(t95) * sd1
    e2_95 = float(t95) * sd1 * math.sqrt(max(chi2, 1.0))

    # Degree stats (for CSV)
    deg = Counter()
    for u, v, *_ in edges:
        deg[u] += 1; deg[v] += 1

    # --- write energies CSV EXACTLY like marvel1.py (same header, order, sorting) ---
    base = os.path.splitext(os.path.basename(network_file))[0]
    label_prefix = (label + "_") if label else ""
    csv_out = os.path.join(outdir, f"{base}_{label_prefix}energies_marvel2.csv")

    rows = []
    for lid in comp_levels:
        q = " ".join(map(str, level_map.get(lid, ())))
        if lid == ref_id:
            rows.append([lid, q, deg[lid], 0.0, 0.0, 0.0, 0.0])
        else:
            j = back_map[lid]
            rows.append([lid, q, deg[lid], energies[lid], sd1[j], e1_95[j], e2_95[j]])

    rows.sort(key=lambda r: r[3])  # sort by energy_cm-1 ascending

    import csv
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["level_id","quantum","degree","energy_cm-1","unc_e1_sd","unc_e1_95","unc_e2_95"])
        wcsv.writerows(rows)

    # Write reweighted network (effective uncertainties from final weights)
    net_w_out = os.path.join(outdir, f"{base}_{label_prefix}network_reweighted.txt")
    with open(net_w_out, "w", encoding="utf-8") as f:
        for t, (u, v, freq, _d0, tag) in enumerate(edges):
            d_eff = math.sqrt(1.0 / w[t])
            f.write(f"{u} {v} {freq:.10f} {d_eff:.7f} {tag}\n")
        if tail_lines:
            for L in tail_lines:
                f.write(L + "\n")
        else:
            f.write("\n# ==== LEVEL ID MAP ====\n")
            for lid in sorted(level_map):
                q = " ".join(map(str, level_map[lid]))
                f.write(f"# {lid} {q}\n")

    # (optional) Export standardized residuals CSV for outlier analysis
    res_out = None
    if export_residuals:
        res_out = os.path.join(outdir, f"{base}_{label_prefix}residuals.csv")
        with open(res_out, "w", newline="", encoding="utf-8") as f:
            wcsv = csv.writer(f)
            wcsv.writerow([
                "u","v","tag",
                "obs_cm-1","model_cm-1","delta_cm-1",
                "sigma_eff_cm-1","sigma_nominal_cm-1",
                "z_standardized","is_ref_u","is_ref_v",
                "quantum_u","quantum_v"
            ])
            # z = delta / sigma_eff, where sigma_eff = sqrt(1/w) and delta = s_ij - (E_u - E_v) = -r
            for t, (u, v, freq, _unc, tag) in enumerate(edges):
                Eu = energies.get(u, 0.0)
                Ev = energies.get(v, 0.0)
                model = Eu - Ev
                delta = freq - model  # = -r[t]
                sigma_eff = math.sqrt(max(1.0 / w[t], 0.0))
                z = delta / sigma_eff if sigma_eff > 0 else float("inf")
                qu = " ".join(map(str, level_map.get(u, ())))
                qv = " ".join(map(str, level_map.get(v, ())))
                wcsv.writerow([
                    u, v, tag,
                    f"{freq:.10f}", f"{model:.10f}", f"{delta:.10f}",
                    f"{sigma_eff:.7f}", f"{D.sigma0[t]:.7f}",
                    f"{z:.5f}", int(u == ref_id), int(v == ref_id),
                    qu, qv
                ])
        # Re-open, sort by |z| descending (largest outliers first)
        import csv as _csv
        with open(res_out, "r", encoding="utf-8") as f:
            rows_res = list(_csv.reader(f))
        header, body = rows_res[0], rows_res[1:]
        body.sort(key=lambda r: abs(float(r[8])) if r[8] not in ("inf","nan","") else float("inf"), reverse=True)
        with open(res_out, "w", newline="", encoding="utf-8") as f:
            wcsv = _csv.writer(f); wcsv.writerow(header); wcsv.writerows(body)

    # --------- final summary (marvel1-like tokens) ----------
    print("---- MARVEL-2 run summary ----")
    print(f"final χ²_red = {chi2:.6f}")
    if unc_mode.lower() == "approx":
        print("uncertainty mode = approx (1/diag + 1/a_sum)")
    else:
        print(f"uncertainty mode = hutch (n_probe={n_probe})")
    e1_med = float(np.median(e1_95)) if e1_95.size else 0.0
    e2_med = float(np.median(e2_95)) if e2_95.size else 0.0
    print(f"uncertainty stats (cm^-1): median e1_95 = {e1_med:.3e}, median e2_95 = {e2_med:.3e}")
    print(f"✓ energies -> {csv_out}")
    print(f"✓ reweighted network -> {net_w_out}")
    if export_residuals and res_out:
        print(f"✓ residuals (sorted by |z|) -> {res_out}")
    print("--------------------------------")

def main():
    ap = argparse.ArgumentParser(description="MARVEL-2 (matrix-free CG + robust reweighting + fast variance)")
    ap.add_argument("--network", required=True, help="network file (u v ν σ tag + level map)")
    ap.add_argument("--ref", default="0 0 0 0 0 1 e",
                    help="reference level quantum numbers 'J v1 v2 l2 v3 r p' (string)")
    ap.add_argument("--outdir", default="/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel2",
                    help="output directory")
    ap.add_argument("--a", type=float, default=0.01, help="robust weight parameter a (Watson)")
    ap.add_argument("--max_iter", type=int, default=20, help="max robust iterations")
    ap.add_argument("--tol", type=float, default=1e-3, help="|chi2_red-1| stop tolerance")
    ap.add_argument("--t95", type=float, default=1.96, help="t for ~95% CI in e(1), e(2)")
    ap.add_argument("--label", default="", help="optional label appended in output filenames")
    ap.add_argument("--unc_mode", choices=["approx","hutch"], default="approx", help="uncertainty mode")
    ap.add_argument("--n_probe", type=int, default=64, help="Hutchinson probes if unc_mode=hutch")
    ap.add_argument("--recheck-component-each-iter", action="store_true", help="optionally re-DFS per iter")
    ap.add_argument("--cg_tol", type=float, default=1e-10, help="CG tolerance")
    ap.add_argument("--cg_maxiter", type=int, default=20000, help="CG max iterations")
    ap.add_argument("--seed", type=int, default=1234, help="random seed (Hutchinson)")
    ap.add_argument("--export_residuals", action="store_true",
                    help="export standardized residuals CSV (sorted by |z|)")
    ap.add_argument("--verbose", action="store_true", help="print χ²_red progress each iteration")
    args = ap.parse_args()

    ref_q = tuple(int(x) if i < 6 else x for i, x in enumerate(args.ref.split()))
    run(network_file=args.network, outdir=args.outdir, ref_q=ref_q,
        robust_a=args.a, tol=args.tol, max_iter=args.max_iter, t95=args.t95,
        unc_mode=args.unc_mode, n_probe=args.n_probe,
        recheck_component_each_iter=args.recheck_component_each_iter,
        cg_tol=args.cg_tol, cg_maxiter=args.cg_maxiter, seed=args.seed,
        label=args.label, export_residuals=args.export_residuals, verbose=args.verbose)

if __name__ == "__main__":
    main()
