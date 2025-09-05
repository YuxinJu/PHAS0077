# -*- coding: utf-8 -*-
"""
Strict MARVEL-1 (per JMS 2007): weighted LS + Watson robust reweighting only.
No autoscale, no zcut, no sigma floors, no duplicate penalties.

Implements Eqs. (2)-(5), (7), (10), (11) from the paper.

Input  : a 'network' file produced by preprocessing, with lines
         u v freq_cm-1 unc_cm-1 tag
         and a trailing '# ==== LEVEL ID MAP ====' section.
Output : (1) energies CSV with e(1) and e(2) uncertainties
         (2) a reweighted network (updated per-line effective uncertainty)
         (3) a small run report printed to stdout

Refs   : MARVEL original paper (J. Mol. Spectrosc. 245 (2007) 115–125)
"""

import os, argparse, math
import numpy as np
from collections import defaultdict, Counter
from scipy.sparse import lil_matrix, diags
from scipy.sparse.linalg import cg, LinearOperator

# ---------- I/O helpers ----------

def load_level_id_map(network_file):
    """Parse '# ==== LEVEL ID MAP ====' block -> {level_id: (J v1 v2 l2 v3 r p)}"""
    level_map, reading = {}, False
    with open(network_file, encoding="utf-8") as f:
        for L in f:
            if L.startswith("# ==== LEVEL ID MAP"):
                reading = True
                continue
            if reading and L.startswith("#"):
                parts = L.strip("# \n").split()
                lid = int(parts[0])
                q = tuple(int(x) if i < 6 else x for i, x in enumerate(parts[1:8]))
                level_map[lid] = q
    return level_map

def read_network_edges(network_file):
    """
    Read edges (ignore comment/blank):
    returns edges=[(u,v,freq,unc,tag)], level_ids=list
    """
    edges, level_ids = [], set()
    with open(network_file, encoding="utf-8") as f:
        for L in f:
            if not L.strip() or L.startswith("#"):
                continue
            toks = L.split()
            if len(toks) < 5:
                continue
            u, v = int(toks[0]), int(toks[1])
            freq, unc, tag = float(toks[2]), float(toks[3]), toks[4]
            edges.append((u, v, freq, unc, tag))
            level_ids.update((u, v))
    return edges, sorted(level_ids)

# ---------- core MARVEL-1 ----------

def build_design(edges, level_ids, ref_id):
    """
    Build A (incidence, Eq. (3)), b, sigma0 (di),
    removing the reference level column (so X_ref = 0 by construction).
    """
    idx = {lid: i for i, lid in enumerate(level_ids)}
    ref_i = idx[ref_id]

    m, n = len(edges), len(level_ids)
    A = lil_matrix((m, n), dtype=float)
    b = np.zeros(m, dtype=float)
    sigma0 = np.zeros(m, dtype=float)

    for i, (u, v, f, d, _tag) in enumerate(edges):
        A[i, idx[u]] = +1.0
        A[i, idx[v]] = -1.0
        b[i] = f
        sigma0[i] = d

    # strict: use σ from file as-is; check positivity
    if np.any(sigma0 <= 0):
        n_bad = int(np.sum(sigma0 <= 0))
        raise SystemExit(f"Found {n_bad} transitions with non-positive uncertainty. Strict MARVEL-1 requires σ>0 for all lines.")

    mask_cols = [j for j in range(n) if j != ref_i]
    A_r = A[:, mask_cols]
    return A_r.tocsr(), b, sigma0, mask_cols, idx


def solve_normal_eq(A_r, b, w, atol=1e-12, maxiter=2000):
    """
    Solve (A^T W A) x = A^T W b via CG with Jacobi preconditioner.
    (Paper Eq. (4), but we implement the SPD normal equations.)
    """
    Wsqrt = np.sqrt(w)
    Aw = A_r.multiply(Wsqrt[:, None])            # √W · A
    rhs = Aw.T @ (Wsqrt * b)                     # A^T W b
    M = Aw.T @ Aw                                # A^T W A  (SPD)

    # Jacobi preconditioner
    diagM = M.diagonal().copy()
    diagM[diagM < 1e-18] = 1e-18
    Minv = diags(1.0 / diagM)

    Aop = LinearOperator(M.shape, matvec=M.dot)
    Mpre = LinearOperator(M.shape, matvec=lambda v: Minv @ v)

    x_r, info = cg(Aop, rhs, M=Mpre, atol=atol, maxiter=maxiter)
    if info != 0:
        print(f"⚠️ CG returned info={info} (0 OK, >0 no. of iter)")
    # return M for covariance later
    return x_r, M


def robust_reweight_marvel1(A_r, b, sigma0, max_iter=50, a=1.0/3.0, tol=1e-3):
    """
    Watson robust weighting (Eq. 10) with best-of χ²_red selection (Eq. 11).
    We return the iterate whose χ²_red is closest to 1, not necessarily the last.
    """
    # initial weights and solve
    w = 1.0 / (sigma0**2)
    x_r, M = solve_normal_eq(A_r, b, w)
    resid = b - A_r @ x_r

    dof = max(len(b) - A_r.shape[1], 1)   # Nt - (n-1)
    chi2 = float(np.sum(w * resid**2) / dof)
    print(f"init χ²_red = {chi2:.6f}")

    # keep the best-so-far (closest to 1)
    best = dict(it=0, x=x_r.copy(), resid=resid.copy(), w=w.copy(), M=M, chi2=chi2)

    for it in range(1, max_iter + 1):
        # Watson weight update
        w = 1.0 / (sigma0**2 + a * resid**2)
        x_r, M = solve_normal_eq(A_r, b, w)
        resid = b - A_r @ x_r
        chi2 = float(np.sum(w * resid**2) / dof)
        print(f"iter {it:02d}: χ²_red = {chi2:.6f}")

        # best-of selection
        if abs(chi2 - 1.0) < abs(best["chi2"] - 1.0):
            best.update(it=it, x=x_r.copy(), resid=resid.copy(), w=w.copy(), M=M, chi2=chi2)

        if abs(chi2 - 1.0) < tol:
            break

    if best["it"] != it:
        print(f"best-of: iter {best['it']:02d} with χ²_red = {best['chi2']:.6f}")

    return best["x"], best["resid"], best["w"], best["M"], best["chi2"]


# --- uncertainty estimates e(1), e(2) ---

def diag_inv_hutchinson(M, n_probe=64, seed=0):
    """
    Hutchinson estimator for diag(M^{-1}).
    E[(M^{-1} z) ⊙ z] = diag(M^{-1}), for z with Rademacher ±1.
    """
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    acc = np.zeros(n)

    Aop = LinearOperator(M.shape, matvec=M.dot)
    diagM = M.diagonal().copy()
    diagM[diagM < 1e-18] = 1e-18
    Minv = diags(1.0 / diagM)
    Mpre = LinearOperator(M.shape, matvec=lambda v: Minv @ v)

    for _ in range(n_probe):
        z = rng.choice([-1.0, 1.0], size=n)
        y, info = cg(Aop, z, M=Mpre, atol=1e-10, maxiter=2000)
        if info != 0:
            y = Minv @ z
        acc += y * z
    return acc / n_probe


def compute_uncertainties(M, resid, w, t95=2.0):
    """
    e(1): t * sqrt( (A^T W A)^{-1}_{jj} )  [Eq. (5) with 95% CI via t]
    e(2): t * sqrt( (A^T W A)^{-1}_{jj} * sum_i g_i Δ_i^2 / (Nt - Nl) )  [Eq. (7)]
    """
    dof = max(resid.size - M.shape[0], 1)  # Nt - (n-1)
    scale = float(np.sum(w * resid**2) / dof)

    inv_diag = diag_inv_hutchinson(M, n_probe=64, seed=0)
    sd1 = np.sqrt(np.maximum(inv_diag, 0.0))
    e1_95 = t95 * sd1
    e2_95 = t95 * sd1 * math.sqrt(max(scale, 0.0))
    return e1_95, e2_95, sd1

# ---------- CLI pipeline ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", required=True, help="network file (u v ν σ tag + level map)")
    ap.add_argument("--ref", default="0 0 0 0 0 1 e",
                    help="reference level quantum numbers 'J v1 v2 l2 v3 r p' (string, default CO2 ground e)")
    ap.add_argument("--outdir", default="output/marvel1_strict", help="where to write outputs")
    ap.add_argument("--a", type=float, default=1.0/3.0, help="Watson robust parameter a (Eq. 10, default 1/3)")
    ap.add_argument("--max_iter", type=int, default=50, help="max robust iterations (default 50)")
    ap.add_argument("--tol", type=float, default=1e-3, help="|χ²_red-1| stop tolerance (Eq. 11)")
    ap.add_argument("--t95", type=float, default=2.0, help="t for ≈95% CI in e(1), e(2)")
    ap.add_argument("--label", default="strict", help="optional label to splice into output filenames")

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    edges, level_ids = read_network_edges(args.network)
    level_map = load_level_id_map(args.network)

    # pick reference by quantum labels
    ref_q = tuple(int(x) if i < 6 else x for i, x in enumerate(args.ref.split()))
    try:
        ref_id = next(lid for lid, q in level_map.items() if q == ref_q)
    except StopIteration:
        raise SystemExit(f"Reference level {ref_q} not found in level map of {args.network}")

    print(f"Levels: {len(level_ids)}, Transitions (unique lines): {len(edges)}")
    print(f"Reference level id = {ref_id}, q = {level_map[ref_id]}")

    # Build design (strict)
    A_r, b, sigma0, keep_cols, idx = build_design(edges, level_ids, ref_id)

    # Robust reweighting (Watson) — strict
    x_r, resid, w, M, chi2 = robust_reweight_marvel1(
        A_r, b, sigma0, max_iter=args.max_iter, a=args.a, tol=args.tol
    )

    # Compose full x with reference fixed to 0
    n = len(level_ids)
    ref_i = idx[ref_id]
    x_full = np.zeros(n)
    for col in range(n):
        if col == ref_i:
            x_full[col] = 0.0
        else:
            j = col - 1 if col > ref_i else col
            x_full[col] = x_r[j]

    # Uncertainties e(1), e(2)
    e1_95, e2_95, sd1 = compute_uncertainties(M, resid, w, t95=args.t95)

    def insert_ref(arr):
        out = np.zeros(n)
        for col in range(n):
            if col == ref_i:
                out[col] = 0.0
            else:
                j = col - 1 if col > ref_i else col
                out[col] = arr[j]
        return out

    e1_all = insert_ref(e1_95)
    e2_all = insert_ref(e2_95)
    sd1_all = insert_ref(sd1)

    # ---------- write outputs ----------
    base = os.path.splitext(os.path.basename(args.network))[0]
    label = (args.label + "_") if args.label else ""
    csv_out = os.path.join(args.outdir, f"{base}_{label}energies_marvel1.csv")
    net_w_out = os.path.join(args.outdir, f"{base}_{label}network_reweighted.txt")

    import pandas as pd
    labels = [" ".join(map(str, level_map[lid])) for lid in level_ids]
    df = pd.DataFrame({
        "level_id": level_ids,
        "quantum": labels,
        "energy_cm-1": x_full,
        "unc_e1_sd": sd1_all,
        "unc_e1_95": e1_all,
        "unc_e2_95": e2_all
    })
    df = df.sort_values(["energy_cm-1", "level_id"], ascending=[True, True], kind="mergesort").reset_index(drop=True)
    df.to_csv(csv_out, index=False)
    print(f"✅ energies -> {csv_out}")

    # reweighted network with effective per-line uncertainty d_eff = (1/gi)^0.5
    d_eff = np.sqrt(1.0 / w)
    with open(net_w_out, "w", encoding="utf-8") as f:
        for i, (u, v, freq, _d_orig, tag) in enumerate(edges):
            f.write(f"{u} {v} {freq:.10f} {d_eff[i]:.7f} {tag}\n")
        f.write("\n# ==== LEVEL ID MAP ====\n")
        for lid in sorted(level_map):
            q = " ".join(map(str, level_map[lid]))
            f.write(f"# {lid} {q}\n")
    print(f"✅ reweighted network -> {net_w_out}")

    # run summary
    dof = max(len(b) - A_r.shape[1], 1)
    print("\n---- MARVEL-1 (strict) run summary ----")
    print(f"unique TRs = {len(edges)}, levels = {len(level_ids)}, dof = {dof}")
    print(f"final χ²_red = {chi2:.6f} (target ≈ 1 per Eq. (11))")
    print(f"uncertainty stats (cm^-1): e1_95 median={np.median(e1_all):.3e}, e2_95 median={np.median(e2_all):.3e}")
    print("Reference energy fixed to 0 by construction.")
    print("----------------------------------------")

if __name__ == "__main__":
    main()
