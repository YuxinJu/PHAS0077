#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MARVEL Integrated Pipeline (H2O) — para/ortho split + incremental test + beat-frequency
(Updated: uncertainty = sqrt(diag((A^T W A)^-1)); optional robust reweighting)
"""

from __future__ import annotations
import argparse, os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np, pandas as pd
from collections import defaultdict
import networkx as nx
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr, cg, svds

# ----------------------
# Types & utils
# ----------------------
QNums = Tuple[int, int, int, int, int, int]

def parse_qnums(parts: List[str], start: int) -> QNums:
    return tuple(int(parts[i]) for i in range(start, start + 6))

def parse_transition_line(line: str) -> Optional[Tuple[float, float, QNums, QNums]]:
    """Return (freq, unc, up_q, lo_q) or None if not a valid 14-token line."""
    if not line.strip() or line.lstrip().startswith("#"):
        return None
    parts = line.split()
    if len(parts) < 14:
        return None
    freq = float(parts[0]); unc = float(parts[1])
    up = parse_qnums(parts, 2); lo = parse_qnums(parts, 8)
    return freq, unc, up, lo

def qkey(q: QNums) -> str:
    return " ".join(map(str, q))

# ----------------------
# 000s / isomer labeling
# ----------------------
def is_valid_transition(freq: float, unc: float, up: QNums, lo: QNums) -> bool:
    """Basic sanity: positive freq/unc and non-negative quantum numbers."""
    if not (freq > 0.0 and unc > 0.0):
        return False
    for q in (up, lo):
        if any(int(x) < 0 for x in q):
            return False
    return True

def _isomer_from_parity(q: QNums) -> str:
    # H2O: ortho if Ka+Kc is odd; para if even
    Ka, Kc = q[4], q[5]
    return "ortho" if (Ka + Kc) % 2 == 1 else "para"

def load_isomer_map(zeros_path: str) -> Dict[QNums, str]:
    mapping: Dict[QNums, str] = {}
    if zeros_path is None or not os.path.exists(zeros_path):
        return mapping
    with open(zeros_path, "r", encoding="utf-8") as f:
        for L in f:
            Ls = L.strip()
            if not Ls or Ls.startswith("#"):
                continue
            parts = Ls.split()
            if len(parts) < 6:
                continue
            q = tuple(int(x) for x in parts[:6])
            label = None
            if len(parts) >= 7:
                tag = parts[6].lower()
                if tag in ("para","p"): label = "para"
                elif tag in ("ortho","o"): label = "ortho"
            mapping[q] = label if label is not None else _isomer_from_parity(q)
    return mapping

def classify_level(q: QNums, iso_map: Dict[QNums, str]) -> str:
    return iso_map.get(q, _isomer_from_parity(q))

def filter_transitions_by_isomer(inp: str, out_para: str, out_ortho: str, zeros_path: Optional[str]) -> Tuple[int,int]:
    """Split transitions into para & ortho by *both endpoints'* isomer; drop cross-isomer lines."""
    iso_map = load_isomer_map(zeros_path) if zeros_path else {}
    n_para = n_ortho = 0
    with open(inp, "r", encoding="utf-8") as fin, \
         open(out_para, "w", encoding="utf-8") as fpara, \
         open(out_ortho, "w", encoding="utf-8") as fortho:
        for L in fin:
            parsed = parse_transition_line(L)
            if parsed is None:
                continue
            freq, unc, up, lo = parsed
            if not is_valid_transition(freq, unc, up, lo):
                continue
            iso_u = classify_level(up, iso_map)
            iso_l = classify_level(lo, iso_map)
            if iso_u != iso_l:  # forbid cross-isomer
                continue
            (fpara if iso_u == "para" else fortho).write(L)
            if iso_u == "para": n_para += 1
            else: n_ortho += 1
    return n_para, n_ortho

# ----------------------
# Dedup + connected component + network
# ----------------------
def dedup_by_weight(inp: str, out_dedup: str) -> int:
    """Weighted-average dedup for identical (upper,lower)."""
    groups: Dict[Tuple[QNums, QNums], List[Tuple[float, float]]] = defaultdict(list)
    with open(inp, "r", encoding="utf-8") as fin:
        for L in fin:
            parsed = parse_transition_line(L)
            if parsed is None: continue
            f, s, up, lo = parsed
            if not is_valid_transition(f, s, up, lo): continue
            groups[(up, lo)].append((f, s))
    with open(out_dedup, "w", encoding="utf-8") as fout:
        for (up, lo), vals in groups.items():
            freqs = np.array([v[0] for v in vals], dtype=float)
            uncs  = np.array([v[1] for v in vals], dtype=float)
            mask = (uncs > 0.0) & np.isfinite(uncs) & np.isfinite(freqs)
            freqs = freqs[mask]; uncs = uncs[mask]
            if freqs.size == 0: continue
            w = 1.0 / (uncs**2)
            W = float(np.sum(w))
            if not np.isfinite(W) or W <= 0.0: continue
            f_bar   = float(np.sum(w * freqs) / W)
            unc_bar = float(np.sqrt(1.0 / W))
            if not (f_bar > 0.0 and unc_bar > 0.0): continue
            fout.write(f"{f_bar:.12f} {unc_bar:.12e} "
                       + " ".join(map(str,up)) + " " + " ".join(map(str,lo)) + "\n")
    return len(groups)

def prune_to_largest_cc(inp_dedup: str, out_pruned: str) -> int:
    G = nx.Graph()
    with open(inp_dedup, "r", encoding="utf-8") as fin:
        for L in fin:
            parsed = parse_transition_line(L)
            if parsed is None: continue
            _, _, up, lo = parsed
            G.add_edge(tuple(up), tuple(lo), raw=L)
    if G.number_of_edges() == 0:
        open(out_pruned, "w").close()
        return 0
    largest_cc = max(nx.connected_components(G), key=len)
    m = 0
    with open(out_pruned, "w", encoding="utf-8") as fout:
        for u, v, data in G.edges(data=True):
            if u in largest_cc and v in largest_cc:
                fout.write(data["raw"]); m += 1
    return m

def assign_level_ids(inp_pruned: str, out_network: str) -> Tuple[str, Dict[int, QNums], List[Tuple[int,int,float,float]]]:
    level_id_map: Dict[QNums, int] = {}
    edges: List[Tuple[int,int,float,float]] = []
    next_id = 0
    with open(inp_pruned, "r", encoding="utf-8") as fin:
        for L in fin:
            parsed = parse_transition_line(L)
            if parsed is None: continue
            f, s, up, lo = parsed
            for st in (up, lo):
                if st not in level_id_map:
                    level_id_map[st] = next_id; next_id += 1
            u, v = level_id_map[up], level_id_map[lo]
            edges.append((u, v, f, s))
    inv_map: Dict[int, QNums] = {v: k for k, v in level_id_map.items()}
    with open(out_network, "w", encoding="utf-8") as fout:
        for u, v, f, s in edges:
            fout.write(f"{u} {v} {f:.12f} {s:.12e}\n")
        fout.write("\n# ==== LEVEL ID MAP ====\n")
        for lid in sorted(inv_map):
            q = " ".join(map(str, inv_map[lid]))
            fout.write(f"# {lid} {q}\n")
    return out_network, inv_map, edges

def load_level_id_map(network_file: str) -> Dict[int, QNums]:
    level_map: Dict[int, QNums] = {}
    reading = False
    with open(network_file, "r", encoding="utf-8") as f:
        for L in f:
            if L.startswith("# ==== LEVEL ID MAP"):
                reading = True; continue
            if reading and L.startswith("#"):
                parts = L.strip("# \n").split()
                lid = int(parts[0])
                q   = tuple(map(int, parts[1:7]))
                level_map[lid] = q
    return level_map

# ----------------------
# Solvers (baseline & beat)
# ----------------------
@dataclass
class SolveResult:
    csv_path: str
    n_levels: int
    n_edges: int

def _solve_least_squares(edges: List[Tuple[int,int,float,float]], level_map: Dict[int,QNums],
                         out_csv: str, ref_qnums: QNums = (0,0,0,0,0,0),
                         extra_rows: Optional[List[Tuple[List[Tuple[int,int,int]], float, float]]] = None,
                         robust_a: Optional[float] = None, robust_max_iter: int = 20,
                         robust_tol: float = 1e-6, robust_patience: int = 3) -> SolveResult:
    """
    Solve Ax=b with weights 1/sigma^2. Extra_rows encodes extra linear equations:
      each row: ([ (lid, coeff), ... ], rhs_value, sigma)
    For standard transitions: +1*u -1*v = freq
    For a beat (u1-v1) vs (u2-v2): +1*u1 -1*v1 -1*u2 +1*v2 = beat_freq
    """
    # collect ids
    level_ids = sorted(set([u for (u,_,_,_) in edges] + [v for (_,v,_,_) in edges]))
    idx = {lid: i for i, lid in enumerate(level_ids)}
    m = len(edges) + (len(extra_rows) if extra_rows else 0)
    n = len(level_ids)

    A = lil_matrix((m, n), dtype=float)
    b = np.zeros(m, dtype=float)
    sigma = np.zeros(m, dtype=float)

    # standard rows
    for i, (u, v, f, s) in enumerate(edges):
        A[i, idx[u]] =  1.0
        A[i, idx[v]] = -1.0
        b[i] = f
        sigma[i] = s

    # extra rows
    if extra_rows:
        off = len(edges)
        for j, (terms, rhs, s) in enumerate(extra_rows):
            i = off + j
            for (lid, coeff, _) in [(t[0], t[1], 0) for t in terms]:
                A[i, idx[lid]] += float(coeff)
            b[i] = rhs
            sigma[i] = s

    # clamp tiny/invalid sigmas
    pos = sigma[np.isfinite(sigma) & (sigma > 0)]
    eps = max(1e-12, 1e-6 * float(np.median(pos))) if pos.size else 1e-9
    n_bad = int(np.sum(~np.isfinite(sigma) | (sigma <= 0)))
    if n_bad:
        print(f"[warn] {n_bad} zero/invalid sigmas -> clamped to {eps:.3e}")
    sigma = np.where(~np.isfinite(sigma) | (sigma <= eps), eps, sigma)

    # reference level
    ref_id = None
    for lid, q in level_map.items():
        if q == ref_qnums:
            ref_id = lid; break
    if ref_id is None:
        raise ValueError("Reference level not found in level map.")
    ref_pos = idx[ref_id]

    mask = [j for j in range(n) if j != ref_pos]

    # IRLS loop (optional)
    d = sigma.copy()
    sigma_eff = sigma.copy()
    best_score = None
    best_x_full = None
    best_sigma_eff = None
    patience_left = robust_patience

    def _solve_given_sigma(s_eff: np.ndarray):
        w = 1.0 / (s_eff**2)
        W_sqrt = np.sqrt(w)
        Aw = A[:, mask].multiply(W_sqrt[:, None])
        bw = W_sqrt * b
        try:
            _, s_max, _ = svds(Aw, k=1, which="LM")
            _, s_min, _ = svds(Aw, k=1, which="SM")
            cond = float(s_max[0]) / float(s_min[0])
            print(f"[info] cond(Aw) ≈ {cond:.2e}")
        except Exception as e:
            print(f"[warn] cond(Aw) skipped: {e}")
        res = lsqr(Aw.tocsr(), bw)
        x_r = res[0]
        x_full = np.insert(x_r, ref_pos, 0.0)
        r = (A @ x_full) - b
        dof = max(1, A.shape[0] - len(mask))
        chi2_red = float(np.sum((r**2) / (s_eff**2)) / dof)
        return x_full, r, chi2_red

    if robust_a is not None and robust_a > 0.0:
        print(f"[robust] IRLS enabled: a={robust_a}, max_iter={robust_max_iter}")
        for it in range(robust_max_iter):
            x_full_loc, r, chi2_red = _solve_given_sigma(sigma_eff)
            score = abs(chi2_red - 1.0)
            if (best_score is None) or (score < best_score):
                best_score = score
                best_x_full = x_full_loc.copy()
                best_sigma_eff = sigma_eff.copy()
                patience_left = robust_patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    print("[robust] early stop by patience"); break
            sigma_eff_new = np.sqrt(d**2 + robust_a * (r**2))
            delta = float(np.linalg.norm(sigma_eff_new - sigma_eff) /
                          (np.linalg.norm(sigma_eff) + 1e-12))
            sigma_eff = sigma_eff_new
            print(f"[robust] iter {it+1}: chi2_red={chi2_red:.4f}, Δσ_rel={delta:.3e}")
            if delta < robust_tol:
                print("[robust] converged by tol"); break
        if best_x_full is not None:
            x_full = best_x_full
            sigma_eff_final = best_sigma_eff
        else:
            x_full, r, chi2_red = _solve_given_sigma(sigma_eff)
            sigma_eff_final = sigma_eff
    else:
        x_full, r, chi2_red = _solve_given_sigma(sigma_eff)
        sigma_eff_final = sigma_eff

    # uncertainties from covariance diag with final weights
    w_cov = 1.0 / (sigma_eff_final**2)
    Wsqrt_cov = np.sqrt(w_cov)
    Aw_cov = A[:, mask].multiply(Wsqrt_cov[:, None])
    AtWA = (Aw_cov.T @ Aw_cov)
    diag = np.zeros(AtWA.shape[0], dtype=float)
    for i in range(AtWA.shape[0]):
        e = np.zeros(AtWA.shape[0], dtype=float); e[i] = 1.0
        xi, _ = cg(AtWA, e, maxiter=2000)
        diag[i] = xi[i]
    Sigma_full = np.insert(diag, ref_pos, 0.0)
    uncertainty_cm1 = np.sqrt(Sigma_full)

    # output CSV
    labels = [" ".join(map(str, level_map[lid])) for lid in level_ids]
    df = pd.DataFrame({
        "level_id": level_ids,
        "vt v1 v2 J Ka Kc": labels,
        "energy_cm-1": x_full,
        "energy_MHz":  x_full * 29979.2458,
        "uncertainty_cm-1": uncertainty_cm1
    })
    df["__sort"] = [level_map[lid] for lid in level_ids]
    df = df.sort_values("__sort").drop(columns="__sort")
    df.to_csv(out_csv, index=False)
    return SolveResult(csv_path=out_csv, n_levels=len(level_ids), n_edges=len(edges))

def solve_baseline(network_file: str, out_csv: str, ref_qnums: QNums=(0,0,0,0,0,0),
                   robust_a: Optional[float]=None, robust_max_iter: int=20,
                   robust_tol: float=1e-6, robust_patience: int=3) -> SolveResult:
    level_map = load_level_id_map(network_file)
    edges: List[Tuple[int,int,float,float]] = []
    with open(network_file, "r", encoding="utf-8") as f:
        for L in f:
            if not L.strip() or L.startswith("#"): continue
            u, v, f, s = L.split()
            edges.append((int(u), int(v), float(f), float(s)))
    return _solve_least_squares(edges, level_map, out_csv, ref_qnums=ref_qnums,
                                robust_a=robust_a, robust_max_iter=robust_max_iter,
                                robust_tol=robust_tol, robust_patience=robust_patience)

def solve_with_beats(network_file: str, out_csv: str, beat_pairs: Optional[List[Tuple[int,int]]] = None,
                     ref_qnums: QNums=(0,0,0,0,0,0), robust_a: Optional[float]=None,
                     robust_max_iter: int=20, robust_tol: float=1e-6, robust_patience: int=3) -> SolveResult:
    level_map = load_level_id_map(network_file)
    edges: List[Tuple[int,int,float,float]] = []
    with open(network_file, "r", encoding="utf-8") as f:
        for L in f:
            if not L.strip() or L.startswith("#"): continue
            u, v, f, s = L.split()
            edges.append((int(u), int(v), float(f), float(s)))

    extra_rows: List[Tuple[List[Tuple[int,int,int]], float, float]] = []
    if beat_pairs:
        for (i, j) in beat_pairs:
            if not (0 <= i < len(edges) and 0 <= j < len(edges)):
                raise IndexError(f"Beat pair index out of range: ({i},{j})")
            u1, v1, f1, s1 = edges[i]
            u2, v2, f2, s2 = edges[j]
            rhs = f1 - f2
            sig = float((s1**2 + s2**2) ** 0.5)  # combined uncertainty
            terms = [(u1, +1, 0), (v1, -1, 0), (u2, -1, 0), (v2, +1, 0)]
            extra_rows.append((terms, rhs, sig))

    return _solve_least_squares(edges, level_map, out_csv, ref_qnums=ref_qnums, extra_rows=extra_rows,
                                robust_a=robust_a, robust_max_iter=robust_max_iter,
                                robust_tol=robust_tol, robust_patience=robust_patience)

# ----------------------
# Pipeline steps
# ----------------------
def build_network_from_transitions(transitions_path: str, work_dir: str) -> Tuple[str, Dict[int,QNums], List[Tuple[int,int,float,float]]]:
    os.makedirs(work_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(transitions_path))[0]
    dedup_path   = os.path.join(work_dir, f"{base}_dedup.txt")
    pruned_path  = os.path.join(work_dir, f"{base}_dedup_pruned.txt")
    network_path = os.path.join(work_dir, f"{base}_dedup_pruned_network.txt")

    n_groups = dedup_by_weight(transitions_path, dedup_path)
    print(f"[dedup] wrote {dedup_path} ({n_groups} groups)")
    m_edges = prune_to_largest_cc(dedup_path, pruned_path)
    print(f"[prune] wrote {pruned_path} (kept {m_edges} edges in largest CC)")
    net, level_map, edges = assign_level_ids(pruned_path, network_path)
    print(f"[network] {len(level_map)} levels, {len(edges)} edges -> {network_path}")

    # edges index for beat selection
    edges_csv = os.path.join(work_dir, "edges_index.csv")
    rows = []
    for idx, (u, v, f, s) in enumerate(edges):
        rows.append({
            "idx": idx, "u": u, "v": v, "freq": f, "unc": s,
            "u_q": " ".join(map(str, level_map[u])),
            "v_q": " ".join(map(str, level_map[v]))
        })
    pd.DataFrame(rows).to_csv(edges_csv, index=False)
    print(f"[network] edges index saved: {edges_csv}")
    return net, level_map, edges

def load_marvel_baseline(marvel_full_txt: str) -> pd.DataFrame:
    rows = []
    with open(marvel_full_txt, "r", encoding="utf-8") as f:
        for L in f:
            parts = L.split()
            if len(parts) < 8:
                continue
            vt, v1, v2, J, Ka, Kc = map(int, parts[:6])
            energy_m = float(parts[6])
            unc_m    = float(parts[7])
            rows.append({"vt":vt,"v1":v1,"v2":v2,"J":J,"Ka":Ka,"Kc":Kc,"energy_m":energy_m,"uncertainty_m":unc_m})
    return pd.DataFrame(rows)

def merge_with_baseline(local_csv: str, marvel_df: pd.DataFrame) -> pd.DataFrame:
    local = pd.read_csv(local_csv)
    qcols = ["vt","v1","v2","J","Ka","Kc"]
    loc_q = local["vt v1 v2 J Ka Kc"].str.split(expand=True).astype(int)
    loc_q.columns = qcols
    local = pd.concat([local, loc_q], axis=1)
    df = pd.merge(local, marvel_df, on=qcols, how="inner")
    df["ΔE"] = (df["energy_cm-1"] - df["energy_m"]).abs()
    df["ok_std"] = df["ΔE"] <= df["uncertainty_m"]
    return df

def compare_base_vs_beat(base_csv: str, beat_csv: str, out_csv: str) -> pd.DataFrame:
    key = "vt v1 v2 J Ka Kc"
    a = pd.read_csv(base_csv)[[key, "uncertainty_cm-1"]].rename(columns={"uncertainty_cm-1":"σ_base"})
    b = pd.read_csv(beat_csv)[[key, "uncertainty_cm-1"]].rename(columns={"uncertainty_cm-1":"σ_beat"})
    df = pd.merge(a, b, on=key, how="inner")
    df["Δσ"] = df["σ_beat"] - df["σ_base"]
    df["rel%"] = 100.0 * df["Δσ"] / df["σ_base"].replace(0, np.nan)
    df = df.sort_values("Δσ")
    df.to_csv(out_csv, index=False)
    return df

# ----------------------
# Commands & CLI
# ----------------------
def cmd_split(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    out_para  = os.path.join(args.out_dir, "transitions_para.txt")
    out_ortho = os.path.join(args.out_dir, "transitions_ortho.txt")
    n_para, n_ortho = filter_transitions_by_isomer(args.transitions, out_para, out_ortho, args.zeros)
    print(f"[split] para={n_para}, ortho={n_ortho}")
    print(f"  → {out_para}\n  → {out_ortho}")

def _parse_pairs(s: str) -> List[Tuple[int,int]]:
    pairs: List[Tuple[int,int]] = []
    if not s:
        return pairs
    for seg in s.split(","):
        if not seg.strip(): continue
        i, j = seg.split("-")
        pairs.append((int(i), int(j)))
    return pairs

def cmd_solve(args: argparse.Namespace) -> None:
    net, level_map, edges = build_network_from_transitions(args.input, args.work_dir)
    base_csv = os.path.join(args.work_dir, "baseline_energies.csv") if not args.out_base else args.out_base
    beat_csv = os.path.join(args.work_dir, "beat_energies.csv") if not args.out_beat else args.out_beat

    r_base = solve_baseline(net, base_csv, ref_qnums=tuple(args.ref_qnums),
                            robust_a=args.robust_a, robust_max_iter=args.robust_max_iter,
                            robust_tol=args.robust_tol, robust_patience=args.robust_patience)
    print(f"[solve] baseline -> {r_base.csv_path}  ({r_base.n_levels} levels)")
    if args.beat_pairs:
        pairs = _parse_pairs(args.beat_pairs)
        r_beat = solve_with_beats(net, beat_csv, beat_pairs=pairs, ref_qnums=tuple(args.ref_qnums),
                                  robust_a=args.robust_a, robust_max_iter=args.robust_max_iter,
                                  robust_tol=args.robust_tol, robust_patience=args.robust_patience)
        print(f"[solve] with beats -> {r_beat.csv_path}  ({r_beat.n_levels} levels)")

def cmd_incremental(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    marvel_df = load_marvel_baseline(args.marvel_full)
    print(f"[baseline] loaded MARVEL levels: {len(marvel_df)}")

    with open(args.candidates, "r", encoding="utf-8") as f:
        candidates = [L for L in f if L.strip()]

    batches, last_good_N = [], None
    for batch_start in range(0, len(candidates), args.batch_step):
        N = min(batch_start + args.batch_step, len(candidates))
        batches.append(N)
        batch_inp = os.path.join(args.out_dir, f"batch_{N}.txt")
        with open(batch_inp, "w", encoding="utf-8") as fout:
            with open(args.base_sample, "r", encoding="utf-8") as fin0:
                fout.write(fin0.read().rstrip() + "\n")
            fout.writelines(candidates[:N])

        net, _, _ = build_network_from_transitions(batch_inp, args.out_dir)
        base_csv = os.path.join(args.out_dir, f"batch_{N}_baseline_energies.csv")
        _ = solve_baseline(net, base_csv, ref_qnums=tuple(args.ref_qnums),
                           robust_a=args.robust_a, robust_max_iter=args.robust_max_iter,
                           robust_tol=args.robust_tol, robust_patience=args.robust_patience)

        df = merge_with_baseline(base_csv, marvel_df)
        max_dev = float(df["ΔE"].max()) if not df.empty else float("inf")
        mean_dev = float(df["ΔE"].mean()) if not df.empty else float("inf")
        ok_all = bool(df["ok_std"].all()) if not df.empty else False
        print(f"[batch {N}] common={len(df)}  maxΔE={max_dev:.6f}  meanΔE={mean_dev:.6f}  ok_all={ok_all}")
        if max_dev > args.threshold:
            print(f"[stop] maxΔE={max_dev:.6f} > {args.threshold}, stopping.")
            break
        if ok_all:
            last_good_N = N
        if args.stop_at and N >= args.stop_at:
            break

    if last_good_N is None:
        print("[result] No passing batch found.")
        return

    print(f"[result] last good batch = {last_good_N}")
    if args.beat_pairs:
        batch_inp = os.path.join(args.out_dir, f"batch_{last_good_N}.txt")
        net, _, _ = build_network_from_transitions(batch_inp, args.out_dir)
        base_csv = os.path.join(args.out_dir, f"batch_{last_good_N}_baseline_energies.csv")
        beat_csv = os.path.join(args.out_dir, f"batch_{last_good_N}_beat_energies.csv")
        pairs = _parse_pairs(args.beat_pairs)
        _ = solve_with_beats(net, beat_csv, beat_pairs=pairs, ref_qnums=tuple(args.ref_qnums),
                             robust_a=args.robust_a, robust_max_iter=args.robust_max_iter,
                             robust_tol=args.robust_tol, robust_patience=args.robust_patience)
        comp_out = os.path.join(args.out_dir, f"batch_{last_good_N}_beat_comparison.csv")
        comp = compare_base_vs_beat(base_csv, beat_csv, comp_out)
        print(f"[compare] wrote {comp_out}  (n={len(comp)})")

# ----------------------
# CLI
# ----------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MARVEL Integrated Pipeline (H2O)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("split", help="Split transitions into para/ortho using 000s.txt (or parity fallback).")
    sp.add_argument("--transitions", required=True, help="Raw transitions file (14-token per line).")
    sp.add_argument("--zeros", default=None, help="000s.txt path (optional; parity fallback if omitted).")
    sp.add_argument("--out-dir", required=True, help="Directory to write para/ortho files.")
    sp.set_defaults(func=cmd_split)

    ss = sub.add_parser("solve", help="Dedup+prune+network+solve baseline and (optional) beats.")
    ss.add_argument("--input", required=True, help="Transitions file (already filtered, e.g., para only).")
    ss.add_argument("--work-dir", required=True, help="Work/output directory.")
    ss.add_argument("--out-base", default=None, help="Output CSV for baseline energies.")
    ss.add_argument("--out-beat", default=None, help="Output CSV for beat energies (if --beat-pairs given).")
    ss.add_argument("--ref-qnums", nargs=6, type=int, default=[0,0,0,0,0,0], help="Reference level qnums.")
    ss.add_argument("--beat-pairs", default=None, help="Beat pairs as 'i-j,k-l' (indices into edges printed by network).")
    ss.add_argument("--robust-a", type=float, default=None, help="Enable IRLS with w=1/(d^2 + a*res^2)")
    ss.add_argument("--robust-max-iter", type=int, default=20)
    ss.add_argument("--robust-tol", type=float, default=1e-6)
    ss.add_argument("--robust-patience", type=int, default=3)
    ss.set_defaults(func=cmd_solve)

    si = sub.add_parser("incremental", help="Incrementally add candidates, validate vs MARVEL full; optional beats at last-good batch.")
    si.add_argument("--base-sample", required=True, help="Base tiny sample transitions file.")
    si.add_argument("--candidates", required=True, help="Candidates file to append incrementally.")
    si.add_argument("--marvel-full", required=True, help="MARVEL baseline energies (vt v1 v2 J Ka Kc E σ).")
    si.add_argument("--out-dir", required=True, help="Output working directory.")
    si.add_argument("--batch-step", type=int, default=10, help="How many transitions to add per batch.")
    si.add_argument("--threshold", type=float, default=2000.0, help="Early-stop if max|ΔE| exceeds this (cm⁻¹).")
    si.add_argument("--stop-at", type=int, default=70, help="Stop once N >= this value (replicates your 'batch 70').")
    si.add_argument("--ref-qnums", nargs=6, type=int, default=[0,0,0,0,0,0], help="Reference level qnums.")
    si.add_argument("--beat-pairs", default=None, help="If set, also run beat solve at last-good batch: 'i-j,k-l'.")
    si.add_argument("--robust-a", type=float, default=None)
    si.add_argument("--robust-max-iter", type=int, default=20)
    si.add_argument("--robust-tol", type=float, default=1e-6)
    si.add_argument("--robust-patience", type=int, default=3)
    si.set_defaults(func=cmd_incremental)

    return p

def main():
    p = build_parser()
    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
