#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exact AFGL-key audit:
- 用严格的 7 键 (J,v1,v2,l2,v3,r,parity) 与参考能级逐条精确匹配
- 不做一对多最小残差；匹配不到的边计入 unmatched
- 输出方向体检 + 幅度残差统计 + 未匹配键统计

边文件格式（raw_pc / component0 均可）：
  freq  unc  [J v1 v2 l2 v3 r p]_up  [J v1 v2 l2 v3 r p]_lo  tag

参考能级格式（AFGL 含 r）：
  J v1 v2 l2 v3 r parity E_ref [sigma N ...]
"""

import sys, argparse, numpy as np, pandas as pd
from pathlib import Path
import re
from collections import Counter

def read_rawpc(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            t = ln.split()
            if len(t) < 17:  # freq, unc, [7 up], [7 lo], tag
                continue
            nu  = float(t[0].replace("D","E"))
            tag = t[-1]
            u   = t[2:9]   # J v1 v2 l2 v3 r p
            v   = t[9:16]
            rows.append((nu, tag, u, v))
    return rows

def key_afgl(q):  # q: [J,v1,v2,l2,v3,r,p]
    J,v1,v2,l2,v3,r,p = q
    return f"{int(J)}|{int(v1)}|{int(v2)}|{int(l2)}|{int(v3)}|{int(r)}|{str(p)}"

def load_ref_exact(path_lit):
    # 期望列：J v1 v2 l2 v3 r parity E ...
    lit = pd.read_csv(path_lit, sep=r"\s+", header=None, comment="#", engine="python")
    if lit.shape[1] < 8:
        raise ValueError("Reference file needs at least 8 columns: J v1 v2 l2 v3 r parity E ...")
    lit = lit.rename(columns={0:'J',1:'v1',2:'v2',3:'l2',4:'v3',5:'r',6:'parity',7:'E_ref'})
    for c in ['J','v1','v2','l2','v3','r']:
        lit[c] = lit[c].astype(int)
    lit['parity'] = lit['parity'].astype(str)
    lit['_key'] = (lit['J'].astype(str)+"|"+lit['v1'].astype(str)+"|"+lit['v2'].astype(str)+"|"+
                   lit['l2'].astype(str)+"|"+lit['v3'].astype(str)+"|"+lit['r'].astype(str)+"|"+
                   lit['parity'])
    # 检查重复键
    dup = lit.groupby('_key').size()
    dups = dup[dup>1]
    if len(dups):
        # 保留第一条，并输出重复清单
        lit_first = lit.drop_duplicates('_key', keep='first')
        dup_table = dups.reset_index().rename(columns={0:'count'})
        return lit_first.set_index('_key')['E_ref'].to_dict(), dup_table
    return lit.set_index('_key')['E_ref'].to_dict(), None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", required=True, help="raw-PC or component0 file")
    ap.add_argument("--lit",   required=True, help="reference energies (AFGL with r)")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    ref_map, dup_table = load_ref_exact(args.lit)
    rows = read_rawpc(args.edges)

    recs = []
    miss_side_counts = Counter()  # {'u':..., 'v':...}
    miss_key_counts  = Counter()  # key -> count
    for nu, tag, u, v in rows:
        ku, kv = key_afgl(u), key_afgl(v)
        Eu = ref_map.get(ku); Ev = ref_map.get(kv)
        if Eu is None or Ev is None:
            if Eu is None: 
                miss_side_counts['u'] += 1; miss_key_counts[ku] += 1
            if Ev is None: 
                miss_side_counts['v'] += 1; miss_key_counts[kv] += 1
            continue
        diff  = Eu - Ev
        resid = diff - nu
        prod  = diff * nu
        sref  = np.sign(prod) if prod != 0 else np.nan
        bad   = int(sref < 0) if not np.isnan(sref) else 0
        recs.append({
            "tag": tag, "nu": nu, "E_u_ref": Eu, "E_l_ref": Ev,
            "delta_ref": diff, "resid": resid, "s_ref": sref, "bad": bad,
            "u_J": int(u[0]), "u_v1": int(u[1]), "u_v2": int(u[2]), "u_l2": int(u[3]), "u_v3": int(u[4]), "u_r": int(u[5]), "u_p": u[6],
            "v_J": int(v[0]), "v_v1": int(v[1]), "v_v2": int(v[2]), "v_l2": int(v[3]), "v_v3": int(v[4]), "v_r": int(v[5]), "v_p": v[6],
        })

    if dup_table is not None and len(dup_table):
        dup_table.to_csv(outdir/"ref_duplicate_keys.csv", index=False)

    if not recs:
        print("No edges matched exactly on 7-key AFGL.")
        print("Unmatched u/v counts:", dict(miss_side_counts))
        # 写出未匹配键统计，便于定位
        miss_df = pd.DataFrame({"key": list(miss_key_counts.keys()), "count": list(miss_key_counts.values())}) \
                    .sort_values("count", ascending=False)
        miss_df.to_csv(outdir/"unmatched_keys.csv", index=False)
        sys.exit(0)

    df = pd.DataFrame(recs)
    # 方向体检
    grp_sign = df.groupby("tag").agg(n=("bad","size"), n_bad=("bad","sum"), frac_bad=("bad","mean")) \
                 .reset_index().sort_values(["frac_bad","n"], ascending=[False, False])
    grp_sign.to_csv(outdir/"per_tag_sign_audit.csv", index=False)

    # 幅度残差
    grp_res = df.groupby("tag").agg(
        n=("resid","size"),
        med_abs=("resid", lambda x: float(np.median(np.abs(x)))),
        q95_abs=("resid", lambda x: float(np.quantile(np.abs(x), 0.95)))
    ).reset_index().sort_values(["q95_abs","n"], ascending=[False,False])
    grp_res.to_csv(outdir/"per_tag_residuals.csv", index=False)

    # 明细
    df.to_csv(outdir/"edge_sign_flags.csv", index=False)

    # 小表
    top = grp_sign.head(10)
    rows_tex = "\n".join([f"{r.tag} & {int(r.n)} & {int(r.n_bad)} & {r.frac_bad:.3f} \\\\" for _, r in top.iterrows()])
    tex = r"""\begin{table}[htbp]
\centering
\caption{Per-tag direction audit with exact AFGL 7-key matching ($J,v_1,v_2,\ell_2,v_3,r,p$).}
\label{tab:tag_sign_audit_exact}
\small
\begin{tabular}{@{}l S[table-format=5.0] S[table-format=5.0] S[table-format=1.3]@{}}
\toprule
Tag & {Edges $n$} & {Violations} & {Fraction} \\
\midrule
""" + rows_tex + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (outdir/"top_tags_sign_table.tex").write_text(tex)

    # 写出未匹配键统计，便于排查（即使有匹配也输出）
    miss_df = pd.DataFrame({"key": list(miss_key_counts.keys()), "count": list(miss_key_counts.values())}) \
                .sort_values("count", ascending=False)
    miss_df.to_csv(outdir/"unmatched_keys.csv", index=False)

    print("Matched edges (exact):", len(df))
    print("Unmatched u/v counts:", dict(miss_side_counts))
    if dup_table is not None and len(dup_table):
        print("Ref duplicate keys written to:", outdir/"ref_duplicate_keys.csv")
    print("Wrote:", outdir/"per_tag_sign_audit.csv")
    print("Wrote:", outdir/"per_tag_residuals.csv")
    print("Wrote:", outdir/"edge_sign_flags.csv")
    print("Wrote:", outdir/"top_tags_sign_table.tex")
    print("Wrote:", outdir/"unmatched_keys.csv")

if __name__ == "__main__":
    main()
