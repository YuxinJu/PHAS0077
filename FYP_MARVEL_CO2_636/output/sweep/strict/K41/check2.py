# save as quick_check_orientations.py and run in a Kxx dir
import glob, os, pandas as pd, numpy as np

def load_ener_and_beats(run_dir):
    ener = glob.glob(os.path.join(run_dir, "*energies*_beats.csv"))[0]
    beats= glob.glob(os.path.join(run_dir, "*beats_reweighted.txt"))[0]
    E = pd.read_csv(ener).set_index("level_id")["energy_cm-1"].to_dict()
    rows=[]
    with open(beats,"r",encoding="utf-8") as f:
        for L in f:
            if not L.strip() or L.lstrip().startswith("#"): continue
            a,b,c,d,nu = L.split()[:5]
            rows.append((int(a),int(b),int(c),int(d),float(nu)))
    return E, rows

def residuals(E, rows, mode):
    # modes:
    #  "ab_cd": (Ea-Eb) - (Ec-Ed)
    #  "ad_cb": (Ea-Ed) - (Ec-Eb)   <-- 常见另一种书写
    #  "ba_dc": (Eb-Ea) - (Ed-Ec)   == -(ab_cd)
    #  "ac_bd": (Ea-Ec) - (Eb-Ed)
    meds={}
    for name,fn in {
        "ab_cd": lambda a,b,c,d: (E[a]-E[b]) - (E[c]-E[d]),
        "ad_cb": lambda a,b,c,d: (E[a]-E[d]) - (E[c]-E[b]),
        "ba_dc": lambda a,b,c,d: (E[b]-E[a]) - (E[d]-E[c]),
        "ac_bd": lambda a,b,c,d: (E[a]-E[c]) - (E[b]-E[d]),
    }.items():
        res=[fn(a,b,c,d)-nu for a,b,c,d,nu in rows]
        meds[name]=np.median(np.abs(res))
    return meds

RUN="/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/sweep/strict/K41"  # 改成你要查的目录
E, rows = load_ener_and_beats(RUN)
meds = residuals(E, rows, mode=None)
for k,v in meds.items():
    print(f"{k:6s} median |resid| = {v:.6f} cm^-1")
