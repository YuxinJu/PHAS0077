import pandas as pd, numpy as np, glob, os

RUN = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/sweep/strict/K41"  # 改成你要检查的同一目录
ener = glob.glob(os.path.join(RUN, "*energies*_beats.csv"))[0]
beats = glob.glob(os.path.join(RUN, "*beats_reweighted.txt"))[0]

E = pd.read_csv(ener).set_index("level_id")["energy_cm-1"].to_dict()

rows=[]
with open(beats, "r", encoding="utf-8") as f:
    for L in f:
        if not L.strip() or L.lstrip().startswith("#"): 
            continue
        a,b,c,d,nu = L.split()[:5]
        a,b,c,d = map(int,(a,b,c,d)); nu=float(nu)
        nu_pred = (E[a]-E[b]) - (E[c]-E[d])
        resid = nu_pred - nu
        rows.append(dict(a=a,b=b,c=c,d=d,nu_obs=nu,nu_pred=nu_pred,residual=resid,abs_resid=abs(resid)))
df = pd.DataFrame(rows).sort_values("abs_resid", ascending=False)

print("max |residual|:", df["abs_resid"].max())
print("median |residual|:", df["abs_resid"].median())
print(df.head(10)[["a","b","c","d","nu_obs","nu_pred","residual"]])
