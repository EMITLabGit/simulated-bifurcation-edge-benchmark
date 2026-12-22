import pandas as pd; pd.set_option("display.width",250,"display.max_columns",50,"display.max_rows",400)
d=pd.read_csv("mimo.csv"); d["cfg"]=d.solver+"@"+d.work.astype(str)
for N,g in d.groupby("N"):
    for m in (["Popt","eta"] if N<=64 else ["eta"]):
        print(N,m); print(g.groupby(["family","cfg"],sort=False)[m].mean().unstack("family").round(3).to_string())
g=d[d.family.str.endswith("h")]; print(g.groupby(["family","N","cfg"],sort=False)[["Popt","BER_spin","excess_vs_mmse"]].agg({"Popt":"mean","BER_spin":"mean","excess_vs_mmse":"median"}).unstack("cfg").T.round(3).to_string())
