import pandas as pd,sys; pd.set_option("display.width",250,"display.max_columns",50,"display.max_rows",400)
d=pd.concat([pd.read_csv(f,dtype={"family":str}) for f in sys.argv[1:]]); d["cfg"]=d.solver+" "+d.config+"@"+d.work.astype(str); d["fam"]=d.family.astype(str)+" "+d.p.astype(str)
for N,g in d.groupby("N"):
    print("N",N, g.groupby("fam",sort=False)[["c_lmin","c_lmax","ref_norm"]].mean().round(3).T.to_string())
    for m in ("eta_mean","P99"): print(m); print(g.groupby(["cfg","fam"],sort=False)[m].mean().unstack("fam").round(3).to_string())
