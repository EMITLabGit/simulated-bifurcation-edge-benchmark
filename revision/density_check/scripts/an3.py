import pandas as pd, numpy as np
d=pd.read_csv("main.csv",dtype={"family":str}); d["fam"]=d.family+" "+d.p.astype(str)
# work to reach 0.99 w.p. 99%, best budget; pooled success over graphs
d["tts"]=0.0
g=d.groupby(["N","fam","solver","config","work"],sort=False).agg(P=("P99","mean"),n=("runs","sum")).reset_index()
P=g.P; g["tts"]=np.where(P>=.99,g.work,np.where(P>0,g.work*np.log(.01)/np.log(1-P.clip(upper=.989999)),np.inf))
t=g.groupby(["N","solver","config","fam"],sort=False).tts.min().unstack("fam"); print(t.round(1).to_string()); print((t.div(t["01 0.5"],axis=0)).round(2).to_string())
