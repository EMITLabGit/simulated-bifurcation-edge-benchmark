import sys; sys.argv=["x","/tmp/fam"]
exec(open("fam_tabu.py").read().split("w = csv.writer")[0])
R=32; rows=[]
for name, A in inst:
    n=A.shape[0]; rf,W2,sb=ref[name]; cp=np.array([n//2,n,int(3.2*n)]); res={}
    for lab,ten in (("default",max(10,n//100)),("N/20",n//20),("N/5",n//5)):
        res[lab]=np.array([tabu_v(A,int(3.2*n),ten,100+r,cp) for r in range(R)])
    best=max(rf,max(v.max() for v in res.values()))
    for lab,v in res.items():
        e=(v-W2)/(best-W2)
        rows.append([name,n,lab,R,f"{e[:,0].mean():.3f}",f"{e[:,0].min():.3f}",f"{e[:,1].mean():.3f}",f"{e[:,2].mean():.3f}",rf,f"{best:.1f}",f"{(rf-W2)/(best-W2):.4f}",sb])
        print(*rows[-1],flush=True)
w=csv.writer(open("/tmp/fam/fam_tabu.csv","w",newline=""))
w.writerow(["instance","N","tenure","runs","eta_mean_0.5N","eta_min_0.5N","eta_mean_1N","eta_mean_3.2N","old_ref","new_ref","sb_eta_rescale","sb_eta_at_52_old_ref"]); w.writerows(rows)
