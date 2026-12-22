import csv,statistics as S,collections,os
def q(s,p): return sorted(s)[min(len(s)-1,int(p*len(s)))]
print('TAIL'); 
for f in ('tail.csv','tail_fast.csv'):
    d=collections.defaultdict(list);oc=collections.Counter()
    for r in csv.DictReader(open(f)):
        k=(r['dtype'],int(r['agents']),int(r['N'])); d[k].append(float(r['time_ms'])); oc[k]+=int(r['oc3'])
    for k,v in sorted(d.items()): print(f,k,len(v),'med %.1f p95 %.1f p99 %.1f p99.9 %.1f max %.1f oc %d'%(S.median(v),q(v,.95),q(v,.99),q(v,.999),max(v),oc[k]))
for f in ('supp_4500_int8.csv','supp_4500_int8_rn.csv','supp_4500_fp64.csv','repeat_small.csv'):
    if not os.path.exists(f): continue
    d=collections.defaultdict(list)
    for r in csv.DictReader(open(f)): d[r['dtype'],int(r['steps']),int(r['agents']),int(r['N'])].append((float(r['time_ms']),float(r['eta_single_mean']),float(r['eta_best'])))
    for k,v in sorted(d.items()): print(f,k,len(v),'med %.1f max %.1f eta %.3f best %.3f'%(S.median(x[0] for x in v),max(x[0] for x in v),S.mean(x[1] for x in v),S.mean(x[2] for x in v)))
if os.path.exists('baselines.csv'):
    d=collections.defaultdict(list)
    for r in csv.DictReader(open('baselines.csv')): d[int(r['N']),r['method'],int(r['work'])].append((float(r['time_ms']),float(r['eta'])))
    for k,v in sorted(d.items()): print(k,len(v),'ms %.1f eta %.3f'%(S.mean(x[0] for x in v),S.mean(x[1] for x in v)))
