"""Independent check of the scalar results quoted in the paper text and tables (from predictions.csv only)."""
import csv, numpy as np
from scipy import stats
from collections import defaultdict
rows=[r for r in csv.DictReader(open("predictions.csv")) if r["split"]=="test" and int(r["snap"])>=30]   # after the 5-min baseline
y=np.array([int(float(r["y"])) for r in rows])
def arr(k): return np.array([float(r[k]) for r in rows])
out={}
for s in ["vibH","vibV","temp","fused"]:
    p=arr(f"pred_{s}").astype(int); c=arr(f"conf_{s}")
    tpr=np.mean(p[y==1]==1); tnr=np.mean(p[y==0]==0)
    out[s]=dict(acc=round(100*np.mean(p==y),1), bal=round((tpr+tnr)/2,2), conf=round(c.mean(),3), conf_wrong=round(c[p!=y].mean(),3), recall=round(tpr,2))
print(out); print("majority", round(100*np.mean(y==0),1), "n", len(y), "hours", round(sum(max(float(r['t']) for r in rows if r['bearing']==b) for b in set(r['bearing'] for r in rows))/3600,1))
bb=defaultdict(list)
for r in rows: bb[r["bearing"]].append(r)
fa=[np.mean([int(float(r["pred_fused"]))==int(float(r["y"])) for r in v]) for v in bb.values()]
print("fused per-bearing acc range", round(min(fa)*100,1), round(max(fa)*100,1))
def el(fn):
    e=[];l=[]
    for v in bb.values():
        life=np.array([float(r["life"]) for r in v]); x=np.array([fn(r) for r in v])
        e.append(x[life<0.5].mean()); l.append(x[life>=0.5].mean())
    e,l=np.array(e),np.array(l); d=e-l
    t=stats.ttest_rel(e,l); w=stats.wilcoxon(e,l)
    return round(e.mean(),3),round(l.mean(),3),round(t.statistic,2),round(t.pvalue,3),round(w.pvalue,3),round(d.mean()/d.std(ddof=1),2)
P=[("vibH","vibV"),("vibH","temp"),("vibV","temp")]
print("disagreement early/late", el(lambda r: np.mean([r[f"pred_{i}"]!=r[f"pred_{j}"] for i,j in P])))
print("fused conf early/late", el(lambda r: float(r["conf_fused"])))
for s in ["vibH","vibV","temp"]: print(s,"conf early/late", el(lambda r,s=s: float(r[f"conf_{s}"])))
g=[r for r in rows if r["bearing"]=="Bearing2_6"]; h=np.array([float(r["t"])/3600 for r in g]); T=np.array([float(r["T_raw"]) for r in g])
print("2_6 first glitch h", round(h[T>200].min(),2), "eol start", round(h[np.array([r['y']=='1' for r in g])].min(),2))
