# Checkpointed runner: calls the frozen regime.py functions unchanged (regime.py is imported, not modified).
import os, sys, time
sys.argv=[sys.argv[0]]
import regime as R
import pandas as pd
os.makedirs("chunks",exist_ok=True)
def chunk(name,args):
    f=f"chunks/{name}.csv"
    if os.path.exists(f): return pd.read_csv(f)
    d=R.run(args); d.to_csv(f,index=False); print("saved",name,flush=True); return d
t0=time.time(); T=R.TRUTHS
d1=pd.concat([chunk(f"s1_{ti:02d}",[(ti,n,s,r) for n in R.NS for s in R.SNRS for r in range(20)]) for ti in range(len(T))]); d1.to_csv("regime_stage1.csv",index=False)
print("stage1",len(d1),round(time.time()-t0),"s",flush=True)
und=[]
for (k,n,s),g in d1.groupby(["truth","n","snr"]):
    if R.status(int(g.adequate.sum()),len(g),k)[2]=="undecided": und.append((T.index(k),n,s))
print("undecided after stage1:",len(und),flush=True)
parts=[chunk(f"s2_{ti:02d}_{n}_{int(s*10)}",[(ti,n,s,r) for r in range(20,50)]) for (ti,n,s) in sorted(und)]
d2=pd.concat(parts) if parts else pd.DataFrame(); d2.to_csv("regime_stage2.csv",index=False)
dd=pd.concat([d1,d2]); out=[]
for (k,n,s),g in dd.groupby(["truth","n","snr"]):
    a=int(g.adequate.sum()); m=len(g); lo,hi,st=R.status(a,m,k)
    if st=="undecided" and m>=50: st="Boundary-Uncertain"
    out.append(dict(truth=k,n=n,snr=s,reps=m,adequate=a,rate=a/m,ci_lo=lo,ci_hi=hi,status=st))
pd.DataFrame(out).to_csv("regime_table.csv",index=False); print("done",round(time.time()-t0),"s; evals",dd.evals.unique(),"secs med %.2f p90 %.2f"%(dd.secs.median(),dd.secs.quantile(.9)),flush=True)
