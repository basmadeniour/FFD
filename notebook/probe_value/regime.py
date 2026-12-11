import os, time, io, contextlib
os.environ["FFD_MODE"]="smoke"
import matplotlib; matplotlib.use("Agg")
with contextlib.redirect_stdout(io.StringIO()): exec(open('lib2.py').read())
from pyoperon.sklearn import SymbolicRegressor
from joblib import Parallel, delayed
import pandas as pd, numpy as np
from math import sqrt
TRUTHS=list(TRUTH_FN)+list(OPEN_FN); NS=[100,300,1000]; SNRS=[2,8,32]; EVALS=200_000; DEVSEED=2026
FULL="add,sub,mul,div,exp,log,sqrt,square,sin,cos,tanh,abs,constant,variable"
LO,HI=0.50,0.85
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d
def one(ti,n,snr,rep):
    k=TRUTHS[ti]; rng=dataset_rng(3,ti,n,int(snr*10),rep,seed=DEVSEED); x=rng.uniform(0,10,n); s=1.0 if k=="constant" else 1/np.sqrt(snr); y=open_curve(k,x)+rng.normal(0,s,n)
    t=time.perf_counter(); m=SymbolicRegressor(allowed_symbols=FULL,max_length=20,generations=10**6,max_evaluations=EVALS,population_size=200,random_state=1000*ti+rep,n_threads=1,objectives=['r2']); m.fit(x.reshape(-1,1),y); dt=time.perf_counter()-t
    g=np.linspace(x.min(),x.max(),500); f=open_curve(k,g); p=m.predict(g.reshape(-1,1)); v=np.var(f); r=float(np.mean((p-f)**2)/v) if v>0 else float(np.mean((p-f)**2))
    return dict(truth=k,n=n,snr=snr,rep=rep,rae=r,adequate=bool(np.isfinite(r) and r<=0.05),evals=m.stats_["evaluation_count"],secs=dt)
def run(cells_reps):
    return pd.DataFrame(Parallel(n_jobs=2,batch_size=8)(delayed(one)(*a) for a in cells_reps))
def status(k,nn,ct):
    lo,hi=wilson(k,nn); 
    if ct=="constant": return lo,hi,"constant-separate"
    return lo,hi,("in" if lo>=LO and hi<=HI else "out" if (hi<LO or lo>HI) else "undecided")
if __name__=="__main__":
    t0=time.time(); cells=[(ti,n,s) for ti in range(len(TRUTHS)) for n in NS for s in SNRS]
    d1=run([(ti,n,s,r) for (ti,n,s) in cells for r in range(20)]); d1.to_csv("regime_stage1.csv",index=False); print("stage1",round(time.time()-t0),"s",flush=True)
    rows=[]
    for (k,n,s),g in d1.groupby(["truth","n","snr"]): rows.append((k,n,s,int(g.adequate.sum()),len(g)))
    und=[(TRUTHS.index(k),n,s) for k,n,s,a,m in rows if status(a,m,k)[2]=="undecided"]
    print("undecided after stage1:",len(und),flush=True)
    d2=run([(ti,n,s,r) for (ti,n,s) in und for r in range(20,50)]) if und else pd.DataFrame(); d2.to_csv("regime_stage2.csv",index=False)
    dd=pd.concat([d1,d2]); out=[]
    for (k,n,s),g in dd.groupby(["truth","n","snr"]):
        a=int(g.adequate.sum()); m=len(g); lo,hi,st=status(a,m,k)
        if st=="undecided" and m>=50: st="Boundary-Uncertain"
        out.append(dict(truth=k,n=n,snr=s,reps=m,adequate=a,rate=a/m,ci_lo=lo,ci_hi=hi,status=st))
    pd.DataFrame(out).to_csv("regime_table.csv",index=False); print("done",round(time.time()-t0),"s; evals",dd.evals.unique(),"secs med %.2f p90 %.2f"%(dd.secs.median(),dd.secs.quantile(.9)))
