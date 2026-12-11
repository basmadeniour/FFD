import os, sys, time, json
os.environ["FFD_MODE"]="smoke"
import matplotlib; matplotlib.use("Agg")
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('lib.py').read())
from pyoperon.sklearn import SymbolicRegressor
from joblib import Parallel, delayed
import pandas as pd, numpy as np
TRUTHS=["linear","quadratic","log","saturating","threshold","sigmoid_steep","exp_growth","gompertz","sine","bump"]
N=300; SNR=8; REPS=2; P=int(os.environ.get("P","20")); EVALS=200_000; DEVSEED=2026
FULL=("add,sub,mul,div,exp,log,sqrt,square,sin,cos,tanh,abs,constant,variable",20)
def table(sh):
    s={"add","sub","mul","constant","variable"}; L=9
    if sh["monotone"]=="flat": return (",".join(sorted(s)),7)
    if sh["monotone"] in("increasing","decreasing"):
        if sh["trend"]=="diminishing": s|={"div","exp","log","sqrt"}; L=20
        elif sh["trend"]=="accelerating": s|={"exp","square"}; L=20
    else: s|={"div","exp","square","sin","cos"}; L=20
    if sh["abrupt"] or sh["localized"]: s|={"abs","tanh"}; L=20
    return (",".join(sorted(s)),L)
def desc(x,y,seed):
    return characterize(shape_probe(x,y,rng=np.random.default_rng(seed)))
def fit(x,y,tab,seed):
    t=time.perf_counter()
    m=SymbolicRegressor(allowed_symbols=tab[0],max_length=tab[1],generations=10**6,max_evaluations=EVALS,population_size=200,random_state=seed,n_threads=1,objectives=['r2'])
    m.fit(x.reshape(-1,1),y); return m,time.perf_counter()-t
def adeq(m,truth,lo,hi):
    g=np.linspace(lo,hi,500); f=true_curve(truth,g); p=m.predict(g.reshape(-1,1))
    r=np.mean((p-f)**2)/np.var(f) if np.var(f)>0 else np.mean((p-f)**2)
    return float(r), bool(np.isfinite(r) and r<=0.05)
# donor bank: one descriptor per truth (separate rep key 999)
bank={}
for k in TRUTHS:
    rng=dataset_rng(999,TRUTHS.index(k),seed=DEVSEED); x,y,_=make_dataset(k,N,SNR,rng); bank[k]=(desc(x,y,1),table(desc(x,y,1)))
def job(ti,rep):
    k=TRUTHS[ti]; rng=dataset_rng(1,ti,rep,seed=DEVSEED); x,y,_=make_dataset(k,N,SNR,rng); lo,hi=x.min(),x.max()
    d=desc(x,y,5); t2=table(d)
    xo=np.linspace(0,10,N); odesc=desc(xo,true_curve(k,xo),5); to=table(odesc)
    seed=1000*ti+rep; rows=[]
    def rec(arm,tab,m,dt,perm=-1,donor=""):
        r,a=adeq(m,k,lo,hi); rows.append(dict(truth=k,rep=rep,arm=arm,perm=perm,donor=donor,rae=r,adequate=a,evals=m.stats_["evaluation_count"],secs=dt,length=m.stats_["model_length"],syms=tab[0],maxlen=tab[1]))
    for arm,tab in (("1_full",FULL),("2_probe",t2),("O_oracle",to)):
        m,dt=fit(x,y,tab,seed); rec(arm,tab,m,dt)
    donors=[j for j in TRUTHS if j!=k]; prng=np.random.default_rng(seed)
    for p in range(P):
        dn=donors[prng.integers(len(donors))]; tab=bank[dn][1]
        m,dt=fit(x,y,tab,seed+7*p+1); rec("3_shuffled",tab,m,dt,p,dn)
    rows[0]["probe_desc"]=json.dumps(d,default=str); rows[1]["probe_desc"]=json.dumps(d,default=str)
    return rows
if __name__=="__main__":
    t0=time.time()
    out=Parallel(n_jobs=2)(delayed(job)(ti,r) for ti in range(len(TRUTHS)) for r in range(REPS))
    df=pd.DataFrame([r for o in out for r in o]); df.to_csv("pilot_runs.csv",index=False)
    print("done",round(time.time()-t0),"s",len(df),"runs")
