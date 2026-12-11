import os, time, json, io, contextlib
os.environ["FFD_MODE"]="smoke"
import matplotlib; matplotlib.use("Agg")
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('lib2.py').read())
from pyoperon.sklearn import SymbolicRegressor
from joblib import Parallel, delayed
import pandas as pd, numpy as np
TRUTHS=list(TRUTH_FN)+list(OPEN_FN); CLS={**TRUTH_CLASS,**{k:"open" for k in OPEN_FN}}
N=300; SNR=8; REPS=3; P=int(os.environ.get("P","10")); EVALS=200_000; DEVSEED=2026
FULL=("add,sub,mul,div,exp,log,sqrt,square,sin,cos,tanh,abs,constant,variable",20)
# Diagnostic only: any-of groups of operators needed to represent each truth (fixed before the run; never used to alter Arm 2)
R={"constant":[],"linear":[],"quadratic":[],"cubic_S":[],"curve_low":[],"curve_mid":[],"curve_high":[],
   "log":[{"log"}],"log_shift":[{"log"}],"log_osc":[{"log"},{"sin","cos"}],
   "saturating":[{"exp","div","tanh"}],"michaelis_menten":[{"div"}],"gompertz":[{"exp"}],"exp_growth":[{"exp"}],
   "threshold":[{"abs","tanh"}],"piecewise":[{"abs","tanh"}],"pw_mild":[{"abs","tanh"}],"sigmoid_steep":[{"tanh","exp"}],
   "sine":[{"sin","cos"}],"bump":[{"exp"}],"sine_trend":[{"sin","cos"}],"sigm_trend":[{"tanh","exp"}],
   "damped_sine":[{"exp"},{"sin","cos"}],"two_bumps":[{"exp"}],"triangle":[{"abs","sin","cos"}],"skew_peak":[{"exp"}]}
assert set(R)==set(TRUTHS)
def table(sh):
    s={"add","sub","mul","constant","variable"}; L=9
    if sh["monotone"]=="flat": return (",".join(sorted(s)),7)
    if sh["monotone"] in("increasing","decreasing"):
        if sh["trend"]=="diminishing": s|={"div","exp","log","sqrt"}; L=20
        elif sh["trend"]=="accelerating": s|={"exp","square"}; L=20
    else: s|={"div","exp","square","sin","cos"}; L=20
    if sh["abrupt"] or sh["localized"]: s|={"abs","tanh"}; L=20
    return (",".join(sorted(s)),L)
def compat(tab,k): ops=set(tab[0].split(",")); return all(bool(g&ops) for g in R[k])
def desc(x,y,seed): return characterize(shape_probe(x,y,rng=np.random.default_rng(seed)))
def fit(x,y,tab,seed):
    t=time.perf_counter(); m=SymbolicRegressor(allowed_symbols=tab[0],max_length=tab[1],generations=10**6,max_evaluations=EVALS,population_size=200,random_state=seed,n_threads=1,objectives=['r2'])
    m.fit(x.reshape(-1,1),y); return m,time.perf_counter()-t
def oc(k,x): return open_curve(k,x)
def mk(k,n,rng):
    x=rng.uniform(0,10,n); s=1.0 if k=="constant" else 1/np.sqrt(SNR); return x,oc(k,x)+rng.normal(0,s,n)
def adeq(m,k,lo,hi):
    g=np.linspace(lo,hi,500); f=oc(k,g); p=m.predict(g.reshape(-1,1)); v=np.var(f)
    r=np.mean((p-f)**2)/v if v>0 else np.mean((p-f)**2); return float(r),bool(np.isfinite(r) and r<=0.05)
bank={}
for i,k in enumerate(TRUTHS):
    rng=dataset_rng(999,i,seed=DEVSEED); x,y=mk(k,N,rng); bank[k]=table(desc(x,y,1))
def job(ti,rep):
    k=TRUTHS[ti]; rng=dataset_rng(2,ti,rep,seed=DEVSEED); x,y=mk(k,N,rng); lo,hi=x.min(),x.max()
    d=desc(x,y,5); t2=table(d); xo=np.linspace(0,10,N); to=table(desc(xo,oc(k,xo),5))
    seed=1000*ti+rep; rows=[]; nsym2=len(t2[0].split(","))
    def rec(arm,tab,m,dt,perm=-1,donor=""):
        r,a=adeq(m,k,lo,hi); rows.append(dict(truth=k,cls=CLS[k],rep=rep,arm=arm,perm=perm,donor=donor,rae=r,adequate=a,evals=m.stats_["evaluation_count"],secs=dt,
            compat=compat(tab,k),nsym=len(tab[0].split(",")),maxlen=tab[1],syms=tab[0]))
    for arm,tab in (("1_full",FULL),("2_probe",t2),("O_oracle",to)):
        m,dt=fit(x,y,tab,seed); rec(arm,tab,m,dt)
    base=[j for j in TRUTHS if j!=k and CLS[j]!=CLS[k] or (j!=k and CLS[k]=="open")]  # different truth; different class where classes exist
    base=[j for j in TRUTHS if j!=k and bank[j][0]!=t2[0] or (j!=k and False)]
    pU=[j for j in base]
    pC=[j for j in pU if compat(bank[j],k)]
    if pC:
        close=[j for j in pC if abs(len(bank[j][0].split(","))-nsym2)<=2]; pCm=close or pC
    else: pCm=[]
    prng=np.random.default_rng(seed); unmatched=0 if pC else 1
    for p in range(P):
        if pU: dn=pU[prng.integers(len(pU))]; m,dt=fit(x,y,bank[dn],seed+7*p+1); rec("3U_shuffled",bank[dn],m,dt,p,dn)
        if pCm: dn=pCm[prng.integers(len(pCm))]; m,dt=fit(x,y,bank[dn],seed+7*p+3); rec("3C_compat",bank[dn],m,dt,p,dn)
    for r in rows: r["n_donors_U"]=len(pU); r["n_donors_C"]=len(pC); r["probe_desc"]=json.dumps(d,default=str)
    return rows
if __name__=="__main__":
    t0=time.time(); out=Parallel(n_jobs=2)(delayed(job)(ti,r) for ti in range(len(TRUTHS)) for r in range(REPS))
    df=pd.DataFrame([r for o in out for r in o]); df.to_csv("pilot2_runs.csv",index=False); print("done",round(time.time()-t0),"s",len(df))
