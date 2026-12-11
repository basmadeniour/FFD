import sys; sys.argv=[sys.argv[0]]
import regime as R, pandas as pd, numpy as np, hashlib
ch=pd.read_csv("chunks/s1_00.csv"); bad=0; n_checked=0
for (ti,n,s,r) in [(0,100,2,0),(0,300,8,7),(0,1000,32,19),(0,100,32,3)]:
    a=R.one(ti,n,s,r); b=ch[(ch.truth==R.TRUTHS[ti])&(ch.n==n)&(ch.snr==s)&(ch.rep==r)]
    assert len(b)==1; b=b.iloc[0]; n_checked+=1
    same=abs(a["rae"]-b["rae"])<1e-12 and a["adequate"]==b["adequate"] and a["evals"]==b["evals"]
    print((ti,n,s,r),"rae direct %.10f chunk %.10f"%(a["rae"],b["rae"]),"MATCH" if same else "DIFF"); bad+=not same
print("checked",n_checked,"mismatches",bad)
