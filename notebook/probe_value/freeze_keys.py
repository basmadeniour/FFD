import hashlib, json, os, io, contextlib, importlib.metadata as md
os.environ["FFD_MODE"]="smoke"
import matplotlib; matplotlib.use("Agg")
with contextlib.redirect_stdout(io.StringIO()): exec(open('lib2.py').read())
import pandas as pd, numpy as np
TRUTHS=list(TRUTH_FN)+list(OPEN_FN); NS=[100,300,1000]; SNRS=[2,8,32]
rows=[dict(truth=k,truth_index=ti,n=n,snr=s,rep=r,seed=2026,stage_code=3,spawn_key=f"[2026,3,{ti},{n},{int(s*10)},{r}]") for ti,k in enumerate(TRUTHS) for n in NS for s in SNRS for r in range(50)]
pd.DataFrame(rows).to_csv("regime_keys.csv",index=False)
h=lambda p: hashlib.sha256(open(p,"rb").read()).hexdigest()
man=dict(truth_order=TRUTHS,n=NS,snr=SNRS,seed=2026,stage_code=3,rng="numpy SeedSequence([seed, 3, truth_index, n, int(snr*10), rep])",
 versions={p:md.version(p) for p in ("numpy","pandas","scipy","pyoperon")},
 sha256={f:h(f) for f in ("regime_keys.csv","regime.py","lib2.py","freeze_keys.py")})
json.dump(man,open("regime_manifest.json","w"),indent=1); print(json.dumps(man["sha256"],indent=1)); print(len(rows),"keys")
