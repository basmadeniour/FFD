"""A2.7 decision rules from the literature on the same data. Follows the frozen specification in the notebook (section A2.7) and reads every setting from a27_freeze.json.

Per dataset (stage 1, stored): probe, guided set G, one cv_losses call (fold-loss matrix), rae of all 13 candidates and of the P-spline, R4 bootstrap statistics.
Rules R0-R4 are evaluated at analysis time from the stored quantities (pure functions below), so every sweep is exact and free.
Modes: full | smoke | equiv | unit.   full refuses to start if the specification hash or the code hashes differ from the freeze record.
"""
import os, sys, json, time, hashlib, platform, argparse, traceback, warnings, io, contextlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("FFD_MODE", "full")
warnings.filterwarnings("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    import lib_a27 as L

FREEZE = HERE.parent / "v3" / "results" / "a27_freeze.json"
NOTEBOOK = HERE.parent / "v3" / "model.ipynb"
SPEC_START = "### A2.7 Decision rules from the literature on the same data: frozen specification"
SMOKE_SEED, CHECK_SEED = 35712, 435711
CAND = [c.name for c in L.LIB]; NC = len(CAND); KK = np.array([c.k for c in L.LIB], float); RK = np.array([c.rank for c in L.LIB], float)
XG = np.linspace(0, 10, 400)
RATIO = 1.0 / 9.0
TOL = 1e-9; SE_MIN = 1e-7; RAE_TOL = 0.02; B_R4 = 200; MAX_DROP = 10
SWEEP = dict(R0c=[0.02, 0.05, 0.1, 0.2], R0a=[0.01, 0.05, 0.2], R1=[0.25, 0.5, 1, 1.5, 2, 3], R2=[0.25, 0.5, 1, 2, 4], R3=[0.01, 0.05, 0.2, 0.5], R4=[0.25, 0.5, 1, 2, 4])
DEFAULT = ["R0", "R1", "R2", "R3", "R4"]


# ------------------------------------------------------------------ configuration and spec check
def load_freeze(path=None): return json.load(open(path or FREEZE))
def code_hashes(): return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a27.py", Path(__file__).resolve()]}
def spec_hash_from_notebook():
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "markdown" and c.source.startswith(SPEC_START)]
    assert len(cells) == 1, "specification cell not found exactly once"
    return hashlib.sha256(cells[0].source.encode()).hexdigest()
def check_spec(fz):
    h = spec_hash_from_notebook(); return h == fz["spec_sha256"], h


# ------------------------------------------------------------------ the rules (A2.7.3). Inputs: stored quantities of one dataset, restricted to the guided set G.
# Lm: (J, g) fold losses of the guided candidates; Lf: (J,) reference; k, rank: (g,); vy: population variance of y; sdy: SD of y.
def _pick(acc, k, rank, cvl):
    """Simplest accepted candidate by the frozen ordering (k, rank, cv_loss), through the frozen pick_k. Returns the index in G or -1."""
    if len(acc) == 0 or not np.any(acc): return -1
    sub = pd.DataFrame(dict(name=np.arange(len(acc)).astype(str), k=k, rank=rank, cv_loss=cvl)); padj = np.where(acc, 0.0, 1.0)
    r = L.pick_k(sub, padj, 0.05); return -1 if r is None else int(r)

def diff_se(Lm, Lf):
    J = len(Lf); d = Lm - Lf[:, None]; Delta = d.mean(0); se = np.sqrt((1.0 / J + RATIO) * np.var(d, axis=0, ddof=1)); return Delta, se

def margin(Lf, vy, c=0.05):
    fl = float(Lf.mean()); vf = max(vy - fl, 0.0); return c * vf + c * fl

def acc_R0(Lm, Lf, vy, sdy, c=0.05, alpha=0.05):
    if Lm.shape[1] == 0: return np.zeros(0, bool)
    J = len(Lf); Delta, se = diff_se(Lm, Lf); se = np.maximum(se, SE_MIN * sdy); p = stats.t.cdf((Delta - margin(Lf, vy, c)) / se, J - 1)
    ok = np.isfinite(Delta) & np.isfinite(se); p = np.where(ok, p, 1.0); return (L.bh_adjust(p) <= alpha) & ok

def acc_R1(Lm, Lf, vy, sdy, s=1.0):
    if Lm.shape[1] == 0: return np.zeros(0, bool)
    Delta, se = diff_se(Lm, Lf); se = np.maximum(se, SE_MIN * sdy); ok = np.isfinite(Delta) & np.isfinite(se); return (Delta <= s * se) & ok

def acc_R2(Lm, Lf, vy, sdy, m=1.0):
    if Lm.shape[1] == 0: return np.zeros(0, bool)
    Delta, se = diff_se(Lm, Lf); ok = np.isfinite(Delta) & np.isfinite(se); return (Delta <= m * margin(Lf, vy, 0.05)) & ok

def acc_R3(Lm, Lf, k, rank, vy, sdy, alpha=0.05):
    """Retained set of G (boolean). b = argmin of the mean fold loss over G + {f}; b retained untested; others rejected iff p <= alpha/(|G+f|-1)."""
    g = Lm.shape[1]
    if g == 0: return np.zeros(0, bool)
    J = len(Lf); A = np.column_stack([Lm, Lf]); kk = np.r_[k, np.inf]; rr = np.r_[rank, np.inf]; fin = np.isfinite(A).all(0); mean = np.where(fin, A.mean(0), np.inf)
    if not fin.any(): return np.zeros(g, bool)
    order = np.lexsort((rr, kk, mean)); b = int(order[0]); ret = np.zeros(g + 1, bool); ret[b] = True; thr = alpha / (g + 1 - 1)
    for x in range(g + 1):
        if x == b or not fin[x]: continue
        d = A[:, x] - A[:, b]; se = float(np.sqrt((1.0 / J + RATIO) * np.var(d, ddof=1)))
        if se < SE_MIN * sdy: ret[x] = True; continue                      # A2.7.3 R3: SE below 1e-7 x SD(y) means not rejected
        p = 1.0 - stats.t.cdf(d.mean() / se, J - 1)
        if not (p <= thr): ret[x] = True
    return ret[:g]

def acc_R4(q, nd, vy, e=1.0):
    """q: (g,) percentile 95 of the bootstrap distances (NaN if the bootstrap failed); nd: number of dropped resamples."""
    if len(q) == 0 or nd > MAX_DROP: return np.zeros(len(q), bool)
    return np.isfinite(q) & (q <= e * 0.05 * vy)

def decide_all(rec, cfgs):
    """rec: stored dataset record (dict). Returns {config name: index into CAND of the returned form, or -1}."""
    gi = np.array(rec["G_idx"], int); Lm = np.array(rec["Lm"], float).reshape(-1, len(gi)) if len(gi) else np.zeros((20, 0)); Lf = np.array(rec["Lf"], float)
    k, rank = KK[gi], RK[gi]; cvl = Lm.mean(0) if len(gi) else np.zeros(0); vy, sdy = rec["vy"], rec["sdy"]; out = {}
    q = np.array([np.nan if v is None else v for v in rec["r4_q95"]], float); qm = np.array([np.nan if v is None else v for v in rec["r4_mean"]], float); dc = np.array([np.nan if v is None else v for v in rec["r4_d"]], float)
    for name, (rule, par) in cfgs.items():
        if rule == "R0": acc = acc_R0(Lm, Lf, vy, sdy, par[0], par[1])
        elif rule == "R1": acc = acc_R1(Lm, Lf, vy, sdy, par)
        elif rule == "R2": acc = acc_R2(Lm, Lf, vy, sdy, par)
        elif rule == "R3": acc = acc_R3(Lm, Lf, k, rank, vy, sdy, par)
        elif rule == "R4": acc = acc_R4(q, rec["r4_ndrop"], vy, par)
        elif rule == "R4c": acc = acc_R4(dc + q - 2 * qm, rec["r4_ndrop"], vy, par)
        else: raise ValueError(rule)
        j = _pick(acc, k, rank, cvl); out[name] = -1 if j < 0 else int(gi[j])
    return out

def all_configs():
    cf = {"R0": ("R0", (0.05, 0.05)), "R1": ("R1", 1.0), "R2": ("R2", 1.0), "R3": ("R3", 0.05), "R4": ("R4", 1.0), "R4c": ("R4c", 1.0)}
    for c in SWEEP["R0c"]: cf[f"R0|c={c}"] = ("R0", (c, 0.05))
    for a in SWEEP["R0a"]: cf[f"R0|a={a}"] = ("R0", (0.05, a))
    for s in SWEEP["R1"]: cf[f"R1|s={s}"] = ("R1", s)
    for m in SWEEP["R2"]: cf[f"R2|m={m}"] = ("R2", m)
    for a in SWEEP["R3"]: cf[f"R3|a={a}"] = ("R3", a)
    for e in SWEEP["R4"]: cf[f"R4|e={e}"] = ("R4", e); cf[f"R4c|e={e}"] = ("R4c", e)
    return cf


# ------------------------------------------------------------------ stage 1: one dataset
def rae_all(x, y, lo, hi, f, den, cfg):
    """rae of every library candidate and of the P-spline fitted on all data, on the noiseless grid [0, 10]."""
    t = (x - lo) / (hi - lo); out = []
    for c in L.LIB:
        try: m = float(((L.fit_selected(c.name, x, y, lo, hi)(XG) - f) ** 2).mean() / den)
        except Exception: m = float("nan")
        out.append(m)
    mf = float(((L.PSplineBasis(0.0, 1.0, L.n_basis_for(len(x), cfg)).fit(t, y).predict((XG - lo) / (hi - lo)) - f) ** 2).mean() / den)
    return out, mf

def r4_stats(x, y, G, lo, hi, n, cfg, rng):
    """d_c on the observed-range grid; bootstrap distribution of d_c* (B=200, both curves refit, same resamples for every candidate)."""
    t = (x - lo) / (hi - lo); tg = np.linspace(0.0, 1.0, 400); basis = L.PSplineBasis(0.0, 1.0, L.n_basis_for(n, cfg))
    gf = basis.fit(t, y).predict(tg); d = np.array([float(np.mean((c.fit(1.0 + 9.0 * t, y)(1.0 + 9.0 * tg) - gf) ** 2)) for c in G])
    D = np.full((B_R4, len(G)), np.nan)
    for b in range(B_R4):
        idx = rng.integers(0, n, n); tb, yb = t[idx], y[idx]
        try:
            gfb = basis.fit(tb, yb).predict(tg); D[b] = [float(np.mean((c.fit(1.0 + 9.0 * tb, yb)(1.0 + 9.0 * tg) - gfb) ** 2)) for c in G]
        except Exception: pass
    bad = ~np.isfinite(D).all(1); nd = int(bad.sum()); Dg = D[~bad]
    if len(Dg) == 0: return d, np.full(len(G), np.nan), np.full(len(G), np.nan), nd
    return d, np.quantile(Dg, 0.95, axis=0), Dg.mean(0), nd

def run_core(x, y, sigma, truth, key, seed, nb):
    """Streams: data (key); probe then CV (key,999) as the frozen select_form; R4 bootstrap (key,71)."""
    cfg = L.Config(seed=seed, n_boot=nb); n = len(y); assert (cfg.cv_folds, cfg.cv_repeats) == (10, 2), "CV settings differ from the freeze record"
    f = L.true_curve(truth, XG); den = float(f.var() if truth != "constant" else sigma ** 2)
    prng = L.dataset_rng(*key, 999, seed=seed); lo, hi = float(x.min()), float(x.max()); t = (x - lo) / (hi - lo)
    probe = L.shape_probe(x, y, cfg, prng); guided = L.propose(L.characterize(probe, cfg)); G = [c for c in L.LIB if c.name in guided]
    Ld, Lf, _ = L.cv_losses(t, y, G, cfg, prng); Lm = np.column_stack([Ld[c.name] for c in G]) if G else np.zeros((len(Lf), 0))
    rae, raef = rae_all(x, y, lo, hi, f, den, cfg)
    rec = dict(truth=truth, cls=L.TRUTH_CLASS[truth], n=n, den=den, G_idx=[CAND.index(c.name) for c in G], Lm=Lm.ravel().tolist(), Lf=Lf.tolist(), vy=float(np.var(y)), sdy=float(np.std(y)), rae=rae, rae_f=raef, r4_err=None)
    try:
        d, q, qm, nd = r4_stats(x, y, G, lo, hi, n, cfg, L.dataset_rng(*key, 71, seed=seed)) if G else (np.zeros(0), np.zeros(0), np.zeros(0), 0)
    except Exception as e:
        rec["r4_err"] = f"{type(e).__name__}: {e}"; d = q = qm = np.full(len(G), np.nan); nd = B_R4 + 1
    nn = lambda a: [None if not np.isfinite(v) else float(v) for v in a]
    rec.update(r4_d=nn(d), r4_q95=nn(q), r4_mean=nn(qm), r4_ndrop=int(nd), status="ok"); return rec

def run_one(truth, n, snr, rep, seed, nb):
    ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    x, y, sigma = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); rec = run_core(x, y, sigma, truth, key, seed, nb); rec.update(snr=snr, rep=rep); return rec

def ds_path(outdir, truth, n, snr, rep):
    ti = list(L.TRUTH_FN).index(truth); return outdir / "datasets" / f"ds_{ti:02d}_{n}_{int(snr * 10)}_{rep:03d}.json"

def run_job(job, outdir, seed, nb):
    truth, n, snr, rep = job; p = ds_path(outdir, truth, n, snr, rep); t0 = time.time(); history = []
    if p.exists():
        old = json.loads(p.read_text()); history = old.get("error_history", []) + ([dict(error=old["record"].get("error"), trace=old.get("trace"))] if old["record"]["status"] == "error" else [])
    try:
        for attempt in range(2):                                   # one retry with the same streams (A2.7.7); a persistent error stops the analysis and is documented
            try: rec = run_one(truth, n, snr, rep, seed, nb); break
            except Exception as e1:
                history.append(dict(error=f"{type(e1).__name__}: {e1}", trace=traceback.format_exc()))
                if attempt == 1: raise
        out = dict(record=rec, seconds=time.time() - t0, seed=seed, error_history=history)
    except Exception as e:
        out = dict(record=dict(truth=truth, n=n, snr=snr, rep=rep, status="error", error=f"{type(e).__name__}: {e}"), seconds=time.time() - t0, seed=seed, trace=traceback.format_exc(), error_history=history)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o))); os.replace(tmp, p)
    return out["record"]["status"]

def pending_jobs(outdir, jobs, retry_errors=False):
    todo = []
    for j in jobs:
        p = ds_path(outdir, *j)
        if not p.exists(): todo.append(j); continue
        if retry_errors and json.loads(p.read_text())["record"]["status"] == "error": todo.append(j)
    return todo

def make_jobs(truths, ns, snrs, reps): return [(tr, n, s, r) for tr in truths for n in ns for s in snrs for r in range(reps)]

def run_all(jobs, outdir, seed, nb, n_jobs=2, batch=40, stop_after=None, retry_errors=False, log=print):
    from joblib import Parallel, delayed
    (outdir / "datasets").mkdir(parents=True, exist_ok=True)
    todo = pending_jobs(outdir, jobs, retry_errors); log(f"{len(jobs)} datasets in design, {len(jobs) - len(todo)} already done, {len(todo)} to run"); done = 0; t0 = time.time()
    for i in range(0, len(todo), batch):
        b = todo[i:i + batch]
        if stop_after is not None and done >= stop_after: log(f"stopping after {done} (test of resumption)"); return False
        if stop_after is not None: b = b[: max(0, stop_after - done)]
        st = Parallel(n_jobs=n_jobs)(delayed(run_job)(j, outdir, seed, nb) for j in b); done += len(b)
        log(f"  {done}/{len(todo)} done ({time.time() - t0:.0f}s); statuses {pd.Series(st).value_counts().to_dict()}")
    return True

def load_records(outdir, seed=None):
    R, S, eh = [], 0.0, 0
    for p in sorted((outdir / "datasets").glob("ds_*.json")):
        o = json.loads(p.read_text()); assert seed is None or o["seed"] == seed, f"{p.name}: stored seed {o['seed']} differs from {seed}"; r = o["record"]; r["seconds"] = o["seconds"]; S += o["seconds"]; r["ever_error"] = bool(o.get("error_history")) or r["status"] == "error" or bool(r.get("r4_err")); eh += int(r["ever_error"]); R.append(r)
    return R, S, eh


# ------------------------------------------------------------------ analysis (A2.7.4, A2.7.5)
def build(R, cfgs):
    """Arrays over datasets sorted by (truth, n, snr, rep). Returns dict with ret (name -> (N,) index), ADQ, Gm, E, cell id."""
    R = sorted(R, key=lambda r: (list(L.TRUTH_FN).index(r["truth"]), r["n"], r["snr"], r["rep"])); N = len(R)
    rae = np.array([r["rae"] for r in R], float); ADQ = np.isfinite(rae) & (rae <= RAE_TOL + 1e-15); Gm = np.zeros((N, NC), bool)
    for i, r in enumerate(R): Gm[i, r["G_idx"]] = True
    E = (ADQ & Gm).any(1); ret = {name: np.empty(N, int) for name in cfgs}
    for i, r in enumerate(R):
        o = decide_all(r, cfgs)
        for name in cfgs: ret[name][i] = o[name]
    cells = pd.Series([(r["truth"], r["n"], r["snr"]) for r in R]); cid = cells.astype("category").cat.codes.values
    meta = pd.DataFrame(dict(truth=[r["truth"] for r in R], cls=[r["cls"] for r in R], n=[r["n"] for r in R], snr=[r["snr"] for r in R], rep=[r["rep"] for r in R]))
    return dict(R=R, N=N, ADQ=ADQ, Gm=Gm, E=E, ret=ret, cid=cid, meta=meta, rae=rae)

def per_dataset(A, name):
    N = A["N"]; r = A["ret"][name]; returned = r >= 0; adq = np.zeros(N, bool); adq[returned] = A["ADQ"][np.where(returned)[0], r[returned]]
    fs = returned & ~adq; pw = A["E"] & returned & adq
    # parsimony: minimum-k adequate candidate in G (ties by rank)
    kmin = np.full(N, -1)
    for i in np.where(A["E"])[0]:
        c = np.where(A["ADQ"][i] & A["Gm"][i])[0]; kmin[i] = c[np.lexsort((RK[c], KK[c]))[0]]
    rr = np.maximum(r, 0); km = np.maximum(kmin, 0)                          # candidates with equal (k, rank) are tied; the minimum is the (k, rank) pair
    pars = A["E"] & returned & (KK[rr] == KK[km]) & (RK[rr] == RK[km]); kgap = np.where(A["E"] & returned, KK[rr] - KK[km], np.nan)
    return dict(returned=returned, adq=adq, fs=fs, pw=pw, pars=pars, kgap=kgap)

def summarize(A, name, mask=None):
    d = per_dataset(A, name); m = np.ones(A["N"], bool) if mask is None else mask; E = A["E"] & m; ret = d["returned"] & m
    far = (A["meta"]["cls"].values == "far") & m
    return dict(N=int(m.sum()), returned=float(ret.sum() / m.sum()), abstention=float(1 - ret.sum() / m.sum()), FS=float((d["fs"] & m).sum() / m.sum()), adequacy_returned=float((d["adq"] & ret).sum() / ret.sum()) if ret.any() else np.nan,
                E_share=float(E.sum() / m.sum()), Pow=float((d["pw"] & m).sum() / E.sum()) if E.any() else np.nan, returned_far=float((d["returned"] & far).sum() / far.sum()) if far.any() else np.nan,
                parsimony_exact=float((d["pars"] & m).sum() / (E & d["returned"]).sum()) if (E & d["returned"]).any() else np.nan, mean_k_gap=float(np.nanmean(np.where(m, d["kgap"], np.nan))) if np.isfinite(d["kgap"][m]).any() else np.nan)

def agreement(A, name):
    a, b = A["ret"][name], A["ret"]["R0"]; ab = b < 0
    return dict(same_as_R0=float((a == b).mean()), same_as_R0_when_both_return=float((a[(a >= 0) & (b >= 0)] == b[(a >= 0) & (b >= 0)]).mean()) if ((a >= 0) & (b >= 0)).any() else np.nan, returns_when_R0_abstains=float((a[ab] >= 0).mean()) if ab.any() else np.nan)

def boot_ratio(A, names, B, seed_seq):
    """Paired stratified bootstrap (datasets resampled within cells). Returns {name: (FS_b, Pow_b)}; ratios of sums recomputed each replicate."""
    cid = A["cid"]; cells = np.unique(cid); members = [np.where(cid == c)[0] for c in cells]; sizes = {len(m) for m in members}; assert sizes == {50}, sizes
    M = np.stack(members); rng = np.random.default_rng(np.random.SeedSequence(seed_seq)); pd_ = {nm: per_dataset(A, nm) for nm in names}; N = A["N"]; E = A["E"].astype(float)
    FS = {nm: np.empty(B) for nm in names}; PW = {nm: np.empty(B) for nm in names}; fsv = {nm: pd_[nm]["fs"].astype(float) for nm in names}; pwv = {nm: pd_[nm]["pw"].astype(float) for nm in names}
    for b in range(B):
        idx = M[np.arange(len(cells))[:, None], rng.integers(0, 50, (len(cells), 50))].ravel(); Eb = E[idx].sum()
        for nm in names: FS[nm][b] = fsv[nm][idx].sum() / N; PW[nm][b] = pwv[nm][idx].sum() / Eb if Eb > 0 else np.nan
    return FS, PW

def read_delta(point, lo, hi, kind):
    """Readings with the +/-2 point convention (tolerance TOL). kind 'FS': positive = less safe; 'Pow': positive = more power."""
    s = 0.02
    if kind == "FS":
        if lo > TOL and point >= s - TOL: return "less safe"
        if hi < -TOL and point <= -s + TOL: return "safer"
    else:
        if lo > TOL and point >= s - TOL: return "more power"
        if hi < -TOL and point <= -s + TOL: return "less power"
    if lo >= -s - TOL and hi <= s + TOL: return "same"
    return "indeterminate"

def combine(fs_read, pw_read):
    safer_or_same = fs_read in ("safer", "same"); more_or_same = pw_read in ("more power", "same"); less_safe_or_same = fs_read in ("less safe", "same"); less_or_same = pw_read in ("less power", "same")
    if safer_or_same and more_or_same and not (fs_read == "same" and pw_read == "same"): return "baseline dominates"
    if less_safe_or_same and less_or_same and not (fs_read == "same" and pw_read == "same"): return "pipeline dominates"
    if (fs_read == "safer" and pw_read == "less power") or (fs_read == "less safe" and pw_read == "more power"): return "trade-off"
    return "not established"

def frontier_dominates(d_fs, d_pw):
    return bool(d_fs <= 0.005 + TOL and d_pw >= -0.005 - TOL and (d_fs <= -0.02 + TOL or d_pw >= 0.02 - TOL))

def analyse(R, B, seed_seq, log=print):
    cfgs = all_configs(); A = build(R, cfgs); names = list(cfgs)
    summ = {nm: summarize(A, nm) for nm in names}; agree = {nm: agreement(A, nm) for nm in DEFAULT + ["R4c"]}
    FS, PW = boot_ratio(A, DEFAULT, B, seed_seq); boot = {}; readings = {}
    for nm in DEFAULT[1:]:
        dfs, dpw = FS[nm] - FS["R0"], PW[nm] - PW["R0"]; pf, pp = summ[nm]["FS"] - summ["R0"]["FS"], summ[nm]["Pow"] - summ["R0"]["Pow"]
        lf, hf = np.nanpercentile(dfs, [2.5, 97.5]); lp, hp = np.nanpercentile(dpw, [2.5, 97.5]); rf, rp = read_delta(pf, lf, hf, "FS"), read_delta(pp, lp, hp, "Pow")
        boot[nm] = dict(dFS=pf, dFS_lo=float(lf), dFS_hi=float(hf), dPow=pp, dPow_lo=float(lp), dPow_hi=float(hp), n_nan_pow=int(np.isnan(dpw).sum())); readings[nm] = dict(FS=rf, Pow=rp, combined=combine(rf, rp))
    cnt = pd.Series([v["combined"] for v in readings.values()]).value_counts().reindex(["baseline dominates", "pipeline dominates", "trade-off", "not established"], fill_value=0).to_dict(); H1 = not any(v["combined"] == "baseline dominates" for v in readings.values())
    base = [nm for nm in names if nm.split("|")[0] in ("R1", "R2", "R3", "R4")]; base_c = [nm for nm in names if nm.split("|")[0] == "R4c"]; r0 = summ["R0"]
    h2 = {nm: dict(dFS=summ[nm]["FS"] - r0["FS"], dPow=summ[nm]["Pow"] - r0["Pow"]) for nm in base}; fdom = [nm for nm, v in h2.items() if frontier_dominates(v["dFS"], v["dPow"])]
    h2c = {nm: frontier_dominates(summ[nm]["FS"] - r0["FS"], summ[nm]["Pow"] - r0["Pow"]) for nm in base_c}
    r0_cfgs = [nm for nm in names if nm.startswith("R0|")]
    h2_vs_r0sweep = {t: [nm for nm in base if frontier_dominates(summ[nm]["FS"] - summ[t]["FS"], summ[nm]["Pow"] - summ[t]["Pow"])] for t in r0_cfgs}
    strata = {}
    for nm in DEFAULT + ["R4c"]:
        strata[nm] = {}
        for lab, col in [("cls", "cls"), ("n", "n"), ("snr", "snr")]:
            for v in sorted(A["meta"][col].unique()): strata[nm][f"{lab}={v}"] = summarize(A, nm, (A["meta"][col].values == v))
    cv = {}                                                       # R2 containment (structural fact stated in A2.7.3) and R0 abstention
    r0r, r2r = per_dataset(A, "R0")["returned"], per_dataset(A, "R2")["returned"]; cv["R0_returned_but_R2_not"] = int((r0r & ~r2r).sum())
    cv["R2_returns_simpler_or_equal_when_R0_returns"] = bool(r2r[r0r].all() and np.all(KK[A["ret"]["R2"][r0r]] <= KK[A["ret"]["R0"][r0r]]))
    errs = dict(datasets_with_nonfinite_rae_in_G=int(sum(1 for r in A['R'] if any(not np.isfinite(r['rae'][g]) for g in r['G_idx']))), datasets_with_nonfinite_rae_f=int(sum(1 for r in A['R'] if not np.isfinite(r['rae_f']))), datasets_with_r4_drops=int(sum(1 for r in A['R'] if 0 < r['r4_ndrop'] <= B_R4)), r4_failed=int(sum(1 for r in A["R"] if r.get("r4_err"))), r4_over_drop=int(sum(1 for r in A["R"] if r["r4_ndrop"] > MAX_DROP)), r4_mean_dropped=float(np.mean([min(r["r4_ndrop"], B_R4) for r in A["R"]])), N=A["N"])
    return dict(summary=summ, agreement=agree, bootstrap=boot, readings=readings, reading_counts=cnt, H1_holds=bool(H1), H2_frontier_dominating_configs=fdom, H2_holds=bool(len(fdom) == 0), H2_by_config=h2, R4c_frontier_dominates_descriptive=h2c, H2_vs_R0_sweep=h2_vs_r0sweep, strata=strata, checks=cv, errors=errs, E_by_class_n=A["meta"].assign(E=A["E"]).groupby(["cls", "n"])["E"].mean().round(4).to_dict().__repr__())

def save_all(R, outdir, fz, mode, seed, B, started, secs, spec_ok, spec_hash, errors, ever_error):
    res = analyse(R, B, fz["config"]["bootstrap_seed_sequence"] if mode == "full" else [seed, 99]); res.update(mode=mode, seed=seed, bootstrap_B=B, started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds_total=secs, spec_sha256_in_notebook=spec_hash, spec_hash_matches_freeze=spec_ok,
                                                                                                                  library_files_sha256=code_hashes(), freeze_record=fz, errors_dataset_level=errors, datasets_that_ever_raised_an_error=ever_error, python=platform.python_version(), platform=platform.platform())
    pd.DataFrame([dict(config=k, **v) for k, v in res["summary"].items()]).to_csv(outdir / "rule_summary.csv", index=False)
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in R]).drop(columns=["Lm", "Lf", "rae", "r4_d", "r4_q95", "r4_mean", "G_idx"], errors="ignore").to_csv(outdir / "dataset_level.csv", index=False)
    (outdir / "a27_results.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))); return res


# ------------------------------------------------------------------ tests (A2.7.8)
def test_unit():
    # margin with V_f: var(y) > L_flex
    Lf = np.full(20, 0.5); assert abs(margin(Lf, 2.0) - (0.05 * 1.5 + 0.05 * 0.5)) < 1e-15 and abs(margin(Lf, 0.3) - 0.025) < 1e-15
    rng = np.random.default_rng(0); J = 20; Lf = 1.0 + 0.02 * rng.standard_normal(J)
    A_ok = Lf - 0.001 + 0.002 * rng.standard_normal(J); A_bad = Lf + 0.5 + 0.01 * rng.standard_normal(J); A_mid = Lf + 0.18 + 0.05 * rng.standard_normal(J)
    Lm = np.column_stack([A_ok, A_bad, A_mid]); vy, sdy = 4.0, 2.0
    r0 = acc_R0(Lm, Lf, vy, sdy); assert r0.tolist() == [True, False, False], r0
    assert acc_R1(Lm, Lf, vy, sdy).tolist()[:2] == [True, False] and acc_R2(Lm, Lf, vy, sdy, 1.0).tolist() == [True, False, True] and acc_R2(Lm, Lf, vy, sdy, 0.1).tolist() == [True, False, False]       # delta = 0.05*3+0.05=0.2
    assert not acc_R0(Lm, Lf, vy, sdy, 0.0001, 0.05)[2] and acc_R1(Lm, Lf, vy, sdy, 1000).tolist() == [True, True, True]
    # R2 containment on random tables: accepted set of R0 inside that of R2
    for s in range(200):
        r = np.random.default_rng(s); Lf_ = 1 + 0.1 * r.random(J); Lm_ = Lf_[:, None] + r.normal(0.05 * r.random(5), 0.03 * (1 + r.random(5)), (J, 5)); v = 1 + 2 * r.random()
        a0, a2 = acc_R0(Lm_, Lf_, v, 1.0), acc_R2(Lm_, Lf_, v, 1.0, 1.0); assert not np.any(a0 & ~a2), s
    # R3: b in G is retained; flexible best and all rejected -> abstain; ties
    k = np.array([1, 2, 3]); rk = np.array([1, 2, 3]); Lf3 = Lf.copy(); nz = lambda sd=0.01: sd * np.random.default_rng(5).standard_normal((J, 3))
    Lm3 = np.column_stack([Lf + 0.3, Lf - 0.2, Lf + 0.5]) + nz(); ret = acc_R3(Lm3, Lf3, k, rk, 4.0, 2.0); assert ret[1] and not ret[0] and not ret[2], ret                    # b = candidate 2 (best), others clearly worse
    Lm3b = np.column_stack([Lf + 0.3, Lf + 0.4, Lf + 0.5]) + nz(); ret = acc_R3(Lm3b, Lf3, k, rk, 4.0, 2.0); assert not ret.any(), ret                                           # b = f and all candidates rejected: abstain
    Lm3c = np.column_stack([Lf + 0.001 * np.sin(np.arange(J)), Lf + 0.4, Lf + 0.5]) + nz(); ret = acc_R3(Lm3c, Lf3, k, rk, 4.0, 2.0); assert ret[0] and not ret[1], ret          # nearly equal to f: retained
    assert acc_R3(np.column_stack([Lf + 0.3] * 3), Lf, k, rk, 4.0, 2.0).all()          # constant difference: SE = 0 means not rejected (A2.7.3)
    # R3 more liberal with larger alpha
    assert acc_R3(Lm, Lf, np.array([1, 2, 3]), np.array([1, 2, 3]), vy, sdy, 0.5).sum() >= acc_R3(Lm, Lf, np.array([1, 2, 3]), np.array([1, 2, 3]), vy, sdy, 0.01).sum()
    # R4
    q = np.array([0.01, 0.5, 0.3]); assert acc_R4(q, 0, 4.0).tolist() == [True, False, False] and acc_R4(q, 11, 4.0).tolist() == [False] * 3 and acc_R4(q, 0, 4.0, 2.0).tolist() == [True, False, True]
    assert acc_R4(np.array([np.nan, 0.01]), 0, 4.0).tolist() == [False, True]
    # selection order: simplest accepted by (k, rank, cv_loss) through pick_k
    assert _pick(np.array([True, True, False]), np.array([3, 2, 1]), np.array([5, 4, 3]), np.array([1., 2., 3.])) == 1 and _pick(np.array([False, False]), np.array([1, 2]), np.array([1, 2]), np.array([1., 2.])) == -1
    # read / combine
    assert read_delta(0.03, 0.01, 0.05, "FS") == "less safe" and read_delta(-0.03, -0.05, -0.01, "FS") == "safer" and read_delta(0.0, -0.01, 0.01, "FS") == "same" and read_delta(0.03, -0.01, 0.07, "FS") == "indeterminate"
    assert combine("safer", "more power") == "baseline dominates" and combine("same", "more power") == "baseline dominates" and combine("same", "same") == "not established" and combine("less safe", "less power") == "pipeline dominates"
    assert combine("safer", "less power") == "trade-off" and combine("less safe", "more power") == "trade-off" and combine("indeterminate", "more power") == "not established"
    assert frontier_dominates(-0.03, -0.004) and not frontier_dominates(-0.03, -0.01) and not frontier_dominates(0.004, 0.01) and frontier_dominates(0.0, 0.03) and not frontier_dominates(0.0, 0.0)
    print("unit tests passed")

def test_streams_and_equiv(n_check=30):
    """R0 from the stored fold-loss matrix reproduces the stored A1.4 decisions, differences and standard errors (seed 17320); the CV over G alone has the same folds as the frozen CV over all 13."""
    d = HERE.parent / "a14" / "out_full" / "datasets"; files = sorted(d.glob("ds_*.json")); rng = np.random.default_rng(77); pick = [files[i] for i in rng.choice(len(files), n_check, replace=False)]; seed = 17320; nret = 0
    for p in pick:
        old = json.loads(p.read_text()); rc = old["record"]; truth, n, snr, rep = rc["truth"], rc["n"], rc["snr"], rc["rep"]; ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
        x, y, sg = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); rec = run_core(x, y, sg, truth, key, seed, 100)
        o = decide_all(rec, {"R0": ("R0", (0.05, 0.05))})["R0"]; sel = None if o < 0 else CAND[o]; assert sel == rc["selected"], (p.name, sel, rc["selected"])
        gi = np.array(rec["G_idx"]); Lm = np.array(rec["Lm"]).reshape(-1, len(gi)); Lf = np.array(rec["Lf"]); Delta, se = diff_se(Lm, Lf)
        for c in old["candidates"]:
            if c["cand"] in [CAND[g] for g in gi]:
                j = [CAND[g] for g in gi].index(c["cand"]); assert abs(Delta[j] - c["diff"]) < 1e-12 and abs(se[j] - c["se"]) < 1e-12, (p.name, c["cand"])
        nret += int(sel is not None)
        # rae of the returned candidate vs the stored A1.4 true difference T = rae_c*den - rae_f*den
        if sel is not None:
            c = [c for c in old["candidates"] if c["cand"] == sel][0]; T = (rec["rae"][o] - rec["rae_f"]) * rec["den"]; assert (np.isfinite(T) and abs(T - c["true_diff"]) < 1e-10) or (not np.isfinite(T) and not np.isfinite(c["true_diff"])), (p.name, T, c["true_diff"])
    print(f"equivalence: R0 reproduces A1.4 on {len(pick)} stored datasets ({nret} with a returned form); diff, se and T equal")

def test_resume_and_errors():
    import tempfile
    out = Path(tempfile.mkdtemp()); jobs = make_jobs(["constant"], [100], [8], 3); run_all(jobs, out, SMOKE_SEED, 20, n_jobs=1, stop_after=1, log=lambda m: None); assert len(list((out / "datasets").glob("*.json"))) == 1
    run_all(jobs, out, SMOKE_SEED, 20, n_jobs=1, log=lambda m: None); assert len(list((out / "datasets").glob("*.json"))) == 3; R, S, eh = load_records(out); assert len(R) == 3 and all(r["status"] == "ok" for r in R)
    print("resumption test passed")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["full", "smoke", "equiv", "unit"]); ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true"); ap.add_argument("--out", default=None); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--freeze", default=None); a = ap.parse_args()
    if a.mode == "unit": test_unit(); test_resume_and_errors(); sys.exit()
    if a.mode == "equiv": test_streams_and_equiv(); sys.exit()
    fz = load_freeze(a.freeze); cfgd = fz["config"]; spec_ok, spec_hash = check_spec(fz); started = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.mode == "full":
        assert cfgd["bootstrap_seed_sequence"] == [35711, 99] and cfgd["bootstrap_B"] == 2000 and cfgd["r4_B"] == B_R4 and cfgd["r4_max_drop"] == MAX_DROP and cfgd["rae_tol"] == RAE_TOL, "configuration differs from the specification"
        if not spec_ok: sys.exit(f"STOP: specification hash {spec_hash} differs from the freeze record {fz['spec_sha256']}")
        if code_hashes() != fz.get("code_sha256"): sys.exit(f"STOP: code hashes {code_hashes()} differ from the freeze record {fz.get('code_sha256')}")
        seed, truths, ns, snrs, reps, B = cfgd["seed"], list(L.TRUTH_FN), cfgd["n_list"], cfgd["snr_list"], cfgd["datasets_per_cell"], cfgd["bootstrap_B"]; outdir = Path(a.out or HERE / "out_full")
    else:
        seed = SMOKE_SEED; assert seed != cfgd["seed"] and seed not in cfgd["excluded_seeds"]
        truths, ns, snrs, reps, B = list(L.TRUTH_FN)[:6], [100, 300], [8], 50, 200; outdir = Path(a.out or HERE / "out_smoke")
    outdir.mkdir(parents=True, exist_ok=True); logf = open(outdir / "run.log", "a")
    def log(m): s = f"[{time.strftime('%H:%M:%S')}] {m}"; print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"mode={a.mode} seed={seed} spec_hash_matches_freeze={spec_ok}")
    jobs = make_jobs(truths, ns, snrs, reps)
    finished = run_all(jobs, outdir, seed, cfgd["probe_n_boot"], n_jobs=a.jobs, stop_after=a.stop_after, retry_errors=a.retry_errors, log=log)
    if finished:
        R, secs, ever_error = load_records(outdir, seed)
        if {(r['truth'], r['n'], r['snr'], r['rep']) for r in R} != set(jobs): sys.exit(f"dataset keys differ from the design: {len(R)} files, {len(jobs)} jobs")
        errors = sum(1 for r in R if r["status"] == "error"); log(f"datasets {len(R)}, errors {errors}, datasets that ever raised an error or had an R4 failure: {ever_error}; seconds per dataset {secs / len(R):.1f}")
        if errors: sys.exit("STOP: technical errors in the decision stage (A2.7.7); see the dataset files")
        if a.mode == "smoke":
            import copy
            R = [r for r in R]                               # smoke: strata of 50 are not complete across cells; bootstrap requires M = 50 per cell, which the smoke design satisfies
        res = save_all(R, outdir, fz, a.mode, seed, B, started, secs, spec_ok, spec_hash, errors, ever_error)
        log("reading counts: " + json.dumps(res["reading_counts"]) + f"; H1 {res['H1_holds']}; H2 {res['H2_holds']}"); log("saved")
