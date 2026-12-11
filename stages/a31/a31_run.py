"""A3.1 robustness of the frozen rule to heteroscedastic errors (C1, C1'), heavy tails (C2) and a non-uniform design (C3), against a control (C0).
Follows the frozen specification in the notebook (section A3.1). Every setting comes from a31_freeze.json.
Modes: full | smoke | equiv | unit.   full refuses to start if the specification hash or the code hashes differ from the freeze record."""
import os, sys, json, time, hashlib, platform, argparse, traceback, warnings, io, contextlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    import lib_a31 as L

FREEZE = HERE.parent / "v3" / "results" / "a31_freeze.json"
NOTEBOOK = HERE.parent / "v3" / "model.ipynb"
SPEC_START = "### A3.1 Robustness to departures from the base error model: frozen specification"
SMOKE_SEED, CHECK_SEED = 24602, 424601
CAND = [c.name for c in L.LIB]; NC = len(CAND)
CONDS = ["C0", "C1", "C1p", "C2", "C3"]; DEPARTURES = ["C1", "C1p", "C2", "C3"]
M = 50
XG = np.linspace(0, 10, 400)
TG = np.linspace(0, 1, 100001)
FCDF = 0.6 * stats.beta.cdf(TG, 2, 8) + 0.4 * stats.beta.cdf(TG, 8, 2)
PDF_G = (0.6 * stats.beta.pdf(XG / 10, 2, 8) + 0.4 * stats.beta.pdf(XG / 10, 8, 2)) / 10
W_C3 = PDF_G / PDF_G.sum(); W_UNI = np.full(len(XG), 1.0 / len(XG))


# ------------------------------------------------------------------ configuration and spec check
def load_freeze(path=None): return json.load(open(path or FREEZE))
def code_hashes(): return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a31.py", Path(__file__).resolve()]}
def spec_hash_from_notebook():
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "markdown" and c.source.startswith(SPEC_START)]
    assert len(cells) == 1, "specification cell not found exactly once"
    return hashlib.sha256(cells[0].source.encode()).hexdigest()
def check_spec(fz): h = spec_hash_from_notebook(); return h == fz["spec_sha256"], h


# ------------------------------------------------------------------ data
def s_inc(x): return np.sqrt(0.2 + 1.6 * (np.asarray(x) / 10.0))
def s_dec(x): return np.sqrt(1.8 - 1.6 * (np.asarray(x) / 10.0))
def Q(u): return np.interp(u, FCDF, TG)

def draws(key, n, seed):
    rng = L.dataset_rng(*key, seed=seed); u = rng.random(n); z = rng.standard_normal(n)
    V = L.dataset_rng(*key, 777, seed=seed).chisquare(3, n)
    return u, z, V

def condition_data(cond, truth, u, z, V, snr):
    """x, y, sigma, eps for one condition from the shared draws."""
    sigma = 1.0 if truth == "constant" else 1.0 / np.sqrt(snr)
    x = 10.0 * Q(u) if cond == "C3" else 10.0 * u
    eps = sigma * (z * s_inc(x) if cond == "C1" else z * s_dec(x) if cond == "C1p" else z / np.sqrt(V) if cond == "C2" else z)
    return x, L.true_curve(truth, x) + eps, sigma, eps


# ------------------------------------------------------------------ one condition
def frozen_pipeline(x, y, cfg, prng):
    lo, hi = float(x.min()), float(x.max()); t = (x - lo) / (hi - lo)
    probe = L.shape_probe(x, y, cfg, prng); guided = L.propose(L.characterize(probe, cfg))
    tab = L.evaluate_candidates(t, y, L.LIB, cfg, prng).set_index("name", drop=False)
    J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    sub = tab.loc[[a for a in tab.index if a in guided]]; sel = None
    if len(sub):
        p = stats.t.cdf((sub["diff"].values - (0.05 * vf + 0.05 * fl)) / sub["se"].values, J - 1)
        sel = L.pick_k(sub.assign(p=p), L.bh_adjust(p), cfg.alpha)
    return dict(tab=tab, guided=guided, sel=sel, J=J, lo=lo, hi=hi)

def targets_all(x, y, truth, f, cfg, w):
    """T (weights w on the noiseless grid) and the uniform-grid T, MSE of every candidate (weights w), for fits on all points; also the weighted signal variance."""
    lo, hi = float(x.min()), float(x.max()); t = (x - lo) / (hi - lo)
    sqf = (L.PSplineBasis(0.0, 1.0, L.n_basis_for(len(x), cfg)).fit(t, y).predict((XG - lo) / (hi - lo)) - f) ** 2; mfw, mfu = float(np.sum(w * sqf)), float(sqf.mean())
    T, Tu, Mw, Mu = {}, {}, {}, {}
    for a in CAND:
        sq = (L.fit_selected(a, x, y, lo, hi)(XG) - f) ** 2; Mw[a] = float(np.sum(w * sq)); Mu[a] = float(sq.mean()); T[a] = Mw[a] - mfw; Tu[a] = Mu[a] - mfu
    return T, Tu, Mw, Mu

def run_condition(cond, truth, n, snr, rep, seed, nb, u, z, V, key, delta_rel=0.05, alpha=0.05):
    cfg = L.Config(seed=seed, n_boot=nb, delta_rel=delta_rel, alpha=alpha); assert (cfg.cv_folds, cfg.cv_repeats) == (10, 2), "CV settings differ from the freeze record"
    x, y, sigma, eps = condition_data(cond, truth, u, z, V, snr); f = L.true_curve(truth, XG); w = W_C3 if cond == "C3" else W_UNI
    r = frozen_pipeline(x, y, cfg, L.dataset_rng(*key, 999, seed=seed)); tq = stats.t.ppf(1 - cfg.alpha, r["J"] - 1)
    T, Tu, Mw, Mu = targets_all(x, y, truth, f, cfg, w); tab = r["tab"]; sel = r["sel"]
    var_sig = float(np.sum(w * (f - np.sum(w * f)) ** 2)); den = sigma ** 2 if truth == "constant" else var_sig; den_u = sigma ** 2 if truth == "constant" else float(f.var())
    cands = []
    for a in CAND:
        d, s = float(tab.loc[a, "diff"]), float(tab.loc[a, "se"])
        cands.append(dict(truth=truth, n=n, snr=snr, rep=rep, cond=cond, cand=a, guided=bool(a in r["guided"]), returned=bool(a == sel), diff=d, se=s, U=d + tq * s, T=T[a], Tu=Tu[a]))
    assert all(np.isfinite(c[k]) for c in cands for k in ["diff", "se", "U"]) and all(c["se"] > 0 for c in cands), "non-finite CV quantity or SE <= 0"      # a recorded error, retried
    ee = eps / sigma
    rec = dict(truth=truth, cls=L.TRUTH_CLASS[truth], n=n, snr=snr, rep=rep, cond=cond, status="abstained" if sel is None else "ok", sel=sel, n_guided=len(r["guided"]), J=r["J"], den=den, den_u=den_u,
               kurt=float(stats.kurtosis(ee, fisher=False)), max_abs_eps=float(np.abs(ee).max()), beyond6=bool((np.abs(ee) > 6).any()), sigma=sigma, var_sig=var_sig)
    if sel is not None:
        c = [c for c in cands if c["cand"] == sel][0]
        rec.update(diff=c["diff"], se=c["se"], U=c["U"], T=c["T"], Tu=c["Tu"], cov=bool(c["T"] <= c["U"]), cov_u=bool(c["Tu"] <= c["U"]), rae=Mw[sel] / den, rae_u=Mu[sel] / den_u)
        rec["fs"] = bool(not (rec["rae"] <= 0.02)); rec["fs_u"] = bool(not (rec["rae_u"] <= 0.02))
    else: rec.update(diff=np.nan, se=np.nan, U=np.nan, T=np.nan, Tu=np.nan, cov=False, cov_u=False, rae=np.nan, rae_u=np.nan, fs=False, fs_u=False)
    return rec, cands

def run_one(truth, n, snr, rep, seed, nb, delta_rel=0.05, alpha=0.05, conds=CONDS):
    ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep); u, z, V = draws(key, n, seed); out = {}
    for c in conds: out[c] = run_condition(c, truth, n, snr, rep, seed, nb, u, z, V, key, delta_rel, alpha)
    return out

def ds_path(outdir, truth, n, snr, rep):
    ti = list(L.TRUTH_FN).index(truth); return outdir / "datasets" / f"ds_{ti:02d}_{n}_{int(snr * 10)}_{rep:03d}.json"

def run_job(job, outdir, seed, nb, cfgd):
    truth, n, snr, rep = job; p = ds_path(outdir, truth, n, snr, rep); t0 = time.time(); history = []
    if p.exists():
        old = json.loads(p.read_text()); history = old.get("error_history", []) + ([dict(error=old.get("error"), trace=old.get("trace"))] if old.get("status") == "error" else [])
    try:
        res = run_one(truth, n, snr, rep, seed, nb, cfgd["delta_rel"], cfgd["alpha"]); out = dict(status="ok", conds={c: dict(record=v[0], candidates=v[1]) for c, v in res.items()}, seconds=time.time() - t0, seed=seed, error_history=history)
    except Exception as e:
        out = dict(status="error", error=f"{type(e).__name__}: {e}", truth=truth, n=n, snr=snr, rep=rep, conds={}, seconds=time.time() - t0, seed=seed, trace=traceback.format_exc(), error_history=history)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o))); os.replace(tmp, p)
    return out["status"]

def pending_jobs(outdir, jobs, retry_errors=False):
    todo = []
    for j in jobs:
        p = ds_path(outdir, *j)
        if not p.exists(): todo.append(j); continue
        if retry_errors and json.loads(p.read_text())["status"] == "error": todo.append(j)
    return todo

def make_jobs(truths, ns, snrs, reps): return [(tr, n, s, r) for tr in truths for n in ns for s in snrs for r in range(reps)]

def run_all(jobs, outdir, seed, nb, cfgd, n_jobs=2, batch=20, stop_after=None, retry_errors=False, log=print):
    from joblib import Parallel, delayed
    (outdir / "datasets").mkdir(parents=True, exist_ok=True)
    todo = pending_jobs(outdir, jobs, retry_errors); log(f"{len(jobs)} datasets in design, {len(jobs) - len(todo)} already done, {len(todo)} to run"); done = 0; t0 = time.time()
    for i in range(0, len(todo), batch):
        b = todo[i:i + batch]
        if stop_after is not None and done >= stop_after: log(f"stopping after {done} (test of resumption)"); return False
        if stop_after is not None: b = b[: max(0, stop_after - done)]
        st = Parallel(n_jobs=n_jobs)(delayed(run_job)(j, outdir, seed, nb, cfgd) for j in b); done += len(b)
        log(f"  {done}/{len(todo)} done ({time.time() - t0:.0f}s); statuses {pd.Series(st).value_counts().to_dict()}")
    return True

def load_results(outdir):
    R, C, S, eh = [], [], 0.0, 0
    for p in sorted((outdir / "datasets").glob("ds_*.json")):
        d = json.loads(p.read_text()); S += d["seconds"]; eh += int(len(d.get("error_history", [])) > 0 or d["status"] == "error")
        if d["status"] == "error": R.append(dict(cond="ERROR", status="error", truth=d["truth"], n=d["n"], snr=d["snr"], rep=d["rep"], error=d["error"])); continue
        for c, v in d["conds"].items(): R.append(v["record"]); C += v["candidates"]
    return pd.DataFrame(R), pd.DataFrame(C), S, eh


# ------------------------------------------------------------------ arrays (cond, cell, replicate)
def build_arrays(D, truths, ns, snrs):
    cells = [(tr, n, s) for tr in truths for n in ns for s in snrs]; ci = {c: i for i, c in enumerate(cells)}; ki = {c: i for i, c in enumerate(CAND)}; oi = {c: i for i, c in enumerate(CONDS)}
    assert (D["status"] != "error").all(), "persistent error: stop and document"
    shp = (len(CONDS), len(cells), M); A = {}
    for k in ["acc", "cov", "cov_u", "fs", "fs_u", "beyond6"]: A[k] = np.zeros(shp, bool)
    for k in ["z", "z_u", "diff", "se", "kurt", "max_abs_eps", "n_guided", "rae"]: A[k] = np.full(shp, np.nan)
    A["cstar"] = np.full(shp, -1, int); seen = np.zeros(shp, bool)
    o = np.array([oi[c] for c in D["cond"]]); c_ = np.array([ci[(a, b, d)] for a, b, d in zip(D["truth"], D["n"], D["snr"])]); r_ = D["rep"].values.astype(int); assert (r_ < M).all()
    seen[o, c_, r_] = True; assert seen.all(), "arrays incomplete"
    acc = D["sel"].map(lambda v: isinstance(v, str)).values; A["acc"][o, c_, r_] = acc
    for k in ["cov", "cov_u", "fs", "fs_u", "beyond6"]: A[k][o, c_, r_] = D[k].values.astype(bool)
    for k in ["diff", "se", "kurt", "max_abs_eps", "n_guided", "rae"]: A[k][o, c_, r_] = D[k].values
    A["cstar"][o, c_, r_] = [ki[v] if isinstance(v, str) else -1 for v in D["sel"]]
    with np.errstate(invalid="ignore", divide="ignore"):
        A["z"][o, c_, r_] = (D["T"].values - D["diff"].values) / D["se"].values; A["z_u"][o, c_, r_] = (D["Tu"].values - D["diff"].values) / D["se"].values
    A["z"][~A["acc"]] = np.nan; A["z_u"][~A["acc"]] = np.nan
    return cells, A

def guided_counts(C, cells):
    ci = {c: i for i, c in enumerate(cells)}; oi = {c: i for i, c in enumerate(CONDS)}; shp = (len(CONDS), len(cells), M); G = np.zeros(shp); Gc = np.zeros(shp)
    o = np.array([oi[c] for c in C["cond"]]); c_ = np.array([ci[(a, b, d)] for a, b, d in zip(C["truth"], C["n"], C["snr"])]); r_ = C["rep"].values.astype(int); g = C["guided"].values.astype(bool); cov = (C["T"].values <= C["U"].values)
    np.add.at(G, (o[g], c_[g], r_[g]), 1.0); np.add.at(Gc, (o[g], c_[g], r_[g]), cov[g].astype(float)); return G, Gc


# ------------------------------------------------------------------ metrics
def wquantile(v, w, q):
    """numpy 'linear' quantile of values repeated w times (integer weights)."""
    m = w > 0; v, w = v[m], w[m].astype(int)
    if len(v) == 0: return np.nan
    return float(np.quantile(np.repeat(v, w), q))

def cond_metrics(A, G, Gc, w, sel, k):
    """Metrics of condition index k on the cells in `sel` with datasets weighted by w (cells, M)."""
    W = w[sel]; acc = A["acc"][k][sel]; cov = A["cov"][k][sel]; Wa = W * acc; N = float(Wa.sum()); r = lambda a, b: a / b if b > 0 else np.nan; m = {}
    m["n_acc"] = N; m["cov_acc"] = r(float((Wa * cov).sum()), N); m["cov_acc_u"] = r(float((Wa * A["cov_u"][k][sel]).sum()), N)
    pc = (Wa * cov).sum(axis=1); pn = Wa.sum(axis=1); ok = pn > 0; m["cov_macro"] = float((pc[ok] / pn[ok]).mean()) if ok.any() else np.nan
    Nall = float(W.sum()); m["abstention"] = 1 - r(N, Nall); m["fs_all"] = r(float((W * A["fs"][k][sel]).sum()), Nall); m["fs_rep"] = r(float((Wa * A["fs"][k][sel]).sum()), N); m["fs_u_all"] = r(float((W * A["fs_u"][k][sel]).sum()), Nall)
    m["cov_guided"] = r(float((W * Gc[k][sel]).sum()), float((W * G[k][sel]).sum()))
    z = A["z"][k][sel]; zok = np.isfinite(z) & (W > 0); m["z_mean"] = r(float((W * np.where(zok, z, 0)).sum()), float((W * zok).sum())); m["z_n"] = float((W * zok).sum())
    return m

def diff_metrics(A, G, Gc, w, sel, k):
    """Differences of condition k against C0: accepted sets (D_acc) and both-accepted subset (D_both), plus descriptive paired differences."""
    m0, mk = cond_metrics(A, G, Gc, w, sel, 0), cond_metrics(A, G, Gc, w, sel, k); out = {}
    out["D_acc"] = mk["cov_acc"] - m0["cov_acc"]
    W = w[sel]; both = A["acc"][0][sel] & A["acc"][k][sel]; Wb = W * both; Nb = float(Wb.sum())
    c0 = float((Wb * A["cov"][0][sel]).sum()) / Nb if Nb > 0 else np.nan; ck = float((Wb * A["cov"][k][sel]).sum()) / Nb if Nb > 0 else np.nan
    out["D_both"] = ck - c0; out["both_N"] = Nb; out["both_cov_C0"] = c0; out["both_cov_Ck"] = ck
    for q in ["abstention", "fs_all", "fs_rep", "cov_macro", "cov_guided", "cov_acc_u", "z_mean"]: out[f"D_{q}"] = mk[q] - m0[q]
    return out

def strata_masks(cells):
    tr = np.array([c[0] for c in cells]); n = np.array([c[1] for c in cells]); s = np.array([c[2] for c in cells]); cls = np.array([L.TRUTH_CLASS[t] for t in tr]); Mk = {"all": np.ones(len(cells), bool)}
    for v in sorted(set(n)): Mk[f"n={v}"] = n == v
    for v in sorted(set(s)): Mk[f"snr={v}"] = s == v
    for v in ["exact", "near", "far"]: Mk[f"class={v}"] = cls == v
    return Mk

def all_metrics(A, G, Gc, w, sel):
    r = {}
    for k, c in enumerate(CONDS):
        for mk, mv in cond_metrics(A, G, Gc, w, sel, k).items(): r[f"{c}|{mk}"] = mv
    for c in DEPARTURES:
        for mk, mv in diff_metrics(A, G, Gc, w, sel, CONDS.index(c)).items(): r[f"{c}-C0|{mk}"] = mv
    return r

def bootstrap(A, G, Gc, cells, B, seed_seq):
    rng = np.random.default_rng(np.random.SeedSequence(seed_seq)); nC = len(cells); sel = np.ones(nC, bool); rows = []
    for b in range(B):
        w = rng.multinomial(M, np.full(M, 1.0 / M), size=nC).astype(float); rows.append(all_metrics(A, G, Gc, w, sel))
    return pd.DataFrame(rows)

def interval(v, level=0.95):
    v = np.asarray(v, float); lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return dict(se=float(np.nanstd(v, ddof=1)), lo=float(np.nanpercentile(v, lo)), hi=float(np.nanpercentile(v, hi)), n_nan=int(np.isnan(v).sum()), n=int(len(v)))

def read_D(p, c, band=0.02):
    """Reading of one difference: degraded / not degraded / improved / indeterminate, negative / indeterminate (A3.1.4)."""
    if c["n_nan"] > 0.01 * c["n"] or np.isnan(c["lo"]) or np.isnan(c["hi"]) or np.isnan(p): return "indeterminate"
    if p <= -band and c["hi"] < 0: return "degraded"
    if c["lo"] > -band and c["hi"] < band: return "not degraded"
    if p >= band and c["lo"] > 0: return "improved"
    if c["hi"] < 0 and p > -band: return "indeterminate, negative"
    return "indeterminate"

def read_H(rd_acc, rd_both):
    ok = {"not degraded", "improved"}
    return "supported" if rd_acc in ok and rd_both in ok else "rejected" if "degraded" in (rd_acc, rd_both) else "not established"


# ------------------------------------------------------------------ descriptive: boundary stratum (point estimates; halves = replicates 0-24 and 25-49)
def boundary_descriptive(A, cells, lo_k=2, hi_k=23, fixed_from_c0=False):
    out = {}; H = M // 2; cs = A["cstar"]
    for k, c in enumerate(CONDS):
        src = cs[0] if fixed_from_c0 else cs[k]; num = den = units = 0
        for ci in range(len(cells)):
            for h in range(2):
                sl = slice(0, H) if h == 0 else slice(H, M); ol = slice(H, M) if h == 0 else slice(0, H)
                for cand in range(NC):
                    cnt = int((src[ci, ol] == cand).sum())
                    if lo_k <= cnt <= hi_k:
                        units += 1; mk = (cs[k][ci, sl] == cand); num += int((mk & A["cov"][k][ci, sl]).sum()); den += int(mk.sum())
        out[c] = dict(units=units, reported=den, cov=num / den if den else np.nan)
    return out


# ------------------------------------------------------------------ save
def save_all(D, C, outdir, fz, mode, seed, boot_B, started, run_seconds, spec_ok, spec_hash, truths, ns, snrs, errors, ever_error=0):
    cfgd = fz["config"]; cells, A = build_arrays(D, truths, ns, snrs); G, Gc = guided_counts(C, cells); masks = strata_masks(cells); w1 = np.ones((len(cells), M))
    point = {k: all_metrics(A, G, Gc, w1, sel) for k, sel in masks.items()}; boot = bootstrap(A, G, Gc, cells, boot_B, cfgd["bootstrap_seed_sequence"])
    ci = {k: interval(boot[k].values, cfgd["ci_level"]) for k in point["all"]}; readings = {}
    for c in DEPARTURES:
        pa, pb = point["all"][f"{c}-C0|D_acc"], point["all"][f"{c}-C0|D_both"]; ra, rb = read_D(pa, ci[f"{c}-C0|D_acc"]), read_D(pb, ci[f"{c}-C0|D_both"]); readings[c] = dict(D_acc=ra, D_both=rb, hypothesis=read_H(ra, rb))
    zq = {c: dict(p95=float(np.nanquantile(A["z"][k], 0.95)), mean=float(np.nanmean(A["z"][k])), p95_uniform_grid=float(np.nanquantile(A["z_u"][k], 0.95)), n_undefined_se=0) for k, c in enumerate(CONDS)}
    diag = {c: dict(kurtosis_mean=float(D[D["cond"] == c]["kurt"].mean()), max_abs_eps_over_sigma_max=float(D[D["cond"] == c]["max_abs_eps"].max()), share_beyond6=float(D[D["cond"] == c]["beyond6"].mean())) for c in CONDS}
    ess = float(1.0 / np.sum(W_C3 ** 2) / len(XG))
    sig = D[D["cond"] == "C3"].groupby("truth")["var_sig"].first().to_dict()
    bd = {"own": boundary_descriptive(A, cells), "fixed_from_C0": boundary_descriptive(A, cells, fixed_from_c0=True)}
    D.to_csv(outdir / "dataset_level.csv", index=False); boot.to_csv(outdir / "bootstrap_replicates.csv", index=False)
    meta = dict(mode=mode, seed=seed, errors=errors, datasets_that_ever_raised_an_error=ever_error, point=point, bootstrap=ci, readings=readings, z_quantiles=zq, error_diagnostics=diag, boundary_descriptive=bd, c3_effective_sample_fraction=ess, c3_signal_variance_by_truth=sig,
                bootstrap_B=boot_B, bootstrap_seed_sequence=cfgd["bootstrap_seed_sequence"], spec_hash_matches_freeze=spec_ok, spec_sha256_notebook=spec_hash, freeze_record=fz,
                library_files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a31.py", Path(__file__)]},
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=__import__("scipy").__version__, pandas=pd.__version__, platform=platform.platform()),
                started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), compute_seconds_sum=run_seconds)
    (outdir / "a31_results.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))); return meta


# ------------------------------------------------------------------ tests
def test_unit():
    # scales and errors
    xx = np.linspace(0, 10, 200001); assert abs(np.mean(s_inc(xx) ** 2) - 1) < 1e-4 and abs(np.mean(s_dec(xx) ** 2) - 1) < 1e-4 and s_inc(xx).min() > 0 and s_dec(xx).min() > 0
    rng = np.random.default_rng(3); z = rng.standard_normal(2_000_000); V = rng.chisquare(3, 2_000_000); e = z / np.sqrt(V); assert abs(e.var() - 1) < 0.05, e.var()      # heavy tails: var estimate converges slowly
    assert abs(np.median(np.abs(e)) - stats.t.ppf(0.75, 3) / np.sqrt(3)) < 0.01
    # quantile function of the mixture
    assert np.all(np.diff(FCDF) > 0) and FCDF[0] == 0 and abs(FCDF[-1] - 1) < 1e-12; u = np.random.default_rng(1).random(10000); Fq = 0.6 * stats.beta.cdf(Q(u), 2, 8) + 0.4 * stats.beta.cdf(Q(u), 8, 2); assert np.abs(Fq - u).max() < 1e-6
    # C0 data equal the A1.4 data procedure for the same stream
    key = (3, 100, 80, 5); sd = 17320; rg = L.dataset_rng(*key, seed=sd); x14, y14, s14 = L.make_dataset("sine", 100, 8.0, rg); u_, z_, V_ = draws(key, 100, sd); x0, y0, s0, _ = condition_data("C0", "sine", u_, z_, V_, 8.0)
    assert np.allclose(x14, x0, rtol=0, atol=1e-13) and np.allclose(y14, y0, rtol=0, atol=1e-13) and s14 == s0
    # weights: uniform p gives the uniform target; C3 weights sum to 1; weights concentrate near the ends
    assert abs(W_C3.sum() - 1) < 1e-12 and W_C3[:40].sum() > W_C3[180:220].sum() and abs(W_UNI.sum() - 1) < 1e-12
    cfg = L.Config(seed=CHECK_SEED, n_boot=20); xs, ys, _, _ = condition_data("C0", "sine", u_, z_, V_, 8.0); f = L.true_curve("sine", XG); T, Tu, _, _ = targets_all(xs, ys, "sine", f, cfg, W_UNI); assert all(abs(T[a] - Tu[a]) < 1e-12 for a in CAND)
    # readings
    mk = lambda lo, hi, nn=0: dict(lo=lo, hi=hi, n_nan=nn, n=100, se=0.0)
    assert read_D(-.03, mk(-.04, -.01)) == "degraded" and read_D(.0, mk(-.01, .015)) == "not degraded" and read_D(.03, mk(.01, .05)) == "improved" and read_D(-.015, mk(-.026, -.004)) == "indeterminate, negative"
    assert read_D(-.01, mk(-.03, .01)) == "indeterminate" and read_D(0, mk(-.005, .005, 5)) == "indeterminate" and read_D(np.nan, mk(np.nan, np.nan)) == "indeterminate"
    assert read_H("not degraded", "improved") == "supported" and read_H("degraded", "not degraded") == "rejected" and read_H("not degraded", "indeterminate") == "not established" and read_H("indeterminate, negative", "not degraded") == "not established"
    # metrics on constructed arrays: C0 covers 90 of 100 accepted, C1 covers 80 of 100 accepted
    nc = 2; shp = (len(CONDS), nc, M); A = {k: np.zeros(shp, bool) for k in ["acc", "cov", "cov_u", "fs", "fs_u", "beyond6"]}; A["z"] = np.full(shp, np.nan); A["cstar"] = np.full(shp, -1, int)
    A["acc"][:] = True; A["cov"][0] = True; A["cov"][0][:, :5] = False; A["cov"][1] = True; A["cov"][1][:, :10] = False; A["acc"][1][:, 45:] = False; A["cstar"][:] = 0; A["z"][A["acc"]] = 0.5
    G = np.zeros(shp) + 3; Gc = np.zeros(shp) + 2; sel = np.ones(nc, bool); w = np.ones((nc, M)); m = cond_metrics(A, G, Gc, w, sel, 0); assert abs(m["cov_acc"] - 0.9) < 1e-12 and abs(m["abstention"]) < 1e-12 and abs(m["cov_guided"] - 2 / 3) < 1e-12
    d = diff_metrics(A, G, Gc, w, sel, 1)
    m1 = cond_metrics(A, G, Gc, w, sel, 1); assert abs(m1["cov_acc"] - 70 / 90) < 1e-12 and abs(m1["abstention"] - 0.1) < 1e-12 and abs(d["D_acc"] - (70 / 90 - 0.9)) < 1e-12
    assert d["both_N"] == 90 and abs(d["both_cov_C0"] - 80 / 90) < 1e-12 and abs(d["both_cov_Ck"] - 70 / 90) < 1e-12 and abs(d["D_both"] - (70 / 90 - 80 / 90)) < 1e-12      # both-accepted: first 45 datasets per cell, C0 misses 5, C1 misses 10
    # empty accepted set gives NaN, a zero-weight cell is ignored
    A0 = {k: v.copy() for k, v in A.items()}; A0["acc"][0][:] = False; assert np.isnan(cond_metrics(A0, G, Gc, w, sel, 0)["cov_acc"]); w0 = w.copy(); w0[0] = 0; assert abs(cond_metrics(A, G, Gc, w0, sel, 0)["cov_acc"] - 0.9) < 1e-12
    assert interval([1.0, np.nan, 3.0])["n_nan"] == 1 and interval([1.0, 2.0, 3.0])["n_nan"] == 0
    # weighted quantile equals numpy quantile of the expanded values
    v = np.array([1., 5., 2., 9.]); ww = np.array([2, 0, 3, 1]); assert wquantile(v, ww, 0.95) == float(np.quantile([1, 1, 2, 2, 2, 9], 0.95))
    # bootstrap is reproducible and keeps the per-cell total
    cells = [("constant", 100, 2), ("linear", 100, 2)]; b1 = bootstrap(A, G, Gc, cells, 5, [1, 2]); b2 = bootstrap(A, G, Gc, cells, 5, [1, 2]); assert b1.equals(b2)
    print("unit tests passed")

def test_brute():
    """Resampled datasets expanded explicitly versus the weighted sums, for coverage, D_acc and D_both."""
    rng = np.random.default_rng(11); nc = 3; shp = (len(CONDS), nc, M); A = {}
    A["acc"] = rng.random(shp) < 0.8; A["cov"] = (rng.random(shp) < 0.9) & A["acc"]; A["cov_u"] = A["cov"].copy(); A["fs"] = rng.random(shp) < .2; A["fs_u"] = A["fs"].copy(); A["beyond6"] = np.zeros(shp, bool); A["z"] = np.where(A["acc"], rng.normal(0, 1, shp), np.nan); A["cstar"] = np.where(A["acc"], 0, -1)
    G = rng.integers(1, 4, shp).astype(float); Gc = np.minimum(G, rng.integers(0, 4, shp)).astype(float); w = rng.multinomial(M, np.full(M, 1 / M), size=nc).astype(float); sel = np.ones(nc, bool)
    for k in [1, 3]:
        d = diff_metrics(A, G, Gc, w, sel, k); n0 = c0 = nk = ck = nb = cb0 = cbk = 0
        for c in range(nc):
            idx = np.repeat(np.arange(M), w[c].astype(int)); a0, ak = A["acc"][0][c][idx], A["acc"][k][c][idx]; v0, vk = A["cov"][0][c][idx], A["cov"][k][c][idx]
            n0 += a0.sum(); c0 += (a0 & v0).sum(); nk += ak.sum(); ck += (ak & vk).sum(); b = a0 & ak; nb += b.sum(); cb0 += (b & v0).sum(); cbk += (b & vk).sum()
        assert abs(d["D_acc"] - (ck / nk - c0 / n0)) < 1e-12 and abs(d["D_both"] - (cbk / nb - cb0 / nb)) < 1e-12 and d["both_N"] == nb
    print("brute-force test passed")

def test_equiv(n_ds=16):
    """C0 reproduces the A1.4 procedure on stored A1.4 datasets (seed 17320): same Delta_hat, SE, T_true and returned candidate."""
    d14 = HERE.parent / "a14" / "out_full" / "datasets"; assert d14.exists(), "A1.4 output directory needed for the equivalence check"
    import itertools; truths = list(L.TRUTH_FN); chk = 0; worst = 0.0; nret = 0
    for truth, n, snr, rep in itertools.islice(((t, n_, s, r) for t in [truths[i] for i in (0, 1, 4, 9, 12, 16)] for n_ in (100, 300) for s in (8,) for r in (1, 7)), n_ds):
        ti = truths.index(truth); p = d14 / f"ds_{ti:02d}_{n}_{int(snr * 10)}_{rep:03d}.json"
        if not p.exists(): continue
        old = json.loads(p.read_text()); key = (ti, n, int(snr * 10), rep); u, z, V = draws(key, n, 17320)
        rec, cands = run_condition("C0", truth, n, snr, rep, 17320, 100, u, z, V, key)
        assert rec["sel"] == old["record"]["selected"], (truth, n, rep, rec["sel"], old["record"]["selected"]); nret += rec["sel"] is not None
        byname = {c["cand"]: c for c in cands}
        for oc in old["candidates"]:
            nc = byname[oc["cand"]]; worst = max(worst, abs(nc["diff"] - oc["diff"]), abs(nc["se"] - oc["se"]), abs(nc["T"] - oc["true_diff"])); assert nc["guided"] == oc["guided"]
        chk += 1
    assert chk >= 10 and worst < 1e-9, (chk, worst)
    print(f"equivalence: C0 = A1.4 procedure on {chk} stored A1.4 datasets ({nret} with a returned candidate), max difference {worst:.1e}")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["full", "smoke", "equiv", "unit"]); ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true"); ap.add_argument("--out", default=None); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--freeze", default=None); a = ap.parse_args()
    if a.mode == "unit": test_unit(); test_brute(); sys.exit()
    if a.mode == "equiv": test_equiv(); sys.exit()
    fz = load_freeze(a.freeze); cfgd = fz["config"]; spec_ok, spec_hash = check_spec(fz); started = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.mode == "full":
        if not spec_ok: sys.exit(f"STOP: specification hash {spec_hash} differs from the freeze record {fz['spec_sha256']}")
        if code_hashes() != fz.get("code_sha256"): sys.exit(f"STOP: code hashes {code_hashes()} differ from the freeze record {fz.get('code_sha256')}")
        seed, truths, ns, snrs, reps, B = cfgd["seed"], list(L.TRUTH_FN), cfgd["n_list"], cfgd["snr_list"], cfgd["datasets_per_cell"], cfgd["bootstrap_B"]; outdir = Path(a.out or HERE / "out_full")
    else:
        seed = SMOKE_SEED; assert seed in fz["engineering_seeds"] and seed != cfgd["seed"]
        truths, ns, snrs, reps, B = ["constant", "linear", "sine"], [100], [8], M, 40; outdir = Path(a.out or HERE / "out_smoke")
    outdir.mkdir(parents=True, exist_ok=True); logf = open(outdir / "run.log", "a")
    def log(m): s = f"[{time.strftime('%H:%M:%S')}] {m}"; print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"mode={a.mode} seed={seed} spec_hash_matches_freeze={spec_ok}")
    jobs = make_jobs(truths, ns, snrs, reps)
    finished = run_all(jobs, outdir, seed, cfgd["probe_n_boot"], cfgd, n_jobs=a.jobs, stop_after=a.stop_after, retry_errors=a.retry_errors, log=log)
    if finished:
        D, C, secs, ever_error = load_results(outdir); errors = int((D["status"] == "error").sum()); log(f"records {len(D)}, errors {errors}, datasets that ever raised an error: {ever_error}")
        meta = save_all(D, C, outdir, fz, a.mode, seed, B, started, secs, spec_ok, spec_hash, truths, ns, snrs, errors, ever_error)
        log("readings: " + json.dumps(meta["readings"])); log("saved")
