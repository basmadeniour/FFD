"""A1.6 nested standard error for the bound. Follows the frozen specification in the notebook (section A1.6) and reads every setting from a16_freeze.json.

Per dataset, two arms.  Arm N: frozen rule on all n points decides c*; bound U_NCV for c* on all n points (nested standard error); target T_full.
Arm X: A1.5 split; frozen rule on S1 decides c*; bound U_NCV for c* on S2; target T_S2 (T_full descriptive).  Comparators: U_NB (Nadeau-Bengio, the frozen bound) and a width-matched placebo.
Modes: full | smoke | equiv | unit | diag.   full refuses to start if the specification hash or the code hashes differ from the freeze record.
"""
import os, sys, json, time, hashlib, platform, argparse, traceback, warnings, io, contextlib, dataclasses
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("FFD_MODE", "full")
warnings.filterwarnings("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    import lib_a16 as L

FREEZE = HERE.parent / "v3" / "results" / "a16_freeze.json"
NOTEBOOK = HERE.parent / "v3" / "model.ipynb"
SPEC_START = "### A1.6 Nested-CV standard error for the bound: frozen specification"
SMOKE_SEED, CHECK_SEED = 30104, 430103               # engineering seeds
CAND = [c.name for c in L.LIB]; NC = len(CAND)
HALF = 25                                            # datasets per half-cell (replicates 0-24 and 25-49)
XG = np.linspace(0, 10, 400)
SCALES = (0.9, 1.0, 0.81)                            # primary, no size scaling, bias-style scaling
TOL = 1e-9                                           # tolerance for comparisons of proportions (A1.6.6)
RATIO = 1.0 / 9.0                                    # Nadeau-Bengio ratio n_test/n_train for 10-fold CV


# ------------------------------------------------------------------ configuration and spec check
def load_freeze(path=None): return json.load(open(path or FREEZE))
def code_hashes(): return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a16.py", Path(__file__).resolve()]}
def spec_hash_from_notebook():
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "markdown" and c.source.startswith(SPEC_START)]
    assert len(cells) == 1, "specification cell not found exactly once"
    return hashlib.sha256(cells[0].source.encode()).hexdigest()
def check_spec(fz):
    h = spec_hash_from_notebook(); return h == fz["spec_sha256"], h


# ------------------------------------------------------------------ the nested standard error (A1.6.2)
def _delta_and_d(cand, xa, ya, xb, yb, cfg):
    """Delta(A -> B): both models fitted on A with A's own lo, hi and n_basis_for(|A|); P-spline clipped to A's range, candidate extrapolated. Returns the mean and the pointwise differences."""
    lo, hi = float(xa.min()), float(xa.max()); ta, tb = (xa - lo) / (hi - lo), (xb - lo) / (hi - lo)
    pf = L.PSplineBasis(0.0, 1.0, L.n_basis_for(len(xa), cfg)).fit(ta, ya).predict(tb); pc = cand.fit(1.0 + 9.0 * ta, ya)(1.0 + 9.0 * tb)
    d = (yb - pc) ** 2 - (yb - pf) ** 2; return float(d.mean()), d

def ncv_parts(x, y, name, se_nb, J, cfg, rng):
    """Nested scheme for candidate `name` on the sample (x, y). Draw order of rng: two outer permutations, then one inner permutation per outer split b = 0..19 in order."""
    cand = L.LIB_BY_NAME[name]; m = len(y); cfg1 = dataclasses.replace(cfg, cv_repeats=1)
    perms = [rng.permutation(m) for _ in range(2)]; g, v, eo_l, ei_l = [], [], [], []
    for p in perms:
        for te in np.array_split(p, 10):
            tr = np.setdiff1d(p, te, assume_unique=True)
            e_out, d = _delta_and_d(cand, x[tr], y[tr], x[te], y[te], cfg)
            lo, hi = float(x[tr].min()), float(x[tr].max()); tb = (x[tr] - lo) / (hi - lo)
            Lc, Lf, _ = L.cv_losses(tb, y[tr], [cand], cfg1, rng); e_in = float(np.mean(Lc[name] - Lf))
            g.append(e_in - e_out); v.append(float(np.var(d, ddof=1)) / len(te)); eo_l.append(e_out); ei_l.append(e_in)
    g, v = np.array(g), np.array(v); assert len(g) == 20 and np.isfinite(g).all() and np.isfinite(v).all(), "non-finite nested quantity"
    return nested_se(g, v, se_nb, J)

def nested_se(g, v, se_nb, J):
    S2 = float(np.mean(g ** 2) - np.mean(v)); floor = se_nb ** 2 / (1.0 + J * RATIO)       # = var(d_j)/J by the Nadeau-Bengio formula
    se = {s: float(np.sqrt(max(s * S2, floor, 1e-14))) for s in SCALES}
    return dict(S2=S2, floor=floor, se_ncv=se[0.9], se_ncv1=se[1.0], se_ncv081=se[0.81], floor_applies=bool(0.9 * S2 < floor), s2_le0=bool(S2 <= 0), mean_g=float(g.mean()))


# ------------------------------------------------------------------ stages: one dataset
def frozen_pipeline(x, y, cfg, prng):
    """The frozen rule of A1.4 on a whole sample (same draws and order as the A1.4 procedure: probe, then CV)."""
    lo, hi = float(x.min()), float(x.max()); t = (x - lo) / (hi - lo)
    probe = L.shape_probe(x, y, cfg, prng); guided = L.propose(L.characterize(probe, cfg))
    tab = L.evaluate_candidates(t, y, L.LIB, cfg, prng).set_index("name", drop=False)
    J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    sub = tab.loc[[a for a in tab.index if a in guided]]; sel = None
    if len(sub):
        p = stats.t.cdf((sub["diff"].values - (0.05 * vf + 0.05 * fl)) / sub["se"].values, J - 1)
        sel = L.pick_k(sub.assign(p=p), L.bh_adjust(p), cfg.alpha)
    return dict(tab=tab, guided=guided, sel=sel, J=J, fl=fl, vf=vf, lo=lo, hi=hi)

def target1(xs, ys, f, cfg, name):
    """T = MSE(candidate fitted on the sample, f) - MSE(P-spline fitted on the sample, f) on the noiseless grid [0, 10]; may be non-finite (extrapolation)."""
    lo, hi = float(xs.min()), float(xs.max()); ts = (xs - lo) / (hi - lo)
    mf = float(((L.PSplineBasis(0.0, 1.0, L.n_basis_for(len(xs), cfg)).fit(ts, ys).predict((XG - lo) / (hi - lo)) - f) ** 2).mean())
    m = float(((L.fit_selected(name, xs, ys, lo, hi)(XG) - f) ** 2).mean()); return m - mf

def arm_block(x, y, name, diff, se_nb, J, delta, tq, rng_ncv, cfg):
    """Quantities of one arm for the returned candidate on sample (x, y): NB bound, nested standard errors (one retry with the same stream; a persistent failure leaves the bound missing = not covered)."""
    out = dict(diff=float(diff), se_nb=float(se_nb), delta=float(delta), U_nb=float(diff + tq * se_nb), ncv_fail=False, ncv_err=None)
    for attempt in range(2):
        try:
            p = ncv_parts(x, y, name, se_nb, J, cfg, rng_ncv()); out.update({k: p[k] for k in ["S2", "floor", "se_ncv", "se_ncv1", "se_ncv081", "floor_applies", "s2_le0", "mean_g"]}); out["ncv_fail"] = False; break
        except Exception as e:
            out["ncv_err"] = f"{type(e).__name__}: {e}"; out["ncv_fail"] = True
    if out["ncv_fail"]: out.update(S2=np.nan, floor=np.nan, se_ncv=np.nan, se_ncv1=np.nan, se_ncv081=np.nan, floor_applies=False, s2_le0=False, mean_g=np.nan)
    for s, k in [(0.9, "U_ncv"), (1.0, "U_ncv1"), (0.81, "U_ncv081")]: out[k] = float(diff + tq * out[{0.9: "se_ncv", 1.0: "se_ncv1", 0.81: "se_ncv081"}[s]])
    return out

def run_core(x, y, sigma, truth, key, seed, nb, f, delta_rel=0.05, alpha=0.05):
    """Streams: data (key); step 5 / Arm N decision (key,999); Arm N nested (key,61,1); split (key,15); Arm X decision (key,15,1,999); S2 CV (key,15,2); Arm X nested (key,61,2)."""
    cfg = L.Config(seed=seed, n_boot=nb, delta_rel=delta_rel, alpha=alpha); n = len(y); assert (cfg.cv_folds, cfg.cv_repeats) == (10, 2), "CV settings differ from the freeze record"
    rec = dict(truth=truth, cls=L.TRUTH_CLASS[truth], n=n, rep=key[3], den=float(f.var() if truth != "constant" else sigma ** 2))
    # ---- Arm N
    r5 = frozen_pipeline(x, y, cfg, L.dataset_rng(*key, 999, seed=seed)); tq5 = stats.t.ppf(1 - cfg.alpha, r5["J"] - 1); s5 = r5["sel"]; rec.update(sel_n=s5, n_guided_n=len(r5["guided"]))
    if s5 is not None:
        row = r5["tab"].loc[s5]; b = arm_block(x, y, s5, row["diff"], row["se"], r5["J"], 0.05 * r5["vf"] + 0.05 * r5["fl"], tq5, lambda: L.dataset_rng(*key, 61, 1, seed=seed), cfg)
        b["T"] = target1(x, y, f, cfg, s5); b["T_full"] = b["T"]; rec["n"] = n; rec.update({f"N_{k}": v for k, v in b.items()})
    # ---- Arm X
    perm = L.dataset_rng(*key, 15, seed=seed).permutation(n); i1, i2 = np.sort(perm[: n // 2]), np.sort(perm[n // 2:]); x1, y1, x2, y2 = x[i1], y[i1], x[i2], y[i2]
    r1 = frozen_pipeline(x1, y1, cfg, L.dataset_rng(*key, 15, 1, 999, seed=seed)); s1 = r1["sel"]; rec.update(sel_x=s1, n_guided_x=len(r1["guided"]))
    if s1 is not None:
        lo2, hi2 = float(x2.min()), float(x2.max()); t2 = (x2 - lo2) / (hi2 - lo2)
        tab2 = L.evaluate_candidates(t2, y2, [L.LIB_BY_NAME[s1]], cfg, L.dataset_rng(*key, 15, 2, seed=seed)).set_index("name", drop=False); fl2 = tab2.attrs["flex_loss"]; J2 = tab2.attrs["J"]
        delta2 = 0.05 * max(float(np.var(y2)) - fl2, 0.0) + 0.05 * fl2; tq2 = stats.t.ppf(1 - cfg.alpha, J2 - 1); row = tab2.loc[s1]
        b = arm_block(x2, y2, s1, row["diff"], row["se"], J2, delta2, tq2, lambda: L.dataset_rng(*key, 61, 2, seed=seed), cfg)
        b["T"] = target1(x2, y2, f, cfg, s1); b["T_full"] = target1(x, y, f, cfg, s1); rec.update({f"X_{k}": v for k, v in b.items()})
    rec["status"] = "ok"; return rec

def run_one(truth, n, snr, rep, seed, nb, delta_rel=0.05, alpha=0.05):
    ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    x, y, sigma = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); f = L.true_curve(truth, XG)
    rec = run_core(x, y, sigma, truth, key, seed, nb, f, delta_rel, alpha); rec.update(snr=snr, half=0 if rep < HALF else 1); return rec

def ds_path(outdir, truth, n, snr, rep):
    ti = list(L.TRUTH_FN).index(truth); return outdir / "datasets" / f"ds_{ti:02d}_{n}_{int(snr * 10)}_{rep:03d}.json"

def run_job(job, outdir, seed, nb, cfgd):
    truth, n, snr, rep = job; p = ds_path(outdir, truth, n, snr, rep); t0 = time.time(); history = []
    if p.exists():
        old = json.loads(p.read_text()); history = old.get("error_history", []) + ([dict(error=old["record"].get("error"), trace=old.get("trace"))] if old["record"]["status"] == "error" else [])
    try:
        for attempt in range(2):                                                      # one retry with the same streams (A1.6.4); a persistent decision-stage error stops the analysis and is documented
            try: rec = run_one(truth, n, snr, rep, seed, nb, cfgd["delta_rel"], cfgd["alpha"]); break
            except Exception as e1:
                history.append(dict(error=f"{type(e1).__name__}: {e1}", trace=traceback.format_exc()))
                if attempt == 1: raise
        out = dict(record=rec, seconds=time.time() - t0, seed=seed, error_history=history)
    except Exception as e:
        out = dict(record=dict(truth=truth, n=n, snr=snr, rep=rep, half=0 if rep < HALF else 1, status="error", error=f"{type(e).__name__}: {e}"), seconds=time.time() - t0, seed=seed, trace=traceback.format_exc(), error_history=history)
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

def run_all(jobs, outdir, seed, nb, cfgd, n_jobs=2, batch=40, stop_after=None, retry_errors=False, log=print):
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
    R, S, eh = [], 0.0, 0
    for p in sorted((outdir / "datasets").glob("ds_*.json")):
        d = json.loads(p.read_text()); R.append(d["record"]); S += d["seconds"]
        eh += int(len(d.get("error_history", [])) > 0 or d["record"]["status"] == "error" or bool(d["record"].get("N_ncv_err")) or bool(d["record"].get("X_ncv_err")))
    return pd.DataFrame(R), S, eh


# ------------------------------------------------------------------ arrays (cells, half, dataset-in-half) and indicators
FIELDS = ["diff", "se_nb", "delta", "U_nb", "U_ncv", "U_ncv1", "U_ncv081", "se_ncv", "T", "T_full", "S2", "mean_g"]
FLAGS = ["ncv_fail", "floor_applies", "s2_le0"]

def build_arrays(D, truths, ns, snrs):
    cells = [(tr, n, s) for tr in truths for n in ns for s in snrs]; ci = {c: i for i, c in enumerate(cells)}; ki = {c: i for i, c in enumerate(CAND)}; shp = (len(cells), 2, HALF)
    assert (D["status"] != "error").all(), "persistent error: stop and document"
    di = np.array([ci[(a, b, d)] for a, b, d in zip(D["truth"], D["n"], D["snr"])]); rep = D["rep"].values.astype(int); dh = (rep >= HALF).astype(int); dd = rep % HALF; A = {}
    for P, sel in [("N", "sel_n"), ("X", "sel_x")]:
        c = np.full(shp, -1, int)
        for r_i, s in enumerate(D[sel]):
            if isinstance(s, str): c[di[r_i], dh[r_i], dd[r_i]] = ki[s]
        A[f"cstar_{P}"] = c
        for k in FIELDS:
            a = np.full(shp, np.nan); col = f"{P}_{k}"
            if col in D: a[di, dh, dd] = D[col].values.astype(float)
            A[f"{P}_{k}"] = a
        for k in FLAGS:
            a = np.zeros(shp, bool); col = f"{P}_{k}"
            if col in D: a[di, dh, dd] = D[col].fillna(False).values.astype(bool)
            A[f"{P}_{k}"] = a
        rp = c >= 0
        for k in ["diff", "se_nb", "delta", "U_nb"]: assert np.isfinite(A[f"{P}_{k}"][rp]).all(), f"non-finite {P}_{k}"
        ok = rp & ~A[f"{P}_ncv_fail"]; assert np.isfinite(A[f"{P}_U_ncv"][ok]).all() and np.isfinite(A[f"{P}_se_ncv"][ok]).all(), f"non-finite nested bound in {P}"
    return cells, A

def width_scale(A, cells):
    """k_n of the placebo, per arm and n: median SE_NCV / median SE_NB over the reported datasets of that n (standard errors only, no coverage result). Computed once."""
    nn = np.array([c[1] for c in cells]); k = {}
    for P in ["N", "X"]:
        rp = (A[f"cstar_{P}"] >= 0) & ~A[f"{P}_ncv_fail"]; k[P] = {}
        for n in sorted(set(nn)):
            msk = rp & (nn == n)[:, None, None]; k[P][int(n)] = float(np.median(A[f"{P}_se_ncv"][msk]) / np.median(A[f"{P}_se_nb"][msk])) if msk.any() else np.nan
    return k

def derived(A, cells, kn):
    nn = np.array([c[1] for c in cells]); R = {}
    for P in ["N", "X"]:
        rp = A[f"cstar_{P}"] >= 0; R[f"{P}_rep"] = rp; T, Tf = A[f"{P}_T"], A[f"{P}_T_full"]; kk = np.vectorize(lambda n: kn[P].get(int(n), np.nan))(nn)[:, None, None]; tq = (A[f"{P}_U_nb"] - A[f"{P}_diff"]) / A[f"{P}_se_nb"]
        U_pl = A[f"{P}_diff"] + tq * kk * A[f"{P}_se_nb"]
        with np.errstate(invalid="ignore"):
            cov = lambda U, TT: np.nan_to_num(((TT <= U) & rp).astype(float))
            R[f"{P}_cNB"] = cov(A[f"{P}_U_nb"], T); R[f"{P}_cNCV"] = cov(A[f"{P}_U_ncv"], T); R[f"{P}_cPL"] = cov(U_pl, T); R[f"{P}_cNCV1"] = cov(A[f"{P}_U_ncv1"], T); R[f"{P}_cNCV081"] = cov(A[f"{P}_U_ncv081"], T)
            R[f"{P}_cfNB"] = cov(A[f"{P}_U_nb"], Tf); R[f"{P}_cfNCV"] = cov(A[f"{P}_U_ncv"], Tf)
            R[f"{P}_Tle0"] = np.nan_to_num(((T <= 0) & rp).astype(float)); unc = (A[f"{P}_U_ncv"] > A[f"{P}_delta"]) & rp & ~np.isnan(A[f"{P}_U_ncv"]); R[f"{P}_unconf"] = unc.astype(float); R[f"{P}_cNCV_unconf"] = R[f"{P}_cNCV"] * unc
            R[f"{P}_cNB_unconf"] = R[f"{P}_cNB"] * (((A[f"{P}_U_nb"] > A[f"{P}_delta"]) & rp).astype(float))
            R[f"{P}_unconf_nb"] = ((A[f"{P}_U_nb"] > A[f"{P}_delta"]) & rp).astype(float)
        R[f"{P}_floor"] = (A[f"{P}_floor_applies"] & rp).astype(float); R[f"{P}_s2le0"] = (A[f"{P}_s2_le0"] & rp).astype(float); R[f"{P}_fail"] = (A[f"{P}_ncv_fail"] & rp).astype(float)
        R[f"{P}_tdiff"] = np.nan_to_num(np.where(np.isfinite(Tf) & np.isfinite(T) & rp, Tf - T, 0.0)); R[f"{P}_tdiff_ok"] = (np.isfinite(Tf) & np.isfinite(T) & rp).astype(float)
        ret = np.zeros(A[f"cstar_{P}"].shape + (NC,), bool)
        for k in range(NC): ret[..., k] = A[f"cstar_{P}"] == k
        R[f"{P}_ret"] = ret
    return R


# ------------------------------------------------------------------ additive per-cell sums and metrics
def cell_sums(R, w, bnd_range=None):
    out = {}
    for P in ["N", "X"]:
        rep = R[f"{P}_rep"]; Wm_all = w * rep; ret = R[f"{P}_ret"]
        pools = [("all", np.ones_like(rep))]
        if bnd_range is not None:
            lo_b, hi_b = bnd_range; rc = (w[..., None] * ret).sum(axis=2); oc = rc[:, ::-1, :]; bnd_unit = (oc >= lo_b - 1e-9) & (oc <= hi_b + 1e-9)
            bnd_ds = np.where(rep, np.take_along_axis(np.broadcast_to(bnd_unit[:, :, None, :], ret.shape), np.argmax(ret, axis=-1)[..., None], axis=-1)[..., 0], False); pools.append(("bnd", bnd_ds)); out[f"{P}_units_bnd"] = bnd_unit.sum(axis=(1, 2)).astype(float)
        for pool, mask in pools:
            Wm = Wm_all * mask; out[f"{P}_{pool}_N"] = Wm.sum(axis=(1, 2))
            for nm in ["cNB", "cNCV", "cPL", "cNCV1", "cNCV081", "cfNB", "cfNCV", "Tle0", "unconf", "cNCV_unconf", "cNB_unconf", "unconf_nb", "floor", "s2le0", "fail", "tdiff", "tdiff_ok"]:
                out[f"{P}_{pool}_{nm}"] = (w * mask * R[f"{P}_{nm}"]).sum(axis=(1, 2))
        out[f"{P}_all_total"] = w.sum(axis=(1, 2))
    return out

def metrics(S, sel, pools=("all",)):
    g = lambda k: float(np.sum(S[k][sel])); r = lambda a, b: a / b if b > 0 else np.nan; m = {}
    for P in ["N", "X"]:
        for pool in pools:
            if f"{P}_{pool}_N" not in S: continue
            N = g(f"{P}_{pool}_N"); q = f"{P}_{pool}"; m[f"{q}_N"] = N
            for nm in ["cNB", "cNCV", "cPL", "cNCV1", "cNCV081", "cfNB", "cfNCV", "Tle0", "unconf", "unconf_nb", "floor", "s2le0", "fail"]: m[f"{q}_{nm}"] = r(g(f"{q}_{nm}"), N)
            m[f"{q}_D_NCV_NB"] = m[f"{q}_cNCV"] - m[f"{q}_cNB"]; m[f"{q}_D_NCV_PL"] = m[f"{q}_cNCV"] - m[f"{q}_cPL"]; m[f"{q}_D_NCV_NCV1"] = m[f"{q}_cNCV081"] - m[f"{q}_cNCV"]
            m[f"{q}_cNCV_unconf_cov"] = r(g(f"{q}_cNCV_unconf"), g(f"{q}_unconf")); m[f"{q}_cNB_unconf_cov"] = r(g(f"{q}_cNB_unconf"), g(f"{q}_unconf_nb"))
            m[f"{q}_tdiff"] = r(g(f"{q}_tdiff"), g(f"{q}_tdiff_ok")); m[f"{q}_Dfull_NCV_minus_T"] = m[f"{q}_cfNCV"] - m[f"{q}_cNCV"]
        if f"{P}_units_bnd" in S: m[f"{P}_units_bnd"] = g(f"{P}_units_bnd")
        m[f"{P}_abstention"] = 1 - r(g(f"{P}_all_N"), g(f"{P}_all_total"))
    return m

def strata_masks(cells):
    tr = np.array([c[0] for c in cells]); n = np.array([c[1] for c in cells]); s = np.array([c[2] for c in cells]); cls = np.array([L.TRUTH_CLASS[t] for t in tr]); M = {"all": np.ones(len(cells), bool)}
    for v in sorted(set(n)): M[f"n={v}"] = n == v
    for v in sorted(set(s)): M[f"snr={v}"] = s == v
    for v in ["exact", "near", "far"]: M[f"class={v}"] = cls == v
    return M

def bootstrap(R, cells, B, seed_seq):
    rng = np.random.default_rng(np.random.SeedSequence(seed_seq)); rows = []; nC = len(cells); allsel = np.ones(nC, bool); M = 2 * HALF
    for b in range(B):
        w = rng.multinomial(M, np.full(M, 1.0 / M), size=nC).astype(float).reshape(nC, 2, HALF); rows.append(metrics(cell_sums(R, w), allsel))
    return pd.DataFrame(rows)

def interval(v, level=0.95):
    v = np.asarray(v, float); lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return dict(se=float(np.nanstd(v, ddof=1)), lo=float(np.nanpercentile(v, lo)), hi=float(np.nanpercentile(v, hi)), n_nan=int(np.isnan(v).sum()), n=int(len(v)))

def read_h(point, ci, cfgd):
    """H_N1, H_N2, H_X1, H_X2 and the width qualifier as written in A1.6.5. More than 1 % NaN replicates make a reading 'not established'."""
    th, sz, pm = cfgd["h1_threshold"], cfgd["h2_size"], cfgd["placebo_margin"]; out = {}
    def bad(c): return c["n_nan"] > 0.01 * c["n"] or np.isnan(c["lo"]) or np.isnan(c["hi"])
    for P in ["N", "X"]:
        q = f"{P}_all"; c = ci[f"{q}_cNCV"]; lvl = "not established" if bad(c) else "holds" if c["lo"] >= th - TOL else "fails" if c["hi"] < th - TOL else "not established"
        c2 = ci[f"{q}_D_NCV_NB"]; p2 = point[f"{q}_D_NCV_NB"]; chg = "not established" if bad(c2) else "improved" if (p2 >= sz - TOL and c2["lo"] > TOL) else "not improved" if c2["hi"] < sz - TOL else "not established"
        cp = ci[f"{q}_D_NCV_PL"]; pp = point[f"{q}_D_NCV_PL"]; wq = "undefined" if bad(cp) else "beyond width" if (pp >= pm - TOL and cp["lo"] > TOL) else "not distinguishable from width"
        out[f"H_{P}1"] = lvl; out[f"H_{P}2"] = chg; out[f"width_{P}"] = wq
        out[f"H_{P}1_with_width"] = lvl if lvl != "holds" else f"holds, {wq}"; out[f"H_{P}2_with_width"] = chg if chg != "improved" else f"improved, {wq}"
    return out

# ------------------------------------------------------------------ save
def save_all(D, outdir, fz, mode, seed, boot_B, started, run_seconds, spec_ok, spec_hash, truths, ns, snrs, errors, ever_error=0):
    cfgd = fz["config"]; cells, A = build_arrays(D, truths, ns, snrs); kn = width_scale(A, cells); R = derived(A, cells, kn); w1 = np.ones((len(cells), 2, HALF)); S = cell_sums(R, w1, cfgd["boundary_count_range"]); masks = strata_masks(cells)
    point = {k: metrics(S, sel, pools=("all", "bnd")) for k, sel in masks.items()}
    boot = bootstrap(R, cells, boot_B, cfgd["bootstrap_seed_sequence"]); ci = {mk: interval(boot[mk].values, cfgd["ci_level"]) for mk in boot.columns}
    readings = read_h(point["all"], ci, cfgd)
    med = {}
    for P in ["N", "X"]:
        rp = A[f"cstar_{P}"] >= 0
        with np.errstate(invalid="ignore"):
            wn = (A[f"{P}_U_nb"] - A[f"{P}_diff"]) / A[f"{P}_delta"]; wc = (A[f"{P}_U_ncv"] - A[f"{P}_diff"]) / A[f"{P}_delta"]; ratio = A[f"{P}_se_ncv"] / A[f"{P}_se_nb"]
            z = (A[f"{P}_T"] - A[f"{P}_diff"]) / A[f"{P}_se_ncv"]
        zok = rp & np.isfinite(z); ok = rp & np.isfinite(wc) & np.isfinite(wn) & (A[f"{P}_delta"] > 0)
        med[P] = dict(median_width_over_delta_nb=float(np.median(wn[ok])) if ok.any() else None, median_width_over_delta_ncv=float(np.median(wc[ok])) if ok.any() else None,
                      se_ratio_mean=float(np.nanmean(ratio[rp])) if rp.any() else None, se_ratio_quartiles=[float(v) for v in np.nanpercentile(ratio[rp], [25, 50, 75])] if rp.any() else None,
                      mean_width_over_delta_nb=float(np.mean(wn[ok])) if ok.any() else None, mean_width_over_delta_ncv=float(np.mean(wc[ok])) if ok.any() else None,
                      z_mean=float(np.mean(z[zok])) if zok.any() else None, z_p95=float(np.percentile(z[zok], 95)) if zok.any() else None, z_excluded_nonfinite=int((rp & ~np.isfinite(z)).sum()), mean_signed_g=float(np.nanmean(A[f"{P}_mean_g"][rp])) if rp.any() else None, n_reported=int(rp.sum()))
        by_n = {}
        for n in ns:
            msk = rp & (np.array([c[1] for c in cells]) == n)[:, None, None]
            by_n[int(n)] = dict(ncv_fail_share=float(A[f"{P}_ncv_fail"][msk].mean()) if msk.any() else None, floor_share=float(A[f"{P}_floor_applies"][msk].mean()) if msk.any() else None, s2_le0_share=float(A[f"{P}_s2_le0"][msk].mean()) if msk.any() else None,
                                se_ratio_median=float(np.nanmedian(ratio[msk])) if msk.any() else None)
        med[P]["by_n"] = by_n
    D.to_csv(outdir / "dataset_level.csv", index=False); boot.to_csv(outdir / "bootstrap_replicates.csv", index=False)
    meta = dict(mode=mode, seed=seed, errors=errors, datasets_that_ever_raised_an_error=ever_error, point=point, bootstrap=ci, readings=readings, placebo_scale_kn=kn, descriptive=med,
                bootstrap_B=boot_B, bootstrap_seed_sequence=cfgd["bootstrap_seed_sequence"], spec_hash_matches_freeze=spec_ok, spec_sha256_notebook=spec_hash, freeze_record=fz,
                library_files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a16.py", Path(__file__)]},
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=__import__("scipy").__version__, pandas=pd.__version__, platform=platform.platform()),
                started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), compute_seconds_sum=run_seconds)
    (outdir / "a16_results.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))); return meta


# ------------------------------------------------------------------ tests
def _synth_arrays(nc=2, seed=1):
    rng = np.random.default_rng(seed); shp = (nc, 2, HALF); A = {}
    for P in ["N", "X"]:
        A[f"cstar_{P}"] = np.where(rng.random(shp) < .6, rng.integers(0, 3, shp), -1)
        d = rng.normal(.2, .1, shp); se = rng.uniform(.05, .15, shp); A[f"{P}_diff"] = d; A[f"{P}_se_nb"] = se; A[f"{P}_delta"] = np.full(shp, .5); A[f"{P}_U_nb"] = d + 1.729 * se
        sc = se * rng.uniform(.8, 1.6, shp); A[f"{P}_se_ncv"] = sc; A[f"{P}_U_ncv"] = d + 1.729 * sc; A[f"{P}_U_ncv1"] = d + 1.729 * sc * 1.05; A[f"{P}_U_ncv081"] = d + 1.729 * sc * .95
        A[f"{P}_T"] = rng.normal(.2, .15, shp); A[f"{P}_T_full"] = A[f"{P}_T"] + rng.normal(0, .02, shp); A[f"{P}_S2"] = rng.normal(0, 1, shp); A[f"{P}_mean_g"] = rng.normal(0, .01, shp)
        for k in FLAGS: A[f"{P}_{k}"] = rng.random(shp) < .1
    return A

def test_unit():
    cfgd = dict(h1_threshold=.93, h2_size=.02, placebo_margin=.01)
    # ---- nested scheme: partitions, formulas, floor and scaling on constructed values
    g = np.array([0.1, -0.1] * 10); v = np.full(20, 0.004); r = nested_se(g, v, se_nb=0.1, J=20); S2 = 0.01 - 0.004
    assert abs(r["S2"] - S2) < 1e-15 and abs(r["floor"] - 0.01 / (1 + 20 / 9)) < 1e-15 and r["floor_applies"] is False and r["s2_le0"] is False
    assert abs(r["se_ncv"] - np.sqrt(max(0.9 * S2, r["floor"]))) < 1e-15 and abs(r["se_ncv1"] - np.sqrt(max(S2, r["floor"]))) < 1e-15 and abs(r["se_ncv081"] - np.sqrt(max(.81 * S2, r["floor"]))) < 1e-15
    r = nested_se(np.full(20, .01), np.full(20, .01), se_nb=0.2, J=20); assert r["s2_le0"] and r["floor_applies"] and abs(r["se_ncv"] - np.sqrt(0.04 / (1 + 20 / 9))) < 1e-15
    r = nested_se(g, v, se_nb=0.2, J=20); assert r["floor_applies"] is True and abs(r["se_ncv"] ** 2 - r["floor"]) < 1e-15
    cfg = L.Config(seed=1, n_boot=20); rng = np.random.default_rng(3); m = 60; x = np.sort(rng.uniform(0, 10, m)); y = x * 0.3 + rng.normal(0, .5, m)
    perms = [np.random.default_rng(9).permutation(m) for _ in range(1)]; p = perms[0]
    for te in np.array_split(p, 10):
        tr = np.setdiff1d(p, te, assume_unique=True); assert len(te) == 6 and len(tr) == 54 and not set(te) & set(tr) and set(te) | set(tr) == set(range(m))
    o = ncv_parts(x, y, "linear", 0.1, 20, cfg, np.random.default_rng(5)); o2 = ncv_parts(x, y, "linear", 0.1, 20, cfg, np.random.default_rng(5)); assert o == o2                       # deterministic given the stream
    # hand computation of one outer split: e_out and v_b for a known candidate
    cand = L.LIB_BY_NAME["linear"]; xa, ya = x[:54], y[:54]; xb, yb = x[54:], y[54:]; e, d = _delta_and_d(cand, xa, ya, xb, yb, cfg); assert abs(e - d.mean()) < 1e-15 and len(d) == 6
    # nested quantities of one dataset do not depend on any other dataset (same stream, same data, other data in the process)
    _ = ncv_parts(x * 0.5 + 1, y, "const", 0.1, 20, cfg, np.random.default_rng(6)); assert ncv_parts(x, y, "linear", 0.1, 20, cfg, np.random.default_rng(5)) == o
    # v_b against a Monte Carlo estimate of the sampling variance of an outer-fold mean (pointwise differences d_i, iid draws)
    rr = np.random.default_rng(11); est = []; truev = []
    for _ in range(400):
        xs = rr.uniform(0, 10, 60); ys = 0.3 * xs + rr.normal(0, .5, 60); xt = rr.uniform(0, 10, 6); yt = 0.3 * xt + rr.normal(0, .5, 6)
        e_, d_ = _delta_and_d(cand, xs, ys, xt, yt, cfg); est.append(np.var(d_, ddof=1) / 6); truev.append(e_)
    assert 0.6 < np.mean(est) / np.var(truev) < 1.7, (np.mean(est), np.var(truev))                  # same order (the variance of e_out also contains the training-set variation)
    # ---- indicators, ratio of sums, bootstrap, readings
    A = _synth_arrays(2, 1); cells = [("constant", 100, 2), ("linear", 100, 2)]; kn = width_scale(A, cells); R = derived(A, cells, kn); w = np.ones((2, 2, HALF)); S = cell_sums(R, w, [2, 23]); mt = metrics(S, np.ones(2, bool), pools=("all", "bnd"))
    rp = A["cstar_N"] >= 0; manual = np.mean((A["N_T"] <= A["N_U_ncv"])[rp]); assert abs(mt["N_all_cNCV"] - manual) < 1e-12 and mt["N_all_N"] == rp.sum() and abs(mt["N_abstention"] - (1 - rp.mean())) < 1e-12
    assert abs(mt["N_all_D_NCV_NB"] - (np.mean((A["N_T"] <= A["N_U_ncv"])[rp]) - np.mean((A["N_T"] <= A["N_U_nb"])[rp]))) < 1e-12
    w2 = np.ones((2, 2, HALF)); w2[0, 0, 3] = 2; w2[0, 0, 7] = 0; S2_ = cell_sums(R, w2); assert abs(S2_["N_all_total"][0] - 2 * HALF) < 1e-12
    A0 = dict(A); A0["cstar_N"] = np.full((2, 2, HALF), -1, int); R0 = derived(A0, cells, width_scale(A0, cells)); m0 = metrics(cell_sums(R0, w, [2, 23]), np.ones(2, bool), pools=("all", "bnd")); assert np.isnan(m0["N_all_cNCV"]) and m0["N_abstention"] == 1.0   # empty reported set
    # placebo has the same median width scale by construction: k_n = median(se_ncv)/median(se_nb)
    for P in ["N", "X"]:
        for n, k in kn[P].items(): assert np.isfinite(k) and 0.5 < k < 2
    mk = lambda lo, hi, nn=0: dict(lo=lo, hi=hi, n_nan=nn, n=100, se=0.0)
    def ci_for(**kv):
        base = {}
        for P in ["N", "X"]: base.update({f"{P}_all_cNCV": mk(.94, .96), f"{P}_all_D_NCV_NB": mk(.025, .05), f"{P}_all_D_NCV_PL": mk(.012, .03)})
        base.update(kv); return base
    pt = {f"{P}_all_D_NCV_NB": .035 for P in "NX"}; pt.update({f"{P}_all_D_NCV_PL": .02 for P in "NX"}); r = read_h(pt, ci_for(), cfgd)
    assert r["H_N1"] == "holds" and r["H_N2"] == "improved" and r["width_N"] == "beyond width" and r["H_N1_with_width"] == "holds, beyond width" and r["H_X2_with_width"] == "improved, beyond width"
    pt2 = {k: v for k, v in pt.items()}; pt2["N_all_D_NCV_PL"] = .005; r = read_h(pt2, ci_for(**{"N_all_D_NCV_PL": mk(-.01, .02)}), cfgd); assert r["width_N"] == "not distinguishable from width" and r["H_N1_with_width"] == "holds, not distinguishable from width"
    r = read_h(pt, ci_for(**{"N_all_cNCV": mk(.90, .92), "N_all_D_NCV_NB": mk(-.01, .01)}), cfgd); assert r["H_N1"] == "fails" and r["H_N2"] == "not improved"
    r = read_h(pt, ci_for(**{"X_all_cNCV": mk(.92, .95), "X_all_D_NCV_NB": mk(.0, .05)}), cfgd); assert r["H_X1"] == "not established" and r["H_X2"] == "not established"
    r = read_h(pt, ci_for(**{"N_all_cNCV": mk(.94, .96, 5)}), cfgd); assert r["H_N1"] == "not established"
    r = read_h(pt, ci_for(**{"N_all_cNCV": mk(np.nan, np.nan)}), cfgd); assert r["H_N1"] == "not established"
    assert interval([1.0, np.nan, 3.0])["n_nan"] == 1
    b1 = bootstrap(R, cells, 8, [1, 2]); b2 = bootstrap(R, cells, 8, [1, 2]); assert b1.equals(b2)
    print("unit tests passed")

def test_isolation():
    """Arm X: S1 never reads S2 and S2 never reads S1 (the nested scheme runs on S2 alone); Arm N unaffected by the split."""
    truth, n, snr, rep, seed = "sine", 300, 32.0, 3, SMOKE_SEED; ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    x, y, sigma = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); f = L.true_curve(truth, XG)
    perm = L.dataset_rng(*key, 15, seed=seed).permutation(n); i1, i2 = np.sort(perm[: n // 2]), np.sort(perm[n // 2:]); assert len(i1) == n // 2 and len(i2) == n - n // 2 and not set(i1) & set(i2)
    base = None
    for tr in ["sine", "linear", "gompertz", "constant", "threshold", "sigmoid_steep"]:
        for nn_, ss_ in [(300, 32.0), (300, 8.0), (100, 32.0)]:
            for rp in range(6):
                k_ = (list(L.TRUTH_FN).index(tr), nn_, int(ss_ * 10), rp); xx, yy, sg = L.make_dataset(tr, nn_, ss_, L.dataset_rng(*k_, seed=seed)); ff = L.true_curve(tr, XG)
                r0 = run_core(xx, yy, sg, tr, k_, seed, 30, ff)
                if r0.get("sel_x") is not None: base = (tr, nn_, ss_, rp, xx, yy, sg, ff, k_, r0); break
            if base: break
        if base: break
    assert base is not None, "no dataset with a returned candidate in Arm X for the isolation test"
    tr, nn_, ss_, rp, xx, yy, sg, ff, k_, r0 = base; perm = L.dataset_rng(*k_, 15, seed=seed).permutation(nn_); j1, j2 = np.sort(perm[: nn_ // 2]), np.sort(perm[nn_ // 2:])
    ya = yy.copy(); ya[j2] += np.random.default_rng(1).normal(0, 3, len(j2)); ra = run_core(xx, ya, sg, tr, k_, seed, 30, ff)
    assert ra["sel_x"] == r0["sel_x"] and ra["n_guided_x"] == r0["n_guided_x"]                    # S1 decision unchanged when S2 changes
    yb = yy.copy(); yb[j1] += np.random.default_rng(2).normal(0, 3, len(j1)); rb = run_core(xx, yb, sg, tr, k_, seed, 30, ff)
    if rb.get("sel_x") == r0["sel_x"]:
        for kx in ["diff", "se_nb", "delta", "U_nb", "S2", "se_ncv", "T"]: assert np.array_equal(np.array(rb[f"X_{kx}"]), np.array(r0[f"X_{kx}"])), kx      # S2 quantities unchanged when S1 changes (given the same c*)
    assert abs(ra["X_diff"] - r0["X_diff"]) > 0 or ra["X_T"] != r0["X_T"]                            # and the changed half really changed the S2 quantities
    # the CV for c* alone has the same splits as a CV over all 13 candidates (permutations are drawn independently of the candidate list)
    lo, hi = float(xx.min()), float(xx.max()); t = (xx - lo) / (hi - lo); cfg = L.Config(seed=seed, n_boot=30)
    t_all = L.evaluate_candidates(t, yy, L.LIB, cfg, np.random.default_rng(4)).set_index("name"); t_one = L.evaluate_candidates(t, yy, [L.LIB_BY_NAME["linear"]], cfg, np.random.default_rng(4)).set_index("name")
    assert abs(t_all.loc["linear", "diff"] - t_one.loc["linear", "diff"]) < 1e-14 and abs(t_all.loc["linear", "se"] - t_one.loc["linear", "se"]) < 1e-14
    ss = [L.dataset_rng(*k_, *k, seed=seed).random() for k in [(15,), (15, 1, 999), (15, 2), (999,), (61, 1), (61, 2)]]; assert len(set(ss)) == 6        # distinct streams
    print("isolation tests passed")

def test_equiv(n_each=8):
    """Arm N reproduces c*, diff, se and T of the A1.4 procedure on stored A1.4 datasets (seed 17320); Arm X reproduces S1's selection, diff2, se2 and T_S2 of stored A1.5 datasets (seed 19937)."""
    out = {}
    for name, seed, d in [("A1.4", 17320, HERE.parent / "a14" / "out_full" / "datasets"), ("A1.5", 19937, HERE.parent / "a15" / "out_full" / "datasets")]:
        files = sorted(d.glob("ds_*.json")); assert files, f"no stored {name} datasets"; rng = np.random.default_rng(77); pick = [files[i] for i in rng.choice(len(files), 4 * n_each, replace=False)]; chk = nret = 0
        for p in pick:
            old = json.loads(p.read_text()); rc = old["record"]; truth, n, snr, rep = rc["truth"], rc["n"], rc["snr"], rc["rep"]; ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep); cfg = L.Config(seed=seed, n_boot=100)
            x, y, sg = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); f = L.true_curve(truth, XG)
            if name == "A1.4":
                r5 = frozen_pipeline(x, y, cfg, L.dataset_rng(*key, 999, seed=seed)); assert r5["sel"] == rc["selected"], (p.name, r5["sel"], rc["selected"]); chk += 1
                if r5["sel"] is not None:
                    c = [c for c in old["candidates"] if c["cand"] == r5["sel"]][0]; row = r5["tab"].loc[r5["sel"]]; assert abs(row["diff"] - c["diff"]) < 1e-12 and abs(row["se"] - c["se"]) < 1e-12
                    t = target1(x, y, f, cfg, r5["sel"]); assert (t == c["true_diff"]) or abs(t - c["true_diff"]) < 1e-10 or (not np.isfinite(t) and not np.isfinite(c["true_diff"])), (t, c["true_diff"]); nret += 1
            else:
                perm = L.dataset_rng(*key, 15, seed=seed).permutation(n); i1, i2 = np.sort(perm[: n // 2]), np.sort(perm[n // 2:]); r1 = frozen_pipeline(x[i1], y[i1], cfg, L.dataset_rng(*key, 15, 1, 999, seed=seed)); assert r1["sel"] == rc["sel1"], (p.name, r1["sel"], rc["sel1"]); chk += 1
                if r1["sel"] is not None:
                    x2, y2 = x[i2], y[i2]; lo2, hi2 = float(x2.min()), float(x2.max()); t2 = (x2 - lo2) / (hi2 - lo2)
                    tab2 = L.evaluate_candidates(t2, y2, [L.LIB_BY_NAME[r1["sel"]]], cfg, L.dataset_rng(*key, 15, 2, seed=seed)); c = [c for c in old["candidates"] if c["cand"] == r1["sel"]][0]
                    assert abs(tab2.iloc[0]["diff"] - c["diff2"]) < 1e-12 and abs(tab2.iloc[0]["se"] - c["se2"]) < 1e-12, (p.name,)
                    for tt, ref in [(target1(x2, y2, f, cfg, r1["sel"]), c["T2"]), (target1(x, y, f, cfg, r1["sel"]), c["Tfull"])]: assert (tt == ref) or abs(tt - ref) < 1e-10 or (not np.isfinite(tt) and not np.isfinite(ref)), (tt, ref)
                    nret += 1
        out[name] = (chk, nret)
    print(f"equivalence: A1.4 Arm N path {out['A1.4'][0]} datasets ({out['A1.4'][1]} with a returned candidate); A1.5 Arm X path {out['A1.5'][0]} datasets ({out['A1.5'][1]} with a returned candidate)")

def diag(reps=300, seed=CHECK_SEED):
    """Engineering diagnostic (A1.6.8): misspecified linear candidate, truth curve_mid, base model; prints ratio mean(SE_NCV^2)/Var(diff - T), floor share and coverage. Not used to tune anything."""
    cfg = L.Config(seed=seed, n_boot=30); cand = L.LIB_BY_NAME["linear"]; f = L.true_curve("curve_mid", XG); ti = list(L.TRUTH_FN).index("curve_mid"); res = {}
    for m in [50, 100]:
        rows = []
        for rep in range(reps):
            rng = L.dataset_rng(ti, m, 80, rep, 1, seed=seed); x = rng.uniform(0, 10, m); y = L.true_curve("curve_mid", x) + rng.normal(0, 1 / np.sqrt(8), m)
            lo, hi = float(x.min()), float(x.max()); t = (x - lo) / (hi - lo); tab = L.evaluate_candidates(t, y, [cand], cfg, L.dataset_rng(ti, m, 80, rep, 2, seed=seed)).iloc[0]; J = 20
            p = ncv_parts(x, y, "linear", tab["se"], J, cfg, L.dataset_rng(ti, m, 80, rep, 3, seed=seed)); T = target1(x, y, f, cfg, "linear"); tq = stats.t.ppf(.95, J - 1)
            rows.append(dict(diff=tab["diff"], se_nb=tab["se"], se_ncv=p["se_ncv"], floor=p["floor_applies"], T=T, cov_ncv=T <= tab["diff"] + tq * p["se_ncv"], cov_nb=T <= tab["diff"] + tq * tab["se"]))
        d = pd.DataFrame(rows); ok = np.isfinite(d["T"]); res[m] = dict(ratio=float((d["se_ncv"][ok] ** 2).mean() / np.var((d["diff"] - d["T"])[ok])), ratio_nb=float((d["se_nb"][ok] ** 2).mean() / np.var((d["diff"] - d["T"])[ok])),
                                                                        floor_share=float(d["floor"].mean()), cov_ncv=float(d["cov_ncv"][ok].mean()), cov_nb=float(d["cov_nb"][ok].mean()), n_ok=int(ok.sum()))
        print(m, res[m], flush=True)
    return res


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["full", "smoke", "equiv", "unit", "diag"]); ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true"); ap.add_argument("--out", default=None); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--freeze", default=None); a = ap.parse_args()
    if a.mode == "unit": test_unit(); test_isolation(); sys.exit()
    if a.mode == "equiv": test_equiv(); sys.exit()
    if a.mode == "diag": diag(); sys.exit()
    fz = load_freeze(a.freeze); cfgd = fz["config"]; spec_ok, spec_hash = check_spec(fz); started = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.mode == "full":
        if not spec_ok: sys.exit(f"STOP: specification hash {spec_hash} differs from the freeze record {fz['spec_sha256']}")
        if code_hashes() != fz.get("code_sha256"): sys.exit(f"STOP: code hashes {code_hashes()} differ from the freeze record {fz.get('code_sha256')}")
        seed, truths, ns, snrs, reps, B = cfgd["seed"], list(L.TRUTH_FN), cfgd["n_list"], cfgd["snr_list"], cfgd["datasets_per_cell"], cfgd["bootstrap_B"]; outdir = Path(a.out or HERE / "out_full")
    else:
        seed = SMOKE_SEED; assert seed != cfgd["seed"] and seed not in cfgd["excluded_seeds"]
        truths, ns, snrs, reps, B = ["constant", "linear", "sine"], [100], [8], 2 * HALF, 40; outdir = Path(a.out or HERE / "out_smoke")
    outdir.mkdir(parents=True, exist_ok=True); logf = open(outdir / "run.log", "a")
    def log(m): s = f"[{time.strftime('%H:%M:%S')}] {m}"; print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"mode={a.mode} seed={seed} spec_hash_matches_freeze={spec_ok}")
    jobs = make_jobs(truths, ns, snrs, reps)
    finished = run_all(jobs, outdir, seed, cfgd["probe_n_boot"], cfgd, n_jobs=a.jobs, stop_after=a.stop_after, retry_errors=a.retry_errors, log=log)
    if finished:
        D, secs, ever_error = load_results(outdir)
        if len(D) != len(jobs): sys.exit(f"incomplete: {len(D)} of {len(jobs)} datasets")
        errors = int((D["status"] == "error").sum()); log(f"datasets {len(D)}, errors {errors}, datasets that ever raised an error or had a nested failure: {ever_error}; seconds per dataset {secs / len(D):.1f}")
        meta = save_all(D, outdir, fz, a.mode, seed, B, started, secs, spec_ok, spec_hash, truths, ns, snrs, errors, ever_error)
        log("readings: " + json.dumps(meta["readings"])); log("saved")
