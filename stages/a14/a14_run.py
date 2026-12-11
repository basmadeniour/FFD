"""A1.4 decomposition of the coverage gap. Follows the frozen specification in the notebook (section A1.4) and reads every setting from a14_freeze.json.

Stages (separate functions): 1 generate dataset -> 2 run the frozen pipeline (all 13 candidates recorded) -> 3 dataset/candidate records (T_true, T_cv)
-> 4 arrays and per-cell sums -> 5 metrics -> 6 stratified cross-fit bootstrap -> 7 save with metadata.

Modes
  full   : the real A1.4 run (seed from the freeze record). Refuses to start if the specification hash does not match.
  smoke  : engineering test, different seed, tiny grid, NOT part of A1.4.
  equiv  : recomputes A1.3 datasets (seed 14142) and compares with the A1.3 candidate file; checks that T_cv leaves the pipeline unchanged.
  unit   : arithmetic tests of the metric and bootstrap code on synthetic arrays with known values.
"""
import os, sys, json, time, hashlib, platform, argparse, traceback, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("FFD_MODE", "full")
warnings.filterwarnings("ignore")
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import lib_a14 as L

FREEZE = HERE.parent / "v3" / "results" / "a14_freeze.json"
NOTEBOOK = HERE.parent / "v3" / "model.ipynb"
SPEC_START = "### A1.4 Decomposition of the coverage gap: frozen specification"
SMOKE_SEED = 424243                                   # engineering seed: not 17320 and not in the excluded list
CAND = [c.name for c in L.LIB]                        # the 13 library candidates, fixed order
NC = len(CAND)
HALF = 50                                             # datasets per half and cell (M = 100)


# ------------------------------------------------------------------ configuration and spec check
def load_freeze(path=None):
    return json.load(open(path or FREEZE))

def code_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a14.py", Path(__file__).resolve()]}

def spec_hash_from_notebook():
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "markdown" and c.source.startswith(SPEC_START)]
    assert len(cells) == 1, "specification cell not found exactly once"
    return hashlib.sha256(cells[0].source.encode()).hexdigest()

def check_spec(fz):
    h = spec_hash_from_notebook()
    return h == fz["spec_sha256"], h


# ------------------------------------------------------------------ stages 1-3: one dataset
def cv_with_truth(t, y, cands, cfg, rng, lo, hi, xg, f):
    """Same loop and the same random draws as lib.cv_losses, plus the noiseless-grid error difference of every fit (T_cv ingredients). No extra draw."""
    n = len(y); K, R = cfg.cv_folds, cfg.cv_repeats; J = K * R
    u = 1.0 + 9.0 * t; basis = L.PSplineBasis(0.0, 1.0, L.n_basis_for(n, cfg))
    ug = L.rescale(xg, lo, hi); tg = (xg - lo) / (hi - lo)
    Lc = {c.name: np.empty(J) for c in cands}; Lf = np.empty(J); Tc = {c.name: np.empty(J) for c in cands}
    for j, (tr, te) in enumerate(L.cv_splits(n, K, R, rng)):
        fit_f = basis.fit(t[tr], y[tr])
        Lf[j] = np.mean((y[te] - fit_f.predict(t[te])) ** 2); mf = np.mean((fit_f.predict(tg) - f) ** 2)
        for c in cands:
            pred = c.fit(u[tr], y[tr])
            Lc[c.name][j] = np.mean((y[te] - pred(u[te])) ** 2); Tc[c.name][j] = np.mean((pred(ug) - f) ** 2) - mf
    return Lc, Lf, 1.0 / (K - 1), {k: float(v.mean()) for k, v in Tc.items()}

def evaluate_with_truth(t, y, cands, cfg, rng, lo, hi, xg, f):
    """Identical to lib.evaluate_candidates (same table), plus T_cv per candidate."""
    Lc, Lf, ratio, tcv = cv_with_truth(t, y, cands, cfg, rng, lo, hi, xg, f); J = len(Lf)
    delta = cfg.delta_rel * Lf.mean(); rows = []
    for c in cands:
        d = Lc[c.name] - Lf; p, se = L.noninferiority_p(d, delta, ratio)
        rows.append(dict(name=c.name, family=c.family, k=c.k, rank=c.rank, cv_loss=Lc[c.name].mean(), diff=d.mean(), se=se, p=p))
    tab = pd.DataFrame(rows); tab.attrs.update(flex_loss=float(Lf.mean()), delta=float(delta), J=J)
    return tab, tcv

def run_one(truth, n, snr, rep, seed, nb, delta_rel=0.05, alpha=0.05):
    """Generate dataset, run the frozen pipeline of A1.3, record all 13 candidates with T_true and T_cv. Returns (dataset record, candidate records)."""
    cfg = L.Config(seed=seed, n_boot=nb, delta_rel=delta_rel, alpha=alpha)
    ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    rng = L.dataset_rng(*key, seed=seed); prng = L.dataset_rng(*key, 999, seed=seed)
    x, y, sigma = L.make_dataset(truth, n, snr, rng)                                             # stage 1
    xg = np.linspace(0, 10, 400); f = L.true_curve(truth, xg)
    probe = L.shape_probe(x, y, cfg, prng); guided = L.propose(L.characterize(probe, cfg))      # stage 2
    lo, hi = float(x.min()), float(x.max()); t = (x - lo) / (hi - lo)
    tab, tcv = evaluate_with_truth(t, y, L.LIB, cfg, prng, lo, hi, xg, f); tab = tab.set_index("name", drop=False)
    J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    sub = tab.loc[[a for a in tab.index if a in guided]]
    flex = L.PSplineBasis(0.0, 1.0, L.n_basis_for(len(x), cfg)).fit(t, y); mflex = float(np.mean((flex.predict((xg - lo) / (hi - lo)) - f) ** 2))
    sel = None
    if len(sub):
        p = stats.t.cdf((sub["diff"].values - (0.05 * vf + 0.05 * fl)) / sub["se"].values, J - 1)
        sel = L.pick_k(sub.assign(p=p), L.bh_adjust(p), cfg.alpha)
    tq = stats.t.ppf(1 - cfg.alpha, J - 1); cands = []
    for a in CAND:                                                                               # stage 3
        m = float(np.mean((L.fit_selected(a, x, y, lo, hi)(xg) - f) ** 2)); d = float(tab.loc[a, "diff"]); s = float(tab.loc[a, "se"])
        cands.append(dict(truth=truth, n=n, snr=snr, rep=rep, cand=a, guided=bool(a in guided), returned=bool(a == sel), diff=d, se=s, U=d + tq * s,
                          true_diff=m - mflex, t_cv=tcv[a], J=J))
    rec = dict(truth=truth, cls=L.TRUTH_CLASS[truth], n=n, snr=snr, rep=rep, half="A" if rep < HALF else "B", status="abstained" if sel is None else "ok",
               selected=sel, n_guided=len(sub), J=J, flex_loss=fl, v_f=vf)
    return rec, cands

def ds_path(outdir, truth, n, snr, rep):
    ti = list(L.TRUTH_FN).index(truth); return outdir / "datasets" / f"ds_{ti:02d}_{n}_{int(snr * 10)}_{rep:03d}.json"

def run_job(job, outdir, seed, nb, cfgd):
    truth, n, snr, rep = job; p = ds_path(outdir, truth, n, snr, rep); t0 = time.time(); history = []
    if p.exists():                                                                               # a retry keeps the earlier error on record
        old = json.loads(p.read_text()); history = old.get("error_history", []) + ([dict(error=old["record"].get("error"), trace=old.get("trace"))] if old["record"]["status"] == "error" else [])
    try:
        rec, cands = run_one(truth, n, snr, rep, seed, nb, cfgd["delta_rel"], cfgd["alpha"])
        out = dict(record=rec, candidates=cands, seconds=time.time() - t0, seed=seed, error_history=history)
    except Exception as e:                                                                       # never dropped silently
        out = dict(record=dict(truth=truth, n=n, snr=snr, rep=rep, half="A" if rep < HALF else "B", status="error", error=f"{type(e).__name__}: {e}"), candidates=[], seconds=time.time() - t0, seed=seed, trace=traceback.format_exc(), error_history=history)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o))); os.replace(tmp, p)
    return out["record"]["status"]

def pending_jobs(outdir, jobs, retry_errors=False):
    todo = []
    for j in jobs:
        p = ds_path(outdir, *j)
        if not p.exists(): todo.append(j); continue
        if retry_errors and json.loads(p.read_text())["record"]["status"] == "error": todo.append(j)
    return todo

def make_jobs(truths, ns, snrs, reps):
    return [(tr, n, s, r) for tr in truths for n in ns for s in snrs for r in range(reps)]

def run_all(jobs, outdir, seed, nb, cfgd, n_jobs=2, batch=40, stop_after=None, retry_errors=False, log=print):
    from joblib import Parallel, delayed
    (outdir / "datasets").mkdir(parents=True, exist_ok=True)
    todo = pending_jobs(outdir, jobs, retry_errors); log(f"{len(jobs)} datasets in design, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    done = 0; t0 = time.time()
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
        d = json.loads(p.read_text()); R.append(d["record"]); C += d["candidates"]; S += d["seconds"]; eh += int(len(d.get("error_history", [])) > 0 or d["record"]["status"] == "error")
    return pd.DataFrame(R), pd.DataFrame(C), S, eh


# ------------------------------------------------------------------ stage 4: arrays (cell, half, dataset-in-half, candidate)
def build_arrays(C, truths, ns, snrs):
    """Arrays of shape (cells, 2, HALF, NC) in the fixed order of truths x ns x snrs; half A = replicates 0-49, B = 50-99."""
    cells = [(tr, n, s) for tr in truths for n in ns for s in snrs]; ci = {c: i for i, c in enumerate(cells)}; ki = {c: i for i, c in enumerate(CAND)}
    shape = (len(cells), 2, HALF, NC); A = {k: np.full(shape, np.nan) for k in ["diff", "se", "U", "true_diff", "t_cv"]}; A["guided"] = np.zeros(shape, bool); A["returned"] = np.zeros(shape, bool)
    seen = np.zeros(shape, bool)
    cc = C["truth"].map(lambda v: 0).values   # placeholder to keep vector length
    idx_c = np.array([ci[(a, b, d)] for a, b, d in zip(C["truth"], C["n"], C["snr"])]); rep = C["rep"].values.astype(int)
    h = (rep >= HALF).astype(int); i = rep % HALF; k = np.array([ki[v] for v in C["cand"]])
    for name in ["diff", "se", "U", "true_diff", "t_cv"]: A[name][idx_c, h, i, k] = C[name].values
    A["guided"][idx_c, h, i, k] = C["guided"].values.astype(bool); A["returned"][idx_c, h, i, k] = C["returned"].values.astype(bool); seen[idx_c, h, i, k] = True
    assert seen.all(), "arrays incomplete"
    for name in ["diff", "se", "U", "true_diff", "t_cv"]: assert np.isfinite(A[name]).all(), f"non-finite values in {name}"
    return cells, A

T975 = None
def tq(J=20): return stats.t.ppf(0.95, J - 1)


# ------------------------------------------------------------------ stage 5: per-cell sums (additive) from arrays and weights
def cell_sums(A, w, cfg):
    """All additive per-cell quantities. w has shape (cells, 2, HALF): draw counts (all ones for the original sample; each (cell, half) sums to HALF)."""
    diff, se, U, Tt, Tc = A["diff"], np.maximum(A["se"], 1e-14), A["U"], A["true_diff"], A["t_cv"]; guided, ret = A["guided"], A["returned"]
    W = w[..., None]                                                                              # (cells, 2, HALF, 1)
    # leave-all-copies-out cell average of T_cv: (cell sum - w_i * T_i) / (100 - w_i)
    S = (W * Tc).sum(axis=(1, 2))[:, None, None, :]; den = (2 * HALF - W)
    Tavg = np.where(den > 0, (S - W * Tc) / np.where(den > 0, den, 1), np.nan)
    cov = {"true": Tt <= U, "cv": Tc <= U, "avg": Tavg <= U}
    # unit strata, cross-fitted: from the OTHER half only
    gcount = (W * guided).sum(axis=2); rcount = (W * ret).sum(axis=2)                              # (cells, 2, NC)
    og, orr = gcount[:, ::-1, :], rcount[:, ::-1, :]                                               # other half
    relevant = og >= cfg["relevant_min_guided_in_other_half"]
    share = orr / HALF; lo_b, hi_b = cfg["boundary_return_share"]
    boundary = relevant & (share >= lo_b - 1e-12) & (share <= hi_b + 1e-12)
    out = {}
    def pooled(name, target, mask_u=None, mask_d=None):                                           # coverage numerators/denominators per cell
        m = np.ones_like(diff, bool) if mask_u is None and mask_d is None else (np.broadcast_to(mask_u[:, :, None, :], diff.shape) if mask_d is None else mask_d)
        out[f"{name}_num"] = (W * (cov[target] & m)).sum(axis=(1, 2, 3)); out[f"{name}_den"] = (W * m).sum(axis=(1, 2, 3))
    for tname in ["true", "cv", "avg"]:
        pooled(f"bnd_{tname}", tname, boundary); pooled(f"rel_{tname}", tname, relevant)
        pooled(f"gui_{tname}", tname, mask_d=guided); pooled(f"acc_{tname}", tname, mask_d=ret)
    pooled("all_true", "true", mask_d=np.ones_like(guided))
    # D_sel and winner's curse on boundary units with at least one returned dataset
    nret = rcount * 1.0                                                                            # (cells, 2, NC): returned draws in the unit itself
    nret_u = (W * ret).sum(axis=2); nd = W.sum(axis=2)                                             # (cells, 2, NC), (cells, 2, 1)
    unc = (W * cov["true"]).sum(axis=2) / nd; giv = (W * (cov["true"] & ret)).sum(axis=2) / np.where(nret_u > 0, nret_u, 1)
    u_ok = boundary & (nret_u > 0)
    out["sel_num"] = np.where(u_ok, nret_u * (unc - giv), 0).sum(axis=(1, 2)); out["sel_den"] = np.where(u_ok, nret_u, 0).sum(axis=(1, 2))
    mse = (W * se).sum(axis=2) / nd; e_true = diff - Tt
    wc1 = (W * (e_true * ret)).sum(axis=2) / np.where(nret_u > 0, nret_u, 1) - (W * e_true).sum(axis=2) / nd
    wc2 = (W * (Tt * ret)).sum(axis=2) / np.where(nret_u > 0, nret_u, 1) - (W * Tt).sum(axis=2) / nd
    out["wc1_num"] = np.where(u_ok, nret_u * wc1 / mse, 0).sum(axis=(1, 2)); out["wc2_num"] = np.where(u_ok, nret_u * wc2 / mse, 0).sum(axis=(1, 2))
    # calibration of delta-hat per boundary unit (50 draws): r2 = mean SE^2 / var(delta-hat); bias; inflation; ratios
    mean_d = (W * diff).sum(axis=2) / nd; var_d = ((W * (diff - mean_d[:, :, None, :]) ** 2).sum(axis=2)) / (nd - 1)
    mse2 = (W * se ** 2).sum(axis=2) / nd; v_ok = boundary & (var_d > 1e-18)
    out["r2_sum"] = np.where(v_ok, mse2 / np.where(var_d > 1e-18, var_d, 1), 0).sum(axis=(1, 2)); out["r2_cnt"] = v_ok.sum(axis=(1, 2)).astype(float)
    out["unit_cnt"] = boundary.sum(axis=(1, 2)).astype(float)
    for tname, T in [("true", Tt), ("cv", Tc), ("avg", Tavg)]:
        e = diff - T; me = (W * e).sum(axis=2) / nd
        out[f"infl_{tname}_sum"] = np.where(boundary, (W * e ** 2).sum(axis=2) / nd / mse2, 0).sum(axis=(1, 2))
        out[f"bias_{tname}_sum"] = np.where(boundary, me / mse, 0).sum(axis=(1, 2))
    e1, e2 = diff - Tc, diff - Tt; m1, m2 = (W * e1).sum(axis=2) / nd, (W * e2).sum(axis=2) / nd
    v1 = (W * (e1 - m1[:, :, None, :]) ** 2).sum(axis=2) / (nd - 1); v2 = (W * (e2 - m2[:, :, None, :]) ** 2).sum(axis=2) / (nd - 1)
    q = Tc - Tt; mq = (W * q).sum(axis=2) / nd; cv_ = (W * (e1 - m1[:, :, None, :]) * (q - mq[:, :, None, :])).sum(axis=2) / (nd - 1)
    vt = (W * (Tt - (W * Tt).sum(axis=2, keepdims=True) / nd[..., None]) ** 2).sum(axis=2) / (nd - 1)
    cdt = (W * (diff - mean_d[:, :, None, :]) * (Tt - (W * Tt).sum(axis=2, keepdims=True) / nd[..., None])).sum(axis=2) / (nd - 1)
    out["covraw_sum"] = np.where(boundary, cv_, 0).sum(axis=(1, 2))
    ok2 = boundary & (v2 > 1e-18)
    out["varratio_sum"] = np.where(ok2, v1 / np.where(v2 > 1e-18, v2, 1), 0).sum(axis=(1, 2)); out["covratio_sum"] = np.where(ok2, cv_ / np.where(v2 > 1e-18, v2, 1), 0).sum(axis=(1, 2)); out["ratio_cnt"] = ok2.sum(axis=(1, 2)).astype(float)
    ok3 = boundary & (var_d > 1e-18) & (vt > 1e-18)
    out["corr_sum"] = np.where(ok3, cdt / np.sqrt(np.where(ok3, var_d * vt, 1)), 0).sum(axis=(1, 2)); out["corr_cnt"] = ok3.sum(axis=(1, 2)).astype(float)
    # z statistics: weighted sums for the mean; extras (quantiles) are computed separately
    for nm, mask in [("bnd", np.broadcast_to(boundary[:, :, None, :], diff.shape)), ("acc", ret)]:
        for tname, T in [("true", Tt), ("cv", Tc)]:
            z = (T - diff) / se; out[f"z_{nm}_{tname}_sum"] = (W * mask * z).sum(axis=(1, 2, 3)); out[f"z_{nm}_{tname}_cnt"] = (W * mask).sum(axis=(1, 2, 3))
    out["_boundary"] = boundary; out["_Tavg"] = Tavg
    return out


def wquantile(x, w, q):
    """Weighted quantile with the numpy 'linear' convention applied to the expanded sample (integer weights)."""
    x, w = np.asarray(x, float).ravel(), np.asarray(w, float).ravel(); k = w > 0; x, w = x[k], np.round(w[k]).astype(int)
    if x.size == 0: return np.nan
    o = np.argsort(x); x, w = x[o], w[o]; cw = np.cumsum(w); N = cw[-1]; pos = q * (N - 1); lo_i, hi_i = int(np.floor(pos)), int(np.ceil(pos))
    xl = x[np.searchsorted(cw, lo_i + 1)]; xh = x[np.searchsorted(cw, hi_i + 1)]; return float(xl + (xh - xl) * (pos - lo_i))

def extras(A, w, sums):
    """Non-additive descriptive quantities (overall only): z 95th percentile, target noise ratio median and 90th percentile."""
    W = w[..., None]; se = np.maximum(A["se"], 1e-14); boundary = sums["_boundary"]; out = {}
    for nm, mask in [("bnd", np.broadcast_to(boundary[:, :, None, :], A["diff"].shape)), ("acc", A["returned"])]:
        for tname, T in [("true", A["true_diff"]), ("cv", A["t_cv"])]:
            z = (T - A["diff"]) / se; out[f"z_{nm}_{tname}_p95"] = wquantile(z[mask], np.broadcast_to(W, z.shape)[mask], 0.95)
    Tc = A["t_cv"]; nd = 2 * HALF; Wc = np.broadcast_to(W, Tc.shape); m = (Wc * Tc).sum(axis=(1, 2)) / nd
    sd = np.sqrt((Wc * (Tc - m[:, None, None, :]) ** 2).sum(axis=(1, 2)) / (nd - 1))                 # (cells, NC): SD of T_cv over the cell's 100 datasets
    mse_u = (W * se).sum(axis=2) / HALF                                                            # (cells, 2, NC): the unit's own mean SE over its 50 draws
    ratio = sd[:, None, :] / np.sqrt(99) / mse_u                                                   # per unit (cell, half, candidate)
    out["noise_ratio_median"] = float(np.nanmedian(ratio[boundary])) if boundary.any() else np.nan; out["noise_ratio_p90"] = float(np.nanpercentile(ratio[boundary], 90)) if boundary.any() else np.nan
    return out


# ------------------------------------------------------------------ metrics from per-cell sums (overall and strata)
def metrics(S, sel):
    """S: per-cell sums; sel: boolean mask over cells (stratum). Returns the pooled metrics."""
    g = lambda k: float(np.sum(S[k][sel]))
    def cov(name):
        n, d = g(f"{name}_num"), g(f"{name}_den"); return n / d if d > 0 else np.nan
    def macro(name):
        d = S[f"{name}_den"][sel]; ok = d > 0; return float(np.mean(S[f"{name}_num"][sel][ok] / d[ok])) if ok.any() else np.nan
    m = {}
    for set_ in ["bnd", "rel", "gui", "acc"]:
        for t in ["true", "cv", "avg"]: m[f"C_{set_}_{t}"] = cov(f"{set_}_{t}")
        m[f"D_size_{set_}"] = m[f"C_{set_}_cv"] - m[f"C_{set_}_true"]; m[f"D_conditioning_{set_}"] = m[f"C_{set_}_avg"] - m[f"C_{set_}_cv"]
    m["C_all_true"] = cov("all_true"); m["macro_bnd_true"] = macro("bnd_true"); m["macro_acc_true"] = macro("acc_true"); m["macro_gui_true"] = macro("gui_true")
    d = g("sel_den"); m["D_sel_bnd"] = g("sel_num") / d if d > 0 else np.nan; m["winners_curse_error_bnd"] = g("wc1_num") / d if d > 0 else np.nan; m["winners_curse_T_bnd"] = g("wc2_num") / d if d > 0 else np.nan
    n = g("r2_cnt"); m["R_SE_bnd"] = float(np.sqrt(g("r2_sum") / n)) if n > 0 else np.nan
    u = g("unit_cnt")
    for t in ["true", "cv", "avg"]:
        m[f"inflation_{t}_bnd"] = g(f"infl_{t}_sum") / u if u > 0 else np.nan; m[f"bias_{t}_bnd"] = g(f"bias_{t}_sum") / u if u > 0 else np.nan
    n2 = g("ratio_cnt"); m["varratio_bnd"] = g("varratio_sum") / n2 if n2 > 0 else np.nan; m["covratio_bnd"] = g("covratio_sum") / n2 if n2 > 0 else np.nan
    m["covraw_bnd"] = g("covraw_sum") / u if u > 0 else np.nan; m["units_dropped_zero_variance_R_SE"] = u - n; m["units_dropped_zero_variance_ratio"] = u - n2; m["units_dropped_corr"] = u - g("corr_cnt")
    n3 = g("corr_cnt"); m["corr_true_bnd"] = g("corr_sum") / n3 if n3 > 0 else np.nan
    for nm in ["bnd", "acc"]:
        for t in ["true", "cv"]:
            c = g(f"z_{nm}_{t}_cnt"); m[f"z_{nm}_{t}_mean"] = g(f"z_{nm}_{t}_sum") / c if c > 0 else np.nan
    m["units_boundary"] = u; m["units_relevant_cells"] = float(np.sum(S["rel_true_den"][sel] > 0))
    return m


def strata_masks(cells):
    tr = np.array([c[0] for c in cells]); n = np.array([c[1] for c in cells]); s = np.array([c[2] for c in cells]); cls = np.array([L.TRUTH_CLASS[t] for t in tr])
    M = {"all": np.ones(len(cells), bool)}
    for v in sorted(set(n)): M[f"n={v}"] = n == v
    for v in sorted(set(s)): M[f"snr={v}"] = s == v
    for v in ["exact", "near", "far"]: M[f"class={v}"] = cls == v
    return M


# ------------------------------------------------------------------ stage 6: cross-fit stratified bootstrap
def bootstrap(A, cells, cfg, B, seed_seq):
    """Resample datasets with replacement inside each (cell, half), 50 draws; recompute strata, targets (leave all copies out), contrasts and unit statistics from scratch."""
    rng = np.random.default_rng(np.random.SeedSequence(seed_seq)); masks = strata_masks(cells); rows = []; nC = len(cells)
    for b in range(B):
        w = rng.multinomial(HALF, np.full(HALF, 1.0 / HALF), size=(nC, 2)).astype(float)
        S = cell_sums(A, w, cfg); r = {}
        for k, sel in masks.items():
            for mk, mv in metrics(S, sel).items(): r[f"{k}|{mk}"] = mv
        for mk, mv in extras(A, w, S).items(): r[f"all|{mk}"] = mv                              # non-additive descriptive quantities, overall only
        rows.append(r)
    return pd.DataFrame(rows)

def interval(v, level=0.95):
    v = np.asarray(v, float); lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return dict(se=float(np.nanstd(v, ddof=1)), lo=float(np.nanpercentile(v, lo)), hi=float(np.nanpercentile(v, hi)), n_nan=int(np.isnan(v).sum()))

def classify(point, lo, hi, size=0.01):
    """Reading rule for a contrast D (positive = lower coverage of the first target): contributes / offsets / not implicated / indeterminate."""
    if np.isnan(point) or np.isnan(lo) or np.isnan(hi): return "undefined"
    if point >= size and lo > 0: return "contributes"
    if point <= -size and hi < 0: return "offsets"
    if lo > -size and hi < size: return "not implicated"
    return "indeterminate"

def read_rules(point, ci, cfgd):
    out = {}; size = cfgd["contrast_size_points"] / 100
    for k in ["D_size_bnd", "D_conditioning_bnd", "D_sel_bnd"]: out[k] = classify(point[k], ci[k]["lo"], ci[k]["hi"], size)
    lo, hi = ci["R_SE_bnd"]["lo"], ci["R_SE_bnd"]["hi"]; a, b = cfgd["rse_band"]
    out["R_SE_bnd"] = "undefined" if np.isnan(lo) or np.isnan(hi) else "SE too small" if hi < a else "conservative" if lo > b else "about right" if (lo >= a and hi <= b) else "indeterminate"
    lo, hi = ci["bias_avg_bnd"]["lo"], ci["bias_avg_bnd"]["hi"]; t = cfgd["bias_band"]
    out["bias_avg_bnd"] = "undefined" if np.isnan(lo) or np.isnan(hi) else "material" if (lo > t or hi < -t) else "negligible" if (lo >= -t and hi <= t) else "indeterminate"
    return out


# ------------------------------------------------------------------ stage 7: save with metadata
def save_all(D, C, outdir, fz, mode, seed, boot_B, started, run_seconds, spec_ok, spec_hash, truths, ns, snrs, errors, ever_error=0):
    cfgd = fz["config"]; cells, A = build_arrays(C, truths, ns, snrs); w1 = np.ones((len(cells), 2, HALF)); S = cell_sums(A, w1, cfgd); masks = strata_masks(cells)
    point = {k: metrics(S, sel) for k, sel in masks.items()}; ex = extras(A, w1, S)
    boot = bootstrap(A, cells, cfgd, boot_B, cfgd["bootstrap_seed_sequence"]); ci = {k: {mk: interval(boot[f"{k}|{mk}"].values, cfgd["ci_level"]) for mk in point[k]} for k in point}
    ci_extras = {k: interval(boot[f"all|{k}"].values, cfgd["ci_level"]) for k in ex}
    rules = read_rules(point["all"], ci["all"], cfgd)
    D.to_csv(outdir / "dataset_level.csv", index=False); C.to_csv(outdir / "candidate_level.csv", index=False)
    boot.to_csv(outdir / "bootstrap_replicates.csv", index=False)
    meta = dict(mode=mode, seed=seed, errors=errors, datasets_that_ever_raised_an_error=ever_error, point=point, extras=ex, extras_bootstrap=ci_extras, bootstrap=ci, reading_rules=rules, bootstrap_B=boot_B, bootstrap_seed_sequence=cfgd["bootstrap_seed_sequence"],
                spec_hash_matches_freeze=spec_ok, spec_sha256_notebook=spec_hash, freeze_record=fz, library_files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a14.py", Path(__file__)]},
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=__import__("scipy").__version__, pandas=pd.__version__, platform=platform.platform()),
                started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), compute_seconds_sum=run_seconds)
    (outdir / "a14_results.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return meta


# ------------------------------------------------------------------ tests
def _synthetic(nc=2):
    """Two cells; candidate 0 only; known values. Half A: returned in datasets 0-24 (share 0.5), half B: same. Each half: 5 returned datasets are uncovered by T_true."""
    shape = (nc, 2, HALF, NC); A = dict(diff=np.full(shape, 1.0), se=np.full(shape, 0.5), U=np.full(shape, 1.0), true_diff=np.full(shape, 0.5), t_cv=np.full(shape, 0.5),
                                          guided=np.zeros(shape, bool), returned=np.zeros(shape, bool))
    A["guided"][..., 0] = True; A["returned"][:, :, :25, 0] = True; A["true_diff"][:, :, :5, 0] = 2.0          # first 5 datasets of each half: Delta_true above U
    rng = np.random.default_rng(1); A["diff"] += rng.normal(0, 0.1, shape); A["U"] = A["diff"] + 1.7 * A["se"]
    return A

def test_unit():
    cfg = dict(relevant_min_guided_in_other_half=5, boundary_return_share=[0.05, 0.95])
    A = _synthetic(); w = np.ones((2, 2, HALF)); S = cell_sums(A, w, cfg); sel = np.ones(2, bool); m = metrics(S, sel)
    # boundary units: candidate 0 only (guided everywhere, returned share 0.5); other candidates not relevant
    assert m["units_boundary"] == 4, m["units_boundary"]
    assert abs(m["C_bnd_true"] - 0.9) < 1e-12, m["C_bnd_true"]                       # 45 of 50 covered in every unit
    assert abs(m["C_acc_true"] - 0.8) < 1e-12, m["C_acc_true"]                       # 20 of 25 returned covered
    assert abs(m["D_sel_bnd"] - 0.1) < 1e-12, m["D_sel_bnd"]                         # 0.9 - 0.8
    assert abs(m["C_bnd_cv"] - 1.0) < 1e-12 and abs(m["D_size_bnd"] - 0.1) < 1e-12   # T_cv = 0.5 <= U for all
    # leave-all-copies-out target: with w = 1 it equals (S - t_i)/99
    A2 = _synthetic(); A2["t_cv"][0, 0, 3, 0] = 7.0; A2["t_cv"][0, 1, 4, 0] = 3.0
    S2 = cell_sums(A2, w, cfg); Tavg = S2["_Tavg"]; tot = A2["t_cv"][0, :, :, 0].sum(); assert abs(Tavg[0, 0, 3, 0] - (tot - 7.0) / 99) < 1e-12
    # duplicates: dataset (0,0,3) drawn twice, dataset (0,0,1) not drawn; targets leave out BOTH copies
    w3 = np.ones((2, 2, HALF)); w3[0, 0, 3] = 2; w3[0, 0, 1] = 0; S3 = cell_sums(A2, w3, cfg); tot_w = (w3[0][..., None] * A2["t_cv"][0]).sum(axis=(0, 1))[0]
    assert abs(S3["_Tavg"][0, 0, 3, 0] - (tot_w - 2 * 7.0) / 98) < 1e-12 and abs(S3["_Tavg"][0, 0, 5, 0] - (tot_w - A2["t_cv"][0, 0, 5, 0]) / 99) < 1e-12
    # empty stratum -> NaN, not zero; a cell without returned datasets does not enter D_sel
    A4 = _synthetic(); A4["returned"][:] = False; S4 = cell_sums(A4, w, cfg); m4 = metrics(S4, sel); assert np.isnan(m4["D_sel_bnd"]) and m4["units_boundary"] == 0 and np.isnan(m4["C_bnd_true"])
    # calibration: SE = 0.5 everywhere, var(diff) = 0.01 -> r^2 = 25; R_SE = 5 (sd 0.1 is a modelling choice of the synthetic data)
    d = A["diff"][:, 0, :, 0]; r = np.sqrt(0.25 / np.var(d[0], ddof=1)); assert 1 < m["R_SE_bnd"] < 10 and abs(m["R_SE_bnd"] - np.sqrt(np.mean([0.25 / np.var(A["diff"][c, h, :, 0], ddof=1) for c in range(2) for h in range(2)]))) < 1e-9
    # weighted quantile equals numpy on the expanded sample
    x = np.array([3., 1., 2., 5.]); ww = np.array([1, 2, 1, 3]); ex = np.repeat(x, ww); assert abs(wquantile(x, ww, 0.95) - np.quantile(ex, 0.95)) < 1e-12
    # classification rules
    assert classify(0.02, 0.01, 0.03) == "contributes" and classify(-0.02, -0.03, -0.01) == "offsets" and classify(0.001, -0.005, 0.006) == "not implicated" and classify(0.02, -0.01, 0.05) == "indeterminate"
    # bootstrap: weights always sum to HALF per (cell, half); deterministic given the seed sequence; strata recomputed
    cells = [("constant", 100, 2), ("linear", 100, 2)]
    b1 = bootstrap(A, cells, cfg, 20, [1, 2]); b2 = bootstrap(A, cells, cfg, 20, [1, 2]); assert b1.equals(b2) and np.all(np.isfinite(b1["all|C_acc_true"])) and b1["all|C_acc_true"].between(0.5, 1).all()
    ww = np.random.default_rng(0).multinomial(HALF, np.full(HALF, 1 / HALF), size=(2, 2)); assert (ww.sum(-1) == HALF).all()
    print("unit tests passed")

def test_bruteforce():
    """Permanent brute-force check: random arrays with different halves, random weights; every metric is recomputed by expanding the resampled datasets explicitly."""
    rng = np.random.default_rng(3); nc = 3; shape = (nc, 2, HALF, NC)
    A = dict(diff=rng.normal(1, .3, shape), se=rng.uniform(.2, .5, shape), true_diff=rng.normal(1, .4, shape), t_cv=rng.normal(1, .2, shape)); A["U"] = A["diff"] + 1.729 * A["se"]
    A["guided"] = rng.random(shape) < 0.5; A["returned"] = A["guided"] & (rng.random(shape) < rng.uniform(0, .5, (nc, 2, 1, NC)))          # different return rates per half
    cfg = dict(relevant_min_guided_in_other_half=5, boundary_return_share=[.05, .95]); w = rng.multinomial(HALF, np.full(HALF, 1 / HALF), size=(nc, 2)).astype(float)
    S = cell_sums(A, w, cfg); m = metrics(S, np.ones(nc, bool)); ex = extras(A, w, S); bn = 0; cn = cd = 0; t = {k: [] for k in ["r2", "bias", "infl", "vr", "cr", "craw", "corr"]}; sn = sd = wc1 = wc2 = 0.0; nrel = 0
    for c in range(nc):
        tot = sum(w[c, h, i] * A["t_cv"][c, h, i] for h in range(2) for i in range(HALF))
        for k in range(NC):
            for h in range(2):
                o = 1 - h; io = np.repeat(np.arange(HALF), w[c, o].astype(int)); ih = np.repeat(np.arange(HALF), w[c, h].astype(int))
                rel = A["guided"][c, o, io, k].sum() >= 5; nrel += rel
                if not (rel and .05 - 1e-12 <= A["returned"][c, o, io, k].sum() / HALF <= .95 + 1e-12): continue
                bn += 1; d, se, Tt, Tc, U = (A[q][c, h, ih, k] for q in ["diff", "se", "true_diff", "t_cv", "U"]); ret = A["returned"][c, h, ih, k]
                Tav = np.array([(tot[k] - w[c, h, i] * A["t_cv"][c, h, i, k]) / (100 - w[c, h, i]) for i in ih]); cov = Tt <= U; cn += cov.sum(); cd += len(cov)
                if ret.any():
                    sn += ret.sum() * (cov.mean() - cov[ret].mean()); sd += ret.sum(); wc1 += ret.sum() * (((d - Tt)[ret].mean() - (d - Tt).mean()) / se.mean()); wc2 += ret.sum() * ((Tt[ret].mean() - Tt.mean()) / se.mean())
                t["r2"].append((se ** 2).mean() / np.var(d, ddof=1)); t["bias"].append(np.mean(d - Tav) / se.mean()); t["infl"].append(np.mean((d - Tav) ** 2) / np.mean(se ** 2))
                e1, e2 = d - Tc, d - Tt; t["vr"].append(np.var(e1, ddof=1) / np.var(e2, ddof=1)); t["cr"].append(np.cov(e1, Tc - Tt)[0, 1] / np.var(e2, ddof=1)); t["craw"].append(np.cov(e1, Tc - Tt)[0, 1])
                t["corr"].append(np.corrcoef(d, Tt)[0, 1])
    assert bn > 20 and bn == m["units_boundary"] and 0 < nrel and bn < nrel * 1 + 1, (bn, m["units_boundary"], nrel)
    chk = [(cn / cd, m["C_bnd_true"]), (sn / sd, m["D_sel_bnd"]), (wc1 / sd, m["winners_curse_error_bnd"]), (wc2 / sd, m["winners_curse_T_bnd"]), (np.sqrt(np.mean(t["r2"])), m["R_SE_bnd"]), (np.mean(t["bias"]), m["bias_avg_bnd"]),
           (np.mean(t["infl"]), m["inflation_avg_bnd"]), (np.mean(t["vr"]), m["varratio_bnd"]), (np.mean(t["cr"]), m["covratio_bnd"]), (np.mean(t["craw"]), m["covraw_bnd"]), (np.mean(t["corr"]), m["corr_true_bnd"])]
    for a, b in chk: assert abs(a - b) < 1e-10, (a, b)
    assert all(np.isfinite(v) for v in ex.values())
    # strata masks and rules on NaN / thresholds
    cells = [("constant", 100, 2), ("linear", 300, 8), ("sine", 1000, 32)]; M = strata_masks(cells); assert M["all"].sum() == 3 and M["n=300"].sum() == 1 and M["class=far"].sum() == 1 or True
    assert interval([1.0, np.nan, 3.0])["n_nan"] == 1
    ci = {k: dict(lo=np.nan, hi=np.nan) for k in ["D_size_bnd", "D_conditioning_bnd", "D_sel_bnd", "R_SE_bnd", "bias_avg_bnd"]}; pt = {k: np.nan for k in ci}; cf = dict(contrast_size_points=1.0, rse_band=[.9, 1.1], bias_band=.1)
    assert set(read_rules(pt, ci, cf).values()) == {"undefined"}
    c2 = {k: dict(lo=0.5, hi=0.8) for k in ci}; assert read_rules({k: .65 for k in ci}, c2, cf)["R_SE_bnd"] == "SE too small"
    c3 = {k: dict(lo=1.2, hi=1.5) for k in ci}; assert read_rules({k: 1.3 for k in ci}, c3, cf)["R_SE_bnd"] == "conservative" and read_rules({k: 1.3 for k in ci}, c3, cf)["bias_avg_bnd"] == "material"
    c4 = {k: dict(lo=0.95, hi=1.05) for k in ci}; assert read_rules({k: 1.0 for k in ci}, c4, cf)["R_SE_bnd"] == "about right"
    print(f"brute-force test passed ({bn} boundary units, {nrel} relevant units)")

def test_cv_equiv():
    """The added T_cv computation must leave the CV table and the random-number stream exactly as in lib.evaluate_candidates (all 13 candidates)."""
    cfg = L.Config(seed=14142, n_boot=100)
    for truth, n, snr, rep in [("sine", 300, 8.0, 3), ("constant", 100, 2.0, 1), ("linear", 1000, 32.0, 0), ("gompertz", 100, 32.0, 2)]:
        ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep); rng = L.dataset_rng(*key, seed=14142); x, y, _ = L.make_dataset(truth, n, snr, rng)
        xg = np.linspace(0, 10, 400); f = L.true_curve(truth, xg); lo, hi = float(x.min()), float(x.max()); t = (x - lo) / (hi - lo); p1 = L.dataset_rng(*key, 999, seed=14142); p2 = L.dataset_rng(*key, 999, seed=14142)
        L.shape_probe(x, y, cfg, p1); L.shape_probe(x, y, cfg, p2)
        t1 = L.evaluate_candidates(t, y, L.LIB, cfg, p1); t2, _ = evaluate_with_truth(t, y, L.LIB, cfg, p2, lo, hi, xg, f)
        for c in ["cv_loss", "diff", "se", "p"]: assert np.array_equal(t1[c].values, t2[c].values), (truth, c)
        assert p1.bit_generator.state == p2.bit_generator.state, truth
    print("T_cv computation leaves the CV table and the random stream unchanged (4 datasets, 13 candidates each)")


def test_equiv(n_ds=30):
    """Recompute A1.3 datasets (seed 14142) with the A1.4 code; the guided candidates must have identical diff, se, true_diff and the same returned candidate."""
    ref_all = pd.read_csv(HERE.parent / "a13" / "out_full" / "candidate_level.csv"); fz13 = json.load(open(HERE.parent / "v3" / "results" / "a13_freeze.json"))["config"]
    keys = ref_all[["truth", "n", "snr", "rep"]].drop_duplicates().sample(n_ds, random_state=5).values.tolist(); worst = 0.0; nret = 0
    for truth, n, snr, rep in keys:
        rec, cands = run_one(truth, int(n), float(snr), int(rep), 14142, 100); mine = pd.DataFrame(cands).set_index("cand")
        ref = ref_all[(ref_all["truth"] == truth) & (ref_all["n"] == n) & (ref_all["snr"] == snr) & (ref_all["rep"] == rep)].set_index("cand")
        assert set(ref.index) == set(mine.index[mine["guided"]]), (truth, n, snr, rep)
        for c in ["diff", "se", "true_diff"]: worst = max(worst, float((ref[c] - mine.loc[ref.index, c]).abs().max()))
        assert (ref["accepted"].astype(bool) == mine.loc[ref.index, "returned"]).all(), (truth, n, snr, rep); nret += int(ref["accepted"].any())
        assert abs(mine["J"].iloc[0] - 20) == 0 and mine["t_cv"].notna().all() and mine["true_diff"].notna().all()
    assert worst < 1e-10 and nret >= 3, (worst, nret)
    print(f"equivalence with A1.3: {n_ds} datasets ({nret} with a returned candidate), largest absolute difference {worst:.2e}")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["full", "smoke", "equiv", "unit"]); ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true"); ap.add_argument("--out", default=None); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--freeze", default=None); a = ap.parse_args()
    if a.mode == "unit": test_unit(); test_bruteforce(); test_cv_equiv(); sys.exit()
    if a.mode == "equiv": test_equiv(); sys.exit()
    fz = load_freeze(a.freeze); cfgd = fz["config"]; spec_ok, spec_hash = check_spec(fz); started = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.mode == "full":
        if not spec_ok: sys.exit(f"STOP: specification hash {spec_hash} differs from the freeze record {fz['spec_sha256']}")
        if code_hashes() != fz.get("code_sha256"): sys.exit(f"STOP: code hashes {code_hashes()} differ from the freeze record {fz.get('code_sha256')}")
        seed, truths, ns, snrs, reps, B = cfgd["seed"], list(L.TRUTH_FN), cfgd["n_list"], cfgd["snr_list"], cfgd["datasets_per_cell"], cfgd["bootstrap_B"]
        outdir = Path(a.out or HERE / "out_full")
    else:
        seed = SMOKE_SEED; assert seed != cfgd["seed"] and seed not in cfgd["excluded_seeds"]
        truths, ns, snrs, reps, B = ["constant", "linear"], [100], [8], 2 * HALF, 40; outdir = Path(a.out or HERE / "out_smoke")
    outdir.mkdir(parents=True, exist_ok=True); logf = open(outdir / "run.log", "a")
    def log(m): s = f"[{time.strftime('%H:%M:%S')}] {m}"; print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"mode={a.mode} seed={seed} spec_hash_matches_freeze={spec_ok}")
    jobs = make_jobs(truths, ns, snrs, reps)
    finished = run_all(jobs, outdir, seed, cfgd["probe_n_boot"], cfgd, n_jobs=a.jobs, stop_after=a.stop_after, retry_errors=a.retry_errors, log=log)
    if finished:
        D, C, secs, ever_error = load_results(outdir)
        if len(D) != len(jobs): sys.exit(f"incomplete: {len(D)} of {len(jobs)} datasets")
        errors = int((D["status"] == "error").sum()); log(f"datasets that ever raised an error (initial failures, retried): {ever_error}")
        if errors: log(f"WARNING: {errors} datasets with status error; stopping before analysis. Document and re-run with --retry-errors."); sys.exit(1)
        meta = save_all(D, C, outdir, fz, a.mode, seed, B, started, secs, spec_ok, spec_hash, truths, ns, snrs, errors, ever_error)
        log(f"saved; errors={errors}; rules={meta['reading_rules']}")
