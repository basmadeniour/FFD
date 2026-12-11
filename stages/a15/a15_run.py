"""A1.5 cross-fitted bound. Follows the frozen specification in the notebook (section A1.5) and reads every setting from a15_freeze.json.

Per dataset: split (S1 selection half, S2 validation half) -> frozen rule on S1 (c*, U1) -> 13 candidates on S2 (U2, T_S2) -> targets
(T_S1, T_S2, T_full, restricted-grid versions) -> frozen rule on all n (paired, descriptive). Then arrays, additive per-cell sums, metrics,
stratified bootstrap (strata and everything else recomputed), readings H1-H3.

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
    import lib_a15 as L

FREEZE = HERE.parent / "v3" / "results" / "a15_freeze.json"
NOTEBOOK = HERE.parent / "v3" / "model.ipynb"
SPEC_START = "### A1.5 Cross-fitted bound: frozen specification"
SMOKE_SEED = 515151                                   # engineering seed: not 19937 and not in the excluded list
CAND = [c.name for c in L.LIB]; NC = len(CAND)
HALF = 50
XG = np.linspace(0, 10, 400)


# ------------------------------------------------------------------ configuration and spec check
def load_freeze(path=None): return json.load(open(path or FREEZE))
def code_hashes(): return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a15.py", Path(__file__).resolve()]}
def spec_hash_from_notebook():
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "markdown" and c.source.startswith(SPEC_START)]
    assert len(cells) == 1, "specification cell not found exactly once"
    return hashlib.sha256(cells[0].source.encode()).hexdigest()
def check_spec(fz):
    h = spec_hash_from_notebook(); return h == fz["spec_sha256"], h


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

def targets(xs, ys, f, cfg):
    """T (grid [0,10]), T restricted to [lo, hi], bad flag, and the candidate MSEs, for all 13 candidates fitted on the sample (own lo, hi)."""
    lo, hi = float(xs.min()), float(xs.max()); ts = (xs - lo) / (hi - lo); mask = (XG >= lo) & (XG <= hi)
    sqf = (L.PSplineBasis(0.0, 1.0, L.n_basis_for(len(xs), cfg)).fit(ts, ys).predict((XG - lo) / (hi - lo)) - f) ** 2; mf, mfr = float(sqf.mean()), float(sqf[mask].mean())
    T, Tr, bad, M = {}, {}, {}, {}
    for a in CAND:
        sq = (L.fit_selected(a, xs, ys, lo, hi)(XG) - f) ** 2; m = float(sq.mean()); T[a] = m - mf; Tr[a] = float(sq[mask].mean()) - mfr
        bad[a] = bool((not np.isfinite(T[a])) or m > 10 * mf); M[a] = m
    return T, Tr, bad, M, mf

def run_core(x, y, sigma, truth, key, seed, nb, f, delta_rel=0.05, alpha=0.05):
    """Everything after data generation. Streams: split (key,15); step 2 (key,15,1,999); step 3 (key,15,2); step 5 (key,999)."""
    cfg = L.Config(seed=seed, n_boot=nb, delta_rel=delta_rel, alpha=alpha); n = len(y); assert (cfg.cv_folds, cfg.cv_repeats) == (10, 2), "CV settings differ from the freeze record"
    perm = L.dataset_rng(*key, 15, seed=seed).permutation(n); i1, i2 = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])
    x1, y1, x2, y2 = x[i1], y[i1], x[i2], y[i2]
    # step 2: decision and U1 on S1 only
    r1 = frozen_pipeline(x1, y1, cfg, L.dataset_rng(*key, 15, 1, 999, seed=seed)); tq = stats.t.ppf(1 - cfg.alpha, r1["J"] - 1)
    T1, T1r, bad1, M1, mf1 = targets(x1, y1, f, cfg)
    # step 3: all 13 candidates on S2 only (a failure is retried once with the same stream, then recorded as s2_fail)
    s2_fail, err2 = False, None
    for attempt in range(2):
        try:
            lo2, hi2 = float(x2.min()), float(x2.max()); t2 = (x2 - lo2) / (hi2 - lo2)
            tab2 = L.evaluate_candidates(t2, y2, L.LIB, cfg, L.dataset_rng(*key, 15, 2, seed=seed)).set_index("name", drop=False)
            fl2 = tab2.attrs["flex_loss"]; delta2 = 0.05 * max(float(np.var(y2)) - fl2, 0.0) + 0.05 * fl2; T2, T2r, bad2, M2, mf2 = targets(x2, y2, f, cfg); break
        except Exception as e:
            err2 = f"{type(e).__name__}: {e}"
            if attempt == 1: s2_fail = True
    if s2_fail:
        nan = {a: np.nan for a in CAND}; tab2 = pd.DataFrame(dict(diff=nan, se=nan)); fl2 = delta2 = mf2 = np.nan; T2 = T2r = M2 = nan; bad2 = {a: True for a in CAND}
    # full-data targets and step 5 (paired frozen rule on all n)
    TF, _, _, MF, mfF = targets(x, y, f, cfg)
    r5 = frozen_pipeline(x, y, cfg, L.dataset_rng(*key, 999, seed=seed)); tq5 = stats.t.ppf(1 - cfg.alpha, r5["J"] - 1)
    den = f.var() if truth != "constant" else sigma ** 2
    sel1, sel5 = r1["sel"], r5["sel"]
    cands = []
    for a in CAND:
        d1, s1 = float(r1["tab"].loc[a, "diff"]), float(r1["tab"].loc[a, "se"]); d2, s2 = float(tab2.loc[a, "diff"]), float(tab2.loc[a, "se"]); U2 = d2 + tq * s2 if np.isfinite(d2) else np.nan
        cands.append(dict(truth=truth, n=n, snr=None, rep=key[3], cand=a, guided1=bool(a in r1["guided"]), returned1=bool(a == sel1), diff1=d1, se1=s1, U1=d1 + tq * s1, T1=T1[a], T1r=T1r[a], bad1=bad1[a],
                          diff2=d2, se2=s2, U2=U2, T2=T2[a], T2r=T2r[a], bad2=bad2[a], Tfull=TF[a], m_full=MF[a], conf=bool(U2 <= delta2) if np.isfinite(U2) else False))
    assert all(np.isfinite(c[k]) for c in cands for k in ["diff1", "se1", "U1"]) and (s2_fail or all(np.isfinite(c[k]) for c in cands for k in ["diff2", "se2", "U2"])), "non-finite CV quantity"       # becomes a recorded error, retried
    rec = dict(truth=truth, cls=L.TRUTH_CLASS[truth], n=n, rep=key[3], status="abstained" if sel1 is None else "ok", sel1=sel1, sel5=sel5, n_guided1=len(r1["guided"]), n_guided5=len(r5["guided"]), J=r1["J"],
               fl1=r1["fl"], fl2=fl2, delta2=delta2, mflex1=mf1, mflex2=mf2, mflexF=mfF, s2_fail=s2_fail, err2=err2, den=float(den))
    rec["fs_x"] = bool(sel1 is not None and not (MF[sel1] / den <= 0.02)); rec["fs_5"] = bool(sel5 is not None and not (MF[sel5] / den <= 0.02))     # a non-finite refit MSE counts as a false simplification
    if sel5 is not None:
        d5, s5 = float(r5["tab"].loc[sel5, "diff"]), float(r5["tab"].loc[sel5, "se"]); rec.update(diff5=d5, se5=s5, U5=d5 + tq5 * s5, cov5=bool(TF[sel5] <= d5 + tq5 * s5))
    else: rec.update(diff5=np.nan, se5=np.nan, U5=np.nan, cov5=False)
    return rec, cands

def run_one(truth, n, snr, rep, seed, nb, delta_rel=0.05, alpha=0.05):
    ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    x, y, sigma = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); f = L.true_curve(truth, XG)
    rec, cands = run_core(x, y, sigma, truth, key, seed, nb, f, delta_rel, alpha)
    rec.update(snr=snr, half="A" if rep < HALF else "B")
    for c in cands: c["snr"] = snr
    return rec, cands

def ds_path(outdir, truth, n, snr, rep):
    ti = list(L.TRUTH_FN).index(truth); return outdir / "datasets" / f"ds_{ti:02d}_{n}_{int(snr * 10)}_{rep:03d}.json"

def run_job(job, outdir, seed, nb, cfgd):
    truth, n, snr, rep = job; p = ds_path(outdir, truth, n, snr, rep); t0 = time.time(); history = []
    if p.exists():
        old = json.loads(p.read_text()); history = old.get("error_history", []) + ([dict(error=old["record"].get("error"), trace=old.get("trace"))] if old["record"]["status"] == "error" else [])
    try:
        rec, cands = run_one(truth, n, snr, rep, seed, nb, cfgd["delta_rel"], cfgd["alpha"]); out = dict(record=rec, candidates=cands, seconds=time.time() - t0, seed=seed, error_history=history)
    except Exception as e:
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
    R, C, S, eh = [], [], 0.0, 0
    for p in sorted((outdir / "datasets").glob("ds_*.json")):
        d = json.loads(p.read_text()); R.append(d["record"]); C += d["candidates"]; S += d["seconds"]; eh += int(len(d.get("error_history", [])) > 0 or d["record"]["status"] == "error" or bool(d["record"].get("s2_fail")) or d["record"].get("err2") is not None)
    return pd.DataFrame(R), pd.DataFrame(C), S, eh


# ------------------------------------------------------------------ arrays: (cells, half, dataset-in-half[, candidate])
def build_arrays(D, C, truths, ns, snrs):
    cells = [(tr, n, s) for tr in truths for n in ns for s in snrs]; ci = {c: i for i, c in enumerate(cells)}; ki = {c: i for i, c in enumerate(CAND)}
    shp = (len(cells), 2, HALF); shc = shp + (NC,)
    assert (D["status"] != "error").all(), "persistent error in step 2 or 5: stop and document"
    A = {k: np.full(shc, np.nan) for k in ["diff1", "se1", "U1", "T1", "T1r", "diff2", "se2", "U2", "T2", "T2r", "Tfull", "m_full"]}
    for k in ["guided1", "returned1", "bad1", "bad2", "conf"]: A[k] = np.zeros(shc, bool)
    seen = np.zeros(shc, bool)
    idx = np.array([ci[(a, b, d)] for a, b, d in zip(C["truth"], C["n"], C["snr"])]); rep = C["rep"].values.astype(int); h = (rep >= HALF).astype(int); i = rep % HALF; k = np.array([ki[v] for v in C["cand"]])
    for name in ["diff1", "se1", "U1", "T1", "T1r", "diff2", "se2", "U2", "T2", "T2r", "Tfull", "m_full"]: A[name][idx, h, i, k] = C[name].values
    for name in ["guided1", "returned1", "bad1", "bad2", "conf"]: A[name][idx, h, i, k] = C[name].values.astype(bool)
    seen[idx, h, i, k] = True; assert seen.all(), "arrays incomplete"
    s2f = np.zeros(shp, bool); di = np.array([ci[(a, b, d)] for a, b, d in zip(D["truth"], D["n"], D["snr"])]); dh = (D["rep"].values.astype(int) >= HALF).astype(int); dd = D["rep"].values.astype(int) % HALF
    s2f[di, dh, dd] = D["s2_fail"].values.astype(bool)
    for name in ["diff1", "se1", "U1"]: assert np.isfinite(A[name]).all(), f"non-finite values in {name}"      # targets may be non-finite (extrapolation of log/sqrt forms outside a half's range): never covered, and counted by the 'bad' flags
    ok2 = ~s2f[..., None] & np.ones(shc, bool)
    for name in ["diff2", "se2", "U2"]: assert np.isfinite(A[name][ok2]).all(), f"non-finite values in {name}"
    # dataset-level arrays
    def dsarr(col, fill, dtype):
        a = np.full(shp, fill, dtype=dtype); a[di, dh, dd] = D[col].values; return a
    cstar = np.full(shp, -1, int); c5 = np.full(shp, -1, int)
    for r_i, (s1, s5) in enumerate(zip(D["sel1"], D["sel5"])):
        if isinstance(s1, str): cstar[di[r_i], dh[r_i], dd[r_i]] = ki[s1]
        if isinstance(s5, str): c5[di[r_i], dh[r_i], dd[r_i]] = ki[s5]
    A["cstar"] = cstar; A["c5"] = c5; A["s2fail"] = s2f; A["fs_x"] = dsarr("fs_x", False, bool); A["fs_5"] = dsarr("fs_5", False, bool); A["cov5"] = dsarr("cov5", False, bool)
    return cells, A

def derived(A):
    """Per-dataset indicators of the reported candidate c* and per-candidate coverage indicators; computed once (they do not depend on the bootstrap weights)."""
    cs = A["cstar"]; rep = cs >= 0; pick = lambda X: np.where(rep, np.take_along_axis(X, np.maximum(cs, 0)[..., None], axis=-1)[..., 0], np.nan)
    with np.errstate(invalid="ignore"):
        cov2all = (A["T2"] <= A["U2"]); cov1all = (A["T1"] <= A["U1"]); covfall = (A["Tfull"] <= A["U2"]); cov2rall = (A["T2r"] <= A["U2"]); cov1rall = (A["T1r"] <= A["U1"])
    R = dict(cov2all=cov2all & ~np.isnan(A["U2"]), rep=rep)
    R["cov2"] = np.nan_to_num(pick(cov2all.astype(float))); R["cov1"] = np.nan_to_num(pick(cov1all.astype(float))); R["covf"] = np.nan_to_num(pick(covfall.astype(float)))
    R["cov2r"] = np.nan_to_num(pick(cov2rall.astype(float))); R["cov1r"] = np.nan_to_num(pick(cov1rall.astype(float)))
    R["conf"] = np.nan_to_num(pick(A["conf"].astype(float))); td = pick(np.where(np.isfinite(A["Tfull"]) & np.isfinite(A["T2"]), A["Tfull"] - A["T2"], np.nan)); R["tdiff"] = np.nan_to_num(td); R["tdiff_ok"] = np.where(np.isnan(td), 0.0, 1.0) * rep; R["bad1"] = np.nan_to_num(pick(A["bad1"].astype(float))); R["bad2"] = np.nan_to_num(pick(A["bad2"].astype(float)))
    R["s2fail"] = A["s2fail"] & rep; R["fs_x"] = A["fs_x"] & rep; R["fs_5"] = A["fs_5"]; R["cov5"] = A["cov5"]; R["rep5"] = A["c5"] >= 0
    ret = np.zeros(A["cstar"].shape + (NC,), bool)
    for k in range(NC): ret[..., k] = cs == k
    R["ret"] = ret
    return R


# ------------------------------------------------------------------ additive per-cell sums
def cell_sums(R, w, cfg):
    W = w; ret = R["ret"]; Wc = W[..., None]; lo_b, hi_b = cfg["boundary_count_range"]
    rc = (Wc * ret).sum(axis=2); oc = rc[:, ::-1, :]                                                # returned counts in the unit's other half (cells, 2, NC)
    bnd_unit = (oc >= lo_b - 1e-9) & (oc <= hi_b + 1e-9)
    bnd_ds = np.where(R["rep"], np.take_along_axis(np.broadcast_to(bnd_unit[:, :, None, :], ret.shape), np.argmax(ret, axis=-1)[..., None], axis=-1)[..., 0], False)
    out = {}
    for pool, mask in [("bnd", bnd_ds), ("rep", R["rep"])]:
        Wm = W * mask; out[f"{pool}_N"] = Wm.sum(axis=(1, 2))
        for nm, X in [("C2", R["cov2"]), ("C1", R["cov1"]), ("Cf", R["covf"]), ("C2r", R["cov2r"]), ("C1r", R["cov1r"]), ("conf", R["conf"]), ("C2conf", R["cov2"] * R["conf"]), ("C2nconf", R["cov2"] * (1 - R["conf"])),
                      ("tdiff", R["tdiff"]), ("tdiff_ok", R["tdiff_ok"]), ("bad1", R["bad1"]), ("bad2", R["bad2"]), ("s2fail", R["s2fail"].astype(float))]:
            out[f"{pool}_{nm}"] = (Wm * X).sum(axis=(1, 2))
    # H2: unconditional versus given-reported coverage of the unit's candidate (target T_S2, bound U2)
    unc = (Wc * R["cov2all"]).sum(axis=2) / W.sum(axis=2)[..., None]; giv_n = (Wc * R["cov2all"] * ret).sum(axis=2); u_ok = bnd_unit & (rc > 0)
    out["sel_num"] = np.where(u_ok, rc * unc - giv_n, 0).sum(axis=(1, 2)); out["sel_den"] = np.where(u_ok, rc, 0).sum(axis=(1, 2))
    out["units_boundary"] = bnd_unit.sum(axis=(1, 2)).astype(float); out["units_with_reported"] = u_ok.sum(axis=(1, 2)).astype(float)
    # dataset level, all datasets
    rep, rep5 = R["rep"], R["rep5"]; both = rep & rep5; out["N"] = W.sum(axis=(1, 2))
    for nm, X in [("rep_x", rep), ("rep_5", rep5), ("both", both), ("only_x", rep & ~rep5), ("only_5", ~rep & rep5), ("neither", ~rep & ~rep5), ("fs_x", R["fs_x"]), ("fs_5", R["fs_5"]),
                  ("fs_x_rep", R["fs_x"] & rep), ("fs_5_rep", R["fs_5"] & rep5), ("both_covx", both * R["cov2"]), ("both_cov5", both * R["cov5"]), ("both_covf", both * R["covf"])]:
        out[nm] = (W * X).sum(axis=(1, 2))
    return out

def metrics(S, sel):
    g = lambda k: float(np.sum(S[k][sel])); r = lambda a, b: a / b if b > 0 else np.nan; m = {}
    for pool in ["bnd", "rep"]:
        N = g(f"{pool}_N"); m[f"{pool}_N"] = N
        for nm in ["C2", "C1", "Cf", "C2r", "C1r", "bad1", "bad2", "s2fail"]: m[f"{pool}_{nm}"] = r(g(f"{pool}_{nm}"), N)
        m[f"{pool}_tdiff"] = r(g(f"{pool}_tdiff"), g(f"{pool}_tdiff_ok")); m[f"{pool}_tdiff_finite_share"] = r(g(f"{pool}_tdiff_ok"), N)
        m[f"{pool}_conf_share"] = r(g(f"{pool}_conf"), N); m[f"{pool}_unconf_share"] = 1 - m[f"{pool}_conf_share"] if N > 0 else np.nan
        m[f"{pool}_C2_confirmed"] = r(g(f"{pool}_C2conf"), g(f"{pool}_conf")); m[f"{pool}_C2_unconfirmed"] = r(g(f"{pool}_C2nconf"), N - g(f"{pool}_conf"))
        m[f"{pool}_H3_contrast"] = m[f"{pool}_C2"] - m[f"{pool}_C1"]; m[f"{pool}_Cf_minus_C2"] = m[f"{pool}_Cf"] - m[f"{pool}_C2"]; m[f"{pool}_C2r_minus_C2"] = m[f"{pool}_C2r"] - m[f"{pool}_C2"]
    d = ((S["bnd_C2"][sel] / np.where(S["bnd_N"][sel] > 0, S["bnd_N"][sel], 1))[S["bnd_N"][sel] > 0]); m["macro_bnd_C2"] = float(d.mean()) if len(d) else np.nan
    m["D_sel_xfit"] = r(g("sel_num"), g("sel_den")); m["units_boundary"] = g("units_boundary"); m["units_boundary_without_reported"] = g("units_boundary") - g("units_with_reported")
    N = g("N"); m["datasets"] = N
    for nm in ["rep_x", "rep_5", "both", "only_x", "only_5", "neither"]: m[f"count_{nm}"] = g(nm)
    m["abstention_x"] = 1 - r(g("rep_x"), N); m["abstention_5"] = 1 - r(g("rep_5"), N)
    m["fs_x_all"] = r(g("fs_x"), N); m["fs_5_all"] = r(g("fs_5"), N); m["fs_x_reported"] = r(g("fs_x_rep"), g("rep_x")); m["fs_5_reported"] = r(g("fs_5_rep"), g("rep_5"))
    b = g("both"); m["both_cov_xfit_T_S2"] = r(g("both_covx"), b); m["both_cov_frozen_all_n_T_full"] = r(g("both_cov5"), b); m["both_cov_xfit_T_full"] = r(g("both_covf"), b)
    return m

def strata_masks(cells):
    tr = np.array([c[0] for c in cells]); n = np.array([c[1] for c in cells]); s = np.array([c[2] for c in cells]); cls = np.array([L.TRUTH_CLASS[t] for t in tr]); M = {"all": np.ones(len(cells), bool)}
    for v in sorted(set(n)): M[f"n={v}"] = n == v
    for v in sorted(set(s)): M[f"snr={v}"] = s == v
    for v in ["exact", "near", "far"]: M[f"class={v}"] = cls == v
    return M

def bootstrap(R, cells, cfg, B, seed_seq):
    rng = np.random.default_rng(np.random.SeedSequence(seed_seq)); masks = strata_masks(cells); rows = []; nC = len(cells)
    for b in range(B):
        w = rng.multinomial(HALF, np.full(HALF, 1.0 / HALF), size=(nC, 2)).astype(float); S = cell_sums(R, w, cfg); r = {}
        for k, sel in masks.items():
            for mk, mv in metrics(S, sel).items(): r[f"{k}|{mk}"] = mv
        rows.append(r)
    return pd.DataFrame(rows)

def interval(v, level=0.95):
    v = np.asarray(v, float); lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return dict(se=float(np.nanstd(v, ddof=1)), lo=float(np.nanpercentile(v, lo)), hi=float(np.nanpercentile(v, hi)), n_nan=int(np.isnan(v).sum()), n=int(len(v)))

def read_h(point, ci, cfgd):
    """H1, H2, H3 as written in A1.5.5. NaN replicates above 1 % make a reading 'not established'."""
    out = {}; th1, band, size = cfgd["h1_threshold"], cfgd["h2_band"], cfgd["h3_size"]
    def nan_bad(c): return c["n_nan"] > 0.01 * c["n"] or np.isnan(c["lo"]) or np.isnan(c["hi"])
    c = ci["bnd_C2"]; out["H1"] = "not established" if nan_bad(c) else "holds" if c["lo"] >= th1 else "fails" if c["hi"] < th1 else "not established"
    c = ci["D_sel_xfit"]; out["H2"] = "not established" if nan_bad(c) else "holds" if (c["lo"] > -band and c["hi"] < band) else "fails" if (c["lo"] > band or c["hi"] < -band) else "not established"
    c = ci["bnd_H3_contrast"]; p = point["bnd_H3_contrast"]; out["H3"] = "not established" if nan_bad(c) else "holds" if (p >= size and c["lo"] > 0) else "fails" if c["hi"] < size else "not established"
    out["T_full_condition"] = "undefined" if np.isnan(point["bnd_Cf_minus_C2"]) else "T_full coverage more than 2 points below T_S2" if point["bnd_Cf_minus_C2"] < -0.02 else "T_full within 2 points of T_S2 or higher"
    return out

def indep_corr(A):
    """Pooled cross-half correlation of the CV difference of a fixed candidate between S1 and S2: mean over (cell, candidate) of the correlation over the cell's datasets."""
    d1 = A["diff1"].reshape(A["diff1"].shape[0], -1, NC); d2 = A["diff2"].reshape(d1.shape); cs = []
    for c in range(d1.shape[0]):
        for k in range(NC):
            a, b = d1[c, :, k], d2[c, :, k]; ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() > 10 and a[ok].std() > 1e-12 and b[ok].std() > 1e-12: cs.append(np.corrcoef(a[ok], b[ok])[0, 1])
    return float(np.mean(cs)), len(cs)


# ------------------------------------------------------------------ save
def save_all(D, C, outdir, fz, mode, seed, boot_B, started, run_seconds, spec_ok, spec_hash, truths, ns, snrs, errors, ever_error=0):
    cfgd = fz["config"]; cells, A = build_arrays(D, C, truths, ns, snrs); R = derived(A); w1 = np.ones((len(cells), 2, HALF)); S = cell_sums(R, w1, cfgd); masks = strata_masks(cells)
    point = {k: metrics(S, sel) for k, sel in masks.items()}; boot = bootstrap(R, cells, cfgd, boot_B, cfgd["bootstrap_seed_sequence"])
    ci = {k: {mk: interval(boot[f"{k}|{mk}"].values, cfgd["ci_level"]) for mk in point[k]} for k in point}; readings = read_h(point["all"], ci["all"], cfgd); ic, ic_n = indep_corr(A)
    D.to_csv(outdir / "dataset_level.csv", index=False); C.to_csv(outdir / "candidate_level.csv", index=False); boot.to_csv(outdir / "bootstrap_replicates.csv", index=False)
    meta = dict(mode=mode, seed=seed, errors=errors, datasets_that_ever_raised_an_error=ever_error, point=point, bootstrap=ci, readings=readings, independence_correlation=ic, independence_pairs=ic_n,
                bootstrap_B=boot_B, bootstrap_seed_sequence=cfgd["bootstrap_seed_sequence"], spec_hash_matches_freeze=spec_ok, spec_sha256_notebook=spec_hash, freeze_record=fz,
                library_files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a15.py", Path(__file__)]},
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=__import__("scipy").__version__, pandas=pd.__version__, platform=platform.platform()),
                started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), compute_seconds_sum=run_seconds)
    (outdir / "a15_results.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))); return meta


# ------------------------------------------------------------------ tests
def _synth(nc=2, seed=1):
    rng = np.random.default_rng(seed); shp = (nc, 2, HALF); shc = shp + (NC,)
    A = {k: rng.normal(1, .3, shc) for k in ["diff1", "diff2", "T1", "T2", "T1r", "T2r", "Tfull"]}; A["se1"] = rng.uniform(.2, .5, shc); A["se2"] = rng.uniform(.2, .5, shc)
    A["U1"] = A["diff1"] + 1.729 * A["se1"]; A["U2"] = A["diff2"] + 1.729 * A["se2"]; A["m_full"] = np.abs(rng.normal(1, .3, shc))
    A["guided1"] = np.ones(shc, bool); A["returned1"] = np.zeros(shc, bool); A["bad1"] = rng.random(shc) < .02; A["bad2"] = rng.random(shc) < .02; A["conf"] = rng.random(shc) < .7
    A["cstar"] = np.where(rng.random(shp) < .6, rng.integers(0, 3, shp), -1); A["c5"] = np.where(rng.random(shp) < .6, rng.integers(0, 3, shp), -1); A["s2fail"] = np.zeros(shp, bool)
    A["fs_x"] = rng.random(shp) < .2; A["fs_5"] = rng.random(shp) < .2; A["cov5"] = rng.random(shp) < .9
    return A

def test_unit():
    cfg = dict(boundary_count_range=[3, 47], h1_threshold=.93, h2_band=.01, h3_size=.02)
    # constructed values: c* = candidate 0 in datasets 0-24 of each half (share 0.5), U2 covers T2 except 5 returned datasets; U1 covers all but 12 returned
    nc = 2; shp = (nc, 2, HALF); shc = shp + (NC,); A = {k: np.zeros(shc) for k in ["diff1", "diff2", "T1", "T2", "T1r", "T2r", "Tfull", "m_full"]}
    A["se1"] = np.full(shc, .5); A["se2"] = np.full(shc, .5); A["U1"] = np.full(shc, 1.0); A["U2"] = np.full(shc, 1.0)
    A["T2"][:, :, :5, 0] = 2.0; A["T1"][:, :, :12, 0] = 2.0; A["T1r"] = A["T1"].copy(); A["T2r"] = A["T2"].copy(); A["Tfull"] = A["T2"].copy()
    for k in ["guided1", "returned1", "bad1", "bad2", "conf"]: A[k] = np.zeros(shc, bool)
    A["conf"][..., 0] = True; A["conf"][:, :, :5, 0] = False
    A["cstar"] = np.full(shp, -1, int); A["cstar"][:, :, :25] = 0; A["c5"] = A["cstar"].copy(); A["s2fail"] = np.zeros(shp, bool); A["fs_x"] = np.zeros(shp, bool); A["fs_5"] = np.zeros(shp, bool); A["cov5"] = np.ones(shp, bool)
    R = derived(A); w = np.ones(shp); S = cell_sums(R, w, cfg); m = metrics(S, np.ones(nc, bool))
    assert m["units_boundary"] == 4 and m["bnd_N"] == 100, (m["units_boundary"], m["bnd_N"])
    assert abs(m["bnd_C2"] - 0.8) < 1e-12 and abs(m["bnd_C1"] - 0.52) < 1e-12 and abs(m["bnd_H3_contrast"] - 0.28) < 1e-12, (m["bnd_C2"], m["bnd_C1"])
    assert abs(m["D_sel_xfit"] - (0.9 - 0.8)) < 1e-12, m["D_sel_xfit"]                                   # unconditional 45/50 vs given reported 20/25
    assert abs(m["bnd_C2_unconfirmed"] - 0.0) < 1e-12 and abs(m["bnd_C2_confirmed"] - 1.0) < 1e-12 and abs(m["bnd_unconf_share"] - 0.2) < 1e-12
    assert abs(m["abstention_x"] - 0.5) < 1e-12 and m["count_both"] == 100 and m["count_neither"] == 100 and m["count_only_x"] == 0
    # duplicates and zero-weight draws keep the per-(cell, half) total
    w2 = np.ones(shp); w2[0, 0, 3] = 2; w2[0, 0, 40] = 0; S2 = cell_sums(R, w2, cfg); assert abs(S2["N"][0] - 100) < 1e-12 and S2["bnd_N"][0] == 51
    # empty stratum -> NaN; a cell without reported datasets
    A0 = dict(A); A0["cstar"] = np.full(shp, -1, int); R0 = derived(A0); m0 = metrics(cell_sums(R0, w, cfg), np.ones(nc, bool)); assert np.isnan(m0["bnd_C2"]) and np.isnan(m0["D_sel_xfit"]) and m0["units_boundary"] == 0
    # readings
    mk = lambda lo, hi, nn=0: dict(lo=lo, hi=hi, n_nan=nn, n=100, se=0.0)
    pt = dict(bnd_H3_contrast=.03, bnd_Cf_minus_C2=-.03)
    ci = dict(bnd_C2=mk(.94, .96), D_sel_xfit=mk(-.005, .004), bnd_H3_contrast=mk(.01, .05)); r = read_h(pt, ci, cfg); assert r["H1"] == "holds" and r["H2"] == "holds" and r["H3"] == "holds" and "more than 2 points" in r["T_full_condition"]
    ci = dict(bnd_C2=mk(.90, .92), D_sel_xfit=mk(.02, .04), bnd_H3_contrast=mk(-.01, .01)); r = read_h(pt, ci, cfg); assert r["H1"] == "fails" and r["H2"] == "fails" and r["H3"] == "fails"
    ci = dict(bnd_C2=mk(.92, .95), D_sel_xfit=mk(-.02, .02), bnd_H3_contrast=mk(.0, .05)); r = read_h(dict(bnd_H3_contrast=.015, bnd_Cf_minus_C2=0), ci, cfg); assert r["H1"] == r["H2"] == r["H3"] == "not established"
    ci = dict(bnd_C2=mk(.94, .96, 5), D_sel_xfit=mk(-.005, .004), bnd_H3_contrast=mk(.01, .05)); assert read_h(pt, ci, cfg)["H1"] == "not established"       # more than 1 % NaN replicates
    ci = dict(bnd_C2=mk(np.nan, np.nan), D_sel_xfit=mk(np.nan, np.nan), bnd_H3_contrast=mk(np.nan, np.nan)); assert set(v for k, v in read_h(pt, ci, cfg).items() if k != "T_full_condition") == {"not established"}
    assert interval([1.0, np.nan, 3.0])["n_nan"] == 1
    b1 = bootstrap(R, [("constant", 100, 2), ("linear", 100, 2)], cfg, 10, [1, 2]); b2 = bootstrap(R, [("constant", 100, 2), ("linear", 100, 2)], cfg, 10, [1, 2]); assert b1.equals(b2)
    print("unit tests passed")

def test_bruteforce():
    """Random arrays and weights: every H1/H2/H3 ingredient recomputed by explicit expansion of the resampled datasets."""
    rng = np.random.default_rng(5); nc = 3; A = _synth(nc, seed=7); cfg = dict(boundary_count_range=[3, 47])
    A["cstar"] = np.where(rng.random((nc, 2, HALF)) < rng.uniform(.05, .95, (nc, 2, 1)), rng.integers(0, 3, (nc, 2, HALF)), -1)
    R = derived(A); w = rng.multinomial(HALF, np.full(HALF, 1 / HALF), size=(nc, 2)).astype(float); S = cell_sums(R, w, cfg); m = metrics(S, np.ones(nc, bool)); n = dict(c2=0, c1=0, cf=0, N=0, sn=0, sd=0, ub=0, ur=0)
    for c in range(nc):
        for h in range(2):
            o = 1 - h; io = np.repeat(np.arange(HALF), w[c, o].astype(int)); ih = np.repeat(np.arange(HALF), w[c, h].astype(int))
            for k in range(NC):
                cnt = int((A["cstar"][c, o, io] == k).sum()); b = 3 <= cnt <= 47; n["ub"] += b
                if not b: continue
                ret = A["cstar"][c, h, ih] == k; cov = (A["T2"][c, h, ih, k] <= A["U2"][c, h, ih, k])
                n["c2"] += (cov & ret).sum(); n["c1"] += ((A["T1"][c, h, ih, k] <= A["U1"][c, h, ih, k]) & ret).sum(); n["cf"] += ((A["Tfull"][c, h, ih, k] <= A["U2"][c, h, ih, k]) & ret).sum(); n["N"] += ret.sum()
                if ret.any(): n["sn"] += ret.sum() * (cov.mean() - cov[ret].mean()); n["sd"] += ret.sum(); n["ur"] += 1
    assert n["ub"] > 10 and n["N"] > 30 and n["ub"] == m["units_boundary"] and n["ur"] == m["units_boundary"] - m["units_boundary_without_reported"]
    for a, b in [(n["c2"] / n["N"], m["bnd_C2"]), (n["c1"] / n["N"], m["bnd_C1"]), (n["cf"] / n["N"], m["bnd_Cf"]), (n["sn"] / n["sd"], m["D_sel_xfit"]), (n["N"], m["bnd_N"])]: assert abs(a - b) < 1e-10, (a, b)
    print(f"brute-force test passed ({n['ub']} boundary units, {n['N']:.0f} reported datasets)")

def test_split_isolation():
    """Step 2 never reads S2 and step 3 never reads S1: change y on one half and compare every output of the other half."""
    truth, n, snr, rep, seed = "sine", 100, 8.0, 3, SMOKE_SEED; ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    x, y, sigma = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); f = L.true_curve(truth, XG)
    perm = L.dataset_rng(*key, 15, seed=seed).permutation(n); i1, i2 = np.sort(perm[: n // 2]), np.sort(perm[n // 2:]); assert len(i1) == 50 and len(i2) == 50 and not set(i1) & set(i2) and len(set(i1) | set(i2)) == n
    base_r, base_c = run_core(x, y, sigma, truth, key, seed, 30, f); b = pd.DataFrame(base_c)
    ya = y.copy(); ya[i2] += np.random.default_rng(1).normal(0, 3, len(i2))          # S2 changed
    ra, ca = run_core(x, ya, sigma, truth, key, seed, 30, f); a = pd.DataFrame(ca)
    for col in ["guided1", "returned1", "diff1", "se1", "U1", "T1", "T1r"]: assert np.array_equal(a[col].values, b[col].values), col
    assert ra["sel1"] == base_r["sel1"] and ra["fl1"] == base_r["fl1"]
    yb = y.copy(); yb[i1] += np.random.default_rng(2).normal(0, 3, len(i1))          # S1 changed
    rb, cb = run_core(x, yb, sigma, truth, key, seed, 30, f); c = pd.DataFrame(cb)
    for col in ["diff2", "se2", "U2", "T2", "T2r", "conf"]: assert np.array_equal(c[col].values, b[col].values), col
    assert rb["delta2"] == base_r["delta2"] and rb["fl2"] == base_r["fl2"]
    assert (a["diff2"] != b["diff2"]).any() and (c["diff1"] != b["diff1"]).any()      # and the changed half really changed
    # streams are distinct
    ss = [L.dataset_rng(*key, *k, seed=seed).random() for k in [(15,), (15, 1, 999), (15, 2), (999,)]]; assert len(set(ss)) == 4
    print("split isolation test passed")

def test_equiv(n_ds=6):
    """Step 2 equals the frozen A1.4 code run on the S1 data as a whole dataset; step 5 reproduces the A1.4 procedure on datasets of seed 17320."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("a14_run", HERE.parent / "a14" / "a14_run.py"); a14 = importlib.util.module_from_spec(spec); sys.modules["a14_run"] = a14
    with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(a14)
    seed = SMOKE_SEED; worst = 0.0; nret = 0
    for truth, n, snr, rep in [("sine", 300, 8.0, 3), ("constant", 100, 2.0, 1), ("linear", 300, 32.0, 0), ("gompertz", 100, 32.0, 2), ("sine", 100, 32.0, 5), ("quadratic" if "quadratic" in L.TRUTH_FN else "linear", 300, 8.0, 2)][:n_ds]:
        ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep); x, y, sigma = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); f = L.true_curve(truth, XG)
        perm = L.dataset_rng(*key, 15, seed=seed).permutation(n); i1 = np.sort(perm[: n // 2]); x1, y1 = x[i1], y[i1]; cfg = L.Config(seed=seed, n_boot=30)
        mine = frozen_pipeline(x1, y1, cfg, L.dataset_rng(*key, 15, 1, 999, seed=seed))
        # A1.4 code path on the same S1 data and the same stream
        prng = L.dataset_rng(*key, 15, 1, 999, seed=seed); lo, hi = float(x1.min()), float(x1.max()); t = (x1 - lo) / (hi - lo)
        probe = a14.L.shape_probe(x1, y1, cfg, prng); guided = a14.L.propose(a14.L.characterize(probe, cfg)); tab, _ = a14.evaluate_with_truth(t, y1, a14.L.LIB, cfg, prng, lo, hi, XG, f); tab = tab.set_index("name", drop=False)
        J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y1)) - fl, 0.0); sub = tab.loc[[a for a in tab.index if a in guided]]; sel = None
        if len(sub):
            p = stats.t.cdf((sub["diff"].values - (0.05 * vf + 0.05 * fl)) / sub["se"].values, J - 1); sel = a14.L.pick_k(sub.assign(p=p), a14.L.bh_adjust(p), cfg.alpha)
        assert mine["sel"] == sel and list(mine["guided"]) == list(guided), (truth, mine["sel"], sel); nret += sel is not None
        worst = max(worst, float(np.abs(mine["tab"]["diff"].values - tab["diff"].values).max()), float(np.abs(mine["tab"]["se"].values - tab["se"].values).max()))
    assert worst < 1e-12, worst
    # step 5 versus stored A1.4 datasets (seed 17320) when the A1.4 output directory exists
    d14 = HERE.parent / "a14" / "out_full" / "datasets"; chk = 0
    if d14.exists():
        for truth, n, snr, rep in [("sine", 300, 8.0, 3), ("linear", 100, 8.0, 0), ("constant", 300, 2.0, 1)]:
            p = a14.ds_path(HERE.parent / "a14" / "out_full", truth, n, snr, rep)
            if not p.exists(): continue
            old = json.loads(p.read_text()); ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep); cfg = L.Config(seed=17320, n_boot=100)
            x, y, _ = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=17320)); r5 = frozen_pipeline(x, y, cfg, L.dataset_rng(*key, 999, seed=17320))
            assert r5["sel"] == old["record"]["selected"], (truth, r5["sel"], old["record"]["selected"]); chk += 1
            for c in old["candidates"]: assert abs(float(r5["tab"].loc[c["cand"], "diff"]) - c["diff"]) < 1e-12 and abs(float(r5["tab"].loc[c["cand"], "se"]) - c["se"]) < 1e-12
    print(f"equivalence: step 2 = frozen code on S1 ({n_ds} datasets, {nret} with a returned candidate, max difference {worst:.1e}); step 5 = A1.4 procedure on {chk} stored A1.4 datasets")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["full", "smoke", "equiv", "unit"]); ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true"); ap.add_argument("--out", default=None); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--freeze", default=None); a = ap.parse_args()
    if a.mode == "unit": test_unit(); test_bruteforce(); test_split_isolation(); sys.exit()
    if a.mode == "equiv": test_equiv(); sys.exit()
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
        D, C, secs, ever_error = load_results(outdir)
        if len(D) != len(jobs): sys.exit(f"incomplete: {len(D)} of {len(jobs)} datasets")
        errors = int((D["status"] == "error").sum()); log(f"datasets {len(D)}, errors {errors}, datasets that ever raised an error or failed step 3: {ever_error}")
        meta = save_all(D, C, outdir, fz, a.mode, seed, B, started, secs, spec_ok, spec_hash, truths, ns, snrs, errors, ever_error)
        log(f"independence correlation {meta['independence_correlation']:.3f} over {meta['independence_pairs']} (cell, candidate) pairs")
        if a.mode == "smoke" and abs(meta["independence_correlation"]) > 0.05: sys.exit("STOP: independence check failed on the smoke grid")
        log("readings: " + json.dumps(meta["readings"])); log("saved")
