"""A1.3 calibration confirmation. Follows the frozen specification in the notebook (section A1.3) and reads every setting from a13_freeze.json.

Stages (separate functions): 1 generate dataset -> 2 run frozen pipeline -> 3 dataset-level record -> 4 metrics -> 5 bootstrap -> 6 save with metadata.

Modes
  full   : the real A1.3 run (seed from the freeze record). Refuses to start if the specification hash does not match.
  smoke  : engineering test, different seed, tiny grid, NOT part of A1.3.
  equiv  : re-computes A1.1 datasets (seed 2026) and compares with diag_calib2_dev.csv.
  unit   : arithmetic tests of the metric and bootstrap code on synthetic data.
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
    import lib_a13 as L

FREEZE = HERE.parent / "v3" / "results" / "a13_freeze.json"
NOTEBOOK = HERE.parent / "v3" / "model.ipynb"
SPEC_START = "### A1.3 Calibration confirmation: frozen specification"
SMOKE_SEED = 424242                                   # engineering seed: not 14142 and not in the excluded list


# ------------------------------------------------------------------ configuration and spec check
def load_freeze():
    return json.load(open(FREEZE))

def spec_hash_from_notebook():
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "markdown" and c.source.startswith(SPEC_START)]
    assert len(cells) == 1, "specification cell not found exactly once"
    return hashlib.sha256(cells[0].source.encode()).hexdigest()

def check_spec(fz):
    h = spec_hash_from_notebook()
    ok = h == fz["spec_sha256"]
    return ok, h


# ------------------------------------------------------------------ stages 1-3: one dataset
def run_one(truth, n, snr, rep, seed, nb, delta_rel=0.05, alpha=0.05, q2_tol=0.02):
    """Generate dataset, run the frozen pipeline (full-sample design of A1.1), return (dataset record, candidate records)."""
    cfg = L.Config(seed=seed, n_boot=nb, delta_rel=delta_rel, alpha=alpha)
    ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    rng = L.dataset_rng(*key, seed=seed); prng = L.dataset_rng(*key, 999, seed=seed)
    x, y, sigma = L.make_dataset(truth, n, snr, rng)                                   # stage 1
    xg = np.linspace(0, 10, 400); f = L.true_curve(truth, xg)
    probe = L.shape_probe(x, y, cfg, prng); guided = L.propose(L.characterize(probe, cfg))   # stage 2
    lo, hi = float(x.min()), float(x.max()); t = (x - lo) / (hi - lo)
    tab = L.evaluate_candidates(t, y, L.LIB, cfg, prng).set_index("name", drop=False)
    J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    sub = tab.loc[[a for a in tab.index if a in guided]]
    flex = L.PSplineBasis(0.0, 1.0, L.n_basis_for(len(x), cfg)).fit(t, y); mflex = float(np.mean((flex.predict((xg - lo) / (hi - lo)) - f) ** 2))
    if len(sub):
        p = stats.t.cdf((sub["diff"].values - (0.05 * vf + 0.05 * fl)) / sub["se"].values, J - 1)
        sel = L.pick_k(sub.assign(p=p), L.bh_adjust(p), cfg.alpha)
    else:
        sel = None
    tq = stats.t.ppf(1 - cfg.alpha, J - 1)
    cands = []
    for a in sub.index:                                                                # stage 3
        m = float(np.mean((L.fit_selected(a, x, y, lo, hi)(xg) - f) ** 2)); d = float(sub.loc[a, "diff"]); s = float(sub.loc[a, "se"])
        cands.append(dict(truth=truth, n=n, snr=snr, rep=rep, cand=a, diff=d, se=s, true_diff=m - mflex, J=J, accepted=bool(a == sel), U=d + tq * s, covered=bool((m - mflex) <= d + tq * s)))
    den = f.var() if truth != "constant" else sigma ** 2
    rec = dict(truth=truth, cls=L.TRUTH_CLASS[truth], n=n, snr=snr, rep=rep, status="abstained" if sel is None else "ok", accepted=sel is not None, selected=sel,
               n_guided=len(sub), n_cand=len(cands), n_cand_cov=int(sum(c["covered"] for c in cands)))
    if sel is not None:
        c = [c for c in cands if c["cand"] == sel][0]
        rec.update(diff=c["diff"], se=c["se"], true_diff=c["true_diff"], U=c["U"], covered=c["covered"], J=c["J"])
        rae = float(np.mean((L.fit_selected(sel, x, y, lo, hi)(xg) - f) ** 2) / den); rec.update(rae=rae, false_simplification=bool(rae > q2_tol))
    else:
        rec.update(diff=np.nan, se=np.nan, true_diff=np.nan, U=np.nan, covered=np.nan, J=J, rae=np.nan, false_simplification=False)
    return rec, cands

def ds_path(outdir, truth, n, snr, rep):
    ti = list(L.TRUTH_FN).index(truth); return outdir / "datasets" / f"ds_{ti:02d}_{n}_{int(snr * 10)}_{rep:02d}.json"

def run_job(job, outdir, seed, nb, cfgd):
    truth, n, snr, rep = job; p = ds_path(outdir, truth, n, snr, rep); t0 = time.time()
    try:
        rec, cands = run_one(truth, n, snr, rep, seed, nb, cfgd["delta_rel"], cfgd["alpha"], cfgd["q2_tolerance"])
        out = dict(record=rec, candidates=cands, seconds=time.time() - t0, seed=seed)
    except Exception as e:                                                             # never dropped silently
        out = dict(record=dict(truth=truth, n=n, snr=snr, rep=rep, status="error", error=f"{type(e).__name__}: {e}"), candidates=[], seconds=time.time() - t0, seed=seed, trace=traceback.format_exc())
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o))); os.replace(tmp, p)
    return out["record"]["status"]

def pending_jobs(outdir, jobs, retry_errors=False):
    todo = []
    for j in jobs:
        p = ds_path(outdir, *j)
        if not p.exists(): todo.append(j); continue
        st = json.loads(p.read_text())["record"]["status"]
        if st == "error" and retry_errors: todo.append(j)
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
    R, C, S = [], [], 0.0
    for p in sorted((outdir / "datasets").glob("ds_*.json")):
        d = json.loads(p.read_text()); R.append(d["record"]); C += d["candidates"]; S += d["seconds"]
    return pd.DataFrame(R), pd.DataFrame(C), S


# ------------------------------------------------------------------ stage 4: metrics
CELL = ["truth", "n", "snr"]

def cell_table(D):
    """Per cell: datasets, accepted candidates, covered among accepted (coverage undefined, NaN, if no accepted)."""
    g = D.groupby(CELL, sort=True)
    T = pd.DataFrame(dict(datasets=g.size(), accepted=g["accepted"].sum(), covered=g.apply(lambda d: int(d.loc[d["accepted"], "covered"].astype(float).sum()), include_groups=False),
                          fs=g["false_simplification"].sum())).reset_index()
    T["q1_cell"] = np.where(T["accepted"] > 0, T["covered"] / T["accepted"].where(T["accepted"] > 0), np.nan)
    return T

def point_metrics(D, C):
    ok = D[D["status"].isin(["ok", "abstained"])]; acc = ok[ok["accepted"]]
    T = cell_table(ok); defined = T["q1_cell"].notna()
    return dict(datasets=len(ok), accepted=len(acc), abstention_share=1 - len(acc) / len(ok) if len(ok) else np.nan,
                Q1=float(acc["covered"].astype(float).mean()) if len(acc) else np.nan, Q1_macro=float(T.loc[defined, "q1_cell"].mean()) if defined.any() else np.nan,
                cells_defined=int(defined.sum()), cells_total=len(T), allcand_coverage=float(C["covered"].mean()) if len(C) else np.nan, Q2_false_simplification=float(ok["false_simplification"].mean()))

def strata_tables(D, C):
    ok = D[D["status"].isin(["ok", "abstained"])]; out = {}
    for k in ["n", "snr", "truth", "cls"]:
        rows = []
        for v, d in ok.groupby(k):
            a = d[d["accepted"]]
            rows.append({k: v, "datasets": len(d), "accepted": len(a), "abstention_share": 1 - len(a) / len(d), "Q1": float(a["covered"].astype(float).mean()) if len(a) else np.nan, "Q2_false_simplification": float(d["false_simplification"].mean())})
        out[k] = pd.DataFrame(rows)
    return out


# ------------------------------------------------------------------ stage 5: stratified bootstrap
def bootstrap(D, C, B, seed_seq, ci_level=0.95):
    """Resample datasets with replacement inside each cell (cell sizes kept); recompute everything in every replicate.
    A cell with no accepted candidate in a replicate is left out of Q1_macro for that replicate (K_b recorded); K_b == 0 gives NaN."""
    ok = D[D["status"].isin(["ok", "abstained"])].copy()
    cc = C.groupby(["truth", "n", "snr", "rep"]).agg(nc=("covered", "size"), ncov=("covered", "sum")).reset_index() if len(C) else pd.DataFrame(columns=["truth", "n", "snr", "rep", "nc", "ncov"])
    ok = ok.merge(cc, on=["truth", "n", "snr", "rep"], how="left").fillna({"nc": 0, "ncov": 0})
    ok["cov_acc"] = np.where(ok["accepted"], ok["covered"].astype(float).fillna(0.0), 0.0)
    rng = np.random.default_rng(np.random.SeedSequence(seed_seq))
    cells = list(ok.groupby(CELL, sort=True))
    acc_sum = np.zeros((len(cells), B)); cov_sum = np.zeros((len(cells), B)); nc_sum = np.zeros(B); ncov_sum = np.zeros(B); fs_sum = np.zeros(B); N = 0
    for ci, (_, d) in enumerate(cells):
        m = len(d); idx = rng.integers(0, m, size=(B, m))
        a = d["accepted"].to_numpy(float); cv = d["cov_acc"].to_numpy(float)
        acc_sum[ci] = a[idx].sum(1); cov_sum[ci] = cv[idx].sum(1)
        nc_sum += d["nc"].to_numpy(float)[idx].sum(1); ncov_sum += d["ncov"].to_numpy(float)[idx].sum(1); fs_sum += d["false_simplification"].to_numpy(float)[idx].sum(1); N += m
    tot_acc = acc_sum.sum(0)
    Q1 = np.where(tot_acc > 0, cov_sum.sum(0) / np.where(tot_acc > 0, tot_acc, 1), np.nan)
    defined = acc_sum > 0; Kb = defined.sum(0)
    cell_cov = np.where(defined, cov_sum / np.where(defined, acc_sum, 1), np.nan)
    with np.errstate(all="ignore"): macro = np.where(Kb > 0, np.nansum(cell_cov, 0) / np.where(Kb > 0, Kb, 1), np.nan)
    res = dict(Q1=Q1, Q1_macro=macro, abstention_share=1 - tot_acc / N, allcand_coverage=np.where(nc_sum > 0, ncov_sum / np.where(nc_sum > 0, nc_sum, 1), np.nan), Q2_false_simplification=fs_sum / N, K_b=Kb.astype(float))
    lo, hi = (1 - ci_level) / 2 * 100, (1 + ci_level) / 2 * 100
    summ = {k: dict(se=float(np.nanstd(v, ddof=1)), lo=float(np.nanpercentile(v, lo)), hi=float(np.nanpercentile(v, hi)), n_nan=int(np.isnan(v).sum())) for k, v in res.items()}
    summ["K_b"].update(min=int(Kb.min()), median=float(np.median(Kb)), max=int(Kb.max()))
    return res, summ


# ------------------------------------------------------------------ stage 6: save with metadata
def save_all(D, C, outdir, fz, mode, seed, boot_B, started, run_seconds, spec_ok, spec_hash, boot_seq):
    pm = point_metrics(D, C); ST = strata_tables(D, C); res, summ = bootstrap(D, C, boot_B, boot_seq, fz["config"]["ci_level"])
    diff = {k: dict(estimate=pm[k] - 0.95, lo=summ[k]["lo"] - 0.95, hi=summ[k]["hi"] - 0.95) for k in ["Q1", "Q1_macro"]}
    D.to_csv(outdir / "dataset_level.csv", index=False); C.to_csv(outdir / "candidate_level.csv", index=False); cell_table(D[D["status"].isin(["ok", "abstained"])]).to_csv(outdir / "cell_table.csv", index=False)
    for k, v in ST.items(): v.to_csv(outdir / f"strata_{k}.csv", index=False)
    pd.DataFrame(res).to_csv(outdir / "bootstrap_replicates.csv", index=False)
    meta = dict(mode=mode, seed=seed, errors=int((D["status"] == "error").sum()), point=pm, bootstrap=summ, difference_from_nominal_0_95=diff, bootstrap_B=boot_B, bootstrap_seed_sequence=boot_seq,
                spec_hash_matches_freeze=spec_ok, spec_sha256_notebook=spec_hash, freeze_record=fz, library_files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a13.py", Path(__file__)]},
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=__import__("scipy").__version__, pandas=pd.__version__, platform=platform.platform()),
                started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), compute_seconds_sum=run_seconds)
    (outdir / "a13_results.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return meta


# ------------------------------------------------------------------ tests
def test_unit():
    """Hand-computed checks of the metric and bootstrap code, including a cell with no accepted candidate."""
    rows = []
    def add(truth, n, snr, rep, acc, cov, fs=False): rows.append(dict(truth=truth, n=n, snr=snr, rep=rep, status="ok" if acc else "abstained", accepted=acc, covered=cov if acc else np.nan, false_simplification=fs))
    for r in range(4): add("A", 100, 2, r, True, r < 3)            # cell A: 4 accepted, 3 covered -> 0.75
    for r in range(4): add("B", 100, 2, r, r < 2, True)            # cell B: 2 accepted, 2 covered -> 1.0 (2 abstentions)
    for r in range(4): add("C", 100, 2, r, False, np.nan)          # cell C: none accepted -> undefined
    D = pd.DataFrame(rows); C = pd.DataFrame(dict(truth=["A"] * 4, n=100, snr=2, rep=range(4), covered=[True, True, False, True]))
    pm = point_metrics(D, C)
    assert pm["accepted"] == 6 and abs(pm["Q1"] - 5 / 6) < 1e-12, pm                              # pooled: (3+2)/(4+2)
    assert pm["cells_defined"] == 2 and pm["cells_total"] == 3 and abs(pm["Q1_macro"] - (0.75 + 1.0) / 2) < 1e-12, pm   # empty cell NOT zero
    assert abs(pm["abstention_share"] - 6 / 12) < 1e-12 and abs(pm["allcand_coverage"] - 0.75) < 1e-12
    res, summ = bootstrap(D, C, 500, [1, 2])
    assert (res["K_b"] <= 2).all() and (res["K_b"] >= 0).all()                                   # cell C never counted; K_b varies with cell B
    assert summ["K_b"]["max"] == 2 and summ["K_b"]["min"] >= 1 and 0 < summ["Q1"]["lo"] <= summ["Q1"]["hi"] <= 1
    r2, s2 = bootstrap(D, C, 500, [1, 2]); assert np.array_equal(res["Q1"], r2["Q1"], equal_nan=True)       # deterministic given the seed sequence
    # all cells empty in a replicate -> NaN (K_b == 0), counted
    D0 = D.copy(); D0["accepted"] = False; D0["status"] = "abstained"; D0["covered"] = np.nan
    r0, s0 = bootstrap(D0, C, 50, [1, 2]); assert np.isnan(r0["Q1"]).all() and np.isnan(r0["Q1_macro"]).all() and s0["Q1"]["n_nan"] == 50 and (r0["K_b"] == 0).all()
    print("unit tests passed")

def test_equiv(n_ds=8):
    """Recompute A1.1 datasets (seed 2026, development) with the A1.3 code and compare with diag_calib2_dev.csv (design == full)."""
    G = pd.read_csv(HERE.parent / "v3" / "results" / "diag_calib2_dev.csv"); G = G[G["design"] == "full"]
    keys = G[["truth", "n", "snr", "rep"]].drop_duplicates().sample(n_ds, random_state=3).values.tolist(); worst = 0.0; nacc = 0
    for truth, n, snr, rep in keys:
        rec, cands = run_one(truth, int(n), float(snr), int(rep), 2026, 100)
        ref = G[(G["truth"] == truth) & (G["n"] == n) & (G["snr"] == snr) & (G["rep"] == rep)].set_index("cand"); mine = pd.DataFrame(cands).set_index("cand")
        assert set(ref.index) == set(mine.index), (truth, n, snr, rep)
        for c in ["diff", "se", "true_diff"]: worst = max(worst, float((ref[c] - mine.loc[ref.index, c]).abs().max()))
        assert (ref["accepted"].astype(bool) == mine.loc[ref.index, "accepted"]).all(), (truth, n, snr, rep); nacc += int(ref["accepted"].any())
    assert worst < 1e-10, worst
    print(f"equivalence with A1.1: {n_ds} datasets ({nacc} with an accepted candidate), largest absolute difference {worst:.2e}")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["full", "smoke", "equiv", "unit"]); ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true"); ap.add_argument("--out", default=None); ap.add_argument("--jobs", type=int, default=2); a = ap.parse_args()
    if a.mode == "unit": test_unit(); sys.exit()
    if a.mode == "equiv": test_equiv(); sys.exit()
    fz = load_freeze(); cfgd = fz["config"]; spec_ok, spec_hash = check_spec(fz); started = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.mode == "full":
        if not spec_ok: sys.exit(f"STOP: specification hash {spec_hash} differs from the freeze record {fz['spec_sha256']}")
        seed, truths, ns, snrs, reps, B, bseq = cfgd["seed"], list(L.TRUTH_FN), cfgd["n_list"], cfgd["snr_list"], cfgd["replicates_per_cell"], cfgd["bootstrap_B"], cfgd["bootstrap_seed_sequence"]
        outdir = Path(a.out or HERE / "out_full")
    else:
        seed = SMOKE_SEED; assert seed != cfgd["seed"] and seed not in cfgd["excluded_seeds"]
        truths, ns, snrs, reps, B, bseq = ["constant", "linear", "quadratic", "sine"], [100], [8], 3, 200, [SMOKE_SEED, 99]; outdir = Path(a.out or HERE / "out_smoke")
    outdir.mkdir(parents=True, exist_ok=True); logf = open(outdir / "run.log", "a")
    def log(m): s = f"[{time.strftime('%H:%M:%S')}] {m}"; print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"mode={a.mode} seed={seed} spec_hash_matches_freeze={spec_ok}")
    jobs = make_jobs(truths, ns, snrs, reps)
    finished = run_all(jobs, outdir, seed, cfgd["probe_n_boot"], cfgd, n_jobs=a.jobs, stop_after=a.stop_after, retry_errors=a.retry_errors, log=log)
    if finished:
        D, C, secs = load_results(outdir)
        if len(D) != len(jobs): sys.exit(f"incomplete: {len(D)} of {len(jobs)} datasets")
        meta = save_all(D, C, outdir, fz, a.mode, seed, B, started, secs, spec_ok, spec_hash, bseq)
        log(f"saved; errors={meta['errors']}; point={meta['point']}")
