"""A1.7 margin aligned with the adequacy tolerance. Follows the frozen specification in the notebook (section A1.7); settings come from a17_freeze.json.
Shared, already frozen functions (rules, margin, readings, rae) are imported from a27_run.py, whose hash is part of the freeze record.
Stage 1 (stored per dataset): probe, guided set G, one cv_losses call, rae of all 13 candidates and of the P-spline.  Stage 2 (analysis): v1, v2, R1, sweep, coverage, bootstrap, readings.
Modes: full | smoke | equiv | unit.
"""
import os, sys, json, time, hashlib, platform, argparse, traceback, warnings, io, contextlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    import a27_run as A
L = A.L

FREEZE = HERE.parent / "v3" / "results" / "a17_freeze.json"
NOTEBOOK = HERE.parent / "v3" / "model.ipynb"
SPEC_START = "### A1.7 Margin aligned with the adequacy tolerance: frozen specification"
SMOKE_SEED, CHECK_SEED = 40122, 440121
TOL = A.TOL; CAND = A.CAND; NC = A.NC; KK = A.KK; RK = A.RK
CFGS = {"v1": ("R0", (0.05, 0.05)), "v2": ("R0", (0.02, 0.05)), "R1": ("R1", 1.0),
        "c=0.01": ("R0", (0.01, 0.05)), "c=0.02": ("R0", (0.02, 0.05)), "c=0.03": ("R0", (0.03, 0.05)), "c=0.05": ("R0", (0.05, 0.05))}


def load_freeze(path=None): return json.load(open(path or FREEZE))
def code_hashes(): return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "lib_a27.py", HERE / "a27_run.py", Path(__file__).resolve()]}
def spec_hash_from_notebook():
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "markdown" and c.source.startswith(SPEC_START)]
    assert len(cells) == 1, "specification cell not found exactly once"
    return hashlib.sha256(cells[0].source.encode()).hexdigest()
def check_spec(fz):
    h = spec_hash_from_notebook(); return h == fz["spec_sha256"], h


# ------------------------------------------------------------------ stage 1
def run_core(x, y, sigma, truth, key, seed, nb):
    """Streams: data (key); probe then CV (key,999) as the frozen select_form. No R4 bootstrap."""
    cfg = L.Config(seed=seed, n_boot=nb); n = len(y); assert (cfg.cv_folds, cfg.cv_repeats) == (10, 2), "CV settings differ from the freeze record"
    f = L.true_curve(truth, A.XG); den = float(f.var() if truth != "constant" else sigma ** 2)
    prng = L.dataset_rng(*key, 999, seed=seed); lo, hi = float(x.min()), float(x.max()); t = (x - lo) / (hi - lo)
    probe = L.shape_probe(x, y, cfg, prng); guided = L.propose(L.characterize(probe, cfg)); G = [c for c in L.LIB if c.name in guided]
    Ld, Lf, _ = L.cv_losses(t, y, G, cfg, prng); Lm = np.column_stack([Ld[c.name] for c in G]) if G else np.zeros((len(Lf), 0))
    rae, raef = A.rae_all(x, y, lo, hi, f, den, cfg)
    return dict(truth=truth, cls=L.TRUTH_CLASS[truth], n=n, den=den, G_idx=[CAND.index(c.name) for c in G], Lm=Lm.ravel().tolist(), Lf=Lf.tolist(), vy=float(np.var(y)), sdy=float(np.std(y)), rae=rae, rae_f=raef,
                r4_d=[], r4_q95=[], r4_mean=[], r4_ndrop=0, r4_err=None, status="ok")

def run_one(truth, n, snr, rep, seed, nb):
    ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    x, y, sigma = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); rec = run_core(x, y, sigma, truth, key, seed, nb); rec.update(snr=snr, rep=rep); return rec

def run_job(job, outdir, seed, nb):
    truth, n, snr, rep = job; p = A.ds_path(outdir, truth, n, snr, rep); t0 = time.time(); history = []
    if p.exists():
        old = json.loads(p.read_text()); history = old.get("error_history", []) + ([dict(error=old["record"].get("error"), trace=old.get("trace"))] if old["record"]["status"] == "error" else [])
    try:
        for attempt in range(2):
            try: rec = run_one(truth, n, snr, rep, seed, nb); break
            except Exception as e1:
                history.append(dict(error=f"{type(e1).__name__}: {e1}", trace=traceback.format_exc()))
                if attempt == 1: raise
        out = dict(record=rec, seconds=time.time() - t0, seed=seed, error_history=history)
    except Exception as e:
        out = dict(record=dict(truth=truth, n=n, snr=snr, rep=rep, status="error", error=f"{type(e).__name__}: {e}"), seconds=time.time() - t0, seed=seed, trace=traceback.format_exc(), error_history=history)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o))); os.replace(tmp, p)
    return out["record"]["status"]

def run_all(jobs, outdir, seed, nb, n_jobs=2, batch=40, stop_after=None, retry_errors=False, log=print):
    from joblib import Parallel, delayed
    (outdir / "datasets").mkdir(parents=True, exist_ok=True)
    todo = A.pending_jobs(outdir, jobs, retry_errors); log(f"{len(jobs)} datasets in design, {len(jobs) - len(todo)} already done, {len(todo)} to run"); done = 0; t0 = time.time()
    for i in range(0, len(todo), batch):
        b = todo[i:i + batch]
        if stop_after is not None and done >= stop_after: log(f"stopping after {done} (test of resumption)"); return False
        if stop_after is not None: b = b[: max(0, stop_after - done)]
        st = Parallel(n_jobs=n_jobs)(delayed(run_job)(j, outdir, seed, nb) for j in b); done += len(b)
        log(f"  {done}/{len(todo)} done ({time.time() - t0:.0f}s); statuses {pd.Series(st).value_counts().to_dict()}")
    return True


# ------------------------------------------------------------------ stage 2
def coverage_vectors(R, ret, tq=None):
    """For the returned candidate of each dataset: T = (rae_c - rae_f) x den, U = Delta + t(19, 0.95) SE (margin-free), covered, valid (finite T and U)."""
    N = len(R); T = np.full(N, np.nan); U = np.full(N, np.nan); tq = stats.t.ppf(0.95, 19) if tq is None else tq
    for i, r in enumerate(R):
        j = ret[i]
        if j < 0: continue
        gi = list(r["G_idx"]); col = gi.index(j); Lm = np.array(r["Lm"], float).reshape(-1, len(gi)); Lf = np.array(r["Lf"], float); Delta, se = A.diff_se(Lm, Lf)
        T[i] = (r["rae"][j] - r["rae_f"]) * r["den"]; U[i] = Delta[col] + tq * se[col]
    valid = (ret >= 0) & np.isfinite(T) & np.isfinite(U); return T, U, valid & (T <= U), valid

def with_tol(Ab, tol):
    B = dict(Ab); B["ADQ"] = np.isfinite(Ab["rae"]) & (Ab["rae"] <= tol + 1e-15); B["E"] = (B["ADQ"] & Ab["Gm"]).any(1); return B

def analyse(R, B, seed_seq):
    Ab = A.build(R, CFGS); R = Ab["R"]; N = Ab["N"]; names = list(CFGS); rs = Ab["ret"]
    pdv = {nm: A.per_dataset(Ab, nm) for nm in names}; A05 = with_tol(Ab, 0.05); pd05 = {nm: A.per_dataset(A05, nm) for nm in ["v1", "v2"]}
    T1, U1, cov1, val1 = coverage_vectors(R, rs["v1"]); T2, U2, cov2, val2 = coverage_vectors(R, rs["v2"]); both = val1 & val2
    # bootstrap: same resampled indices for all quantities
    cid = Ab["cid"]; cells = np.unique(cid); M = np.stack([np.where(cid == c)[0] for c in cells]); assert M.shape[1] == 50
    rng = np.random.default_rng(np.random.SeedSequence(seed_seq)); Eall = {"02": Ab["E"].astype(float), "05": A05["E"].astype(float)}
    qs = {}; keys = ["FS_v1", "FS_v2", "FS_R1", "Pow_v1", "Pow_v2", "Pow_R1", "FS05_v1", "FS05_v2", "Pow05_v1", "Pow05_v2", "cov_diff", "cov_v1_both", "cov_v2_both", "n_both"]
    for k in keys: qs[k] = np.full(B, np.nan)
    for b in range(B):
        idx = M[np.arange(len(cells))[:, None], rng.integers(0, 50, (len(cells), 50))].ravel(); E2 = Eall["02"][idx].sum(); E5 = Eall["05"][idx].sum()
        for nm in ["v1", "v2", "R1"]: qs[f"FS_{nm}"][b] = pdv[nm]["fs"][idx].sum() / N; qs[f"Pow_{nm}"][b] = pdv[nm]["pw"][idx].sum() / E2 if E2 > 0 else np.nan
        for nm in ["v1", "v2"]: qs[f"FS05_{nm}"][b] = pd05[nm]["fs"][idx].sum() / N; qs[f"Pow05_{nm}"][b] = pd05[nm]["pw"][idx].sum() / E5 if E5 > 0 else np.nan
        ib = both[idx]; nb_ = ib.sum(); qs["n_both"][b] = nb_
        if nb_ > 0: qs["cov_v1_both"][b] = cov1[idx][ib].mean(); qs["cov_v2_both"][b] = cov2[idx][ib].mean(); qs["cov_diff"][b] = qs["cov_v2_both"][b] - qs["cov_v1_both"][b]
    ci = lambda a: [float(v) for v in np.nanpercentile(a, [2.5, 97.5])]
    point = {}
    for nm in ["v1", "v2", "R1"]: point[f"FS_{nm}"] = float(pdv[nm]["fs"].sum() / N); point[f"Pow_{nm}"] = float(pdv[nm]["pw"].sum() / Ab["E"].sum())
    for nm in ["v1", "v2"]: point[f"FS05_{nm}"] = float(pd05[nm]["fs"].sum() / N); point[f"Pow05_{nm}"] = float(pd05[nm]["pw"].sum() / A05["E"].sum())
    point["cov_v1_both"] = float(cov1[both].mean()); point["cov_v2_both"] = float(cov2[both].mean()); point["cov_diff"] = point["cov_v2_both"] - point["cov_v1_both"]; point["n_both"] = int(both.sum())
    def diff(a, b): d = qs[a] - qs[b]; return d, point[a] - point[b]
    out = {}; lo, hi = ci(qs["FS_v2"]); out["FS_v2"] = dict(point=point["FS_v2"], lo=lo, hi=hi)
    for lab, a, b, kind in [("dFS_v2_v1", "FS_v2", "FS_v1", "FS"), ("dPow_v2_v1", "Pow_v2", "Pow_v1", "Pow"), ("dFS_R1_v2", "FS_R1", "FS_v2", "FS"), ("dPow_R1_v2", "Pow_R1", "Pow_v2", "Pow"), ("dFS05_v2_v1", "FS05_v2", "FS05_v1", "FS"), ("dPow05_v2_v1", "Pow05_v2", "Pow05_v1", "Pow")]:
        d, p = diff(a, b); l, h = ci(d); out[lab] = dict(point=float(p), lo=l, hi=h, reading=A.read_delta(p, l, h, kind))
    l, h = ci(qs["cov_diff"]); out["cov_diff"] = dict(point=point["cov_diff"], lo=l, hi=h, n_nan=int(np.isnan(qs["cov_diff"]).sum()))
    H = {}
    H["H1a"] = bool(point["FS_v2"] <= 0.10 + TOL); H["H1b"] = out["dFS_v2_v1"]["reading"] == "safer"
    H["H2"] = bool(out["dPow_v2_v1"]["point"] >= -0.02 - TOL and out["dPow_v2_v1"]["lo"] >= -0.03 - TOL)
    H["H3"] = bool(out["cov_diff"]["point"] >= -0.02 - TOL and out["cov_diff"]["lo"] >= -0.03 - TOL)
    h4 = A.combine(out["dFS_R1_v2"]["reading"], out["dPow_R1_v2"]["reading"]); H["H4_reading"] = h4; H["H4"] = h4 != "baseline dominates"
    s05 = A.combine(out["dFS05_v2_v1"]["reading"], out["dPow05_v2_v1"]["reading"]); H["sensitivity_tol05_v2_vs_v1"] = {"baseline dominates": "v2 dominates v1", "pipeline dominates": "v1 dominates v2"}.get(s05, s05)
    summ = {nm: A.summarize(Ab, nm) for nm in names}; strata = {}
    for nm in ["v1", "v2"]:
        strata[nm] = {}
        for lab, col in [("cls", "cls"), ("n", "n"), ("snr", "snr"), ("truth", "truth")]:
            for v in sorted(Ab["meta"][col].unique()): strata[nm][f"{lab}={v}"] = A.summarize(Ab, nm, (Ab["meta"][col].values == v))
        for n_ in sorted(Ab["meta"]["n"].unique()):
            for s_ in sorted(Ab["meta"]["snr"].unique()): strata[nm][f"n={n_},snr={s_}"] = A.summarize(Ab, nm, (Ab["meta"]["n"].values == n_) & (Ab["meta"]["snr"].values == s_))
    floor_flags = {k: bool(strata["v2"][k]["Pow"] - strata["v1"][k]["Pow"] < -0.20) for k in strata["v1"] if k.startswith("n=") and "snr" in k and np.isfinite(strata["v2"][k]["Pow"]) and np.isfinite(strata["v1"][k]["Pow"])}
    r1, r2 = rs["v1"], rs["v2"]; breach = bool(any(floor_flags.values()))
    both_ret = int(((r1 >= 0) & (r2 >= 0)).sum()); macro = []
    for c_ in np.unique(cid):
        m_ = (cid == c_) & both
        if m_.any(): macro.append((cov1[m_].mean(), cov2[m_].mean()))
    macro = np.array(macro) if macro else np.zeros((0, 2))
    acc_cont = True
    for r_ in R:
        gi_ = np.array(r_["G_idx"], int); Lm_ = np.array(r_["Lm"], float).reshape(-1, len(gi_)) if len(gi_) else np.zeros((20, 0)); Lf_ = np.array(r_["Lf"], float)
        a1_, a2_ = A.acc_R0(Lm_, Lf_, r_["vy"], r_["sdy"], 0.05, 0.05), A.acc_R0(Lm_, Lf_, r_["vy"], r_["sdy"], 0.02, 0.05); acc_cont = acc_cont and not np.any(a2_ & ~a1_)
    checks = dict(accepted_set_v2_inside_v1_all_datasets=bool(acc_cont), v2_returns_without_v1=int(((r2 >= 0) & (r1 < 0)).sum()), v2_simpler_than_v1=int(((r2 >= 0) & (r1 >= 0) & (KK[np.maximum(r2, 0)] < KK[np.maximum(r1, 0)])).sum()), v2_far_returned=int(((r2 >= 0) & (Ab["meta"]["cls"].values == "far")).sum()), v1_far_returned=int(((r1 >= 0) & (Ab["meta"]["cls"].values == "far")).sum()))
    impl = bool(checks["accepted_set_v2_inside_v1_all_datasets"] and checks["v2_returns_without_v1"] == 0 and checks["v2_simpler_than_v1"] == 0 and checks["v2_far_returned"] == 0)
    H["impl_consistent"] = impl; H["adopt_v2"] = bool(H["H1a"] and H["H2"] and impl); H["H1a_interval_upper_le_0.10"] = bool(out["FS_v2"]["hi"] <= 0.10 + TOL)
    agree = dict(both_return_equal=float(((r1 >= 0) & (r2 >= 0) & (r1 == r2)).sum() / N), v1_returns_v2_abstains=float(((r1 >= 0) & (r2 < 0)).sum() / N))
    # share of returned datasets whose bound exceeds the margin (not confirmed within tolerance)
    unconf = {}
    for nm, c in [("v1", 0.05), ("v2", 0.02)]:
        cnt = tot = 0
        for i, r in enumerate(R):
            j = rs[nm][i]
            if j < 0: continue
            Lf = np.array(r["Lf"], float); u = (U1 if nm == "v1" else U2)[i]; tot += 1; cnt += int(np.isfinite(u) and u > A.margin(Lf, r["vy"], c))
        unconf[nm] = cnt / tot if tot else np.nan
    cov_levels = dict(macro_cov_v1_both=float(macro[:, 0].mean()) if len(macro) else None, macro_cov_v2_both=float(macro[:, 1].mean()) if len(macro) else None, n_cells_both=int(len(macro)), n_both_returned=both_ret, n_both_valid=int(both.sum()), pooled_v1=float(cov1[val1].mean()), pooled_v2=float(cov2[val2].mean()), n_valid_v1=int(val1.sum()), n_valid_v2=int(val2.sum()), n_nonfinite_T_v1=int(((rs["v1"] >= 0) & ~val1).sum()), n_nonfinite_T_v2=int(((rs["v2"] >= 0) & ~val2).sum()))
    errs = dict(datasets_with_nonfinite_rae_in_G=int(sum(1 for r in R if any(not np.isfinite(r["rae"][g]) for g in r["G_idx"]))), datasets_with_nonfinite_rae_f=int(sum(1 for r in R if not np.isfinite(r["rae_f"]))), N=N)
    nan_counts = {k: int(np.isnan(v).sum()) for k, v in qs.items()}
    return dict(point=point, ci=out, nan_counts_bootstrap=nan_counts, any_stratum_power_floor_breach=breach, hypotheses=H, summary=summ, strata=strata, power_floor_flags_n_snr=floor_flags, checks=checks, agreement=agree, share_bound_exceeds_margin=unconf, coverage_levels=cov_levels, errors=errs)

def save_all(R, outdir, fz, mode, seed, B, started, secs, spec_ok, spec_hash, errors, ever_error):
    res = analyse(R, B, fz["config"]["bootstrap_seed_sequence"] if mode == "full" else [seed, 99])
    res.update(mode=mode, seed=seed, bootstrap_B=B, started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds_total=secs, spec_sha256_in_notebook=spec_hash, spec_hash_matches_freeze=spec_ok, library_files_sha256=code_hashes(), freeze_record=fz,
               errors_dataset_level=errors, datasets_that_ever_raised_an_error=ever_error, python=platform.python_version(), platform=platform.platform())
    pd.DataFrame([dict(config=k, **v) for k, v in res["summary"].items()]).to_csv(outdir / "rule_summary.csv", index=False)
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in R]).drop(columns=["Lm", "Lf", "rae", "r4_d", "r4_q95", "r4_mean", "G_idx"], errors="ignore").to_csv(outdir / "dataset_level.csv", index=False)
    (outdir / "a17_results.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))); return res


# ------------------------------------------------------------------ tests (A1.7.7)
def test_unit():
    Lf = np.full(20, 0.5); assert abs(A.margin(Lf, 2.0, 0.02) - (0.02 * 1.5 + 0.02 * 0.5)) < 1e-15 and abs(A.margin(Lf, 0.3, 0.02) - 0.02 * 0.5) < 1e-15           # V_f = 0 when var(y) < L_flex
    J = 20
    for s in range(300):                                                                                                                                      # containment: v2 accepted set inside v1's
        r = np.random.default_rng(s); Lf_ = 1 + 0.1 * r.random(J); Lm_ = Lf_[:, None] + r.normal(0.05 * r.random(6) - 0.01, 0.03 * (1 + r.random(6)), (J, 6)); v = 0.5 + 2 * r.random()
        a1, a2 = A.acc_R0(Lm_, Lf_, v, 1.0, 0.05, 0.05), A.acc_R0(Lm_, Lf_, v, 1.0, 0.02, 0.05); assert not np.any(a2 & ~a1), s
    # coverage definition on a synthetic record: T = (rae_c - rae_f) x den, U = Delta + tq SE, margin-free
    r = np.random.default_rng(1); Lf_ = 1 + 0.02 * r.standard_normal(J); Lm_ = (Lf_[:, None] + 0.05 + 0.02 * r.standard_normal((J, 2)))
    rec = dict(G_idx=[0, 3], Lm=Lm_.ravel().tolist(), Lf=Lf_.tolist(), rae=[0.01] + [0.0] * 12, rae_f=0.002, den=2.0, vy=3.0)
    T, U, cov, val = coverage_vectors([rec], np.array([0])); Delta, se = A.diff_se(Lm_, Lf_); assert abs(T[0] - (0.01 - 0.002) * 2.0) < 1e-12 and abs(U[0] - (Delta[0] + stats.t.ppf(0.95, 19) * se[0])) < 1e-12 and val[0] and cov[0] == (T[0] <= U[0])
    T, U, cov, val = coverage_vectors([rec], np.array([3])); assert abs(T[0] - (0.0 - 0.002) * 2.0) < 1e-12 and abs(U[0] - (Delta[1] + stats.t.ppf(0.95, 19) * se[1])) < 1e-12           # second guided column
    rec2 = dict(rec); rec2["rae"] = [np.nan] + [0.0] * 12; T, U, cov, val = coverage_vectors([rec2], np.array([0])); assert not val[0] and not cov[0]          # non-finite T excluded from the denominator
    # reading of H2/H3 boundaries through the same comparisons used in analyse
    assert (-0.02 >= -0.02 - TOL) and not (-0.021 >= -0.02 - TOL)
    import tempfile
    out = Path(tempfile.mkdtemp()); jobs = A.make_jobs(["constant"], [100], [8], 3); run_all(jobs, out, SMOKE_SEED, 20, n_jobs=1, stop_after=1, log=lambda m: None); assert len(list((out / "datasets").glob("*.json"))) == 1
    run_all(jobs, out, SMOKE_SEED, 20, n_jobs=1, log=lambda m: None); R, S, eh = A.load_records(out, SMOKE_SEED); assert len(R) == 3 and all(x["status"] == "ok" for x in R)
    print("unit tests passed")

def test_equiv(n_check=30):
    """(i) v1 from the stored fold-loss matrix equals A2.7's R0 returned form and Delta, SE equal an explicit recomputation (30 stored seed-35711 files drawn with seed 5);
       (ii) the coverage code reproduces U and the coverage indicator of 30 stored A1.4 datasets (seed 17320)."""
    d = HERE / "out_full" / "datasets"; files = sorted(d.glob("ds_*.json")); assert len(files) == 8550, len(files)
    Rall = [json.loads(p.read_text())["record"] for p in files]; Aall = A.build(Rall, {"v1": CFGS["v1"]}); sm = A.summarize(Aall, "v1"); ref = json.load(open(HERE.parent / "v3" / "results" / "a27_full" / "a27_results.json"))["summary"]["R0"]
    for k_ in ["returned", "FS", "Pow", "adequacy_returned", "parsimony_exact", "mean_k_gap", "returned_far"]: assert abs(sm[k_] - ref[k_]) < 1e-12, (k_, sm[k_], ref[k_])
    rng = np.random.default_rng(CHECK_SEED); pick = [files[i] for i in rng.choice(len(files), n_check, replace=False)]; nret = 0
    for p in pick:
        rec = json.loads(p.read_text())["record"]; o_a = A.decide_all(rec, {"R0": ("R0", (0.05, 0.05))})["R0"]; Ab = A.build([rec], {"v1": CFGS["v1"]}); assert Ab["ret"]["v1"][0] == o_a
        gi = rec["G_idx"]; Lm = np.array(rec["Lm"]).reshape(-1, len(gi)); Lf = np.array(rec["Lf"]); Delta, se = A.diff_se(Lm, Lf)
        for j in range(len(gi)):
            dd = Lm[:, j] - Lf; assert abs(dd.mean() - Delta[j]) < 1e-12 and abs(np.sqrt((1 / 20 + 1 / 9) * dd.var(ddof=1)) - se[j]) < 1e-12
        nret += int(o_a >= 0)
    d4 = HERE.parent / "a14" / "out_full" / "datasets"; files = sorted(d4.glob("ds_*.json")); rng = np.random.default_rng(CHECK_SEED + 1); pick = [files[i] for i in rng.choice(len(files), n_check, replace=False)]; seed = 17320; m = 0
    for p in pick:
        old = json.loads(p.read_text()); rc = old["record"]; truth, n, snr, rep = rc["truth"], rc["n"], rc["snr"], rc["rep"]; ti = list(L.TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
        x, y, sg = L.make_dataset(truth, n, snr, L.dataset_rng(*key, seed=seed)); rec = run_core(x, y, sg, truth, key, seed, 100); rec.update(snr=snr, rep=rep); Ab = A.build([rec], {"v1": CFGS["v1"]}); j = Ab["ret"]["v1"][0]
        if j < 0: assert rc["selected"] is None; continue
        T, U, cov, val = coverage_vectors(Ab["R"], Ab["ret"]["v1"]); c = [c for c in old["candidates"] if c["cand"] == CAND[j]][0]
        assert abs(U[0] - c["U"]) < 1e-10, (p.name, U[0], c["U"]); assert (not np.isfinite(c["true_diff"]) and not val[0]) or (val[0] and abs(T[0] - c["true_diff"]) < 1e-10 and cov[0] == (c["true_diff"] <= c["U"])), (p.name, T[0], c["true_diff"]); m += 1
    print(f"equivalence: v1 reproduces A2.7 R0 and explicit Delta/SE on {len(pick)} seed-35711 datasets ({nret} returned); coverage code reproduces U, T and the indicator on {m} stored A1.4 datasets with a returned form")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["full", "smoke", "equiv", "unit"]); ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true"); ap.add_argument("--out", default=None); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--freeze", default=None); a = ap.parse_args()
    if a.mode == "unit": test_unit(); sys.exit()
    if a.mode == "equiv": test_equiv(); sys.exit()
    fz = load_freeze(a.freeze); cfgd = fz["config"]; spec_ok, spec_hash = check_spec(fz); started = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.mode == "full":
        assert cfgd["seed"] == 40121 and cfgd["bootstrap_seed_sequence"] == [40121, 99] and cfgd["bootstrap_B"] == 2000 and cfgd["rae_tol"] == A.RAE_TOL, "configuration differs from the specification"
        if not spec_ok: sys.exit(f"STOP: specification hash {spec_hash} differs from the freeze record {fz['spec_sha256']}")
        if code_hashes() != fz.get("code_sha256"): sys.exit(f"STOP: code hashes {code_hashes()} differ from the freeze record {fz.get('code_sha256')}")
        assert len(L.TRUTH_FN) == 19 and cfgd["n_list"] == [100, 300, 1000] and cfgd["snr_list"] == [2, 8, 32] and cfgd["datasets_per_cell"] == 50
        seed, truths, ns, snrs, reps, B = cfgd["seed"], list(L.TRUTH_FN), cfgd["n_list"], cfgd["snr_list"], cfgd["datasets_per_cell"], cfgd["bootstrap_B"]; outdir = Path(a.out or HERE / "out_a17_full")
    else:
        seed = SMOKE_SEED; assert seed != cfgd["seed"] and seed not in cfgd["excluded_seeds"]
        truths, ns, snrs, reps, B = list(L.TRUTH_FN)[:6], [100, 300], [8], 50, 200; outdir = Path(a.out or HERE / "out_a17_smoke")
    outdir.mkdir(parents=True, exist_ok=True); logf = open(outdir / "run.log", "a")
    def log(m): s = f"[{time.strftime('%H:%M:%S')}] {m}"; print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"mode={a.mode} seed={seed} spec_hash_matches_freeze={spec_ok}")
    jobs = A.make_jobs(truths, ns, snrs, reps)
    finished = run_all(jobs, outdir, seed, cfgd["probe_n_boot"], n_jobs=a.jobs, stop_after=a.stop_after, retry_errors=a.retry_errors, log=log)
    if finished:
        R, secs, ever_error = A.load_records(outdir, seed)
        if {(r["truth"], r["n"], r["snr"], r["rep"]) for r in R} != set(jobs): sys.exit(f"dataset keys differ from the design: {len(R)} files, {len(jobs)} jobs")
        errors = sum(1 for r in R if r["status"] == "error"); log(f"datasets {len(R)}, errors {errors}, datasets that ever raised an error: {ever_error}; seconds per dataset {secs / len(R):.1f}")
        if errors: sys.exit("STOP: technical errors in the decision stage (A1.7.7)")
        res = save_all(R, outdir, fz, a.mode, seed, B, started, secs, spec_ok, spec_hash, errors, ever_error); log("hypotheses: " + json.dumps(res["hypotheses"])); log("saved")
