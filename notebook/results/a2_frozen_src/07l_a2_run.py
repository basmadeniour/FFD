# %% [markdown]
# #### 8.18.2 A2 run (seed 5772; development stream in the smoke and demo modes)

# %%
import hashlib, json
A2_SEED = 5772 if RUN_MODE == "full" else 2026
A2_GRID = dict(smoke=dict(n=[300], snr=[8], reps=2), demo=dict(n=[300, 1000], snr=[4, 16], reps=3), full=dict(n=[100, 300, 1000], snr=[2, 8, 32], reps=20))[RUN_MODE]
A2_TRUTHS = list(TRUTH_FN) + list(OPEN_FN); A2_CLASS = {**TRUTH_CLASS, **{k: "open" for k in OPEN_FN}}
_XG = np.linspace(0, 10, 400)

def _fp_oracle():
    names = ["const", "linear"] + [c.name for c in FP_LIB]; out = {}
    for tr in A2_TRUTHS:
        if tr == "constant": out[tr] = True; continue
        f = open_curve(tr, _XG); out[tr] = bool(min(float(np.mean((fit_selected(a, _XG, f, 0.0, 10.0)(_XG) - f) ** 2)) / f.var() for a in names) <= CFG.rae_tol)
    return out
FP_REPR = _fp_oracle()

def run_a2(truth, n, snr, rep, seed=A2_SEED, nb=GRID["n_boot"]):
    cfg = Config(seed=seed, n_boot=nb); key = (A2_TRUTHS.index(truth), n, int(snr * 10), rep)
    rng = dataset_rng(*key, seed=seed); prng = dataset_rng(*key, 999, seed=seed); x, y, sigma = open_dataset(truth, n, snr, rng)
    f = open_curve(truth, _XG); den = f.var() if truth != "constant" else sigma ** 2; rae = lambda p: float(np.mean((np.asarray(p(_XG)) - f) ** 2) / den)
    probe = shape_probe(x, y, cfg, prng); guided = propose(characterize(probe, cfg)); lo, hi = probe["lo"], probe["hi"]; t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, LIB, cfg, prng).set_index("name", drop=False); J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    sub = tab.loc[[a for a in tab.index if a in guided]]; p = stats.t.cdf((sub["diff"].values - (0.05 * vf + 0.05 * fl)) / sub["se"].values, J - 1); sel = pick_k(sub.assign(p=p), bh_adjust(p), cfg.alpha)
    fsel, fpred = fsp(x, y, lo, hi); gp, edf = gam_fit(x, y); mp, mterms, mknots = mars_like_fit(x, y)
    flex = PSplineBasis(0.0, 1.0, n_basis_for(n, cfg)).fit(t, y)
    return dict(truth=truth, cls=A2_CLASS[truth], n=n, snr=snr, rep=rep, selected=sel, k=float(tab.loc[sel, "k"]) if sel else np.nan, rae_prop=rae(fit_selected(sel, x, y, lo, hi)) if sel else np.nan,
                fsp_form=fsel, rae_fsp=rae(fpred), rae_gam=rae(gp), gam_edf=edf, rae_mars=rae(mp), mars_terms=mterms, rae_flex=rae(lambda xn: flex.predict((xn - lo) / (hi - lo))), fp_repr=FP_REPR[truth])

a2_cache = RESULTS_DIR / f"a2_raw_{RUN_MODE}.csv"
if a2_cache.exists(): A2 = pd.read_csv(a2_cache, keep_default_na=False, na_values=[""]); print("loaded", a2_cache, f"({len(A2)} datasets)")
else:
    t0 = time.time(); jobs = [(tr, n, s, r) for tr in A2_TRUTHS for n in A2_GRID["n"] for s in A2_GRID["snr"] for r in range(A2_GRID["reps"])]
    A2 = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(run_a2)(*j) for j in jobs)); A2.to_csv(a2_cache, index=False)
    print(f"A2: {len(jobs)} datasets in {(time.time() - t0) / 60:.1f} min (seed {A2_SEED}); sha256 of raw output: {hashlib.sha256(a2_cache.read_bytes()).hexdigest()[:16]}")
print("Truths outside the fractional-polynomial family (oracle, 5 % tolerance):", [k for k, v in FP_REPR.items() if not v])
