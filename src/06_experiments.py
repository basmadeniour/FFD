# %% [markdown]
# ## 8. Validation experiments
#
# ### 8.1 Protocol (fixed before the validation run)
#
# The pilot of the previous version of this notebook used one seed stream for both development and reporting, a small grid, and truths the library can represent exactly. This section fixes that:
#
# 1. **Frozen configuration.** Every tunable quantity (`Config`, the library, the detector ratios, the equivalence groups, the scoring tolerance) is fixed in the sections above and **not changed after the validation run is started.**
# 2. **Separate seed streams.** Development, calibration and the `smoke`/`demo` modes use master seed **2026**. The reporting grid (`full`) uses master seed **90210**, which no development step has touched.
#    Any code bug found after the validation run is fixed and disclosed; no parameter is changed in response to validation results.
# 3. **Harder truths.** Besides the seven exact truths and two far-away truths, ten *near-library* truths (§2) test calibration where it matters.
# 4. **Label-free scoring.** Outcomes are scored against the true curve and the representability oracle (§2), not only against family labels, so equivalent forms are treated fairly.
# 5. **Sensitivity** to the tolerance $\delta$ and the FDR level $\alpha$ is part of the protocol (§8.6), because both are free choices.
# 6. **More replicates**: 40 per cell in `full`, with Monte-Carlo standard errors reported.
#
# One pass over the grid (truth × n × SNR × replicate) fits the probe once per dataset and evaluates **every** candidate of the full library and of the FP library once (cross-validated loss and non-inferiority statistic). The decision of each method is then derived from that
# table, so all methods see identical data and identical folds. Method A and ablations C, D, E use the shape-guided subset, B uses the full library, G uses the FP library; BH is applied to the tested subset only.
#
# **Outcome categories** for every run (scored on the noiseless truth; $\mathrm{RAE} = \mathrm{MSE}(\hat g, f)/\mathrm{Var}(f)$, tolerance 5 %):
#
# | Outcome | Definition |
# |---|---|
# | **adequate return** | the method returned a form with RAE ≤ 5 % |
# | **false simplification** | the method returned a form with RAE > 5 % |
# | **justified abstention** | `UNRESOLVED`, and the oracle says no member of the method's library is adequate |
# | **lost power** | `UNRESOLVED`, although the oracle says an adequate member exists |
#
# Methods that cannot abstain (FSP, ablations C and E) can only produce the first two outcomes. Further metrics: recovery of the true family or group (exact truths only), the false-acceptance rate on `constant`/`linear` truths,
# guidance coverage and reduction (RQ1, RQ2), and excess complexity $k_{\text{selected}} - k_{\text{simplest adequate}}$.

# %%
VALIDATION_SEED = 90210
GRIDS = {
    "smoke": dict(n=[300],            snr=[8],        reps=2,  n_boot=40,  seed=2026),
    "demo":  dict(n=[150, 600],       snr=[4, 16],    reps=8,  n_boot=100, seed=2026),
    "full":  dict(n=[100, 300, 1000], snr=[2, 8, 32], reps=40, n_boot=100, seed=VALIDATION_SEED),
}
GRID = GRIDS[RUN_MODE]
RUN_CFG = Config(seed=GRID["seed"], n_boot=GRID["n_boot"])
print(f"mode = {RUN_MODE}: master seed {RUN_CFG.seed}" + ("  (VALIDATION stream, untouched by development)" if RUN_CFG.seed == VALIDATION_SEED else "  (development stream)"))

METHODS = {   # name -> (library, guided, acceptance, fdr, abstain)
    "A_full":          ("full", True,  True,  True,  True),
    "B_blind":         ("full", False, True,  True,  True),
    "C_no_acceptance": ("full", True,  False, True,  True),
    "D_no_fdr":        ("full", True,  True,  False, True),
    "E_no_abstention": ("full", True,  True,  True,  False),
    "G_fp_adequacy":   ("fp",   False, True,  True,  True),
}
SENS = [(d, 0.05) for d in (0.02, 0.05, 0.10, 0.25, 0.50)] + [(0.05, a) for a in (0.01, 0.10)]
FULL_NAMES = {c.name for c in LIB}
FP_NAMES = {"const", "linear"} | {c.name for c in FP_LIB}

def rae_of(pred, truth, lo, hi, sigma):
    xg = np.linspace(lo, hi, 400); f = true_curve(truth, xg)
    denom = f.var() if truth != "constant" else sigma ** 2
    return float(np.mean((pred(xg) - f) ** 2) / denom)

def run_dataset(truth, n, snr, rep, cfg=RUN_CFG):
    ti = list(TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    rng = dataset_rng(*key, seed=cfg.seed); prng = dataset_rng(*key, 999, seed=cfg.seed)
    x, y, sigma = make_dataset(truth, n, snr, rng)
    probe = shape_probe(x, y, cfg, prng); shape = characterize(probe, cfg); guided = propose(shape)
    lo, hi = probe["lo"], probe["hi"]; t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, LIB + [c for c in FP_LIB], cfg, prng)
    fam_true = TRUTH_FAMILY.get(truth); group = GROUPS.get(fam_true, set()); cache = {}
    def rae_for(name):
        if name not in cache: cache[name] = rae_of(fit_selected(name, x, y, lo, hi), truth, lo, hi, sigma)
        return cache[name]
    base = dict(truth=truth, cls=TRUTH_CLASS[truth], n=n, snr=snr, rep=rep, shape=shape_label(shape), guided_size=len(guided),
                covers=bool(group & guided) if fam_true else np.nan, edf=probe["edf"], flex_loss=tab.attrs["flex_loss"])
    rows, srows = [], []
    for m, (lib, use_guide, acc, fdr, ab) in METHODS.items():
        subset = guided if use_guide else (FULL_NAMES if lib == "full" else FP_NAMES)
        d = decide(tab, subset, cfg, acceptance=acc, fdr=fdr, abstain=ab)
        rows.append({**base, "method": m, **d, "family_eval": fp_family(d["selected"]) if d["selected"] else None,
                     "rae": rae_for(d["selected"]) if d["selected"] else np.nan})
    for dl, al in SENS:                                           # sensitivity of method A to delta and alpha
        d = decide(tab, guided, cfg, delta_rel=dl, alpha=al)
        srows.append({**base, "delta_rel": dl, "alpha": al, **d, "rae": rae_for(d["selected"]) if d["selected"] else np.nan})
    sel, pred = fsp(x, y, lo, hi)
    rows.append({**base, "method": "FSP", "status": "FSP", "selected": sel, "family": fp_family(sel), "family_eval": fp_family(sel),
                 "k": np.nan, "n_tested": 3, "n_accepted": np.nan, "rae": rae_of(pred, truth, lo, hi, sigma)})
    flex = PSplineBasis(0.0, 1.0, n_basis_for(n, cfg)).fit(t, y)
    rows.append({**base, "method": "FLEX", "status": "REFERENCE", "selected": "pspline", "family": "flex", "family_eval": "flex",
                 "k": np.nan, "n_tested": 0, "n_accepted": np.nan,
                 "rae": rae_of(lambda xn: flex.predict((xn - lo) / (hi - lo)), truth, lo, hi, sigma)})
    return rows, srows

def run_grid(grid=GRID, cfg=RUN_CFG, n_jobs=N_JOBS):
    jobs = [(tr, n, s, r) for tr in TRUTH_FN for n in grid["n"] for s in grid["snr"] for r in range(grid["reps"])]
    out = Parallel(n_jobs=n_jobs, verbose=0)(delayed(run_dataset)(*j, cfg) for j in jobs)
    return pd.DataFrame([r for rows, _ in out for r in rows]), pd.DataFrame([r for _, srows in out for r in srows])

cache_main, cache_sens = RESULTS_DIR / f"grid_{RUN_MODE}.csv", RESULTS_DIR / f"sens_{RUN_MODE}.csv"
READ = dict(keep_default_na=False, na_values=[""])
if cache_main.exists() and cache_sens.exists():
    R, S = pd.read_csv(cache_main, **READ), pd.read_csv(cache_sens, **READ); print(f"loaded cached results: {cache_main}  ({len(R)} rows)")
else:
    t0 = time.time(); R, S = run_grid(); R.to_csv(cache_main, index=False); S.to_csv(cache_sens, index=False)
    print(f"simulated {len(R) // (len(METHODS) + 2)} datasets x {len(METHODS) + 2} methods in {(time.time() - t0) / 60:.1f} min -> {cache_main}")
R["in_library"] = R["cls"].eq("exact"); S["in_library"] = S["cls"].eq("exact")
print(R.groupby("cls", sort=False)["truth"].nunique().rename("truths").to_frame().T.to_string(),
      f"\n{R['rep'].nunique()} replicates x {R['n'].nunique()} sample sizes x {R['snr'].nunique()} SNR levels per truth")
