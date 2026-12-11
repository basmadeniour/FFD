# %% [markdown]
# ### 8.13 Does the Shape Probe earn its place as the library grows? (library-size experiment)
#
# §8.12 showed that on the 13-family library blind search (`B`) does as well as the probe-guided method (`A`). Two things the 13-family library cannot show: (i) what happens when the library is **much larger**, where blind search pays a multiplicity price (Benjamini–Hochberg over hundreds of tests) and a computational one,
# and (ii) whether the probe's guidance still routes correctly when many near-duplicate candidates exist. This experiment tests both.
#
# **Library tiers** (nested; every candidate is a fixed-form regression with its parameter count $k$ per §1, so the tiers differ only in *how many plausible forms are offered*):
#
# | Tier | Content | Size |
# |---|---|---|
# | T1 | the 13 families of §1 | 13 |
# | T2 | T1 + the 44 fractional polynomials | 57 |
# | T3 | T2 + fixed-constant named transforms: 17 extra powers $u^p$, 4 shifted logs, 10 saturating and 6 exponential rates, 16 fixed-location thresholds, 16 fixed-location hinges | 126 |
# | T4 | T3 + 42 extra two-power forms and 15 two-hinge forms | 183 |
#
# **Guidance.** Each candidate carries the *family tag* of the base family it belongs to (e.g. every power $u^p$ with $p<0$ is tagged `inv`, every fixed threshold `thr`). Method `A` tests the candidates whose tag is in the probe's guided set; `B` tests the whole tier. Both use the pre-specified rule of §8.12 (signal-scale tolerance $c=0.05$, BH at 0.05) and the same data and folds.
#
# **Pre-specified hypotheses** (written before the run; seed 8675, untouched; 19 truths × 3 $n$ × 3 SNR × 15 replicates):
#
# * **H1.** Blind search loses power as the library grows: lost power of `B` at T4 exceeds that at T1 by at least 5 percentage points (exact + near truths).
# * **H2.** Guidance mitigates it: the increase of lost power from T1 to T4 is smaller for `A` than for `B` by at least 3 points.
# * **H3.** Safety is not traded away: false simplification ≤ 2 % for both methods at every tier.
# * **H4.** Guidance reduces the number of tests: mean candidates tested by `A` at T4 ≤ 50 % of `B`'s.
#
# Any hypothesis that fails is reported as failed. Computation time is measured separately in a micro-benchmark.

# %%
def _fit_cols(colfn):
    def fit(u, y):
        b = _ols(colfn(u), y); return lambda un: colfn(un) @ b
    return fit
_FP1_TAG = {0: "log", 0.5: "sqrt", -0.5: "inv_sqrt", -1: "inv", 2: "sq", 3: "cube", 1: "linear"}
_pow_tag = lambda p: "inv" if p < 0 else ("sqrt" if p < 1 else "sq")

def build_pool():
    pool = [(c, c.name, 1) for c in LIB]
    for c in FP_LIB:
        tag = (_FP1_TAG.get(float(c.name[4:-1]), _pow_tag(float(c.name[4:-1]))) if c.family == "fp1" else "quad"); pool.append((c, tag, 2))
    have = {-2, -1, -0.5, 0, 0.5, 1, 2, 3}
    for p in np.arange(-3, 3.01, 0.25):
        if p in have: continue
        pool.append((Cand(f"pow({p:g})", "pow", 2, 2, _fit_cols(lambda u, p=p: np.column_stack([np.ones_like(u), u ** p]))), _pow_tag(p), 3))
    for s in (0.1, 0.3, 1.0, 3.0):
        pool.append((Cand(f"logshift({s:g})", "log", 2, 2, _fit_cols(lambda u, s=s: np.column_stack([np.ones_like(u), np.log(u + s)]))), "log", 3))
    for k in np.geomspace(0.5, 20, 10):
        pool.append((Cand(f"sat@{k:.1f}", "sat", 2, 4, _fit_cols(lambda u, k=k: np.column_stack([np.ones_like(u), 1 - np.exp(-k * (u - 1) / 9)]))), "sat", 3))
    for k in np.geomspace(0.5, 6, 6):
        pool.append((Cand(f"exp@{k:.1f}", "exp", 2, 4, _fit_cols(lambda u, k=k: np.column_stack([np.ones_like(u), np.exp(k * (u - 1) / 9) - 1]))), "sq", 3))
    for c0 in np.linspace(2, 9, 16):
        pool.append((Cand(f"thr@{c0:.1f}", "thr", 3, 5, _fit_cols(lambda u, c0=c0: np.column_stack([np.ones_like(u), u, (u > c0).astype(float)]))), "thr", 3))
    for c0 in np.linspace(2, 9, 16):
        pool.append((Cand(f"hinge@{c0:.1f}", "pw1", 3, 5, _fit_cols(lambda u, c0=c0: np.column_stack([np.ones_like(u), u, np.maximum(u - c0, 0)]))), "pw1", 3))
    P2 = [-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3]
    for i, p1 in enumerate(P2):
        for p2 in P2[i:]:
            if p1 in FP_POWERS and p2 in FP_POWERS: continue
            pool.append((Cand(f"FP2x({p1:g},{p2:g})", "fp2", 5, 7, _fit_fp(p1, p2)), "quad", 4))
    kn = np.linspace(2.5, 8.5, 6)
    for a, b in itertools.combinations(kn, 2):
        pool.append((Cand(f"hinge2@{a:.1f},{b:.1f}", "pw2", 4, 6, _fit_cols(lambda u, a=a, b=b: np.column_stack([np.ones_like(u), u, np.maximum(u - a, 0), np.maximum(u - b, 0)]))), "pw2", 4))
    return pool
POOL = build_pool(); POOL_C = [c for c, _, _ in POOL]; POOL_TAG = {c.name: tag for c, tag, _ in POOL}; POOL_TIER = {c.name: t for c, _, t in POOL}; POOL_BY_NAME = {c.name: c for c in POOL_C}
assert len(POOL_BY_NAME) == len(POOL_C), "candidate names must be unique"
TIER_NAMES = {T: [c.name for c in POOL_C if POOL_TIER[c.name] <= T] for T in (1, 2, 3, 4)}
print("Library sizes by tier:", {f"T{T}": len(v) for T, v in TIER_NAMES.items()})

# representability oracle for each tier (noiseless fits)
_xg = np.linspace(0, 10, 2000); _ug = rescale(_xg, 0, 10); _rae = {}
for tr in TRUTH_FN:
    f = true_curve(tr, _xg); den = f.var() if f.var() > 0 else 1.0
    _rae[tr] = {c.name: float(np.mean((c.fit(_ug, f)(_ug) - f) ** 2) / den) for c in POOL_C}
TIER_REPR = {(tr, T): min(_rae[tr][n] for n in TIER_NAMES[T]) <= CFG.rae_tol for tr in TRUTH_FN for T in TIER_NAMES}
print("Representable truths per tier:", {f"T{T}": int(sum(TIER_REPR[(tr, T)] for tr in TRUTH_FN)) for T in TIER_NAMES}, "of", len(TRUTH_FN))

# %%
SC_SEED = 8675; SC = dict(smoke=dict(n=[300], snr=[8], reps=2), demo=dict(n=[150, 600], snr=[4, 16], reps=4), full=dict(n=[100, 300, 1000], snr=[2, 8, 32], reps=15))[RUN_MODE]
SC_CFG = Config(seed=SC_SEED, n_boot=GRID["n_boot"])

def run_scale(truth, n, snr, rep, cfg=SC_CFG):
    ti = list(TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    rng = dataset_rng(*key, seed=cfg.seed); prng = dataset_rng(*key, 999, seed=cfg.seed); x, y, sigma = make_dataset(truth, n, snr, rng)
    probe = shape_probe(x, y, cfg, prng); guided = propose(characterize(probe, cfg)); lo, hi = probe["lo"], probe["hi"]; t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, POOL_C, cfg, prng).set_index("name", drop=False); J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    tab["p_sig"] = stats.t.cdf((tab["diff"].values - 0.05 * vf) / tab["se"].values, J - 1)
    xg = np.linspace(0, 10, 400); f = true_curve(truth, xg); den = f.var() if truth != "constant" else sigma ** 2; rows = []
    for T, names in TIER_NAMES.items():
        for m, nm_list in (("B", names), ("A", [a for a in names if POOL_TAG[a] in guided])):
            sub = tab.loc[nm_list]; p = sub["p_sig"].values; sel = pick_k(sub.assign(p=p), bh_adjust(p), cfg.alpha)
            r = np.nan if sel is None else float(np.mean((POOL_BY_NAME[sel].fit(rescale(x, lo, hi), y)(rescale(xg, lo, hi)) - f) ** 2) / den)
            rows.append(dict(truth=truth, cls=TRUTH_CLASS[truth], n=n, snr=snr, rep=rep, tier=T, size=len(names), method=m, n_tested=len(nm_list), selected=sel, rae=r, repr=TIER_REPR[(truth, T)]))
    return rows

sc_cache = RESULTS_DIR / f"scaling_{RUN_MODE}.csv"
if sc_cache.exists(): Y = pd.read_csv(sc_cache, keep_default_na=False, na_values=[""]); print("loaded", sc_cache)
else:
    t0 = time.time(); jobs = [(tr, n, s, r) for tr in TRUTH_FN for n in SC["n"] for s in SC["snr"] for r in range(SC["reps"])]
    Y = pd.DataFrame([r for rows in Parallel(n_jobs=N_JOBS)(delayed(run_scale)(*j) for j in jobs) for r in rows]); Y.to_csv(sc_cache, index=False)
    print(f"{len(jobs)} datasets in {(time.time() - t0) / 60:.1f} min (seed {SC_SEED})")
Y["abstain"] = Y["selected"].isna()
Y["outcome"] = np.where(Y["abstain"], np.where(Y["repr"], "lost_power", "justified_abstention"), np.where(Y["rae"] <= CFG.rae_tol, "adequate_return", "false_simplification"))
Y["lp"] = Y["outcome"].eq("lost_power"); Y["fs"] = Y["outcome"].eq("false_simplification"); Y["ok"] = Y["outcome"].eq("adequate_return")
Y["far_event"] = ~Y["abstain"] & Y["truth"].isin(["constant", "linear"]) & ~Y["selected"].isin(["const", "linear", "FP1(1)"])
sz = Y.groupby("tier")["size"].first()
tab_sc = Y[Y["cls"] != "far"].groupby(["tier", "method"]).agg(lost_power=("lp", "mean"), adequate=("ok", "mean"), tested=("n_tested", "mean")).unstack("method")
fs_sc = Y.groupby(["tier", "method"])["fs"].mean().unstack("method"); far_sc = Y[Y["truth"].isin(["constant", "linear"])].groupby(["tier", "method"])["far_event"].mean().unstack("method")
print("Exact + near truths (library size in the index):"); print(tab_sc.round(3).set_index(sz.reindex(tab_sc.index).values).to_string())
print("\nFalse simplification (all truths):"); print(fs_sc.round(4).set_index(sz.reindex(fs_sc.index).values).to_string())
print("\nFalse acceptance on constant/linear:"); print(far_sc.round(4).set_index(sz.reindex(far_sc.index).values).to_string())
print("\nLost power at the largest tier, by n:"); print(Y[(Y["tier"] == 4) & (Y["cls"] != "far")].pivot_table(index="method", columns="n", values="lp", aggfunc="mean").round(3).to_string())

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8)); sizes = sz.values
for m, col in (("A", ACC), ("B", WIN)):
    axes[0].plot(sizes, tab_sc["lost_power"][m].values, "o-", color=col, label=("A: probe-guided" if m == "A" else "B: blind"), lw=2)
    axes[1].plot(sizes, tab_sc["tested"][m].values, "o-", color=col, lw=2); axes[2].plot(sizes, fs_sc[m].values, "o-", color=col, lw=2)
axes[0].set_title("Lost power (exact + near)"); axes[1].set_title("Candidates tested"); axes[2].set_title("False simplification (all truths)")
for ax in axes: ax.set_xlabel("library size"); ax.set_xscale("log")
axes[0].legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "fig08_library_scaling.png"); plt.show()

# %% [markdown]
# **Computation time** (micro-benchmark, `saturating`, $n=300$, same machine): probe + guided-set evaluation against blind evaluation of the whole tier. Candidate fits are cheap here (least squares); the benchmark is a lower bound on the saving when candidate fitting is expensive.

# %%
def time_tiers(reps=4, n=300):
    rows = []
    for r in range(reps):
        rng = dataset_rng(55, r, seed=SC_SEED); x, y, _ = make_dataset("saturating", n, 8, rng); lo, hi = x.min(), x.max(); t = (x - lo) / (hi - lo)
        t0 = time.time(); probe = shape_probe(x, y, SC_CFG, np.random.default_rng(r)); guided = propose(characterize(probe, SC_CFG)); t_probe = time.time() - t0
        for T, names in TIER_NAMES.items():
            t0 = time.time(); evaluate_candidates(t, y, [POOL_BY_NAME[a] for a in names], SC_CFG, np.random.default_rng(r)); tb = time.time() - t0
            g = [POOL_BY_NAME[a] for a in names if POOL_TAG[a] in guided]; t0 = time.time(); evaluate_candidates(t, y, g, SC_CFG, np.random.default_rng(r)); ta = time.time() - t0 + t_probe
            rows.append(dict(tier=T, size=len(names), blind_s=tb, guided_s=ta))
    return pd.DataFrame(rows).groupby(["tier", "size"]).mean().round(2)
print(time_tiers().to_string())

# %%
def hypotheses():
    lp = tab_sc["lost_power"]; ts = tab_sc["tested"]; T1, T4 = lp.index.min(), lp.index.max()
    dB, dA = lp.loc[T4, "B"] - lp.loc[T1, "B"], lp.loc[T4, "A"] - lp.loc[T1, "A"]
    rows = [("H1 blind search loses power as the library grows", f"B: {lp.loc[T1,'B']:.1%} → {lp.loc[T4,'B']:.1%} (Δ {dB*100:+.1f} pts)", "Δ ≥ +5 pts", dB >= 0.05),
            ("H2 guidance mitigates it", f"ΔA {dA*100:+.1f} pts vs ΔB {dB*100:+.1f} pts", "ΔB − ΔA ≥ 3 pts", dB - dA >= 0.03),
            ("H3 false simplification ≤ 2 % at every tier", f"max {fs_sc.values.max():.1%}", "≤ 2 %", fs_sc.values.max() <= 0.02),
            ("H4 guidance halves the number of tests at T4", f"A {ts.loc[T4,'A']:.0f} vs B {ts.loc[T4,'B']:.0f} ({ts.loc[T4,'A']/ts.loc[T4,'B']:.0%})", "≤ 50 %", ts.loc[T4, "A"] <= 0.5 * ts.loc[T4, "B"])]
    return pd.DataFrame(rows, columns=["hypothesis", "observed", "pre-specified", "supported"])
HY = hypotheses(); print(HY.to_string(index=False))
from IPython.display import Markdown, display
display(Markdown(f"**{int(HY['supported'].sum())} of {len(HY)} pre-specified hypotheses supported.** A hypothesis that is not supported is reported as such and is not reinterpreted."))
