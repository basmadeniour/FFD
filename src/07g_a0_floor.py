# %% [markdown]
# ### 8.15 A0: repairing the tolerance at the null (margin floor)
#
# **The defect.** §8.14 showed that the signal-scale tolerance $\delta = c\,\widehat V_f$ collapses when the true signal is zero: on `constant` truths $\widehat V_f \approx 0$, the margin is ≈ 0 and the method abstains in about three runs out of four. A rule that cannot certify "there is no relationship" is not usable.
#
# **The repair.** Add a floor proportional to the noise level,
# $$\delta = c\,\widehat V_f + c_0\,L_{\text{flex}},\qquad c = 0.05\ \text{(fixed)},\quad c_0 \in \{0.005, 0.01, 0.02, 0.05\},$$
# so that when there is no signal the margin is a fraction $c_0$ of the irreducible error, and when there is signal the signal-scale term dominates. ($c_0 = 0.05$ with $c = 0$ is the original noise-scale rule of §8.1.)
#
# **Two-stage protocol, fixed before either stage was run.**
#
# *Stage D (development, seed 2026, 10 replicates per cell).* The rule below picks $c_0$ automatically, there is no manual choice: the **smallest** $c_0$ on the grid that satisfies all four development criteria.
#
# | # | Development criterion (method A, shape-guided, BH at 0.05) |
# |---|---|
# | D1 | lost power on `constant` ≤ 20 % |
# | D2 | false simplification, all truths ≤ 2 % |
# | D3 | false acceptance on `constant`/`linear` ≤ 5 % |
# | D4 | lost power on exact + near truths ≤ 12 % |
#
# If no $c_0$ satisfies all four, the repair is declared **no-go** and stage C is not run.
#
# *Stage C (confirmation, seed 11235, 20 replicates per cell, untouched).* Only the selected $c_0$ is run, next to the two reference rules (`noise_scale`: $c=0, c_0=0.05$; `signal_only`: $c=0.05, c_0=0$). Pre-specified criteria:
#
# | # | Confirmation criterion |
# |---|---|
# | C1 | lost power on `constant` ≤ 20 % |
# | C2 | false simplification ≤ 2 % over all truths, and 0 on the far truths |
# | C3 | false acceptance on `constant`/`linear` ≤ 5 % |
# | C4 | lost power on exact + near truths ≤ 15 % |
# | C5 | false simplification at a **2 %** scoring tolerance is not more than 5 points above that of `noise_scale` (robustness to a stricter standard) |
#
# Everything is reported with Wilson 95 % intervals for the pooled proportions. Failed criteria are reported as failed.

# %%
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return (c - h, c + h)

A0_GRID = [0.005, 0.01, 0.02, 0.05]
A0_DEV = dict(smoke=dict(n=[300], snr=[8], reps=2), demo=dict(n=[300, 1000], snr=[4, 16], reps=4), full=dict(n=[100, 300, 1000], snr=[2, 8, 32], reps=10))[RUN_MODE]
A0_CONF = dict(smoke=dict(n=[300], snr=[8], reps=2), demo=dict(n=[300, 1000], snr=[4, 16], reps=4), full=dict(n=[100, 300, 1000], snr=[2, 8, 32], reps=20))[RUN_MODE]
A0_SEEDS = dict(dev=2026, conf=11235)

def run_a0(truth, n, snr, rep, seed, variants, nb):
    cfg = Config(seed=seed, n_boot=nb); ti = list(TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    rng = dataset_rng(*key, seed=seed); prng = dataset_rng(*key, 999, seed=seed); x, y, sigma = make_dataset(truth, n, snr, rng)
    probe = shape_probe(x, y, cfg, prng); guided = propose(characterize(probe, cfg)); lo, hi = probe["lo"], probe["hi"]; t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, LIB, cfg, prng).set_index("name", drop=False); J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    sub = tab.loc[[a for a in tab.index if a in guided]]; xg = np.linspace(0, 10, 400); f = true_curve(truth, xg); den = f.var() if truth != "constant" else sigma ** 2; rows = []
    for name, (c, c0) in variants.items():
        p = stats.t.cdf((sub["diff"].values - (c * vf + c0 * fl)) / sub["se"].values, J - 1); sel = pick_k(sub.assign(p=p), bh_adjust(p), cfg.alpha)
        r = np.nan if sel is None else float(np.mean((fit_selected(sel, x, y, lo, hi)(xg) - f) ** 2) / den)
        rows.append(dict(truth=truth, cls=TRUTH_CLASS[truth], n=n, snr=snr, rep=rep, rule=name, selected=sel, rae=r))
    return rows

def run_a0_grid(grid, seed, variants, nb=GRID["n_boot"]):
    jobs = [(tr, n, s, r) for tr in TRUTH_FN for n in grid["n"] for s in grid["snr"] for r in range(grid["reps"])]
    return pd.DataFrame([r for rows in Parallel(n_jobs=N_JOBS)(delayed(run_a0)(*j, seed, variants, nb) for j in jobs) for r in rows]), len(jobs)

def score_a0(D, tol=CFG.rae_tol):
    D = D.copy(); D["abstain"] = D["selected"].isna(); D["repr"] = [bool(ORACLE.loc[t, "representable_LIB"]) for t in D["truth"]]
    D["outcome"] = np.where(D["abstain"], np.where(D["repr"], "lost_power", "justified_abstention"), np.where(D["rae"] <= tol, "adequate_return", "false_simplification"))
    D["lp"] = D["outcome"].eq("lost_power"); D["fs"] = D["outcome"].eq("false_simplification"); D["far_event"] = ~D["abstain"] & ~D["selected"].isin(["const", "linear"]); return D

def a0_metrics(D):
    g = lambda m, d: dict(k=int(m.sum()), n=len(d))
    out = {}
    for rule, d in D.groupby("rule", sort=False):
        c = d[d["truth"] == "constant"]; cl = d[d["truth"].isin(["constant", "linear"])]; en = d[d["cls"] != "far"]; far = d[d["cls"] == "far"]
        out[rule] = dict(constant_lost=c["lp"].mean(), fs_all=d["fs"].mean(), fs_far=far["fs"].mean(), far_linear=cl["far_event"].mean(), lost_exact_near=en["lp"].mean(),
                         fs_all_ci=wilson(int(d["fs"].sum()), len(d)), lost_ci=wilson(int(en["lp"].sum()), len(en)))
    return pd.DataFrame(out).T

# ---- Stage D
dev_variants = {f"floor c0={c0}": (0.05, c0) for c0 in A0_GRID}; dev_variants["noise_scale"] = (0.0, 0.05); dev_variants["signal_only"] = (0.05, 0.0)
dev_cache = RESULTS_DIR / f"a0_dev_{RUN_MODE}.csv"
if dev_cache.exists(): DEV = pd.read_csv(dev_cache, keep_default_na=False, na_values=[""]); print("loaded", dev_cache)
else:
    t0 = time.time(); DEV, nd = run_a0_grid(A0_DEV, A0_SEEDS["dev"], dev_variants); DEV.to_csv(dev_cache, index=False); print(f"stage D: {nd} datasets in {(time.time() - t0) / 60:.1f} min (seed {A0_SEEDS['dev']})")
DEVS = score_a0(DEV); DM = a0_metrics(DEVS); print("Stage D (development) metrics:"); print(DM[["constant_lost", "fs_all", "fs_far", "far_linear", "lost_exact_near"]].astype(float).round(3).to_string())
chosen = None
for c0 in A0_GRID:
    m = DM.loc[f"floor c0={c0}"]
    if m["constant_lost"] <= 0.20 and m["fs_all"] <= 0.02 and m["far_linear"] <= 0.05 and m["lost_exact_near"] <= 0.12: chosen = c0; break
print(f"\nSelected by the pre-specified rule: c0 = {chosen}" if chosen is not None else "\nNo c0 satisfies D1–D4: the repair is NO-GO and stage C is not run.")

# %%
# ---- Stage C
if chosen is not None:
    conf_variants = {f"floor c0={chosen}": (0.05, chosen), "noise_scale": (0.0, 0.05), "signal_only": (0.05, 0.0)}
    conf_cache = RESULTS_DIR / f"a0_conf_{RUN_MODE}.csv"
    if conf_cache.exists(): CONF_D = pd.read_csv(conf_cache, keep_default_na=False, na_values=[""]); print("loaded", conf_cache)
    else:
        t0 = time.time(); CONF_D, nc = run_a0_grid(A0_CONF, A0_SEEDS["conf"], conf_variants); CONF_D.to_csv(conf_cache, index=False); print(f"stage C: {nc} datasets in {(time.time() - t0) / 60:.1f} min (seed {A0_SEEDS['conf']})")
    CS = score_a0(CONF_D); CMt = a0_metrics(CS); cs2 = score_a0(CONF_D, tol=0.02)
    print("Stage C (confirmation, seed 11235), pooled proportions:"); print(CMt[["constant_lost", "fs_all", "fs_far", "far_linear", "lost_exact_near"]].astype(float).round(3).to_string())
    print("\n95 % Wilson intervals: false simplification (all truths) and lost power (exact+near)"); print(CMt[["fs_all_ci", "lost_ci"]].map(lambda t: f"[{t[0]:.3f}, {t[1]:.3f}]").to_string())
    sel_rule = f"floor c0={chosen}"; fs2 = cs2.groupby("rule")["fs"].mean()
    print("\nFalse simplification under a stricter scoring tolerance (2 % of Var f):"); print(fs2.round(3).to_string())
    print("\nOutcome shares by class for the selected rule:"); print(CS[CS["rule"] == sel_rule].groupby("cls")["outcome"].value_counts(normalize=True).unstack(fill_value=0).round(3).to_string())
    print("\nLost power by n (exact+near), selected rule:"); print(CS[(CS["rule"] == sel_rule) & (CS["cls"] != "far")].pivot_table(index="rule", columns="n", values="lp", aggfunc="mean").round(3).to_string())
    m = CMt.loc[sel_rule]
    rows = [("C1 lost power on constant", f"{m['constant_lost']:.1%}", "≤ 20 %", m["constant_lost"] <= 0.20),
            ("C2a false simplification, all truths", f"{m['fs_all']:.1%}", "≤ 2 %", m["fs_all"] <= 0.02), ("C2b false simplification, far truths", f"{m['fs_far']:.1%}", "= 0", m["fs_far"] == 0),
            ("C3 false acceptance on constant/linear", f"{m['far_linear']:.1%}", "≤ 5 %", m["far_linear"] <= 0.05), ("C4 lost power, exact + near", f"{m['lost_exact_near']:.1%}", "≤ 15 %", m["lost_exact_near"] <= 0.15),
            ("C5 false simpl. at 2 % scoring vs noise_scale", f"{fs2[sel_rule]:.1%} vs {fs2['noise_scale']:.1%}", "≤ +5 pts", fs2[sel_rule] - fs2["noise_scale"] <= 0.05)]
    A0C = pd.DataFrame(rows, columns=["criterion", "observed", "pre-specified", "met"]); print("\n" + A0C.to_string(index=False))
    from IPython.display import Markdown, display
    display(Markdown(f"**A0 confirmation: {int(A0C['met'].sum())} of {len(A0C)} pre-specified criteria met** (selected rule: $c = 0.05$, $c_0 = {chosen}$, seed 11235)."))
