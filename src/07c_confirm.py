# %% [markdown]
# ### 8.12 Confirmation of a pre-specified, signal-scale tolerance (seed 16180)
#
# §8.10 suggested that a tolerance on the **signal** scale removes most of the lost power. That result was exploratory (the variant was designed after the validation results, and its tolerance equals the scoring tolerance). This section turns it into a **confirmatory test** on a fourth, untouched seed.
#
# **Rationale for the rule.** The non-inferiority margin answers: *how much worse than the flexible fit may a simple form be before we call it inadequate?* A margin proportional to the **noise** ($\delta \propto L_{\text{flex}} \approx \sigma^2$) tolerates a bias that is large relative to the signal when noise is high, and is stricter than necessary when the noise is low and the margin becomes tiny. A margin proportional to the **explained variance**,
# $$\delta = c\,\widehat{V}_f,\qquad \widehat V_f = \max(\mathrm{Var}(y) - L_{\text{flex}},\,0),$$
# bounds the approximation error of the accepted form to a fixed fraction $c$ of what the data can explain, whatever the noise level. It is the quantity a reader interprets ("the form keeps at least $1-c$ of the explained variance").
#
# **Pre-specification (written before the run).**
# * Primary rule: `A_sig05`, i.e. $c = 0.05$, BH at $\alpha = 0.05$, shape-guided set. No other $c$ is considered. Comparators get the *same* tolerance so that the comparison is fair: `B_sig05` (full library, no probe) and `G_sig05` (FP library, no probe); the frozen `A_BH`, `FSP` and the flexible curve are also reported.
# * Grid, replicates and truths: as in §8.1 (3 sample sizes × 3 SNR × 19 truths × 20 replicates).
# * **Success criteria**, over all truths: (1) lost power ≤ 20 % on exact + near truths; (2) false simplification ≤ 2 % over all truths and exactly 0 on the far truths; (3) false-acceptance rate on `constant`/`linear` ≤ 5 %; (4) the false-simplification rate of `A_sig05` is not larger than that of `B_sig05` and `G_sig05`.
# * **Scoring-tolerance robustness (reported, not tuned):** the same decisions are re-scored with tolerances of 2 %, 5 % and 10 % of $\mathrm{Var}(f)$, which removes the "test and scorer ask the same question" objection.
# * Also reported: a **regret** measure that does not depend on any tolerance, the out-of-sample MSE of the returned form relative to the flexible fit, $\dfrac{1 + \mathrm{SNR}\cdot \mathrm{RAE}_g}{1 + \mathrm{SNR}\cdot \mathrm{RAE}_{\text{flex}}}$ (non-constant truths; $\mathrm{SNR}\cdot\mathrm{RAE} = (\mathrm{MSE}_g - \sigma^2)/\sigma^2$).

# %%
CONF_SEED = 16180
CONF = EXT_GRIDS[RUN_MODE]; CONF_CFG = Config(seed=CONF_SEED, n_boot=GRID["n_boot"])

def run_conf(truth, n, snr, rep, cfg=CONF_CFG):
    ti = list(TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    rng = dataset_rng(*key, seed=cfg.seed); prng = dataset_rng(*key, 999, seed=cfg.seed); x, y, sigma = make_dataset(truth, n, snr, rng)
    probe = shape_probe(x, y, cfg, prng); guided = propose(characterize(probe, cfg)); lo, hi = probe["lo"], probe["hi"]; t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, LIB + FP_LIB, cfg, prng); J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    xg = np.linspace(0, 10, 400); f = true_curve(truth, xg); den = f.var() if truth != "constant" else sigma ** 2
    rae = lambda pred: float(np.mean((pred(xg) - f) ** 2) / den); rae_cache = {}
    def rae_sel(s):
        if s is None: return np.nan
        if s not in rae_cache: rae_cache[s] = rae(fit_selected(s, x, y, lo, hi))
        return rae_cache[s]
    flex = PSplineBasis(0.0, 1.0, n_basis_for(n, cfg)).fit(t, y); rflex = rae(lambda xn: flex.predict((xn - lo) / (hi - lo)))
    base = dict(truth=truth, cls=TRUTH_CLASS[truth], n=n, snr=snr, rep=rep, rae_flex=rflex); rows = []
    def sig_pick(names): 
        sub = tab[tab["name"].isin(names)]; p = stats.t.cdf((sub["diff"].values - 0.05 * vf) / sub["se"].values, J - 1); return pick_k(sub, bh_adjust(p), cfg.alpha)
    def bh_pick(names):
        sub = tab[tab["name"].isin(names)]; return pick_k(sub, bh_adjust(sub["p"].values), cfg.alpha)
    for m, sel in (("A_sig05", sig_pick(guided)), ("B_sig05", sig_pick(FULL_NAMES)), ("G_sig05", sig_pick(FP_NAMES)), ("A_BH", bh_pick(guided))):
        rows.append({**base, "method": m, "selected": sel, "rae": rae_sel(sel)})
    s, pred = fsp(x, y, lo, hi); rows.append({**base, "method": "FSP", "selected": s, "rae": rae(pred)})
    return rows

conf_cache = RESULTS_DIR / f"confirm_{RUN_MODE}.csv"
if conf_cache.exists(): C = pd.read_csv(conf_cache, keep_default_na=False, na_values=[""]); print("loaded", conf_cache)
else:
    t0 = time.time(); jobs = [(tr, n, s, r) for tr in TRUTH_FN for n in CONF["n"] for s in CONF["snr"] for r in range(CONF["reps"])]
    C = pd.DataFrame([r for rows in Parallel(n_jobs=N_JOBS)(delayed(run_conf)(*j) for j in jobs) for r in rows]); C.to_csv(conf_cache, index=False)
    print(f"{len(jobs)} datasets in {(time.time() - t0) / 60:.1f} min (seed {CONF_SEED})")

C["abstain"] = C["selected"].isna(); C["method_lib"] = C["method"].map({"A_sig05": "LIB", "B_sig05": "LIB", "A_BH": "LIB", "G_sig05": "FP", "FSP": "FP"})
C["repr"] = [bool(ORACLE.loc[t, "representable_" + l]) for t, l in zip(C["truth"], C["method_lib"])]
def conf_outcome(tol):
    return np.where(C["abstain"], np.where(C["repr"], "lost_power", "justified_abstention"), np.where(C["rae"] <= tol, "adequate_return", "false_simplification"))
C["outcome"] = conf_outcome(CFG.rae_tol)
CM = ["A_sig05", "B_sig05", "G_sig05", "A_BH", "FSP"]
co = C.groupby(["cls", "method"])["outcome"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=OUTS, fill_value=0)
print("Outcome shares (scoring tolerance 5 %), seed 16180:"); print(co.reindex(pd.MultiIndex.from_product([["exact", "near", "far"], CM])).round(3).to_string())

# %%
C["far_event"] = ~C["abstain"] & C["truth"].isin(["constant", "linear"]) & ~C["selected"].isin(["const", "linear", "FP1(1)"])
rob = {f"false simpl. @ {int(t*100)}%": (pd.Series(conf_outcome(t)).eq("false_simplification").groupby(C["method"].values).mean()) for t in (0.02, 0.05, 0.10)}
rob = pd.DataFrame(rob).reindex(CM); rob["lost power @ 5%"] = C.assign(lp=C["outcome"].eq("lost_power")).groupby("method")["lp"].mean().reindex(CM)
rob["FAR linear"] = C[C["truth"].isin(["constant", "linear"])].groupby("method")["far_event"].mean().reindex(CM)
print("Robustness to the scoring tolerance (pooled over all truths):"); print(rob.round(3).to_string())
ns = C[C["truth"] != "constant"].copy(); ns["regret"] = (1 + ns["snr"] * ns["rae"]) / (1 + ns["snr"] * ns["rae_flex"])
reg = ns[~ns["abstain"] | ns["method"].eq("FSP")].groupby("method")["regret"].agg(["median", "mean"]).reindex(CM); print("\nOut-of-sample MSE of the returned form relative to the flexible fit (returned forms only; 1 = as good as flexible):"); print(reg.round(3).to_string())
print("\nLost power by n (exact+near truths):"); print(C[C["cls"] != "far"].assign(lp=lambda d: d["outcome"].eq("lost_power")).pivot_table(index="method", columns="n", values="lp", aggfunc="mean").reindex(CM).round(2).to_string())

# %%
def criteria():
    a = C[C["method"] == "A_sig05"]; b = C[C["method"] == "B_sig05"]; g = C[C["method"] == "G_sig05"]
    lp = a[a["cls"] != "far"]["outcome"].eq("lost_power").mean(); fs = a["outcome"].eq("false_simplification").mean(); fs_far = a[a["cls"] == "far"]["outcome"].eq("false_simplification").mean()
    far = a[a["truth"].isin(["constant", "linear"])]["far_event"].mean(); fsb, fsg = b["outcome"].eq("false_simplification").mean(), g["outcome"].eq("false_simplification").mean()
    rows = [("(1) lost power, exact + near", f"{lp:.1%}", "≤ 20 %", lp <= 0.20), ("(2a) false simplification, all truths", f"{fs:.1%}", "≤ 2 %", fs <= 0.02),
            ("(2b) false simplification, far truths", f"{fs_far:.1%}", "= 0", fs_far == 0), ("(3) false acceptance on constant/linear", f"{far:.1%}", "≤ 5 %", far <= 0.05),
            ("(4) false simpl. not larger than B_sig05 / G_sig05", f"A {fs:.1%} vs B {fsb:.1%}, G {fsg:.1%}", "A ≤ both", fs <= min(fsb, fsg) + 1e-12)]
    return pd.DataFrame(rows, columns=["criterion", "observed", "pre-specified", "met"])
CR = criteria(); print(CR.to_string(index=False))
from IPython.display import Markdown, display
display(Markdown("**Pre-specified criteria: " + f"{int(CR['met'].sum())} of {len(CR)} met.** " + "Unmet criteria, if any, are listed in the table above and are not re-interpreted."))
