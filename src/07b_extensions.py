# %% [markdown]
# ### 8.10 Robustness extensions (designed after the validation run)
#
# A critical read of the pilot raised four concerns that the validation of §8.1–8.9 does not answer by itself. This section tests them. **Disclosure:** these extensions were designed *after* the validation results of §8.3 were seen, so they are
# exploratory in design; to keep them honest they run on a **third, untouched seed (27182)**, every variant listed below is reported (none is dropped), and none changes the frozen configuration used in §8.1–8.9. A first quick look at a preliminary seed (31415, 10 replicates) preceded this section; its qualitative findings (split-sample costs power, BY is more conservative, Holm ≈ BH) are re-tested here.
#
# | Variant | Concern it addresses | What changes relative to method A |
# |---|---|---|
# | `A_BH` | reference | nothing (re-run on the new seed) |
# | `A_BY`, `A_Holm` | dependence between the tests (BH validity); family-wise alternative | multiplicity adjustment |
# | `A_split` | **selection circularity**: the probe sees the data that later validate the candidates | probe on a random half, acceptance (CV, flexible reference) on the other half only |
# | `A_simul` | **pointwise bands** used for decisions over a whole grid | sup-$t$ **simultaneous** bootstrap bands for $f'$ and $f''$ in the shape step |
# | `A_sig05`, `A_sig10` | **tolerance mismatch** (§8.4): $\delta$ scales with the noise, the scoring tolerance with the signal | $\delta = c \cdot \widehat{\mathrm{Var}}(f)$, $\widehat{\mathrm{Var}}(f) = \max(\mathrm{Var}(y) - L_{\text{flex}}, 0)$, $c \in \{0.05, 0.10\}$ |
# | `A_simul_sig05` | both of the above together | |
#
# **Simultaneous band.** For each derivative, with bootstrap draws $d^{*(b)}(g)$ on the grid, $z_b = \max_g |d^{*(b)}(g) - \bar d^*(g)| / s(g)$ and the band is $\hat d(g) \pm q_{0.95}(z)\, s(g)$, where $s$ is the bootstrap standard deviation. The sup-$t$ band covers the *whole curve* with probability ≈ 95 %, whereas pointwise bands cover each point separately.

# %%
EXT_SEED = 27182
EXT_GRIDS = {"smoke": dict(n=[300], snr=[8], reps=2), "demo": dict(n=[150, 600], snr=[4, 16], reps=5), "full": dict(n=[100, 300, 1000], snr=[2, 8, 32], reps=20)}
EXT = EXT_GRIDS[RUN_MODE]; EXT_CFG = Config(seed=EXT_SEED, n_boot=GRID["n_boot"])

def shape_probe_simul(x, y, cfg, rng):
    """Same probe as shape_probe, but the bands of f' and f'' are sup-t simultaneous bands."""
    rng = rng or np.random.default_rng(cfg.seed)
    lo, hi = float(np.min(x)), float(np.max(x)); t = (x - lo) / (hi - lo); n = len(t)
    basis = PSplineBasis(0.0, 1.0, n_basis_for(n, cfg)); g = np.linspace(0, 1, cfg.grid_size); base = basis.fit(t, y)
    F, D1, D2 = [np.empty((cfg.n_boot, cfg.grid_size)) for _ in range(3)]
    for b in range(cfg.n_boot):
        idx = rng.integers(0, n, n); m = basis.fit(t[idx], y[idx]); F[b], D1[b], D2[b] = m.predict(g), m.predict(g, 1), m.predict(g, 2)
    out = dict(grid=g, lo=lo, hi=hi, fit=base, edf=base.edf, lam=base.lam, f=base.predict(g), d1=base.predict(g, 1), d2=base.predict(g, 2))
    qlo, qhi = (1 - cfg.band_level) / 2, 1 - (1 - cfg.band_level) / 2
    out["f_lo"], out["f_hi"] = np.quantile(F, [qlo, qhi], axis=0)
    for key, M in (("d1", D1), ("d2", D2)):
        sd = np.maximum(M.std(0, ddof=1), 1e-12); z = np.max(np.abs(M - M.mean(0)) / sd, axis=1); c = np.quantile(z, cfg.band_level)
        out[key + "_lo"], out[key + "_hi"] = out[key] - c * sd, out[key] + c * sd
    return out

def holm_adjust(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.maximum.accumulate((m - np.arange(m)) * p[o]); out = np.empty(m); out[o] = np.minimum(adj, 1.0); return out
def by_adjust(p):
    m = len(p); return np.minimum(bh_adjust(p) * np.sum(1.0 / np.arange(1, m + 1)), 1.0)
def pick_k(sub, padj, alpha):
    acc = sub[padj <= alpha]
    return None if not len(acc) else acc.sort_values(["k", "rank", "cv_loss"]).iloc[0]["name"]
TRUE_TURN = {"constant": 0, "linear": 0, "quadratic": 1, "log": 0, "saturating": 0, "threshold": 0, "piecewise": 0, "bump": 1}

def run_ext(truth, n, snr, rep, cfg=EXT_CFG):
    ti = list(TRUTH_FN).index(truth); key = (ti, n, int(snr * 10), rep)
    rng = dataset_rng(*key, seed=cfg.seed); prng = dataset_rng(*key, 999, seed=cfg.seed); x, y, sigma = make_dataset(truth, n, snr, rng); rows = []
    def rae(sel):
        if sel is None: return np.nan
        xg = np.linspace(0, 10, 400); f = true_curve(truth, xg); den = f.var() if truth != "constant" else sigma ** 2
        return float(np.mean((fit_selected(sel, x, y, x.min(), x.max())(xg) - f) ** 2) / den)
    def add(m, sel, shape=None):
        rows.append(dict(truth=truth, cls=TRUTH_CLASS[truth], n=n, snr=snr, rep=rep, method=m, selected=sel, rae=rae(sel),
                         n_turn=(shape["n_turn"] if shape else np.nan), covers=np.nan))
    probe = shape_probe(x, y, cfg, np.random.default_rng(prng.integers(1 << 31))); sh = characterize(probe, cfg); guided = propose(sh)
    lo, hi = probe["lo"], probe["hi"]; t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, LIB, cfg, np.random.default_rng(prng.integers(1 << 31))); sub = tab[tab["name"].isin(guided)]; J = tab.attrs["J"]; fl = tab.attrs["flex_loss"]
    for m, f in (("A_BH", bh_adjust), ("A_BY", by_adjust), ("A_Holm", holm_adjust)): add(m, pick_k(sub, f(sub["p"].values), cfg.alpha), sh)
    sig2 = max(float(np.var(y)) - fl, 0.0)
    for m, c in (("A_sig05", 0.05), ("A_sig10", 0.10)):
        p = stats.t.cdf((sub["diff"].values - c * sig2) / sub["se"].values, J - 1); add(m, pick_k(sub, bh_adjust(p), cfg.alpha), sh)
    # simultaneous bands (same data, same CV table: only the guided subset can differ)
    ps = shape_probe_simul(x, y, cfg, np.random.default_rng(prng.integers(1 << 31))); shs = characterize(ps, cfg); gs = propose(shs); subs = tab[tab["name"].isin(gs)]
    add("A_simul", pick_k(subs, bh_adjust(subs["p"].values), cfg.alpha), shs)
    p = stats.t.cdf((subs["diff"].values - 0.05 * sig2) / subs["se"].values, J - 1); add("A_simul_sig05", pick_k(subs, bh_adjust(p), cfg.alpha), shs)
    fam = TRUTH_FAMILY.get(truth); grp = GROUPS.get(fam, set())
    for r in rows: r["covers"] = bool(grp & (gs if r["method"].startswith("A_simul") else guided)) if fam else np.nan
    # split-sample
    perm = prng.permutation(n); h1, h2 = perm[:n // 2], perm[n // 2:]
    p1 = shape_probe(x[h1], y[h1], cfg, prng); sh1 = characterize(p1, cfg); g1 = propose(sh1); t2 = (x[h2] - x[h2].min()) / (x[h2].max() - x[h2].min())
    tab2 = evaluate_candidates(t2, y[h2], LIB, cfg, prng); sub2 = tab2[tab2["name"].isin(g1)]; add("A_split", pick_k(sub2, bh_adjust(sub2["p"].values), cfg.alpha), sh1)
    return rows

ext_cache = RESULTS_DIR / f"ext_{RUN_MODE}.csv"
if ext_cache.exists(): X = pd.read_csv(ext_cache, keep_default_na=False, na_values=[""]); print("loaded", ext_cache)
else:
    t0 = time.time(); jobs = [(tr, n, s, r) for tr in TRUTH_FN for n in EXT["n"] for s in EXT["snr"] for r in range(EXT["reps"])]
    X = pd.DataFrame([r for rows in Parallel(n_jobs=N_JOBS)(delayed(run_ext)(*j) for j in jobs) for r in rows]); X.to_csv(ext_cache, index=False)
    print(f"{len(jobs)} datasets x {X['method'].nunique()} variants in {(time.time() - t0) / 60:.1f} min  (seed {EXT_SEED})")
X["abstain"] = X["selected"].isna()
X["outcome"] = np.where(X["abstain"], np.where([bool(ORACLE.loc[t, "representable_LIB"]) for t in X["truth"]], "lost_power", "justified_abstention"),
                        np.where(X["rae"] <= CFG.rae_tol, "adequate_return", "false_simplification"))
XM = ["A_BH", "A_BY", "A_Holm", "A_split", "A_simul", "A_sig05", "A_sig10", "A_simul_sig05"]
xo = X.groupby(["cls", "method"])["outcome"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=OUTS, fill_value=0)
print("Outcome shares by truth class and variant (seed 27182):"); print(xo.reindex(pd.MultiIndex.from_product([["exact", "near", "far"], XM])).round(3).to_string())

# %% [markdown]
# **What to look for.** Method `A_BH` is the reference. A variant is useful only if it lowers *lost power* without raising *false simplification*, or lowers false simplification without a large loss of power.

# %%
X["fs"] = X["outcome"].eq("false_simplification"); X["lp"] = X["outcome"].eq("lost_power"); X["ok"] = X["outcome"].eq("adequate_return")
X["far_event"] = ~X["abstain"] & X["truth"].isin(["constant", "linear"]) & ~X["selected"].isin(["const", "linear"])
summ = X.groupby("method").apply(lambda d: pd.Series(dict(adequate=d["ok"].mean(), false_simpl=d["fs"].mean(), lost_power=d["lp"].mean(),
        FAR_linear=d[d["truth"].isin(["constant", "linear"])]["far_event"].mean(), coverage=d[d["cls"] == "exact"]["covers"].astype(float).mean()))).reindex(XM)
print("Pooled over all truths:"); print(summ.round(3).to_string())
print("\nLost power by sample size:"); print(X.pivot_table(index="method", columns="n", values="lp", aggfunc="mean").reindex(XM).round(2).to_string())
print("\nFalse simplification by SNR (the tolerance question):"); print(X.pivot_table(index="method", columns="snr", values="fs", aggfunc="mean").reindex(XM).round(3).to_string())
print("\nFalse simplification, near+far truths only:"); print(X[X["cls"] != "exact"].groupby("method")["fs"].mean().reindex(XM).round(3).to_string())

# %% [markdown]
# #### Shape step: false turning points, pointwise vs simultaneous bands
# For truths whose number of turning points is known, the table gives the share of runs in which the detected number of turning points was wrong (`n_turn != truth`) and, among those, the share of **spurious** turning points (detected more than true).

# %%
Z = X[X["truth"].isin(TRUE_TURN) & X["method"].isin(["A_BH", "A_simul"])].copy(); Z["true_turn"] = Z["truth"].map(TRUE_TURN)
Z["wrong"] = Z["n_turn"] != Z["true_turn"]; Z["spurious"] = Z["n_turn"] > Z["true_turn"]; Z["missed"] = Z["n_turn"] < Z["true_turn"]
Z["band"] = Z["method"].map({"A_BH": "pointwise", "A_simul": "simultaneous"})
print(Z.groupby(["truth", "band"])[["wrong", "spurious", "missed"]].mean().unstack("band").round(2).to_string())
print("\nPooled:"); print(Z.groupby("band")[["wrong", "spurious", "missed"]].mean().round(3).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8)); cols = {"adequate_return": ACC, "false_simplification": "#B3261E", "justified_abstention": REF, "lost_power": WIN}
xo.groupby(level="method").mean().reindex(XM)[OUTS].plot.bar(stacked=True, ax=axes[0], color=[cols[o] for o in OUTS], width=.75, legend=False)
axes[0].set_title("Outcomes by variant (unweighted mean of classes)"); axes[0].tick_params(axis="x", rotation=35); axes[0].set_xlabel("")
Z.groupby(["truth", "band"])["wrong"].mean().unstack().plot.bar(ax=axes[1], color=[WIN, ACC], width=.75); axes[1].set_title("Wrong number of turning points"); axes[1].set_xlabel(""); axes[1].tick_params(axis="x", rotation=35)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig07_extensions.png"); plt.show()

# %% [markdown]
# ### 8.11 What the evidence supports after the extensions (generated from the results above)

# %%
def ext_summary():
    s = summ; z = Z.groupby("band")[["wrong", "spurious", "missed"]].mean()
    return "\n".join([
        f"**Extensions, seed {EXT_SEED} (untouched), {len(X) // X['method'].nunique()} datasets.**", "",
        f"* **Selection circularity (`A_split`).** Probing on one half and validating on the other half gives false simplification {s.loc['A_split','false_simpl']:.1%} (reference {s.loc['A_BH','false_simpl']:.1%}) but cuts adequate returns from {s.loc['A_BH','adequate']:.0%} to {s.loc['A_split','adequate']:.0%}. "
        "The result is consistent with circularity *not* being the source of false acceptance in these designs, but the price of avoiding it is power. This is evidence on this grid, not a proof of validity.",
        f"* **Multiplicity.** BY and Holm change adequate returns from {s.loc['A_BH','adequate']:.0%} (BH) to {s.loc['A_BY','adequate']:.0%} and {s.loc['A_Holm','adequate']:.0%}; false simplification is essentially unchanged. BH is not what drives the results.",
        f"* **Pointwise vs simultaneous bands.** Pointwise bands produced spurious turning points in {z.loc['pointwise','spurious']:.1%} of runs on the truths with known turning points (simultaneous: {z.loc['simultaneous','spurious']:.1%}); "
        f"sup-t bands *missed* real turning points more often ({z.loc['simultaneous','missed']:.1%} vs {z.loc['pointwise','missed']:.1%}) and lowered adequate returns to {s.loc['A_simul','adequate']:.0%}. In this design the pointwise bands with the region/trim safeguards are not the weak link; the simultaneous bands are too conservative.",
        f"* **Tolerance on the signal scale (`A_sig05`, $\\delta = 0.05\\,\\widehat{{\\mathrm{{Var}}}}(f)$).** Adequate returns {s.loc['A_sig05','adequate']:.0%} (BH reference {s.loc['A_BH','adequate']:.0%}), lost power {s.loc['A_sig05','lost_power']:.0%} (reference {s.loc['A_BH','lost_power']:.0%}), false simplification {s.loc['A_sig05','false_simpl']:.1%} (reference {s.loc['A_BH','false_simpl']:.1%}). "
        f"With $c = 0.10$ false simplification rises to {s.loc['A_sig10','false_simpl']:.1%}, as expected when the testing tolerance is twice the scoring tolerance.",
        "",
        "**Caveats that matter.** (i) `A_sig05` uses the same 5 % as the scoring tolerance, so its good result partly reflects that the test and the scorer ask the *same question*; with a different scoring tolerance the gain would be smaller or larger. "
        "(ii) $\\widehat{\\mathrm{Var}}(f) = \\mathrm{Var}(y) - L_{\\text{flex}}$ is an estimate, and the rule needs a justified, pre-specified $c$ in the full study. (iii) These variants were designed after the validation results were seen; they are *candidates for a pre-registered confirmation*, not a replacement of the frozen method.",
    ])
from IPython.display import Markdown, display
display(Markdown(ext_summary()))
