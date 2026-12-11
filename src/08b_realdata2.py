# %% [markdown]
# ### 9.2 The same benchmark with the pre-specified tolerance and with blind search
#
# §9 used the frozen rule and only the probe-guided method. Here every pair is also run with (a) the signal-scale tolerance of §8.12 and (b) blind search over the 57-model library (T2), so that the real-data question "does the probe matter?" can be asked at all.
# Variants: `A_BH` (frozen), `A_sig05`, `B_sig05` (full 13 families, no probe), `G_sig05` (FP library, no probe). As in §9 the whole pipeline is inside the outer training fold and an abstention falls back to the flexible curve.

# %%
def select_variants(x, y, cfg, rng):
    probe = shape_probe(x, y, cfg, rng); guided = propose(characterize(probe, cfg)); lo, hi = probe["lo"], probe["hi"]; t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, LIB + FP_LIB, cfg, rng); J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    out = {}
    for m, names, sig in (("A_BH", guided, False), ("A_sig05", guided, True), ("B_sig05", FULL_NAMES, True), ("G_sig05", FP_NAMES, True)):
        sub = tab[tab["name"].isin(names)]; p = stats.t.cdf((sub["diff"].values - 0.05 * vf) / sub["se"].values, J - 1) if sig else sub["p"].values
        out[m] = pick_k(sub, bh_adjust(p), cfg.alpha)
    return out, probe

def real_variants(spec):
    name = spec[0]; x, y = loaded[name]; cfg = REAL_CFG; V = ["A_BH", "A_sig05", "B_sig05", "G_sig05"]
    full, _ = select_variants(x, y, cfg, np.random.default_rng(11)); rows = []
    for rp in range(REAL_MODE["reps"]):
        for f, (tr, te) in enumerate(KFold(REAL_MODE["outer"], shuffle=True, random_state=rp).split(x)):
            sel, probe = select_variants(x[tr], y[tr], cfg, np.random.default_rng([cfg.seed, 5, rp, f])); lo, hi = probe["lo"], probe["hi"]
            flex = lambda xn, p=probe["fit"]: p.predict((xn - lo) / (hi - lo)); mse = lambda pr: float(np.mean((y[te] - pr(x[te])) ** 2)); rec = dict(flex=mse(flex))
            for m in V:
                s = sel[m]; pred = flex if s is None else fit_selected(s, x[tr], y[tr], lo, hi) if (s in LIB_BY_NAME or s in FP_BY_NAME) else flex
                rec[m] = mse(pred); rec[m + "_abs"] = s is None
            rows.append(rec)
    R_ = pd.DataFrame(rows); out = dict(dataset=name)
    for m in V: out[m + "_selected"] = full[m] or "UNRESOLVED"; out[m + "_vs_flex"] = R_[m].mean() / R_["flex"].mean(); out[m + "_abstain"] = R_[m + "_abs"].mean()
    return out

RV = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(real_variants)(s) for s in specs)).set_index("dataset"); RV.to_csv(RESULTS_DIR / f"real_variants_{RUN_MODE}.csv")
show = RV[[c for m in ("A_BH", "A_sig05", "B_sig05", "G_sig05") for c in (m + "_selected",)]]; print("Returned form on the full data:"); print(show.to_string())
print("\nOuter-fold test MSE relative to the flexible fit, and abstention share in the outer folds:")
print(RV[[m + s for m in ("A_BH", "A_sig05", "B_sig05", "G_sig05") for s in ("_vs_flex",)]].round(2).to_string())
agg = pd.DataFrame({m: dict(returned_full_data=int((RV[m + "_selected"] != "UNRESOLVED").sum()), mean_abstain_outer=RV[m + "_abstain"].mean(), median_vs_flex=RV[m + "_vs_flex"].median(), worst_vs_flex=RV[m + "_vs_flex"].max())
                    for m in ("A_BH", "A_sig05", "B_sig05", "G_sig05")}).T
print("\nSummary over the", len(RV), "pairs:"); print(agg.round(2).to_string())
