# %% [markdown]
# ### 8.2 RQ1: does the Shape Probe route to the right family?
#
# Everything downstream depends on this step, so it is examined first. **Coverage** is the share of runs whose guided set contains a family of the true equivalence group (defined for the exact truths only);
# **reduction** is the average guided-set size out of 13. Detector settings were calibrated on the development seed and frozen before the validation run.

# %%
R["abstain"] = R["status"].eq("UNRESOLVED")
R["returned"] = ~R["abstain"] & ~R["method"].eq("FLEX")
LIBKIND = {m: ("FP" if m in ("G_fp_adequacy", "FSP") else "LIB") for m in R["method"].unique()}
def representable(truth, method): return bool(ORACLE.loc[truth, "representable_" + LIBKIND[method]]) if method != "FLEX" else True
def classify(row):
    if row["method"] == "FLEX": return "reference"
    if row["abstain"]: return "lost_power" if representable(row["truth"], row["method"]) else "justified_abstention"
    return "adequate_return" if row["rae"] <= CFG.rae_tol else "false_simplification"
R["outcome"] = R.apply(classify, axis=1)
S["abstain"] = S["status"].eq("UNRESOLVED")
S["outcome"] = np.where(S["abstain"], np.where([bool(ORACLE.loc[t, "representable_LIB"]) for t in S["truth"]], "lost_power", "justified_abstention"),
                        np.where(S["rae"] <= CFG.rae_tol, "adequate_return", "false_simplification"))
FAM_TRUE = R["truth"].map(TRUTH_FAMILY)
R["strict_ok"] = (R["family_eval"] == FAM_TRUE)
R["group_ok"] = [(fe in GROUPS[ft]) if (ft in GROUPS and isinstance(fe, str)) else False for fe, ft in zip(R["family_eval"], FAM_TRUE)]
R["far_event"] = R["returned"] & R["truth"].isin(["constant", "linear"]) & ~R["family_eval"].isin(["const", "linear"])
R["true_k"] = [ORACLE.loc[t, "simplest_" + LIBKIND[m]] if m != "FLEX" else None for t, m in zip(R["truth"], R["method"])]
_k = {c.name: c.k for c in LIB + FP_LIB}
R["k_excess"] = [(_k[s] - _k[t]) if (isinstance(s, str) and isinstance(t, str)) else np.nan for s, t in zip(R["selected"], R["true_k"])]

A = R[R["method"] == "A_full"]
cov = A[A["in_library"]].groupby(["truth", "n", "snr"], sort=False)["covers"].mean().unstack(["n", "snr"])
print("Guidance coverage (exact truths):"); print(cov.round(2).to_string())
print("\nPooled coverage by truth:", A[A["in_library"]].groupby("truth", sort=False)["covers"].mean().round(2).to_dict())
print("Mean guided-set size by class (of 13):", A.groupby("cls", sort=False)["guided_size"].mean().round(1).to_dict())
top = A.groupby("truth", sort=False)["shape"].agg(lambda s: "; ".join(f"{k} ({v})" for k, v in s.value_counts().head(2).items()))
print("\nMost frequent detected shapes:"); print(top.to_string())

# %% [markdown]
# ### 8.3 Outcomes by method and truth class
#
# Each run falls in exactly one outcome category (§8.1). The two *undesirable* ones differ in nature: **false simplification** is an error of commission (a wrong equation reported as adequate);
# **lost power** is an error of omission (an adequate equation exists but was not certified). A method that never abstains cannot lose power, but it can only err by commission.

# %%
MAIN = ["A_full", "B_blind", "G_fp_adequacy", "FSP"]
OUTS = ["adequate_return", "false_simplification", "justified_abstention", "lost_power"]
def outcome_table(df, methods=MAIN):
    t = df[df["method"].isin(methods)].groupby(["cls", "method"])["outcome"].value_counts(normalize=True).unstack(fill_value=0)
    t = t.reindex(columns=OUTS, fill_value=0).reindex(pd.MultiIndex.from_product([["exact", "near", "far"], methods]))
    return t
OT = outcome_table(R); print("Share of runs by outcome (rows: truth class x method)"); print(OT.round(3).to_string())

def mc_se(p, n): return np.sqrt(p * (1 - p) / n)
nA = int((A["cls"] == "near").sum()); print(f"\nMonte-Carlo s.e. of a proportion near 0.5 with the {nA} near-truth runs of method A: {mc_se(.5, nA):.3f}")

fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True); cols = {"adequate_return": ACC, "false_simplification": "#B3261E", "justified_abstention": REF, "lost_power": WIN}
for ax, cls in zip(axes, ["exact", "near", "far"]):
    OT.loc[cls][OUTS].plot.bar(stacked=True, ax=ax, color=[cols[o] for o in OUTS], width=.75, legend=(cls == "far"))
    ax.set_title(f"{cls} truths"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=20)
axes[0].set_ylabel("share of runs"); axes[2].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
fig.tight_layout(); fig.savefig(FIG_DIR / "fig04_outcomes.png"); plt.show()

# %%
def metric_table(df, methods):
    rows = []
    for m in methods:
        d = df[df["method"] == m]; i = d[d["in_library"]]; l = d[d["truth"].isin(["constant", "linear"])]
        rows.append(dict(method=m,
            recovery_strict=i["strict_ok"].mean(), recovery_group=i["group_ok"].mean(), recovery_if_returned=i.loc[i["returned"], "group_ok"].mean(),
            abstain_exact=i["abstain"].mean(), false_simpl_all=(d["outcome"] == "false_simplification").mean(),
            false_simpl_far=(d[d["cls"] == "far"]["outcome"] == "false_simplification").mean(),
            false_simpl_near=(d[d["cls"] == "near"]["outcome"] == "false_simplification").mean(),
            lost_power_all=(d["outcome"] == "lost_power").mean(), FAR_linear=l["far_event"].mean(),
            k_excess=d.loc[d["outcome"] == "adequate_return", "k_excess"].mean()))
    return pd.DataFrame(rows).set_index("method")
print("Pooled over every truth, n and SNR (proportions of runs)"); tab_main = metric_table(R, MAIN); print(tab_main.round(3).to_string())

# %% [markdown]
# *recovery_strict / recovery_group* count an abstention as a miss (exact truths); *recovery_if_returned* conditions on returning a form. *false_simpl_far / near* are the shares of runs on far / near truths that returned a
# form with true-curve error above 5 % of the signal variance. *lost_power_all* is abstention where the oracle says an adequate member exists. *FAR_linear* is the false-acceptance rate of a non-linear form on `constant`/`linear` truths.
# *k_excess* is the mean complexity above the oracle's simplest adequate member among adequate returns (parsimony: how much more complex than necessary the returned form is).

# %%
def per_truth(metric, methods=MAIN, df=None):
    d = (R if df is None else df); d = d[d["method"].isin(methods)]
    return d.pivot_table(index="truth", columns="method", values=metric, aggfunc="mean", sort=False)[methods]
R["is_false_simpl"] = (R["outcome"] == "false_simplification").astype(float); R["is_lost"] = (R["outcome"] == "lost_power").astype(float)
fig, axes = plt.subplots(1, 2, figsize=(14, 3.9))
per_truth("is_false_simpl").plot.bar(ax=axes[0], color=[ACC, WIN, REF, INK], width=.8, legend=False); axes[0].set_title("False simplification, by truth (lower is better)")
per_truth("is_lost", ["A_full", "B_blind", "G_fp_adequacy"]).plot.bar(ax=axes[1], color=[ACC, WIN, REF], width=.8); axes[1].set_title("Lost power, by truth (lower is better)")
for ax in axes: ax.tick_params(axis="x", rotation=60); ax.set_xlabel(""); ax.set_ylim(0, 1.02)
axes[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG_DIR / "fig05_by_truth.png"); plt.show()

# %% [markdown]
# ### 8.4 Operating characteristic of the acceptance rule
#
# The decisive question for a *non-inferiority* rule is not only whether it rejects clearly wrong forms, but **where it switches** from certifying `linear` to refusing it as the truth departs from linearity. The three graded truths
# `curve_low/mid/high` (departure 5 %, 15 %, 40 % of a quadratic bend) have an oracle error of linear of `rae_linear` (shown below). A well-calibrated rule with tolerance $\delta$ should accept `linear` when that error is below $\approx\delta$
# and reject it when it is above. The scoring tolerance (5 % of $\mathrm{Var}(f)$) and the testing tolerance ($\delta$ = 5 % of the *flexible CV loss*, which is $\approx\sigma^2$) are **different quantities**; this table makes the consequence visible.

# %%
oc = R[(R["method"] == "A_full") & R["truth"].isin(["linear", "curve_low", "curve_mid", "curve_high"])].copy()
oc["linear_returned"] = oc["selected"].eq("linear")
oc_t = oc.pivot_table(index=["truth", "snr"], columns="n", values="linear_returned", aggfunc="mean")
oc_t.insert(0, "oracle RAE of linear", [ORACLE.loc[t, "rae_linear"] for t, _ in oc_t.index])
print("Share of runs in which method A returns `linear`:"); print(oc_t.round(2).to_string())
print("\nShare of runs that are false simplifications (returned form, RAE > 5 %):")
print(oc.assign(fs=oc["outcome"].eq("false_simplification")).pivot_table(index=["truth", "snr"], columns="n", values="fs", aggfunc="mean").round(2).to_string())

# %% [markdown]
# ### 8.5 Power: how sample size and noise affect abstention

# %%
Aex = R[(R["method"] == "A_full") & R["in_library"]]
print("Method A, exact truths: share returning a form (1 - abstention) by n and SNR"); print(Aex.assign(r=~Aex["abstain"]).pivot_table(index="n", columns="snr", values="r", aggfunc="mean").round(2).to_string())
Gex = R[(R["method"] == "G_fp_adequacy") & R["in_library"]]
print("\nMethod G (FP + adequacy), exact truths:"); print(Gex.assign(r=~Gex["abstain"]).pivot_table(index="n", columns="snr", values="r", aggfunc="mean").round(2).to_string())
print("\nMethod A: lost power by truth class and n:"); print(R[R["method"] == "A_full"].pivot_table(index="cls", columns="n", values="is_lost", aggfunc="mean").round(2).to_string())

# %% [markdown]
# ### 8.6 Sensitivity to the tolerance $\delta$ and the FDR level $\alpha$
#
# $\delta$ and $\alpha$ are free choices. The same fitted tables are re-decided under other values (method A, shape-guided set), so the rows differ only in the decision rule.

# %%
sens = S.assign(false_simpl=S["outcome"].eq("false_simplification"), lost=S["outcome"].eq("lost_power"), adequate=S["outcome"].eq("adequate_return"),
                far_event=lambda d: ~d["abstain"] & d["truth"].isin(["constant", "linear"]) & ~d["selected"].isin(["const", "linear"]))
st = sens.groupby(["delta_rel", "alpha"]).apply(lambda d: pd.Series(dict(
    adequate_return=d["adequate"].mean(), false_simpl_all=d["false_simpl"].mean(),
    false_simpl_near_far=d[d["cls"] != "exact"]["false_simpl"].mean(), lost_power=d["lost"].mean(), FAR_linear=d[d["truth"].isin(["constant", "linear"])]["far_event"].mean())))
print(st.round(3).to_string())

# %% [markdown]
# ### 8.7 RQ2: candidate economy and run time
#
# The guided set cuts the number of candidates fitted and tested, but the FP library is already small (44 models), so a candidate reduction is **not** the main claim. We report the number of candidates tested per method and a wall-clock micro-benchmark.

# %%
print(R[R["method"].isin(["A_full", "B_blind", "G_fp_adequacy"])].groupby("method")["n_tested"].agg(["mean", "min", "max"]).round(1).to_string())
def time_pipeline(n=300, reps=5):
    out = {"guided (probe + shape-selected candidates)": [], "blind (13 candidates, no probe)": []}
    for r in range(reps):
        rng = dataset_rng(77, r); x, y, _ = make_dataset("saturating", n, 8, rng)
        out["guided (probe + shape-selected candidates)"].append(select_form(x, y, RUN_CFG, np.random.default_rng(r), guided=True)["seconds"])
        t0 = time.time(); lo, hi = x.min(), x.max(); t = (x - lo) / (hi - lo)
        evaluate_candidates(t, y, LIB, RUN_CFG, np.random.default_rng(r)); out["blind (13 candidates, no probe)"].append(time.time() - t0)
    return pd.Series({k: np.mean(v) for k, v in out.items()}, name="seconds per dataset (n = 300)").round(2)
print("\n", time_pipeline().to_string())

# %% [markdown]
# ### 8.8 Ablation (proposal §11.2)
#
# | Config | Change relative to A | Isolates |
# |---|---|---|
# | A | full pipeline | reference |
# | B | no shape guidance (full library) | value of the Shape Probe's guidance |
# | C | no acceptance criterion: lowest CV loss, never abstains | value of the adequacy test |
# | D | no multiplicity control (raw $p \le \alpha$) | value of Benjamini–Hochberg |
# | E | no abstention (forced best candidate when none passes) | value of `UNRESOLVED` |
# | G | FP candidates + same acceptance, no probe | value of shape guidance *given* adequacy testing |

# %%
ABL = ["A_full", "B_blind", "C_no_acceptance", "D_no_fdr", "E_no_abstention", "G_fp_adequacy"]
print(metric_table(R, ABL).round(3).to_string())
print("\nOutcome shares by method, all truths:"); print(R[R["method"].isin(ABL)].groupby("method")["outcome"].value_counts(normalize=True).unstack(fill_value=0).reindex(ABL)[OUTS].round(3).to_string())

# %% [markdown]
# ### 8.9 Summary of this run (generated from the results above)

# %%
from IPython.display import Markdown, display

def summary_markdown():
    A_ = R[R["method"] == "A_full"]; inl = A_[A_["in_library"]]; mt = metric_table(R, ABL + ["FSP"])
    ot = outcome_table(R)
    r = lambda cls, m, o: ot.loc[(cls, m), o]
    lin = oc.groupby("truth")["linear_returned"].mean()
    lines = [
        f"**Run:** mode `{RUN_MODE}`, master seed {RUN_CFG.seed}, {len(A_)} datasets ({A_['rep'].nunique()} replicates per cell), n ∈ {[int(v) for v in sorted(A_['n'].unique())]}, SNR ∈ {[int(v) for v in sorted(A_['snr'].unique())]}; "
        f"{A_['truth'].nunique()} truths (7 exact, 10 near, 2 far).", "",
        f"* **RQ1 (routing).** The guided set contained the true equivalence group in {inl['covers'].mean():.0%} of exact-truth runs, using {A_['guided_size'].mean():.1f} of {len(LIB)} candidates on average.",
        f"* **Exact truths.** A returns an adequate form in {r('exact','A_full','adequate_return'):.0%} of runs, a false simplification in {r('exact','A_full','false_simplification'):.0%}, and loses power in {r('exact','A_full','lost_power'):.0%}. "
        f"(B: {r('exact','B_blind','adequate_return'):.0%} / {r('exact','B_blind','false_simplification'):.0%} / {r('exact','B_blind','lost_power'):.0%}; FSP: {r('exact','FSP','adequate_return'):.0%} adequate.)",
        f"* **Near truths (calibration).** A: adequate {r('near','A_full','adequate_return'):.0%}, false simplification {r('near','A_full','false_simplification'):.0%}, justified abstention {r('near','A_full','justified_abstention'):.0%}, lost power {r('near','A_full','lost_power'):.0%}. "
        f"FSP, which cannot abstain: false simplification {r('near','FSP','false_simplification'):.0%}.",
        f"* **Far truths.** A abstains (justifiably) in {r('far','A_full','justified_abstention'):.0%} of runs and returns an inadequate form in {r('far','A_full','false_simplification'):.0%}; FSP returns an inadequate form in {r('far','FSP','false_simplification'):.0%}.",
        f"* **False acceptance on constant/linear truths.** A {mt.loc['A_full','FAR_linear']:.1%}, B {mt.loc['B_blind','FAR_linear']:.1%}, G {mt.loc['G_fp_adequacy','FAR_linear']:.1%}, FSP {mt.loc['FSP','FAR_linear']:.1%}.",
        f"* **Operating characteristic.** A returned `linear` on {lin.get('linear', float('nan')):.0%} of `linear` runs, and on {lin.get('curve_low', float('nan')):.0%} / {lin.get('curve_mid', float('nan')):.0%} / {lin.get('curve_high', float('nan')):.0%} of runs where the truth departs from linearity by 5 / 15 / 40 % "
        "(see §8.4 for the dependence on n and SNR: the rule is more permissive at low SNR, where the tolerance $\\delta$ scales with the noise level).",
        f"* **Parsimony.** Among adequate returns A's mean excess complexity over the oracle's simplest adequate member is {mt.loc['A_full','k_excess']:.2f} parameters (B {mt.loc['B_blind','k_excess']:.2f}).",
        "",
        "How to read this: wherever the table above shows a method with a larger false-simplification share than A, the difference is the protection that the acceptance test and abstention buy; where A has more lost power than FSP or B, that is the price. "
        "Differences of a few percentage points are within Monte-Carlo error (§8.3); sensitivity to $\\delta$ and $\\alpha$ is in §8.6.",
    ]
    return "\n".join(lines)
display(Markdown(summary_markdown()))
