# %% [markdown]
# ### 8.17 Diagnostic: how well calibrated is the non-inferiority bound?
#
# After the failed refinement of §8.16 the question became *why* the power–robustness trade-off exists. The non-inferiority test rejects "the candidate is worse than $\delta$" when the one-sided bound $U = \widehat\Delta + t_{J-1,\,0.95}\,\widehat{SE}$ falls below $\delta$. If $U$ is calibrated, it should cover the **true** excess error $\Delta_{\text{true}} = \mathrm{MSE}(\hat g, f) - \mathrm{MSE}(\hat g_{\text{flex}}, f)$ in about 95 % of cases. This is **diagnostic work on the development seed (2026) only**; seed 7919 was not used, and nothing here changes the frozen method.
#
# **Estimand.** The truth $f$ is known in simulation, so $\Delta_{\text{true}}$ is computed on a noiseless grid for the model fitted on *this* dataset, i.e. a **dataset-conditional** quantity, not an average over datasets. Coverage is reported at the level of the dataset (candidates of one dataset are not independent), with bootstrap intervals over datasets.
#
# **Hypotheses tested, each written before its run**
#
# | # | Hypothesis | Test |
# |---|---|---|
# | H1 | Reusing the data for probing, selection and testing causes the under-coverage | `A_split` (probe on one half, test on the other): coverage among accepted candidates should rise |
# | H2 | More CV repeats would fix the standard error | not run: the CV is already 10-fold (training = 90 %), the folds and repeats are correlated, and the corrected $t$ already accounts for that |
# | H3 | Unstable $\widehat{SE}$ in some datasets produces the heavy tail of $z = (\Delta_{\text{true}} - \widehat\Delta)/\widehat{SE}$ | compare $\widehat{SE}$ *within* dataset for tail vs non-tail candidates |
# | H4 | The 90 % training size of the CV vs the full-data refit explains the optimistic shift | recompute $\Delta_{\text{true}}$ for models trained on 90 % subsamples |

# %%
from scipy import stats as _st
_files = [RESULTS_DIR / f"diag_calib{s}_dev.csv" for s in ("", "2", "3")]
if all(f.exists() for f in _files):
    G1, G2d, G3 = [pd.read_csv(f) for f in _files]
    for g in (G1, G2d): g["ds"] = g["truth"] + g["n"].astype(str) + g["snr"].astype(str) + g["rep"].astype(str)
    # (a) candidate level
    G1["U"] = G1["diff"] + _st.t.ppf(0.95, G1["J"] - 1) * G1["se"]; G1["cov"] = G1["true_diff"] <= G1["U"]; G1["z"] = (G1["true_diff"] - G1["diff"]) / G1["se"]
    dsc = G1.groupby("ds")["cov"].mean(); bs = [dsc.sample(len(dsc), replace=True, random_state=i).mean() for i in range(400)]
    print(f"All guided candidates: {len(G1)} in {G1['ds'].nunique()} datasets; dataset-level coverage {dsc.mean():.3f} (95% CI {np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f}); target 0.95")
    print("By n:", G1.groupby("n")["cov"].mean().round(3).to_dict(), "| z: mean %.2f, robust SD %.2f, share z>3 %.4f (nominal 0.0013), z<-3 %.4f" % (G1["z"].mean(), (G1["z"].quantile(.75) - G1["z"].quantile(.25)) / 1.349, (G1["z"] > 3).mean(), (G1["z"] < -3).mean()))
    # (b) H1: coverage of the accepted candidate, full vs split
    G2d["U"] = G2d["diff"] + _st.t.ppf(0.95, G2d["J"] - 1) * G2d["se"]; G2d["cov"] = G2d["true_diff"] <= G2d["U"]; G2d["z"] = (G2d["true_diff"] - G2d["diff"]) / G2d["se"]
    nds = G2d["ds"].nunique(); rows = []
    for d in ("full", "split"):
        a = G2d[(G2d["design"] == d) & G2d["accepted"]]; b = [a["cov"].sample(len(a), replace=True, random_state=i).mean() for i in range(400)]
        rows.append(dict(design=d, datasets_with_acceptance=f"{len(a) / nds:.1%}", coverage_of_accepted=f"{a['cov'].mean():.3f}", ci95=f"{np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f}", **{f"n={n}": f"{a[a['n'] == n]['cov'].mean():.3f}" for n in sorted(a["n"].unique())}))
    print("\nH1, accepted candidates under the §8.15 rule (target 0.95):"); print(pd.DataFrame(rows).to_string(index=False))
    # (c) H3: within-dataset relative SE
    F = G2d[G2d["design"] == "full"].copy(); F["rel"] = F["se"] / F.groupby("ds")["se"].transform("median"); F["tail"] = F["z"].abs() > 3
    print("\nH3, SE relative to the dataset median, tail (|z|>3) vs other candidates:"); print(F.groupby("tail")["rel"].describe()[["count", "25%", "50%", "75%"]].round(2).to_string())
    print("Median SE by SNR (a raw comparison across datasets is confounded by SNR):", F.groupby("snr")["se"].median().round(4).to_dict())
    # (d) H4
    for k in ("td100", "td90"):
        z = (G3[k] - G3["diff"]) / G3["se"]; c = G3[k] <= G3["diff"] + _st.t.ppf(0.95, G3["J"] - 1) * G3["se"]; print(f"H4 {k}: mean z {z.mean():.3f}, coverage {c.mean():.3f}")
else: print("diagnostic result files not present in this run mode")

# %% [markdown]
# #### 8.17.1 What the diagnostic shows
#
# * **Observed calibration is below nominal.** The bound covers the true dataset-conditional excess error in about 93 % of cases over all guided candidates and in about **89 %** for the candidate actually accepted by the §8.15 rule (target 95 %). A nominal 95 % guarantee is therefore **not** supported, and the output must not be called a certificate.
# * **H1 not supported.** Splitting the sample leaves coverage among accepted candidates unchanged (88.6 % vs 89.0 %) and lowers the share of datasets with an accepted form (78 % vs 84 %).
# * **H2 not run** (see the table): there is no reason to expect it to help.
# * **H3 weakened.** A first comparison of raw $\widehat{SE}$ values suggested unstable estimates, but it was confounded by the SNR; compared within a dataset, tail candidates have only a modestly smaller relative $\widehat{SE}$ (median 0.74 vs 1.00).
# * **H4 not supported.** The optimistic shift (mean $z \approx +0.2$) is almost unchanged when the truth is computed for 90 % training sets.
# * **What remains is a pattern without a demonstrated cause:** a persistent optimistic shift of about 0.2 standard errors and a heavier right tail (about 1 % of candidates with $z > 3$ versus 0.13 % nominal).
#
# A possible explanation from the literature, **not tested here**, is that cross-validation estimates the *average* prediction error over training sets, not the error of the model fitted on a given dataset (Bates, Hastie & Tibshirani, 2023), so that intervals aimed at the dataset-conditional quantity under-cover. A diagnostic nested-CV study would be justified only after the claim is checked against the paper and the estimand of this method is settled; it is deferred.
#
# **Consequence for how results are reported.** The accept/abstain rule is presented as an *empirically evaluated approximate upper confidence bound*, with its observed coverage among accepted candidates (about 89 %) stated alongside the results, and the tolerance as part of the definition of adequacy (§8.15). Seed 7919 remains unused.
