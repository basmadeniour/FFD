# %% [markdown]
# ## 11. Limitations, deviations from the proposal, and reproduction
#
# ### 11.1 Deviations from, and additions to, the proposal
#
# Transparency about every place where the code makes a choice the proposal leaves open (or adds something to it):
#
# | Item | Proposal | This notebook | Why |
# |---|---|---|---|
# | Probe estimator | smoothing spline (or comparable) | penalised cubic B-spline, GCV | bootstrap bands and repeated CV are far cheaper; same penalty family |
# | Tolerance $\delta$ | pre-specified | **relative**: 5 % of the flexible CV loss | scale-free; close to the noise level; to be justified or varied in the full study |
# | Acceptance test | non-inferiority, corrected resampled $t$ or repeated CV | corrected resampled $t$ on 10×2 repeated CV, BH across the tested set | proposal §6, literature review §9 |
# | `const`, `linear` | in the library | **always evaluated** as anchors, even if the shape suggests otherwise | negligible cost; reference for FAR |
# | Localised-change detectors (`abrupt`, `localized`) | not specified | added, ratios frozen after a pilot | otherwise the "abrupt change → threshold / piecewise" rule cannot fire |
# | `pw1` for monotone accelerating or diminishing shapes | not specified | added | a kink is hard to detect from derivatives alone (§8.2) |
# | Complexity $k(g)$ | counting rule declared | as in §1; thresholds/knots/rate count as parameters | proposal §5 |
# | Scoring tolerance vs. test tolerance | not distinguished | the oracle/scoring tolerance (5 % of $\mathrm{Var}(f)$) differs from $\delta$ (5 % of flexible CV loss ≈ noise level) | §8.4 reports the consequence; to be reconciled in the full study |
| Validation protocol | not specified | frozen configuration, separate validation seed (90210), oracle-based outcome classification, sensitivity grid | to separate development from reporting |
| Post-validation extensions (§8.10) | not specified | split-sample, BY/Holm, simultaneous bands, signal-scale tolerance, run on seed 27182 | to answer circularity / multiplicity / band / tolerance concerns; exploratory in design, none adopted into the frozen configuration |
| Degree ≥ 3 polynomials | experimental | not in the library (`cube` = $u^3$ only) | proposal §4.1 |
#
# ### 11.2 Limitations of the evidence
#
# * **Development and validation are separated, but not independent of the author.** The library, detector ratios and scoring rules were fixed on development seed 2026 and *frozen*; the `full` grid uses seed 90210 once. The designer still chose the truth families, so a different set of truths could give different numbers. Bugs found after the validation run, if any, are listed in the run notes, and no parameter was changed in response to validation results.
# * **Truth classes are a design choice.** "Near" truths were chosen by the author to probe calibration; the proportions reported per class depend on that mix and should not be pooled into a single headline number.
# * **Tolerance mismatch (partly resolved, exploratory).** §8.10 shows that a signal-scale tolerance ($\delta = 0.05\,\widehat{\mathrm{Var}}(f)$) removes most lost power at a small cost in false simplification, but it matches the scoring tolerance by construction and was designed after the validation results; it needs a pre-registered confirmation.
# * **Tolerance mismatch (as specified).** The acceptance tolerance $\delta$ scales with the flexible CV loss (≈ noise variance), whereas the scoring tolerance scales with the signal variance. At low SNR the rule therefore certifies forms whose absolute error exceeds the scoring tolerance (visible in §8.4). This is a property of the rule as specified, reported rather than hidden.
# * **Equivalent forms.** Over a narrow range several families coincide; group recovery partly hides this. The equivalence groups themselves are a modelling choice.
# * **Abstention is library-relative.** `UNRESOLVED` means *no adequate representation in the current library*, not *no simple form exists*.
# * **Conservative test, low power at small n.** The corrected resampled $t$-test and BH correction trade power for protection against false simplification; lost power is concentrated at small $n$ and low SNR (§8.5).
# * **Circularity is reduced, not eliminated.** Everything is fitted inside training folds, but the probe, candidates and acceptance all use the same inner data. The sample-splitting and smoothing-parameter sensitivity analyses of proposal §6.2 are **not** run here.
# * **The Shape Probe's own contribution is not demonstrated.** On the confirmation seed (§8.12) blind search with the same signal-scale tolerance (`B_sig05`) has equal or lower lost power than the probe-guided method (e.g. 3 % vs 8 % on near truths) and a similar false-simplification rate. What the evidence supports is the *adequacy test + abstention*; the probe's benefit is limited to a smaller candidate set, the readable shape description, and a slightly lower false-acceptance rate on constant/linear truths (0 % vs 1.7 %).
# * **Library growth does not make blind search worse (§8.13).** With 13 → 183 candidates, blind search lost no additional power (9.2 % → 9.3 %), so the pre-specified hypotheses H1 and H2 were *not* supported; guidance halves the number of tests (H4) and false simplification stays ≤ 2 % (H3), but computation time was not reduced at these sizes (the probe costs about what it saves). Candidates in a large library are highly correlated, which limits the multiplicity penalty of BH; the benefit of guidance may appear only for libraries with expensive-to-fit candidates or far larger, less redundant libraries, which is untested. Open-world discovery (proposing *new* forms from the probe) is a different method and is not evaluated here.
# * **Real-data abstention remains high.** Even with the signal-scale tolerance, 8 of 13 pairs return `UNRESOLVED` in the full data and blind search returns a form for 6 (A: 5); the probe does not increase the number of returned forms (§9.2).
# * **Open-world extension (§8.14) is a pilot of a different method.** On held-out truths it returned an adequate form for 2 of 5 (`triangle`, `skew_peak`) and abstained on the other 3 (`damped_sine`, `two_bumps`, `log_osc`). "Adequate" means within 5 % of the signal variance, **not** that the returned form is the true one (a triangle wave is approximated by `osc`, an asymmetric peak by `sigm+trend`), so it supports *adequate approximation*, not *discovery of the true equation*. The generator set was designed by the author, the hyper-parameter grids are centred on a probe fitted to all the data (selection circularity is not removed; no split-sample generation was run), stage 2 added 0.6 percentage points of false simplification in the closed world and returned a spurious bump/sigmoid for 2.2 % of pure-noise datasets.
# * **A2 comparison with GAM, a MARS-like baseline and FSP-like (§8.18, seed 5772, one run).** H1 (safety of decisions) not supported (91.2 %; closed-world 97–98 %, open-world 56 %, driven by `sigm_trend` at low $n$/SNR and by a weighting artefact); H2 supported but conditional on the datasets the method chose to answer; H3 supported (+0.0072 of Var(f) against GAM, margin 0.01); H5 inconclusive (adjusted risk difference +0.008); unconditional adequacy 63.9 % versus 96.4 % for GAM. The MARS-like baseline is a custom implementation and the FSP-like baseline was not verified against `mfp` (no R available).
# * **Calibration of the non-inferiority bound is below nominal and its cause is not established (§8.17).** On the development seed the one-sided 95 % bound covered the true dataset-conditional excess error in about 93 % of candidates and in about 89 % of accepted candidates. Sample splitting (H1) did not help, repeats were not a remedy (H2, 10-fold already), an apparent heavy tail of the standard error (H3) was confounded by SNR and weakened within datasets, and the training-size mismatch (H4) explained almost none of the optimistic shift. The result is a stated limitation, not a certificate: the output is an empirically evaluated approximate upper confidence bound. The explanation that cross-validation targets average rather than dataset-conditional error (Bates et al., 2023) is untested.
# * **A0b refinement was NO-GO (§8.16).** Six $(c, c_0)$ pairs were tried on the development seed under criteria fixed in advance; none met D1–D5. Rules with $c_0 = 0.02$ lose power on `constant` (29 %); with $c_0 = 0.05$, lowering $c$ to 0.02 costs power (13 % lost on exact + near, limit 12 %) and $c = 0.03$ breaks robustness at the 2 % scoring tolerance (12 % vs 3 %). The data show a **trade-off frontier** between power and robustness to the adequacy standard, not a free fix. No confirmation seed was spent. The §8.15 rule is therefore reported as is, with its C5 failure, and the tolerance must be presented as a stated definition of adequacy.
# * **A0 repair of the tolerance at the null (§8.15): 5 of 6 pre-specified criteria met.** A noise-proportional floor ($\delta = 0.05\,\widehat V_f + 0.05\,L_{\text{flex}}$) cut lost power on `constant` from about 76–82 % to 14 % and on exact + near truths from 47 % (noise-scale rule) to 6 %, with 1.5 % false simplification (95 % CI 1.1–2.0 %) and 0 % false acceptance on constant/linear (seed 11235). The one failed criterion (C5) is real: scored at a stricter 2 % tolerance, false simplification is 19 % versus 3 % for the noise-scale rule, so the margin $c$ **is** the definition of adequacy and must be reported as such, not as a free tuning constant. The selected $c_0$ sits at the upper edge of the grid tested, so smaller and larger values were not compared beyond it.
# * **Signal-scale tolerance is fragile to a stricter standard.** Re-scored at 2 % of $\mathrm{Var}(f)$, `A_sig05` has 16 % false simplification (§8.12), against 3 % for the noise-scale rule; the choice of $c$ is a real trade-off, not a free improvement.
# * **Flexible fallback is not always safe.** When the pipeline abstains, the fallback is the flexible curve; on some real pairs (e.g. `diamonds_carat`, `trees_girth`) that curve was out-of-sample *worse* than a linear fit (§9), so abstention does not by itself guarantee a good predictor.
# * **Equivalence is approximate.** Recovery by *group* treats shapes that are close over the observed range as equivalent; it does not claim mathematical identity of the functions. The label-free error (RAE) is the primary measure.
# * **Complexity $k(g)$** counts thresholds, knots and rates as ordinary parameters; this understates the effective degrees of freedom of searched parameters (generalised degrees of freedom is not used).
# * **Baselines not implemented:** MARS, lack-of-fit tests, wavelet and MDL selection, and symbolic regression (PySR). FSP, blind search and FP + adequacy are.
# * **Phase 2 is a prototype:** no $H$-statistic diagnostic, no concurvity assessment, no interactions, a single example.
# * **Real-data benchmark** is 13 classical single-predictor pairs from bundled sources: it shows behaviour (accuracy relative to a flexible fit, abstention, stability), not recovery, since the true form is unknown. Pre-stated expectations are informal.
# * **No causal claim.** The selected form is an adequate summary of the observed association over the observed range, not the data-generating mechanism, and it should not be extrapolated beyond that range without domain justification.
#
# ### 11.3 Reproduction
#
# ```bash
# pip install numpy scipy pandas matplotlib scikit-learn joblib pydataset jupyter
# FFD_MODE=smoke jupyter nbconvert --to notebook --execute notebook.ipynb   # ~1 min, sanity check
# FFD_MODE=demo  jupyter nbconvert --to notebook --execute notebook.ipynb   # ~3 min on 2 cores
# FFD_MODE=full  jupyter nbconvert --to notebook --execute notebook.ipynb   # 40 replicates x 3 n x 3 SNR x 19 truths; use for reporting
# ```
#
# Every dataset is generated from `SeedSequence([seed, truth, n, snr, replicate])`, so results are bit-for-bit reproducible for a fixed library version. Simulation results are cached in `results/grid_<mode>.csv`
# (delete the file to re-run); figures are written to `figures/`; a manifest with the configuration and package versions is written to `results/run_manifest.json`.
#
# ### 11.4 References
#
# **Verified against sources in the literature review (✔):**
#
# * Royston, P. & Altman, D.G. (1994). Regression using fractional polynomials of continuous covariates: parsimonious parametric modelling. *J. R. Stat. Soc. C* 43(3), 429-467 *(page range to be confirmed)*.
# * STRATOS TG2. State-of-the-art in selection of variables and functional forms in multivariable analysis: outstanding issues. arXiv:1907.00786.
# * Gosiewska, A., Kozak, A. & Biecek, P. (2021). Simpler is better: lifting interpretability-performance trade-off via automated feature engineering. *Decision Support Systems*, 113556 (arXiv:1902.11035).
# * De Gooijer, J.G. & Yuan, A. (2008). MDL mean function selection in semiparametric kernel regression models. *Comm. Stat. - Theory and Methods* 37(14), 2237-2248.
# * On wavelets to select the parametric form of a regression model. arXiv:1809.11064.
# * Udrescu, S.-M. et al. (2020). AI Feynman 2.0: Pareto-optimal symbolic regression exploiting graph modularity. *NeurIPS* 33.
# * Cranmer, M. (2023). Interpretable machine learning for science with PySR and SymbolicRegression.jl. arXiv:2305.01582.
# * Kacprzyk, K. & van der Schaar, M. (2024). Shape Arithmetic Expressions. *AISTATS*.
#
# **Used by the code, bibliographic details still to be verified (◇):** Benjamini & Hochberg (1995); Nadeau & Bengio (2003); Eilers & Marx (1996, P-splines); Wood (2017, *Generalized Additive Models*); Friedman & Popescu (2008, $H$-statistic).
#
# ### 11.5 Declarations (to be completed by the author)
#
# * **Data and code availability:** synthetic data are generated by the code above; the real-data pairs are exported to `data/*.csv` (sources: scikit-learn Diabetes and the R datasets bundled in `pydataset`; check each source's licence before redistribution).
# * **Use of AI tools:** *to be completed according to the policy of the target venue.*
# * **Funding / competing interests:** *to be completed.*

# %%
manifest = dict(mode=RUN_MODE, grid=GRID, config=RUN_CFG.__dict__, python=sys.version.split()[0],
                numpy=np.__version__, scipy=__import__("scipy").__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__,
                sklearn=__import__("sklearn").__version__, datasets_simulated=int(len(R) // (len(METHODS) + 2)), real_modes=REAL_MODE, validation_seed=VALIDATION_SEED)
(RESULTS_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
print(json.dumps({k: manifest[k] for k in ("mode", "python", "numpy", "scipy", "pandas", "datasets_simulated")}, indent=2))
