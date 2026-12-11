# %% [markdown]
# ### 8.18 A2: protocol for the comparison with GAM, MARS and fractional polynomials (written before any run)
#
# **Status: protocol only. Nothing in this section has been run.** It is written and shared first so that the success criteria cannot be chosen after the results.
#
# **What is compared.** The aim is to learn *where the method adds value and where it does not*, not to show that it beats everything. Each method answers a different question:
#
# | Method | Role in the comparison | Can it abstain? |
# |---|---|---|
# | **Proposed** (frozen §8.15 rule: guided library, $\delta = 0.05\,\widehat V_f + 0.05\,L_{\text{flex}}$, BH 0.05) | adequacy-tested, complexity-aware choice of a named form | yes (`UNRESOLVED`) |
# | **GAM** (`pygam` `LinearGAM`, one spline term, smoothing parameter by GCV grid search on the training data) | flexible smooth reference; accuracy ceiling and its complexity (effective df) | no |
# | **MARS** (**Custom Hinge-Basis MARS-like Baseline**, own single-predictor implementation: hinge basis, forward pass to 11 terms, backward pruning by GCV, penalty 2) | automatic piecewise-linear representation | no |
# | **FSP-like** (custom implementation of the closed test, as in §5; **not** verified against `mfp`) | established parametric form selection with a small fixed family | no |
# | **P-spline reference** (as in §8.1) | reference already used throughout | no |
#
# **Fairness rules (fixed).**
# 1. The proposed method is **frozen**: no parameter changes during or after A2.
# 2. All methods see identical datasets (same seed stream) and are fitted on training data only; scoring is on the noiseless truth.
# 3. Tolerance is the same everywhere: a returned fit is *adequate* if $\mathrm{RAE} \le 5\%$ of $\mathrm{Var}(f)$ (noise variance for `constant`).
# 4. Baseline hyper-parameters are fixed in advance as above; no per-truth tuning. Any departure is recorded in the deviations table.
# 5. Abstention is **not** compared with an implicit "rejection" in GAM or MARS: they always return a fit. For them *inadequate fit* (RAE > 5 %) is reported, which is a different notion from false simplification (a *named simple form* that is inadequate).
#
# **Design.** Seed **5772** (new, untouched). Truths: the 19 of §2 and the 7 open-world truths of §8.14; $n \in \{100, 300, 1000\}$, SNR $\in \{2, 8, 32\}$, 20 replicates per cell.
#
# **Metrics** (per method; proportions with Wilson 95 % intervals, dataset-level): M1 relative error to the truth; M2 adequate-fit rate; M3 complexity (parameters of the returned form; effective df for GAM; number of terms for MARS); M4 false simplification (proposed, FSP) / inadequate fit (GAM, MARS); M5 abstention rate and the cost of abstaining; M6 stability of the returned form across replicates (exact truths); M7 output type (named formula, piecewise function, smooth curve), described, not scored.
#
# **Unit of analysis and inference.** Each replicate is an independently simulated dataset from the same truth, $n$ and SNR; replicates within a cell are therefore independent draws, while the *methods* applied to one dataset are dependent (paired). Consequently: (i) all comparisons between methods are **paired on the dataset**; (ii) a statistic is first computed **within each truth** (averaging over its $n \times$ SNR cells with equal weight), then averaged with **equal weight per truth**, and reported separately for each class (exact, near, far, open-world; open-world results are shown on their own because they test a different ability); (iii) confidence intervals come from a **stratified bootstrap that resamples replicates within each truth × $n$ × SNR cell** (2000 draws), keeping the pairing between methods; (iv) the 26 truths are a fixed benchmark and are not resampled, so conclusions concern this benchmark, not truths in general. A "returned" run is one where the proposed method returned a form; comparisons conditional on that set use exactly those datasets for every method.
#
# **Pre-specified hypotheses** (thresholds are *practical design choices fixed in advance*, not scientifically derived limits). Each is reported as supported or not supported.
#
# | # | Hypothesis (numerator ÷ denominator) | Criterion |
# |---|---|---|
# | A2-H1 | Safety of decisions: returned runs with RAE ≤ 5 % ÷ returned runs, equal weight per truth | point estimate ≥ 95 % **and** lower 95 % bootstrap limit ≥ 90 %. Sensitivity at a 2 % tolerance is reported and is already known to fall short (§8.15) |
# | A2-H2 | Advantage over FSP: $P(\text{Proposed adequate}) - P(\text{FSP adequate})$ on the datasets where Proposed returned a form, truths outside the fractional-polynomial family (oracle on the FP library, same 5 % tolerance) | difference ≥ +10 points **and** lower 95 % limit > 0 |
# | A2-H3 | Cost of simplicity: mean $\mathrm{RAE}_{\text{Proposed}} - \mathrm{RAE}_{\text{GAM}}$ on the same returned datasets, $n \ge 300$, exact + near truths (in units of $\mathrm{Var}(f)$) | point estimate ≤ 0.01 **and** upper 95 % paired-bootstrap limit ≤ 0.01 (non-inferiority margin of one point) |
# | A2-H4 | Complexity: parameters of the returned form versus GAM effective df | description only, no threshold (the two quantities are not equivalent) |
# | A2-H5 | Informativeness of abstention: $P(\text{FSP inadequate} \mid \text{Proposed abstains}) > P(\text{FSP inadequate} \mid \text{Proposed returns})$ | logistic regression with truth, $n$ and SNR as covariates; positive coefficient with lower 95 % limit > 0; the **adjusted risk difference** (standardised over the observed covariate distribution, bootstrap CI) is reported next to the coefficient |
# | A2-H6 | Coverage and selective risk | risk–coverage plot: coverage (share of datasets answered) against selective risk (inadequate share among answers) for every method; no pass/fail. GAM, MARS and FSP always answer (coverage 1) |
#
# Adequacy, coverage and selective risk are kept apart on purpose: abstaining is not automatically a defect, and the question is how much coverage is given up for how much reliability.
#
# **Decision categories** (applied mechanically). *Supported*: the full criterion, including the interval, is met. *Not supported*: the point estimate misses the threshold, or the interval lies entirely on the wrong side of it. *Inconclusive*: the point estimate is on the right side but the interval crosses the threshold (evidence insufficient to judge, which is not the same as failure). A2-H4 and A2-H6 are descriptive.
#
# **Run rules.** Seed 5772 is used once, for this protocol. No threshold, setting or code changes after results are seen; no re-run because a result is unwelcome. If a genuine technical error is found it is documented with its effect before any re-run. The frozen sources of this section and the raw per-run outputs are stored with a SHA-256 hash (`results/a2_freeze.json`, `results/a2_raw_full.csv`). The extra returned basis functions of the MARS-like baseline on pure noise (22 % of the sanity draws) are carried into the results, not hidden behind the passing check. The open-world extension of §8.14 is **not** part of A2: the proposed method is the closed-library method of §8.15 on all 26 truths.
#
# **Not done in this environment (recorded as deviations).** There is no R here, so the check of the FSP implementation against `mfp` (original gate: ≥ 95 % agreement) cannot be run; the MARS-like baseline is an own implementation, not `earth`, and is called that in every table; sanity checks on known truths do not prove equivalence with published MARS, and the FSP-like baseline is not presented as `mfp`. SAFE, PySR and lack-of-fit tests are not part of A2 at this stage.
