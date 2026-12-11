### A1.4 Decomposition of the coverage gap: specification

*Draft v2 (revised after an independent review of v1). Not frozen, not run. Written before any A1.4 code exists. The frozen rule (δ = 0.05·V̂_f + 0.05·L_flex) is unchanged and nothing below is a new method.*

#### A1.4.1 Question and nature of the result
In A1.1 and A1.3 the observed coverage of Δ_true by the one-sided bound U was 0.890 and 0.905 among accepted candidates, and 0.936 over all guided candidates in A1.3. Four mechanisms could push coverage below 0.95, and A1.1/A1.3 cannot separate them:
1. **Selection (winner's curse):** accepted candidates are those whose Δ̂ happens to be small, so Δ̂ is optimistic for them.
2. **Dataset-conditional versus average target:** CV estimates an average over training sets, while Δ_true is the error of the models fitted on this dataset (Bates, Hastie and Tibshirani, 2024; their theory covers a single model under ordinary least squares and does not cover the difference between two models).
3. **Sample size:** each CV model is trained on 0.9·n points; Δ_true refers to models fitted on n points.
4. **Variance:** the corrected resampled standard error SE (Nadeau–Bengio) may not match the sampling variability of Δ̂.

A fifth discrepancy is separated from these by construction: Δ̂ is computed on noisy test folds, so it contains the realised cross term of the test-fold noise with the difference of the two fits, which is absent from any noiseless-grid target; and CV evaluates at the sample's own x while the grid is uniform on [0, 10].

A1.4 is a **descriptive simulation diagnostic**. It measures how far each mechanism moves the observed coverage. It is not a test of a 95 % guarantee, it introduces no success threshold for the method, and its contrasts are not additive shares of the gap. Because accepted candidates satisfy U ≤ δ (acceptance at level 0.05 is equivalent to U ≤ δ before the BH adjustment, and BH only makes it stricter), the accepted coverage is P(T ≤ U | U ≤ δ).

#### A1.4.2 Design (fixed)
| Item | Setting |
|---|---|
| Truths, n, SNR | 19 truths × n ∈ {100, 300, 1000} × SNR ∈ {2, 8, 32} = 171 cells, as A1.1 and A1.3. For the truth "constant" the noise SD is 1 at every SNR, so its three SNR cells have the same design; this is stated, not corrected |
| Errors | i.i.d. Gaussian, homoscedastic (base design) |
| Datasets per cell | M = 100, i.e. 17,100 datasets |
| Seed | **17320**. Checked on 2026-12-03 against the code, logs and result files of this project: not used before. Excluded seeds: 2026, 11235, 7919, 5772, 27182, 16180, 8675, 90210, 31415, 14142, 4242 |
| Pipeline, J = 20 (10 folds × 2 repeats), probe bootstraps, noiseless grid | identical to A1.3; the frozen rule decides which candidate is accepted exactly as in A1.3 |
| Errors in the run | a dataset that raises an error is recorded with its error, retried with the same seed, never dropped, and the number of such datasets is reported |

#### A1.4.3 What is recorded per dataset
For **all 13 library candidates** and the P-spline reference: Δ̂, SE, U = Δ̂ + t(J−1, 0.95)·SE, whether the candidate was guided, and whether it was the candidate returned by the frozen rule. Targets, all on the noiseless grid of A1.3 and all defined as MSE(ĝ_c, f) − MSE(ĝ_flex, f):
* **T_true** (Δ_true of A1.1/A1.3): models fitted on all n points of the dataset.
* **T_cv** (what CV estimates for this dataset): the mean over the dataset's own 20 CV training sets of the same quantity, computed on the very fits used by CV. Δ̂ − T_cv is therefore the test-fold noise component only.
* **T_sub**: models fitted on one random subsample of n_tr = round(0.9·n) points of the dataset (n_tr equals the CV training size for n = 100, 300, 1000). Fitted with the **full-data** range lo, hi for the rescaling, as CV does, and with the P-spline reference on the basis of size `n_basis_for(n)` of the full n, as CV does. The subsample is drawn with its own generator `dataset_rng(*key, 998)`, so that no draw is taken from the generators that feed the CV splits and the probe, and the CV results stay identical to A1.3.

Cell-level averages are computed from the cell's M datasets, leaving out the dataset itself:
* **T_avgsub** = mean of T_sub of the other M − 1 datasets, an average over random subsamples of size n_tr scaled with the parent range. It is the target for the mean of Δ̂ across datasets.
* **T_avg** = mean of T_true of the other M − 1 datasets (the data-generating-process average of the n-fit error). Descriptive only.

Coverage indicator for a target T: 1[T ≤ U].

#### A1.4.4 Candidate sets and pair strata
* **Fixed-candidate set:** every (dataset, candidate) in a *relevant pair*, where a pair is (cell, candidate) and is relevant if the candidate is guided in at least 10 of the cell's 100 datasets (a count that does not use any coverage result). All 100 datasets of the cell contribute.
* **Boundary stratum:** relevant pairs in which the frozen rule returns the candidate in between 5 % and 95 % of the cell's 100 datasets. This stratum is fixed by acceptance frequencies only; it is where the bound has to discriminate.
* **Guided set** (all guided candidates, as in A1.3) and **accepted set** (the returned candidate, as Q1 of A1.3); the accepted coverage with target T_true is the A1.4 repetition of Q1 and is shown beside A1.3 and A1.1, **never pooled with them**.
* All 13 candidates are stored; a coverage over all 13 is reported but not used, since it contains many clearly inadequate candidates that are covered trivially.

#### A1.4.5 Quantities, contrasts and reading rules
Pooling: datasets are pooled within the set (so cells weigh by the number of members); the macro average over cells with at least one member is reported beside it, as Q1_macro in A1.3; cells with no member are undefined, not zero. The 95th percentile of z uses numpy's default linear rule; z_T = (T − Δ̂)/SE, so coverage means z_T ≤ t(19, 0.95) = 1.729.

**Ladder of targets on the fixed-candidate set and on the boundary stratum:**
| Contrast | What changes | Direction and reading rule |
|---|---|---|
| D_size = C(T_cv) − C(T_true) | models trained on n_tr instead of n, still this dataset | positive means the n versus 0.9·n mismatch lowers coverage |
| D_conditioning = C(T_avgsub) − C(T_cv) | this dataset's training sets replaced by the average over training sets, both at n_tr | positive means the dataset-conditional target lowers coverage |
| D_noise component | Δ̂ − T_cv: mean, SD and the share of the error variance of Δ̂ − T_true that it carries | descriptive |

A contrast "contributes" only if its two-sided bootstrap interval excludes 0 **and** its size is at least 1 percentage point; it is "not implicated" if the interval lies inside (−1, +1) points; otherwise "indeterminate". The contrasts form one family and are not adjusted for multiplicity; this is stated. Contrasts are computed in the same bootstrap replicates as the coverage values.

**Selection (mechanism 1), composition-standardised.** For each relevant pair p with at least one dataset where the candidate is returned: the coverage given returned minus the unconditional coverage over the cell's 100 datasets (both with target T_true). Summary S_sel = mean of these differences weighted by the number of returned datasets of each pair; implicated if its interval lies below −1 point. Direct winner's-curse measures per pair, summarised with the same weights: E[Δ̂ − T_true | returned] − E[Δ̂ − T_true] and E[T_true | returned] − E[T_true], each divided by the pooled mean SE. The guided-versus-accepted coverage gap of A1.3 is reported only as such and is **not** read as a selection effect, because the two sets differ in composition and the guided set is itself data-dependent.

**Variance (mechanism 4) and calibration of Δ̂, on the relevant pairs and on the boundary stratum, using all 100 datasets of each pair:**
* R_SE = sqrt(mean of SE²) / SD of Δ̂ across the pair's datasets (SD with ddof = 1); report the median and quartiles over pairs and the pooled version (root of the average variance over pairs);
* error inflation = mean of (Δ̂ − T)² / mean of SE², for T = T_true, T_cv, T_avgsub; pooled over pairs;
* bias of CV for its own average target = mean of (Δ̂ − T_avgsub) / mean of SE, pooled; "material" if its whole interval lies outside ±0.10, "negligible" if inside, otherwise indeterminate;
* corr(Δ̂, T_true) pooled within pairs, and SD of T_true relative to SD of Δ̂;
* target noise ratio = SD of T_sub across a cell's datasets / √99 / mean SE, with its median and 90th percentile over pairs (for T_avg use T_true). If the 90th percentile exceeds 0.25, the contrasts that use T_avgsub are reported as imprecise.
Mechanism 4 is "implicated" only if the pooled R_SE of the boundary stratum has its whole interval below 0.90 **and** the error inflation for T_avgsub has its whole interval above 1.2; "not implicated" if the R_SE interval lies inside (0.90, 1.10); otherwise "indeterminate". The numerical rules in this subsection are diagnostic conventions fixed before the run, not criteria for the method.

Descriptive strata (no reading rules): by n, by SNR, by truth class, for the coverage values and the contrasts.

#### A1.4.6 Uncertainty
Stratified bootstrap: datasets are resampled with replacement within each cell (cell size 100 kept) with all per-candidate quantities carried along. In every replicate everything is **recomputed from scratch**, including the leave-one-out cell averages: for a drawn dataset i the target is (replicate cell sum of the target − its own value) / (M − 1), so the Monte Carlo error of the cell averages enters the intervals. Pair strata (relevant, boundary) are fixed from the original sample and not recomputed. B = 2,000; 95 % percentile intervals; generator numpy `SeedSequence([17320, 99])`. Intervals treat datasets within a cell as independent and cells as fixed.

#### A1.4.7 What follows from the result
No change to the frozen rule follows from A1.4. If the diagnostic implicates a mechanism, a remedy (for example a nested-CV interval for the difference) is a **new method version**, specified with its own criteria before any run, evaluated on a fresh seed, and not pooled with the results of the current rule. If no mechanism is implicated the result is stated as "descriptive only, no attribution". Heteroscedasticity, heavy tails and irregular x remain in A3.1.

#### A1.4.8 Run procedure
Engineering checks before the full run, none part of A1.4: unit tests of the metric and bootstrap code on synthetic data with known coverage, including the per-candidate bootstrap and a cell with no returned candidate; an equivalence check that recomputes eight A1.3 datasets (seed 14142) with the A1.4 code and finds the same Δ̂, SE, T_true and returned candidate for the guided candidates (A1.3 stored only those); a check that T_cv is consistent with the recorded CV (Δ̂ and SE unchanged by the added computation); a smoke run with a different seed and a tiny grid, including a test of resumption and of the specification-hash check. Specification text, settings and code hashes are frozen in a record before the full run. No result is analysed during the run. A technical error is documented before any re-run.
