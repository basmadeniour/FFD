### A1.4 Decomposition of the coverage gap: frozen specification

*Frozen on 2026-12-03 before any A1.4 code is written or run, after two rounds of independent review of earlier drafts. The frozen rule (δ = 0.05·V̂_f + 0.05·L_flex) is unchanged and nothing below is a new method. After this point definitions and settings are not changed in response to results; a technical error is documented before any re-run, and any deviation is reported as a deviation with its reason.*

#### A1.4.1 Question and nature of the result
In A1.1 and A1.3 the observed coverage of Δ_true by the one-sided bound U was 0.890 and 0.905 among accepted candidates, and 0.936 over all guided candidates in A1.3. Four mechanisms could push coverage below 0.95, and A1.1/A1.3 cannot separate them:
1. **Selection (winner's curse):** the returned candidate is one whose Δ̂ happens to be small, so Δ̂ is optimistic for it. The measure below covers guidance and acceptance together, since a returned candidate has to be guided first.
2. **Dataset-conditional versus average target:** CV estimates an average over training sets, while Δ_true is the error of the models fitted on this dataset (Bates, Hastie and Tibshirani, 2024; their theory covers a single model under ordinary least squares and does not cover the difference between two models).
3. **Sample size:** each CV model is trained on 0.9·n points; Δ_true refers to models fitted on n points.
4. **Variance:** the corrected resampled standard error SE (Nadeau–Bengio) may not match the sampling variability of Δ̂.

The residual Δ̂ − T_cv (defined below) contains two further discrepancies that are not separated from each other: the realised cross term of the test-fold noise with the difference of the two fits, which no noiseless-grid target contains, and the fact that CV evaluates at the sample's own x while the grid is uniform on [0, 10].

A1.4 is a **descriptive simulation diagnostic**. It measures how far each mechanism moves the observed coverage. It is not a test of a 95 % guarantee, it introduces no success threshold for the method, and its contrasts are not additive shares of the gap. Accepted candidates satisfy U ≤ δ (acceptance at level 0.05 is equivalent to U ≤ δ before the BH adjustment, and BH only makes it stricter), so the accepted coverage is P(T ≤ U | U ≤ δ).

#### A1.4.2 Design (fixed)
| Item | Setting |
|---|---|
| Truths, n, SNR | 19 truths × n ∈ {100, 300, 1000} × SNR ∈ {2, 8, 32} = 171 cells, as A1.1 and A1.3. For the truth "constant" the noise SD is 1 at every SNR, so its three SNR cells have the same design; this is stated, not corrected |
| Errors | i.i.d. Gaussian, homoscedastic (base design) |
| Datasets per cell | M = 100, replicates numbered 0–99; replicates 0–49 form **half A**, 50–99 form **half B**. 17,100 datasets in total |
| Seed | **17320**. Checked on 2026-12-03 against the code, logs and result files of this project: not used before. Excluded seeds: 2026, 11235, 7919, 5772, 27182, 16180, 8675, 90210, 31415, 14142, 4242 |
| Pipeline, J = 20 (10 folds × 2 repeats), probe bootstraps, noiseless grid | identical to A1.3; the frozen rule decides which candidate is returned exactly as in A1.3 |
| Errors in the run | a dataset that raises an error is recorded with its error, retried with the same seed, never dropped, and the number of such datasets is reported |

#### A1.4.3 What is recorded per dataset
For **all 13 library candidates** and the P-spline reference: Δ̂, SE, U = Δ̂ + t(J−1, 0.95)·SE, whether the candidate was guided, and whether it was the candidate returned by the frozen rule. Two targets per (dataset, candidate), both on the noiseless grid of A1.3 and both of the form MSE(ĝ_c, f) − MSE(ĝ_flex, f):
* **T_true** (Δ_true of A1.1/A1.3): models fitted on all n points of the dataset.
* **T_cv** (what CV estimates for this dataset): the mean over the dataset's own 20 CV training sets of the same quantity, computed on the very fits used by CV, with the full-data range lo, hi for the rescaling and the same reference basis as CV. No random draw is taken in this computation, so Δ̂, SE and the selection stay identical to A1.3. The training sets have n_tr = 0.9·n points (90, 270, 900).

Cell-level average, using the cell's 100 datasets and leaving the dataset itself out: **T_avgcv** = mean of T_cv over the other datasets of the cell (each CV training set is a uniform random subset of size n_tr of an i.i.d. sample, so this is the average error at training size n_tr over datasets; it is the target for the mean of Δ̂ across datasets).

Coverage indicator for a target T: 1[T ≤ U]. z_T = (T − Δ̂)/SE, so coverage means z_T ≤ t(19, 0.95) = 1.729.

#### A1.4.4 Units, sets and the cross-fitted boundary stratum
A **unit** is (cell, candidate, half h) with the datasets of half h of the cell (50 datasets). Its stratum membership is decided from the **other half** only, so that a dataset's coverage indicator is never used to decide whether it is in the stratum:
* the unit is **relevant** if, in the other half, the candidate is guided in at least 5 of the 50 datasets;
* the unit is in the **boundary stratum** if it is relevant and, in the other half, the frozen rule returns the candidate in a share of datasets between 0.05 and 0.95 inclusive.
These definitions use guidance and acceptance frequencies only, never a coverage result. The boundary stratum is where the bound has to discriminate. **All reading rules below use the boundary stratum, pooled.** The set of relevant units, the guided set (all guided candidates, as in A1.3), the accepted set (the returned candidate, as Q1 of A1.3), the macro average over cells and the strata by n, SNR and truth class are **descriptive** and have no reading rule. The accepted coverage with target T_true is the A1.4 repetition of Q1 and is shown beside A1.3 and A1.1, **never pooled with them**. Coverage over all 13 candidates is reported but not used (it contains many clearly inadequate candidates that are covered trivially).

Pooling: coverage values pool datasets over the units of the set (cells weigh by the number of members); the macro average takes the mean over cells that have at least one member, undefined cells being left out, not counted as zero.

#### A1.4.5 Quantities, contrasts and reading rules
**Classification used for every contrast D** (a coverage difference in which a positive value means lower coverage of the stated first target): *contributes* if the point estimate is at least +1 percentage point and the two-sided bootstrap interval excludes 0; *offsets* if the point estimate is at most −1 point and the interval excludes 0; *not implicated* if the whole interval lies inside (−1, +1) points; otherwise *indeterminate*. The contrasts form one family and are not adjusted for multiplicity; this is stated.

| Contrast | Mechanism | Definition |
|---|---|---|
| D_size = C(T_cv) − C(T_true) | 3: sample size (it also includes the averaging over the dataset's 20 training sets) | change from the full-fit target to the CV target of the same dataset |
| D_conditioning = C(T_avgcv) − C(T_cv) | 2: dataset-conditional versus average | change from the dataset's CV target to the over-datasets average, both at size n_tr |
| D_sel = unconditional coverage − coverage given returned, with target T_true | 1: selection | per unit with at least one returned dataset, the unconditional coverage over the unit's 50 datasets minus the coverage over the unit's returned datasets; summarised as the mean over units weighted by the number of returned datasets |

The ladder C(T_true), C(T_cv), C(T_avgcv) with D_size and D_conditioning is also reported, as descriptive values, on the accepted set and on the guided set, **because the observed gap of A1.1 and A1.3 refers to the accepted set**; on these sets the targets are unconditional, so these values are not read with the rules.

Direct winner's-curse measures per unit (descriptive, no reading rule): E[Δ̂ − T_true | returned] − E[Δ̂ − T_true] and E[T_true | returned] − E[T_true], each divided by the unit's mean SE over all its 50 datasets, pooled with weights equal to the number of returned datasets.

**Calibration of Δ̂ (boundary stratum, unit statistics over the unit's 50 datasets, then pooled with equal weight per unit):**
* r_u² = (mean SE²) / (sample variance of Δ̂, ddof = 1). **R_SE = square root of the mean of r_u² over units.** Reading: SE is *too small* if the upper limit of R_SE is below 0.90; *conservative* if its lower limit is above 1.10; *about right* if the whole interval lies inside [0.90, 1.10]; otherwise *indeterminate*. Mechanism 4 is implicated only in the first case.
* Bias of CV for its own average target = mean over units of [mean(Δ̂ − T_avgcv) / mean SE]. *Material* if the whole interval lies outside [−0.10, +0.10], *negligible* if inside, otherwise *indeterminate*.
* Descriptive, same pooling: error inflation = mean over units of [mean (Δ̂ − T)² / mean SE²] for T = T_true, T_cv and T_avgcv; the ratio Var(Δ̂ − T_cv) / Var(Δ̂ − T_true) together with the covariance term Cov(Δ̂ − T_cv, T_cv − T_true); corr(Δ̂, T_true); z_T mean and 95th percentile (numpy linear rule) for T = T_true and T_cv, on the boundary stratum and on the accepted set, to be compared with 1.729; the target noise ratio = SD of T_cv across the cell's datasets / √99 / mean SE, median and 90th percentile over units.
The numerical rules are diagnostic conventions fixed before the run, not criteria for the method.

#### A1.4.6 Uncertainty
Stratified bootstrap: datasets are resampled with replacement **within each cell and half** (50 draws per half, so that halves keep their size) with all per-candidate quantities carried along. In every replicate everything is **recomputed from scratch**: the unit strata (from the resampled other half), all coverage values and contrasts, all unit statistics, and the cell averages T_avgcv. For dataset i drawn c_i times in a replicate, its T_avgcv is (replicate cell sum of T_cv − c_i·T_cv,i) / (100 − c_i), so no copy of the dataset is in its own target and the Monte Carlo error of the cell averages enters the intervals; the dataset carries weight c_i in every sum. B = 2,000; 95 % percentile intervals; generator numpy `SeedSequence([17320, 99])`. A replicate with an empty stratum gives NaN for that quantity and is counted. The intervals treat datasets within a cell and half as independent and cells as fixed.

#### A1.4.7 What follows from the result
No change to the frozen rule follows from A1.4. If a mechanism is implicated, a remedy (for example a nested-CV interval for the difference) is a **new method version**, specified with its own criteria before any run, evaluated on a fresh seed, and not pooled with the results of the current rule. If no mechanism is implicated the result is stated as "descriptive only, no attribution". Heteroscedasticity, heavy tails and irregular x remain in A3.1.

#### A1.4.8 Run procedure
Engineering checks before the full run, none part of A1.4: unit tests of the metric and bootstrap code on synthetic data with known values (including the weights c_i, the leave-copies-out target, a unit with no returned dataset and an empty stratum); an equivalence check that recomputes eight A1.3 datasets (seed 14142) with the A1.4 code and finds the same Δ̂, SE, T_true and returned candidate for the guided candidates (A1.3 stored only those); a check that the added T_cv computation leaves Δ̂, SE and the selection unchanged; a smoke run with a different seed and a tiny grid, including a test of resumption and of the specification-hash check. Specification text, settings and code hashes are frozen in a record before the full run. No result is analysed during the run. A technical error is documented before any re-run.
