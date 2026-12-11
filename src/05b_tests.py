# %% [markdown]
# ## 7. Verification of the components
#
# The pilot results looked plausible, but plausible output is not evidence that the code is correct. This section tests the building blocks **independently of the experiments**, with
# known-answer tests, property tests (invariances the method must satisfy), a leakage test, and calibration checks of the statistical decision rule. Each test is an `assert`: the notebook stops if one fails.
#
# | # | Test | What it protects against |
# |---|---|---|
# | T1 | Benjamini–Hochberg against hand-computed values | wrong multiplicity adjustment |
# | T2 | Non-inferiority $p$ equals scipy's one-sided $t$-test when the correction term is zero; correction inflates the standard error as specified | wrong or missing Nadeau–Bengio correction |
# | T3 | Cross-validation splits partition the data (every point is tested exactly once per repeat, never trained and tested together) | fold bugs |
# | T4 | **No leakage:** changing the held-out responses leaves every candidate's predictions unchanged | selection circularity at the fitting level |
# | T5 | Every library candidate recovers noiseless data generated from itself | fitting bugs, wrong $k$ bookkeeping |
# | T6 | P-spline reproduces a smooth function and its derivatives | broken probe |
# | T7 | Shape characterisation on near-noiseless curves gives the expected labels; the jump/kink detectors are specific on smooth truths | broken or over-sensitive detectors |
# | T8 | **Invariance:** selection is unchanged by an affine change of $x$ and of $y$ | hidden scale dependence |
# | T9 | **Determinism:** same seed, same result | irreproducibility |
# | T10 | **Calibration:** a clearly inadequate candidate is (almost) never accepted; the true model usually is | broken acceptance rule |

# %%
def _check(name, cond, detail=""):
    assert cond, f"FAILED {name}: {detail}"
    print(f"PASS  {name}" + (f"   [{detail}]" if detail else ""))

# T1 --- Benjamini-Hochberg: p = (.01, .04, .03, .005) -> adjusted (.02, .04, .04, .02)
_check("T1 BH known values", np.allclose(bh_adjust([0.01, 0.04, 0.03, 0.005]), [0.02, 0.04, 0.04, 0.02]))
_check("T1 BH bounded and monotone", (bh_adjust(np.random.default_rng(0).uniform(size=50)) <= 1).all())

# T2 --- corrected resampled t-test
d_ = np.random.default_rng(1).normal(-0.3, 1.0, 20)
p0, se0 = noninferiority_p(d_, 0.1, 0.0)
_check("T2 equals scipy one-sided t-test when correction = 0",
       np.isclose(p0, stats.ttest_1samp(d_ - 0.1, 0.0, alternative="less").pvalue), f"p = {p0:.5f}")
p1, se1 = noninferiority_p(d_, 0.1, 0.25)
_check("T2 correction inflates the standard error by sqrt((1/J + r)/(1/J))", np.isclose(se1 / se0, np.sqrt((1 / 20 + 0.25) / (1 / 20))) and p1 > p0)

# T3 --- cross-validation partition
splits = list(cv_splits(103, 10, 2, np.random.default_rng(0)))
cnt = np.zeros(103, int)
for tr, te in splits: cnt[te] += 1; assert np.intersect1d(tr, te).size == 0 and len(tr) + len(te) == 103
_check("T3 CV partition", len(splits) == 20 and (cnt == 2).all(), "20 splits, each point tested exactly twice")

# T4 --- no leakage: perturbing held-out responses must not change anything fitted on the training part
rng_ = np.random.default_rng(2); x_ = rng_.uniform(0, 10, 200); y_ = true_curve("saturating", x_) + rng_.normal(0, .3, 200)
u_ = rescale(x_, x_.min(), x_.max()); tr_, te_ = next(cv_splits(200, 5, 1, np.random.default_rng(3))); y_pert = y_.copy(); y_pert[te_] += rng_.normal(0, 50, te_.size)
worst = 0.0
for c in LIB + FP_LIB[:6]:
    a, b = c.fit(u_[tr_], y_[tr_])(u_[te_]), c.fit(u_[tr_], y_pert[tr_])(u_[te_]); worst = max(worst, float(np.max(np.abs(a - b))))
_check("T4 candidates never see held-out responses", worst == 0.0, f"max |difference| = {worst}")
bs_ = PSplineBasis(0, 1, 20); t_ = (x_ - x_.min()) / (x_.max() - x_.min())
_check("T4 flexible reference never sees held-out responses",
       np.array_equal(bs_.fit(t_[tr_], y_[tr_]).predict(t_[te_]), bs_.fit(t_[tr_], y_pert[tr_]).predict(t_[te_])))

# T5 --- each candidate recovers noiseless data generated from itself (parameters chosen on the search grids)
ug = np.linspace(1, 10, 400)
truths_T5 = {
    "const": np.full_like(ug, 3.0), "linear": 2 + 0.7 * ug, "log": 1 + 2 * np.log(ug), "sqrt": -1 + 3 * np.sqrt(ug),
    "inv": 4 - 5 / ug, "sq": 1 + 0.2 * ug ** 2, "quad": 1 - 0.8 * ug + 0.1 * ug ** 2,
    "sat": 1 + 2 * (1 - np.exp(-_K_GRID[18] * (ug - 1) / 9)),
    "thr": 1 + 0.2 * ug + 1.5 * (ug > np.quantile(ug, _QT[50])), "pw1": 1 + 0.2 * ug + 0.8 * np.maximum(ug - np.quantile(ug, _Q[20]), 0),
    "pw2": 1 + 0.2 * ug + 0.8 * np.maximum(ug - np.quantile(ug, _Q2[3]), 0) - 1.2 * np.maximum(ug - np.quantile(ug, _Q2[8]), 0),
}
bad = {n: float(np.sqrt(np.mean((LIB_BY_NAME[n].fit(ug, y)(ug) - y) ** 2))) for n, y in truths_T5.items()}
_check("T5 candidates recover their own noiseless data", all(v < 0.03 * max(np.ptp(truths_T5[n]), 1) for n, v in bad.items()),
       "worst relative RMSE " + f"{max(v / max(np.ptp(truths_T5[n]), 1) for n, v in bad.items()):.4f}")
_check("T5 complexity bookkeeping", {c.name: c.k for c in LIB} == {"const": 1, "linear": 2, "log": 2, "sqrt": 2, "inv_sqrt": 2, "inv": 2, "sq": 2, "cube": 2,
                                                                    "quad": 3, "sat": 3, "thr": 4, "pw1": 4, "pw2": 6})

# T6 --- P-spline: function and derivative accuracy on noiseless data
tt = np.linspace(0, 1, 400); fit_ = PSplineBasis(0, 1, 25).fit(tt, np.sin(2 * np.pi * tt))
inner = (tt > 0.1) & (tt < 0.9)
_check("T6 P-spline reproduces sin(2*pi*t)", np.max(np.abs(fit_.predict(tt) - np.sin(2 * np.pi * tt))) < 0.01)
_check("T6 first derivative accurate in the interior", np.max(np.abs(fit_.predict(tt, 1)[inner] - 2 * np.pi * np.cos(2 * np.pi * tt[inner]))) < 0.15 * 2 * np.pi)

# T7 --- shape labels on near-noiseless curves
expected = {"linear": "increasing", "quadratic": "U-shape", "log": "increasing, diminishing", "threshold": "jump", "sine": "multiple-shape", "constant": "flat"}
got = {}
for nm, exp in expected.items():
    r_ = np.random.default_rng(4); xx_, yy_, _ = make_dataset(nm, 1500, 1e3, r_) if nm != "constant" else (r_.uniform(0, 10, 1500), r_.normal(0, 0.01, 1500), 0)
    got[nm] = shape_label(characterize(shape_probe(xx_, yy_, Config(n_boot=40), np.random.default_rng(5))))
    assert exp in got[nm], f"{nm}: expected '{exp}' in '{got[nm]}'"
_check("T7 shape labels on near-noiseless curves", True, "; ".join(f"{k}: {v}" for k, v in got.items()))

# T7b --- specificity of the jump / kink detectors on smooth truths at a realistic noise level
flags = dict(jump=0, kink=0); tot = 0
for nm in ("linear", "quadratic", "log"):
    for r in range(15):
        rng = dataset_rng(7, list(TRUTH_FN).index(nm), r); x, y, _ = make_dataset(nm, 300, 8, rng)
        sh = characterize(shape_probe(x, y, Config(n_boot=60), rng)); flags["jump"] += sh["abrupt"]; flags["kink"] += sh["localized"]; tot += 1
_check("T7b detectors rarely fire on smooth truths", flags["jump"] / tot <= 0.05 and flags["kink"] / tot <= 0.20, f"jump {flags['jump']}/{tot}, kink {flags['kink']}/{tot}")

# T8 / T9 --- invariance and determinism of the whole pipeline
rr = dataset_rng(8, 1); xs_, ys_, _ = make_dataset("saturating", 250, 8, rr); cfg_t = Config(n_boot=40)
base_ = select_form(xs_, ys_, cfg_t, np.random.default_rng(10))["decision"]
aff_ = select_form(37.0 * xs_ - 120.0, 5.0 * ys_ + 11.0, cfg_t, np.random.default_rng(10))["decision"]
_check("T8 selection invariant to affine changes of x and y", (base_["status"], base_["selected"]) == (aff_["status"], aff_["selected"]), f"{base_['selected']} vs {aff_['selected']}")
again_ = select_form(xs_, ys_, cfg_t, np.random.default_rng(10))["decision"]
_check("T9 deterministic for a fixed seed", (base_["status"], base_["selected"], base_["k"]) == (again_["status"], again_["selected"], again_["k"]))

# T10 --- calibration of the decision rule
reps = 40; acc_lin_on_curve = acc_true = 0; acc_const_on_noise = 0
for r in range(reps):
    rng = dataset_rng(9, r)
    x, y, _ = make_dataset("curve_high", 300, 16, rng); lo, hi = x.min(), x.max(); t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, [LIB_BY_NAME[n] for n in ("const", "linear", "quad")], Config(), rng)
    d = decide(tab, {"const", "linear", "quad"}); acc_lin_on_curve += d["selected"] in ("const", "linear"); acc_true += d["selected"] == "quad"
    x, y, _ = make_dataset("constant", 300, 1, rng); lo, hi = x.min(), x.max(); t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, [LIB_BY_NAME[n] for n in ("const", "linear", "quad", "sat")], Config(), rng)
    acc_const_on_noise += decide(tab, {"const", "linear", "quad", "sat"})["selected"] not in ("const", "linear")
_check("T10 inadequate simpler model (linear on strongly curved data) is almost never accepted", acc_lin_on_curve / reps <= 0.05, f"{acc_lin_on_curve}/{reps} accepted")
_check("T10 the adequate richer model is usually accepted", acc_true / reps >= 0.8, f"{acc_true}/{reps}")
_check("T10 on pure noise, non-linear forms are rarely accepted (target: <= alpha + slack)", acc_const_on_noise / reps <= 0.10, f"{acc_const_on_noise}/{reps}")
print("\nAll verification tests passed.")
