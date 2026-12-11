# %% [markdown]
# ## 10. Phase 2 prototype: additive model via backfitting
#
# Proposal §8 extends the pipeline to several predictors through **additive** models $y = \beta_0 + \sum_j f_j(x_j) + \varepsilon$ fitted by backfitting: for predictor $j$ the **partial residual**
# $r_j = y - \beta_0 - \sum_{k \ne j} \hat f_k(x_k)$ is passed through the *same* pipeline (probe, shape, candidates, acceptance), the result replaces $\hat f_j$, and the cycle repeats.
#
# This is a **prototype**: it demonstrates the mechanism on a three-predictor example with correlated predictors. It does **not** implement the mandatory additivity diagnostic
# (Friedman's $H$-statistic, §8.2), concurvity measures, or any treatment of interactions (future work, §12.3). Those are required before drawing conclusions from Phase 2.
#
# **Example.** Truth $y = f_1(x_1) + f_2(x_2) + f_3(x_3) + \varepsilon$ with $f_1$ linear, $f_2$ logarithmic, $f_3$ quadratic (each standardised and scaled by $1/\sqrt3$), $\sigma = 0.5$, $n = 800$,
# predictors correlated with $\rho = 0.3$ through a Gaussian copula.

# %%
from scipy.stats import norm

P2_TRUTH = ["linear", "log", "quadratic"]

def make_additive(n, rho, rng, noise=0.5):
    cov = np.full((3, 3), rho) + (1 - rho) * np.eye(3)
    X = 10 * norm.cdf(rng.multivariate_normal(np.zeros(3), cov, n))
    f = sum(true_curve(nm, X[:, j]) for j, nm in enumerate(P2_TRUTH)) / np.sqrt(3)
    return X, f + rng.normal(0, noise, n), f

def backfit(X, y, cfg, cycles=3, rng=None, adaptive=True):
    """adaptive=True: proposed pipeline inside each backfitting step; adaptive=False: flexible P-spline in each step."""
    rng = rng or np.random.default_rng(0); n, p = X.shape; b0 = y.mean()
    fit_j = [lambda xn: np.zeros_like(xn) for _ in range(p)]; f_hat = np.zeros((n, p)); history = []
    for cyc in range(cycles):
        for j in range(p):
            r = y - b0 - f_hat.sum(1) + f_hat[:, j]
            lo, hi = X[:, j].min(), X[:, j].max()
            if adaptive:
                res = select_form(X[:, j], r, cfg, rng)
                pred = res["predictor"] or (lambda xn, q=res["probe"]["fit"]: q.predict((xn - lo) / (hi - lo)))
                label = res["decision"]["selected"] or "UNRESOLVED"
            else:
                m = PSplineBasis(0.0, 1.0, n_basis_for(n, cfg)).fit((X[:, j] - lo) / (hi - lo), r)
                pred = lambda xn, m=m, lo=lo, hi=hi: m.predict((xn - lo) / (hi - lo)); label = "flexible"
            fj = pred(X[:, j]); mu = fj.mean(); f_hat[:, j] = fj - mu
            fit_j[j] = (lambda xn, pred=pred, mu=mu: pred(xn) - mu); history.append(dict(cycle=cyc + 1, predictor=f"x{j + 1}", selected=label))
    return (lambda Xn: b0 + sum(fit_j[j](Xn[:, j]) for j in range(p))), pd.DataFrame(history)

rng = np.random.default_rng(CFG.seed + 9)
X2, y2, f2 = make_additive(800, 0.3, rng); Xt, yt, ft = make_additive(3000, 0.3, np.random.default_rng(CFG.seed + 10))
print("predictor correlations:\n", np.round(np.corrcoef(X2.T), 2))

t0 = time.time(); model_a, hist_a = backfit(X2, y2, Config(n_boot=40), cycles=3, rng=np.random.default_rng(1), adaptive=True)
model_f, _ = backfit(X2, y2, Config(n_boot=40), cycles=3, rng=np.random.default_rng(1), adaptive=False)
lin_b = np.linalg.lstsq(np.column_stack([np.ones(len(X2)), X2]), y2, rcond=None)[0]; model_l = lambda Xn: lin_b[0] + Xn @ lin_b[1:]
print(f"fitted in {time.time() - t0:.1f}s\n")
print("Selected form per predictor and cycle  (truth: x1 linear, x2 log, x3 quadratic):")
print(hist_a.pivot(index="cycle", columns="predictor", values="selected").to_string())
rmse = lambda m: float(np.sqrt(np.mean((m(Xt) - ft) ** 2)))
print("\nRMSE against the noise-free truth on 3000 held-out points:")
print(pd.Series({"proposed (adaptive forms)": rmse(model_a), "flexible additive (P-splines)": rmse(model_f), "linear additive": rmse(model_l)}).round(3).to_string())
