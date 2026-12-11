# %% [markdown]
# #### 8.18.1 Baseline implementations and their checks (no A2 data have been generated)
#
# **GAM** (`pygam.LinearGAM`, one cubic-spline term, $\lambda$ chosen by GCV over a fixed grid, training data only; complexity = effective df).
#
# **Custom Hinge-Basis MARS-like Baseline** (this is *not* `earth` and is never called MARS without that qualifier). Design, fixed before use: basis = intercept, the linear term, and hinge pairs $\max(0, x - t)$, $\max(0, t - x)$ with knots $t$ on a grid of 25 interior quantiles of the training $x$; **forward pass** adds at each step the pair (or the linear term) that most reduces the residual sum of squares, up to 11 terms; **backward pass** removes one term at a time and keeps the subset with the smallest generalised cross-validation score $\mathrm{GCV} = \frac{\mathrm{RSS}/n}{(1 - C(M)/n)^2}$, $C(M) = M + d\,(M-1)/2$ with penalty $d = 2$. Everything, including the choice of the number of terms, uses the training data only. Known departures from published MARS: single predictor only, knots restricted to a quantile grid, no minimum-span or interaction handling.
#
# **Checks before any A2 run:** the fit must (a) use no information outside the training set (it is a function of $(x, y)$ only), (b) return an intercept-only model on pure noise in most draws, (c) place a knot near the true kink of a piecewise-linear truth, (d) stay at few terms on a straight line. These sanity checks do **not** establish equivalence with the published algorithm.

# %%
from pygam import LinearGAM, s as _gs

def gam_fit(x, y, lams=np.logspace(-3, 3, 13)):
    """GAM baseline: returns (predictor, effective df). Lambda by GCV grid search on the training data."""
    n_spl = int(min(25, max(8, len(np.unique(x)) // 2)))
    g = LinearGAM(_gs(0, n_splines=n_spl, spline_order=3)).gridsearch(np.asarray(x, float).reshape(-1, 1), y, lam=lams, progress=False)
    edf = float(g.statistics_["edof"]); return (lambda xn: g.predict(np.asarray(xn, float).reshape(-1, 1))), edf

class MarsLike:
    """Custom hinge-basis MARS-like baseline (single predictor). See the text above for the exact design."""
    def __init__(self, max_terms=11, penalty=2.0, n_knots=25): self.max_terms, self.d, self.n_knots = max_terms, penalty, n_knots
    @staticmethod
    def _cols(x, spec):
        k, t = spec; return x if k == "lin" else np.maximum(0.0, x - t) if k == "r" else np.maximum(0.0, t - x)
    def _design(self, x, specs): return np.column_stack([np.ones_like(x)] + [self._cols(x, sp) for sp in specs])
    def _rss(self, B, y):
        c, *_ = np.linalg.lstsq(B, y, rcond=None); r = y - B @ c; return float(r @ r), c
    def fit(self, x, y):
        x = np.asarray(x, float); y = np.asarray(y, float); n = len(y); kn = np.unique(np.quantile(x, np.linspace(0.05, 0.95, self.n_knots)))
        specs = []; terms = 1
        while terms < self.max_terms:
            best = None
            if ("lin", None) not in specs:
                r, _ = self._rss(self._design(x, specs + [("lin", None)]), y); best = (r, [("lin", None)])
            for t in kn:
                if ("r", t) in specs: continue
                add = [("r", t), ("l", t)]; r, _ = self._rss(self._design(x, specs + add), y)
                if best is None or r < best[0]: best = (r, add)
            if best is None: break
            specs += best[1]; terms += len(best[1])
        # backward pass over the nested sequence of single-term deletions
        def gcv(sp):
            B = self._design(x, sp); r, _ = self._rss(B, y); M = B.shape[1]; C = M + self.d * (M - 1) / 2.0
            return np.inf if C >= n else (r / n) / (1 - C / n) ** 2
        cur = list(specs); best_sp, best_g = list(cur), gcv(cur)
        while cur:
            cands = [(gcv(cur[:i] + cur[i + 1:]), i) for i in range(len(cur))]; g, i = min(cands); cur = cur[:i] + cur[i + 1:]
            if g < best_g: best_g, best_sp = g, list(cur)
        self.specs_ = best_sp; B = self._design(x, best_sp); _, self.coef_ = self._rss(B, y); self.n_terms_ = B.shape[1]; self.knots_ = sorted({round(float(t), 3) for k, t in best_sp if k != "lin"})
        return self
    def predict(self, xn): return self._design(np.asarray(xn, float), self.specs_) @ self.coef_

def mars_like_fit(x, y):
    m = MarsLike().fit(x, y); return m.predict, float(m.n_terms_), m.knots_

# ---- checks (training-data-only functions of (x, y); no A2 seed used)
_rng = np.random.default_rng(777); chk = []
noise_terms = [MarsLike().fit(_x := _rng.uniform(0, 10, 300), _rng.normal(size=300)).n_terms_ for _ in range(40)]
chk.append(("pure noise: intercept-only in ≥ 70 % of 40 draws", f"{np.mean(np.array(noise_terms) == 1):.0%}", np.mean(np.array(noise_terms) == 1) >= 0.70))
kink = []
for _ in range(40):
    xx = _rng.uniform(0, 10, 300); yy = np.where(xx < 4, 0.5 * xx, 2 + 2.0 * (xx - 4)) / 3 + _rng.normal(0, 0.2, 300); m = MarsLike().fit(xx, yy); kink.append(min([abs(t - 4) for t in m.knots_] or [9]))
chk.append(("piecewise-linear truth: a knot within 0.5 of the true kink (x = 4) in ≥ 90 % of 40 draws", f"{np.mean(np.array(kink) <= 0.5):.0%}", np.mean(np.array(kink) <= 0.5) >= 0.90))
lin_terms = [MarsLike().fit(xx := _rng.uniform(0, 10, 300), 1.5 * xx + _rng.normal(0, 1, 300)).n_terms_ for _ in range(40)]
chk.append(("straight line: median number of terms ≤ 3", f"{np.median(lin_terms):.0f}", np.median(lin_terms) <= 3))
xx = _rng.uniform(0, 10, 200); yy = np.sin(xx) + _rng.normal(0, 0.3, 200); a = MarsLike().fit(xx, yy); b = MarsLike().fit(xx.copy(), yy.copy())
chk.append(("deterministic function of the training data only", "identical" if np.allclose(a.predict(np.linspace(0, 10, 50)), b.predict(np.linspace(0, 10, 50))) else "differs", np.allclose(a.predict(np.linspace(0, 10, 50)), b.predict(np.linspace(0, 10, 50)))))
g_pred, g_edf = gam_fit(xx, yy); chk.append(("GAM: effective df of a sine curve between 4 and 20", f"{g_edf:.1f}", 4 <= g_edf <= 20))
CHK = pd.DataFrame(chk, columns=["check", "observed", "passed"]); print(CHK.to_string(index=False))
