# %% [markdown]
# ## 1. Candidate library and complexity measure
#
# The library follows proposal §4.1. All candidates are fitted on the **rescaled predictor** $u = 1 + 9\,(x - x_{\min})/(x_{\max} - x_{\min}) \in [1, 10]$,
# which makes power and logarithmic transforms well defined for any sign of $x$ (the same device Fractional Polynomials use).
# The rescaling uses only the range of $x$, never $y$.
#
# **Complexity** $k(g)$ is the *effective parameter count* (proposal §5): every regression coefficient counts 1, and every additional constant
# estimated from the data (a knot, a threshold location, a rate $k$ in $e^{-kx}$) counts 1 more. Named transforms with fixed constants
# ($\log u$, $\sqrt{u}$, $u^2$ …) count only their coefficients. Ties in $k$ are broken by an interpretability rank
# (named transform < quadratic < saturating < threshold/piecewise), never overriding a difference in $k$.
#
# | Family | Form | $k$ | rank |
# |---|---|---|---|
# | `const` | $c$ | 1 | 0 |
# | `linear` | $\beta_0 + \beta_1 u$ | 2 | 1 |
# | `log`, `sqrt`, `inv_sqrt`, `inv`, `sq`, `cube` | $\beta_0 + \beta_1\, u^{p}$, $p \in \{0(\log), \tfrac12, -\tfrac12, -1, 2, 3\}$ | 2 | 2 |
# | `quad` | $\beta_0 + \beta_1 u + \beta_2 u^2$ | 3 | 3 |
# | `sat` | $a + b\,(1 - e^{-k u'})$, $u' = (u-1)/9$ | 3 | 4 |
# | `thr` | $\beta_0 + \beta_1 u + \gamma\,\mathbb{1}(u > c)$ | 4 | 5 |
# | `pw1` | continuous piecewise linear, one knot | 4 | 5 |
# | `pw2` | continuous piecewise linear, two knots | 6 | 6 |
#
# Thresholds, knots and the saturation rate are estimated **inside each training fold** (grid search over 100 candidate cut points for `thr`, 40 for `pw1`, 12×12 knot pairs for `pw2` and 40 rates for `sat`, with least squares for the
# remaining coefficients), so their cost is honestly reflected in $k(g)$ and they never see held-out data.

# %%
@dataclass
class Cand:
    name: str
    family: str
    k: int
    rank: float
    fit: callable          # fit(u, y) -> predictor(u_new)

def rescale(x, lo, hi):
    return 1.0 + 9.0 * (np.asarray(x, float) - lo) / (hi - lo)

def _ols(B, y):
    return np.linalg.lstsq(B, y, rcond=None)[0]

def _g(u, p):
    return np.log(u) if p == 0 else u ** p

def _fit_const(u, y):
    m = float(np.mean(y)); return lambda un: np.full(np.shape(un), m)

def _fit_linear(u, y):
    b = _ols(np.column_stack([np.ones_like(u), u]), y); return lambda un: b[0] + b[1] * un

def _fit_power(p):
    def fit(u, y):
        b = _ols(np.column_stack([np.ones_like(u), _g(u, p)]), y)
        return lambda un: b[0] + b[1] * _g(un, p)
    return fit

def _fit_quad(u, y):
    b = _ols(np.column_stack([np.ones_like(u), u, u ** 2]), y); return lambda un: b[0] + b[1] * un + b[2] * un ** 2

_K_GRID = np.geomspace(0.3, 30.0, 40)
def _fit_sat(u, y):
    up = (u - 1.0) / 9.0; best = None
    for k in _K_GRID:
        B = np.column_stack([np.ones_like(u), 1.0 - np.exp(-k * up)])
        b = _ols(B, y); sse = np.sum((y - B @ b) ** 2)
        if best is None or sse < best[0]: best = (sse, k, b)
    _, k, b = best
    return lambda un: b[0] + b[1] * (1.0 - np.exp(-k * (un - 1.0) / 9.0))

_QT = np.linspace(0.10, 0.90, 100)
_Q = np.linspace(0.10, 0.90, 40)
def _fit_thr(u, y):
    best = None
    for c in np.unique(np.quantile(u, _QT)):
        B = np.column_stack([np.ones_like(u), u, (u > c).astype(float)])
        b = _ols(B, y); sse = np.sum((y - B @ b) ** 2)
        if best is None or sse < best[0]: best = (sse, c, b)
    _, c, b = best
    return lambda un: b[0] + b[1] * un + b[2] * (un > c)

def _fit_pw1(u, y):
    best = None
    for c in np.unique(np.quantile(u, _Q)):
        B = np.column_stack([np.ones_like(u), u, np.maximum(u - c, 0.0)])
        b = _ols(B, y); sse = np.sum((y - B @ b) ** 2)
        if best is None or sse < best[0]: best = (sse, c, b)
    _, c, b = best
    return lambda un: b[0] + b[1] * un + b[2] * np.maximum(un - c, 0.0)

_Q2 = np.linspace(0.10, 0.90, 12)
def _fit_pw2(u, y):
    best = None; cs = np.unique(np.quantile(u, _Q2))
    for i, j in itertools.combinations(range(len(cs)), 2):
        c1, c2 = cs[i], cs[j]
        B = np.column_stack([np.ones_like(u), u, np.maximum(u - c1, 0.0), np.maximum(u - c2, 0.0)])
        b = _ols(B, y); sse = np.sum((y - B @ b) ** 2)
        if best is None or sse < best[0]: best = (sse, (c1, c2), b)
    _, (c1, c2), b = best
    return lambda un: b[0] + b[1] * un + b[2] * np.maximum(un - c1, 0.0) + b[3] * np.maximum(un - c2, 0.0)

def build_library():
    lib = [Cand("const", "const", 1, 0, _fit_const), Cand("linear", "linear", 2, 1, _fit_linear)]
    for name, p in [("log", 0), ("sqrt", 0.5), ("inv_sqrt", -0.5), ("inv", -1), ("sq", 2), ("cube", 3)]:
        lib.append(Cand(name, name, 2, 2, _fit_power(p)))
    lib += [Cand("quad", "quad", 3, 3, _fit_quad), Cand("sat", "sat", 3, 4, _fit_sat),
            Cand("thr", "thr", 4, 5, _fit_thr), Cand("pw1", "pw1", 4, 5, _fit_pw1), Cand("pw2", "pw2", 6, 6, _fit_pw2)]
    return lib

LIB = build_library()
LIB_BY_NAME = {c.name: c for c in LIB}
print(pd.DataFrame([(c.name, c.family, c.k, c.rank) for c in LIB], columns=["name", "family", "k(g)", "tie-break rank"]).to_string(index=False))

# %% [markdown]
# ### Fractional-polynomial candidates (for the baselines of §6)
#
# FP1 and FP2 use the standard power set $S = \{-2,-1,-0.5,0,0.5,1,2,3\}$ ($0$ means $\log$). Following the counting rule above, each fitted
# exponent counts as one extra degree of freedom: FP1 has $k=3$, FP2 has $k=5$. FP1 gives 8 models, FP2 gives 36 (including repeated powers
# $u^{p}, u^{p}\log u$), 44 in total.

# %%
FP_POWERS = [-2, -1, -0.5, 0, 0.5, 1, 2, 3]

def _fp_cols(u, p1, p2=None):
    if p2 is None: return [_g(u, p1)]
    if p1 == p2:   return [_g(u, p1), _g(u, p1) * np.log(u)]
    return [_g(u, p1), _g(u, p2)]

def _fit_fp(p1, p2=None):
    def fit(u, y):
        B = np.column_stack([np.ones_like(u)] + _fp_cols(u, p1, p2)); b = _ols(B, y)
        return lambda un: np.column_stack([np.ones_like(un)] + _fp_cols(un, p1, p2)) @ b
    return fit

def build_fp_library():
    lib = []
    for p in FP_POWERS:
        lib.append(Cand(f"FP1({p:g})", "fp1", 3, 2.5, _fit_fp(p)))
    for i, p1 in enumerate(FP_POWERS):
        for p2 in FP_POWERS[i:]:
            lib.append(Cand(f"FP2({p1:g},{p2:g})", "fp2", 5, 7, _fit_fp(p1, p2)))
    return lib

FP_LIB = build_fp_library()
FP_BY_NAME = {c.name: c for c in FP_LIB}
print(f"FP library: {len(FP_LIB)} models  ({sum(c.family=='fp1' for c in FP_LIB)} FP1 + {sum(c.family=='fp2' for c in FP_LIB)} FP2)")
