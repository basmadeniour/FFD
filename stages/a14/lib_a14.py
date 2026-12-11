import os, sys, time, warnings, itertools, json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import BSpline
from joblib import Parallel, delayed

warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 160, "display.max_columns", 30, "display.precision", 3)

RUN_MODE = os.environ.get("FFD_MODE", "demo")          # smoke | demo | full
RESULTS_DIR = Path("results"); RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)
N_JOBS = max(1, min(os.cpu_count() or 1, 8))

INK, ACC, WIN, MUT, REF = "#16213A", "#17697A", "#D9822B", "#5B6477", "#8A93A6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUT, "ytick.color": MUT,
    "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 10, "legend.frameon": False,
})

@dataclass(frozen=True)
class Config:
    seed: int = 2026
    # acceptance (proposal §6)
    delta_rel: float = 0.05
    alpha: float = 0.05
    cv_folds: int = 10
    cv_repeats: int = 2
    # Shape Probe (proposal §3.2-3.3)
    n_boot: int = 100
    n_basis_max: int = 25
    grid_size: int = 200
    band_level: float = 0.95
    trim: float = 0.05
    min_region: float = 0.10
    trend_ratio: float = 1.6
    abrupt_ratio: float = 5.0
    localized_ratio: float = 3.0
    # evaluation only
    rae_tol: float = 0.05

CFG = Config()
print(f"mode={RUN_MODE}  jobs={N_JOBS}  python={sys.version.split()[0]}")
print(f"numpy={np.__version__}  scipy={__import__('scipy').__version__}  pandas={pd.__version__}  matplotlib={matplotlib.__version__}")
print(CFG)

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

TRUTH_FN = {
    # exact
    "constant":         lambda t: np.zeros_like(t),
    "linear":           lambda t: t,
    "quadratic":        lambda t: (t - 0.4) ** 2,
    "log":              lambda t: np.log1p(9 * t),
    "saturating":       lambda t: 1 - np.exp(-5 * t),
    "threshold":        lambda t: 0.5 * t + (t > 0.5),
    "piecewise":        lambda t: 0.4 * t + 1.6 * np.maximum(t - 0.5, 0),
    # near
    "gompertz":         lambda t: np.exp(-4 * np.exp(-8 * t)),
    "michaelis_menten": lambda t: t / (0.15 + t),
    "log_shift":        lambda t: np.log(0.2 + t),
    "exp_growth":       lambda t: np.exp(3 * t),
    "cubic_S":          lambda t: (t - 0.5) ** 3 + 0.3 * (t - 0.5),
    "sigmoid_steep":    lambda t: 1 / (1 + np.exp(-20 * (t - 0.5))),
    "pw_mild":          lambda t: t + 0.5 * np.maximum(t - 0.6, 0),
    "curve_low":        lambda t: t + 0.05 * 4 * (t - 0.5) ** 2,
    "curve_mid":        lambda t: t + 0.15 * 4 * (t - 0.5) ** 2,
    "curve_high":       lambda t: t + 0.40 * 4 * (t - 0.5) ** 2,
    # far
    "sine":             lambda t: np.sin(4 * np.pi * t),
    "bump":             lambda t: np.exp(-(t - 0.5) ** 2 / (2 * 0.08 ** 2)),
}
TRUTH_CLASS = {k: ("exact" if i < 7 else "near" if i < 17 else "far") for i, k in enumerate(TRUTH_FN)}
EXACT = [k for k, v in TRUTH_CLASS.items() if v == "exact"]
NEAR = [k for k, v in TRUTH_CLASS.items() if v == "near"]
FAR = [k for k, v in TRUTH_CLASS.items() if v == "far"]
TRUTH_FAMILY = {"constant": "const", "linear": "linear", "quadratic": "quad", "log": "log", "saturating": "sat",
                "threshold": "thr", "piecewise": "pw1"}
IN_LIBRARY = EXACT                         # kept for readability in the analysis code
OUT_LIBRARY = FAR
DIMIN = {"log", "sqrt", "inv_sqrt", "inv", "sat"}
GROUPS = {"const": {"const"}, "linear": {"linear"}, "quad": {"quad"}, "log": DIMIN, "sat": DIMIN,
          "thr": {"thr"}, "pw1": {"pw1", "pw2"}}

_TG = np.linspace(0, 1, 2001)
_STD = {k: (fn(_TG).mean(), fn(_TG).std()) for k, fn in TRUTH_FN.items()}

def true_curve(name, x):
    """Standardised true curve evaluated at x in [0, 10]."""
    mu, sd = _STD[name]
    f = TRUTH_FN[name](np.asarray(x, float) / 10.0)
    return (f - mu) / sd if sd > 0 else f

def make_dataset(name, n, snr, rng):
    x = rng.uniform(0, 10, n)
    sigma = 1.0 if name == "constant" else 1.0 / np.sqrt(snr)
    y = true_curve(name, x) + rng.normal(0, sigma, n)
    return x, y, sigma

def dataset_rng(*keys, seed=None):
    """Deterministic per-dataset generator: every dataset is reproducible from (seed, keys)."""
    return np.random.default_rng(np.random.SeedSequence([CFG.seed if seed is None else seed, *keys]))

def oracle_table(rae_tol=CFG.rae_tol):
    """Best achievable approximation of each noiseless truth by the proposal's library and by the FP library."""
    xg = np.linspace(0, 10, 2000); u = rescale(xg, 0, 10); rows = []
    for name in TRUTH_FN:
        f = true_curve(name, xg); denom = f.var() if f.var() > 0 else 1.0; rec = dict(truth=name, cls=TRUTH_CLASS[name])
        for tag, lib in (("LIB", LIB), ("FP", [c for c in LIB[:2]] + FP_LIB)):
            raes = {c.name: float(np.mean((c.fit(u, f)(u) - f) ** 2) / denom) for c in lib}
            best = min(raes, key=raes.get); adequate = [c for c in lib if raes[c.name] <= rae_tol]
            rec[f"best_{tag}"] = best; rec[f"rae_{tag}"] = raes[best]
            rec[f"simplest_{tag}"] = min(adequate, key=lambda c: (c.k, c.rank)).name if adequate else None
        rec["rae_linear"] = float(np.mean((LIB_BY_NAME["linear"].fit(u, f)(u) - f) ** 2) / denom)
        rows.append(rec)
    return pd.DataFrame(rows).set_index("truth")

ORACLE = oracle_table()
ORACLE["representable_LIB"] = ORACLE["rae_LIB"] <= CFG.rae_tol; ORACLE["representable_FP"] = ORACLE["rae_FP"] <= CFG.rae_tol
print("Representability oracle: best achievable relative error (noiseless fit) and the simplest adequate library member")
print(ORACLE[["cls", "best_LIB", "rae_LIB", "simplest_LIB", "representable_LIB", "rae_FP", "representable_FP", "rae_linear"]].round(4).to_string())

# --- quick look at all truths
fig, axes = plt.subplots(4, 5, figsize=(14, 9), sharex=True)
for ax, name in zip(axes.ravel(), TRUTH_FN):
    rng = dataset_rng(0, list(TRUTH_FN).index(name))
    x, y, s = make_dataset(name, 300, 8, rng)
    ax.scatter(x, y, s=5, color=REF, alpha=.4, lw=0)
    xx = np.linspace(0, 10, 400); ax.plot(xx, true_curve(name, xx), color={"exact": ACC, "near": WIN, "far": INK}[TRUTH_CLASS[name]], lw=2.2)
    ax.set_title(f"{name}", fontsize=9, color={"exact": ACC, "near": WIN, "far": INK}[TRUTH_CLASS[name]])
for ax in axes.ravel()[len(TRUTH_FN):]: ax.axis("off")
fig.suptitle("Synthetic ground truths (SNR = 8, n = 300). Teal = exact, orange = near, dark = far from the library", fontweight="bold", color=INK)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig01_truths.png"); plt.show()

class PSplineBasis:
    """Cubic P-spline on [lo, hi] with second-order difference penalty and GCV smoothing."""
    def __init__(self, lo, hi, n_basis, degree=3):
        self.lo, self.hi, self.k, self.nb = lo, hi, degree, n_basis
        self.t = np.r_[[lo] * degree, np.linspace(lo, hi, n_basis - degree + 1), [hi] * degree]
        D = np.diff(np.eye(n_basis), 2, axis=0); self.P = D.T @ D
        self._lam_grid = np.logspace(-7, 2, 30)

    def design(self, x):
        return BSpline.design_matrix(np.clip(np.asarray(x, float), self.lo, self.hi), self.t, self.k).toarray()

    def fit(self, x, y):
        B = self.design(x); BtB, Bty, n = B.T @ B, B.T @ y, len(y)
        scale = np.trace(BtB) / np.trace(self.P); best = None
        for l in self._lam_grid * scale:
            A = BtB + l * self.P + 1e-9 * np.eye(self.nb)
            beta = np.linalg.solve(A, Bty)
            edf = np.trace(np.linalg.solve(A, BtB))
            gcv = n * np.sum((y - B @ beta) ** 2) / max(n - edf, 1e-6) ** 2
            if best is None or gcv < best[0]: best = (gcv, beta, edf, l)
        _, beta, edf, l = best
        return PSplineFit(self, beta, edf, l)

class PSplineFit:
    def __init__(self, basis, beta, edf, lam):
        self.basis, self.beta, self.edf, self.lam = basis, beta, edf, lam
        self._spl = BSpline(basis.t, beta, basis.k)
        self._d = {0: self._spl, 1: self._spl.derivative(1), 2: self._spl.derivative(2)}
    def predict(self, x, nu=0):
        return self._d[nu](np.clip(np.asarray(x, float), self.basis.lo, self.basis.hi))

def n_basis_for(n, cfg=CFG):
    return int(np.clip(n // 6, 8, cfg.n_basis_max))

def shape_probe(x, y, cfg=CFG, rng=None):
    """Fit the probe and bootstrap bands for f, f', f'' on a grid over the observed range (t = rescaled x in [0, 1])."""
    rng = rng or np.random.default_rng(cfg.seed)
    lo, hi = float(np.min(x)), float(np.max(x)); t = (x - lo) / (hi - lo); n = len(t)
    basis = PSplineBasis(0.0, 1.0, n_basis_for(n, cfg)); g = np.linspace(0, 1, cfg.grid_size)
    base = basis.fit(t, y)
    F, D1, D2 = [np.empty((cfg.n_boot, cfg.grid_size)) for _ in range(3)]
    for b in range(cfg.n_boot):
        idx = rng.integers(0, n, n); m = basis.fit(t[idx], y[idx])
        F[b], D1[b], D2[b] = m.predict(g), m.predict(g, 1), m.predict(g, 2)
    qlo, qhi = (1 - cfg.band_level) / 2, 1 - (1 - cfg.band_level) / 2
    out = dict(grid=g, lo=lo, hi=hi, fit=base, edf=base.edf, lam=base.lam,
               f=base.predict(g), d1=base.predict(g, 1), d2=base.predict(g, 2))
    for key, M in (("f", F), ("d1", D1), ("d2", D2)):
        out[key + "_lo"], out[key + "_hi"] = np.quantile(M, [qlo, qhi], axis=0)
    return out

def plot_probe(probe, x, y, ax=None, title=None):
    lo, hi = probe["lo"], probe["hi"]; xs = lo + probe["grid"] * (hi - lo)
    ax = ax or plt.gca()
    ax.scatter(x, y, s=6, color=REF, alpha=.4, lw=0)
    ax.fill_between(xs, probe["f_lo"], probe["f_hi"], color=ACC, alpha=.18, lw=0, label="95% bootstrap band")
    ax.plot(xs, probe["f"], color=ACC, lw=2.2, label=f"Shape Probe (edf = {probe['edf']:.1f})")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title(title or "Shape Probe"); return ax

# --- demonstration on a saturating relationship
rng = dataset_rng(1, 0)
x_demo, y_demo, _ = make_dataset("saturating", 300, 8, rng)
t0 = time.time(); probe_demo = shape_probe(x_demo, y_demo, CFG, rng); print(f"probe time: {time.time() - t0:.2f}s")
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
plot_probe(probe_demo, x_demo, y_demo, axes[0], "Estimated relationship"); axes[0].legend(fontsize=8)
xs = probe_demo["lo"] + probe_demo["grid"] * (probe_demo["hi"] - probe_demo["lo"])
for ax, key, ttl in ((axes[1], "d1", "First derivative  f′(t)"), (axes[2], "d2", "Second derivative  f″(t)")):
    ax.fill_between(xs, probe_demo[key + "_lo"], probe_demo[key + "_hi"], color=ACC, alpha=.2, lw=0)
    ax.plot(xs, probe_demo[key], color=ACC, lw=2); ax.axhline(0, color=MUT, lw=.8, ls="--"); ax.set_title(ttl); ax.set_xlabel("x")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig02_probe_demo.png"); plt.show()

def _kept_signs(sign, min_len):
    nz = sign[sign != 0]
    if nz.size == 0: return []
    starts = np.flatnonzero(np.r_[True, nz[1:] != nz[:-1]]); ends = np.r_[starts[1:], nz.size]
    out = []
    for s, e in zip(starts, ends):
        if e - s >= min_len:
            if out and out[-1][0] == nz[s]: out[-1] = (nz[s], out[-1][1] + e - s)
            else: out.append((nz[s], e - s))
    return out

def _sign_band(lo_, hi_):
    return np.where(lo_ > 0, 1, np.where(hi_ < 0, -1, 0))

def _spike(d, signif, g, ratio, max_width):
    """Narrow spike of |d| inside the interior window [0.15, 0.85], significant at its peak, large relative to the median.
    The window excludes the boundaries, where spline derivatives are least reliable; the peak must also sit away from the window edge."""
    w = (g >= 0.15) & (g <= 0.85); a = np.abs(d[w]); s = signif[w]
    if a.size == 0 or a.max() <= 0: return False
    i = a.argmax(); pos = i / (a.size - 1)
    if not (0.10 <= pos <= 0.90): return False
    return bool(a[i] >= ratio * max(np.median(a), 1e-12) and (a >= 0.5 * a[i]).mean() <= max_width and s[i])

def characterize(probe, cfg=CFG):
    g = probe["grid"]; m = (g >= cfg.trim) & (g <= 1 - cfg.trim); min_len = max(2, int(cfg.min_region * m.sum()))
    s1 = _sign_band(probe["d1_lo"], probe["d1_hi"])[m]; s2 = _sign_band(probe["d2_lo"], probe["d2_hi"])[m]
    seq1 = [s for s, _ in _kept_signs(s1, min_len)]; seq2 = [s for s, _ in _kept_signs(s2, min_len)]
    n_turn = max(len(seq1) - 1, 0)
    monotone = "flat" if not seq1 else ("increasing" if seq1 == [1] else "decreasing" if seq1 == [-1] else "non-monotone")
    turn = None
    if n_turn == 1: turn = "U" if seq1 == [-1, 1] else "inverted-U"
    elif n_turn > 1: turn = "multiple"
    curv = "none" if not seq2 else ("convex" if seq2 == [1] else "concave" if seq2 == [-1] else "mixed")
    a1 = np.abs(probe["d1"][m]); third = max(len(a1) // 3, 1)
    ratio = a1[:third].mean() / max(a1[-third:].mean(), 1e-12)
    trend = None
    if monotone in ("increasing", "decreasing"):
        trend = "diminishing" if ratio > cfg.trend_ratio else "accelerating" if ratio < 1 / cfg.trend_ratio else "steady"
    sig1 = _sign_band(probe["d1_lo"], probe["d1_hi"]) != 0; sig2 = _sign_band(probe["d2_lo"], probe["d2_hi"]) != 0
    abrupt = _spike(probe["d1"], sig1, g, cfg.abrupt_ratio, 0.30)
    localized = _spike(probe["d2"], sig2, g, cfg.localized_ratio, 0.40)
    return dict(monotone=monotone, n_turn=n_turn, turn=turn, curvature=curv, trend=trend, abrupt=abrupt, localized=localized)

def propose(shape):
    """Shape -> candidate families (proposal section 4.2), plus the const/linear anchors."""
    s = {"const", "linear"}
    if shape["abrupt"] or shape["localized"]: s |= {"thr", "pw1", "pw2"}
    if shape["n_turn"] == 0:
        if shape["trend"] == "diminishing":    s |= {"log", "sqrt", "inv_sqrt", "inv", "sat", "quad", "pw1"}
        elif shape["trend"] == "accelerating": s |= {"quad", "sq", "cube", "pw1"}   # pw1: a hinge also accelerates
        if shape["curvature"] == "mixed":      s |= {"pw1", "pw2"}
    elif shape["n_turn"] == 1:                 s |= {"quad"}
    else:                                      s |= {"pw2"}      # several turning points: piecewise, else UNRESOLVED
    return s

def shape_label(sh):
    parts = [sh["monotone"] if sh["turn"] is None else sh["turn"] + "-shape"]
    if sh["trend"] in ("diminishing", "accelerating"): parts.append(sh["trend"])
    if sh["curvature"] != "none": parts.append(sh["curvature"])
    if sh["abrupt"]: parts.append("jump")
    if sh["localized"]: parts.append("kink")
    return ", ".join(parts)

sh_demo = characterize(probe_demo)
print("Detected shape :", shape_label(sh_demo)); print("Raw properties :", sh_demo)
print("Guided set     :", sorted(propose(sh_demo), key=lambda n: LIB_BY_NAME[n].rank), f"({len(propose(sh_demo))} of {len(LIB)} candidates)")

def bh_adjust(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[order] = np.minimum(adj, 1.0); return out

def noninferiority_p(d, delta, ratio):
    """One-sided corrected resampled t-test of H0: E[D] >= delta. Returns (p, standard error)."""
    J = len(d); se = float(np.sqrt((1.0 / J + ratio) * max(np.var(d, ddof=1), 1e-14)))
    return float(stats.t.cdf((np.mean(d) - delta) / se, J - 1)), se

def cv_splits(n, K, R, rng):
    """Repeated K-fold: yields (train_idx, test_idx), R * K splits in total."""
    for _ in range(R):
        perm = rng.permutation(n)
        for te in np.array_split(perm, K):
            yield np.setdiff1d(perm, te, assume_unique=True), te

def cv_losses(t, y, cands, cfg, rng):
    """Repeated K-fold CV. Returns {name: fold-level MSE array (J,)}, flexible-reference array, and n_test / n_train."""
    n = len(y); K, R = cfg.cv_folds, cfg.cv_repeats; J = K * R
    u = 1.0 + 9.0 * t; basis = PSplineBasis(0.0, 1.0, n_basis_for(n, cfg))
    L = {c.name: np.empty(J) for c in cands}; Lf = np.empty(J)
    for j, (tr, te) in enumerate(cv_splits(n, K, R, rng)):
        Lf[j] = np.mean((y[te] - basis.fit(t[tr], y[tr]).predict(t[te])) ** 2)
        for c in cands:
            L[c.name][j] = np.mean((y[te] - c.fit(u[tr], y[tr])(u[te])) ** 2)
    return L, Lf, 1.0 / (K - 1)

def p_values(tab, delta_rel):
    """Non-inferiority p-values for an arbitrary tolerance (re-uses the stored differences, so tolerance sweeps are free)."""
    J, flex = tab.attrs["J"], tab.attrs["flex_loss"]
    return stats.t.cdf((tab["diff"].values - delta_rel * flex) / tab["se"].values, J - 1)

def evaluate_candidates(t, y, cands, cfg, rng):
    """One row per candidate: CV loss, mean difference to the flexible reference, its standard error, and the p-value at cfg.delta_rel."""
    L, Lf, ratio = cv_losses(t, y, cands, cfg, rng); J = len(Lf)
    delta = cfg.delta_rel * Lf.mean(); rows = []
    for c in cands:
        d = L[c.name] - Lf; p, se = noninferiority_p(d, delta, ratio)
        rows.append(dict(name=c.name, family=c.family, k=c.k, rank=c.rank, cv_loss=L[c.name].mean(), diff=d.mean(), se=se, p=p))
    tab = pd.DataFrame(rows); tab.attrs.update(flex_loss=float(Lf.mean()), delta=float(delta), J=J)
    return tab

def decide(tab, subset, cfg=CFG, acceptance=True, fdr=True, abstain=True, delta_rel=None, alpha=None):
    """Select from `subset` (names). Optional `delta_rel` / `alpha` override the configuration (used for sensitivity analysis)."""
    alpha = cfg.alpha if alpha is None else alpha
    sub = tab[tab["name"].isin(subset)].copy(); n_tested = len(sub)
    if delta_rel is not None: sub["p"] = p_values(tab, delta_rel)[tab["name"].isin(subset).values]
    if not acceptance:                       # ablation C: plain CV minimiser, no adequacy criterion
        r = sub.loc[sub["cv_loss"].idxmin()]
        return dict(status="CVMIN", selected=r["name"], family=r["family"], k=int(r["k"]), n_tested=n_tested, n_accepted=np.nan)
    sub["p_adj"] = bh_adjust(sub["p"].values) if fdr else sub["p"].values
    acc = sub[sub["p_adj"] <= alpha]
    if len(acc):
        r = acc.sort_values(["k", "rank", "cv_loss"]).iloc[0]
        return dict(status="ACCEPTED", selected=r["name"], family=r["family"], k=int(r["k"]), n_tested=n_tested, n_accepted=len(acc))
    if abstain:
        return dict(status="UNRESOLVED", selected=None, family=None, k=np.nan, n_tested=n_tested, n_accepted=0)
    r = sub.loc[sub["cv_loss"].idxmin()]       # ablation E: forced choice when nothing passes
    return dict(status="FORCED", selected=r["name"], family=r["family"], k=int(r["k"]), n_tested=n_tested, n_accepted=0)

def fit_selected(name, x, y, lo, hi):
    """Refit the selected form on all training data; returns predictor in terms of the original x."""
    cand = LIB_BY_NAME.get(name) or FP_BY_NAME[name]
    pred = cand.fit(rescale(x, lo, hi), y)
    return lambda xn: pred(rescale(xn, lo, hi))

def select_form(x, y, cfg=CFG, rng=None, guided=True):
    """Full pipeline of the proposal on one (x, y): probe -> shape -> guided candidates -> acceptance / abstention."""
    rng = rng or np.random.default_rng(cfg.seed); t0 = time.time()
    probe = shape_probe(x, y, cfg, rng); shape = characterize(probe, cfg)
    names = propose(shape) if guided else {c.name for c in LIB}
    cands = [c for c in LIB if c.name in names]
    t = (x - probe["lo"]) / (probe["hi"] - probe["lo"])
    tab = evaluate_candidates(t, y, cands, cfg, rng); dec = decide(tab, names, cfg)
    pred = fit_selected(dec["selected"], x, y, probe["lo"], probe["hi"]) if dec["selected"] else None
    return dict(decision=dec, table=tab, shape=shape, probe=probe, guided_set=names, predictor=pred, seconds=time.time() - t0)

# --- demonstration on the saturating data of section 3
res = select_form(x_demo, y_demo, CFG, np.random.default_rng(7))
print("Detected shape :", shape_label(res["shape"]))
print("Decision       :", {k: v for k, v in res["decision"].items() if k != "n_tested"}, f"({res['seconds']:.2f}s)")
print(f"Flexible CV loss = {res['table'].attrs['flex_loss']:.4f},  tolerance delta = {res['table'].attrs['delta']:.4f}\n")
tab_show = res["table"].copy(); tab_show["p_adj"] = bh_adjust(tab_show["p"].values)
print(tab_show.sort_values(["k", "rank"])[["name", "k", "cv_loss", "diff", "p", "p_adj"]].to_string(index=False))

fig, ax = plt.subplots(figsize=(6.4, 3.9)); plot_probe(res["probe"], x_demo, y_demo, ax, "Selected form vs. flexible reference")
xx = np.linspace(x_demo.min(), x_demo.max(), 300)
ax.plot(xx, res["predictor"](xx), color=WIN, lw=2.4, ls="--", label=f"accepted: {res['decision']['selected']} (k = {res['decision']['k']})")
ax.plot(xx, true_curve("saturating", xx), color=INK, lw=1, ls=":", label="true curve"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig03_selection_demo.png"); plt.show()

def fsp(x, y, lo, hi, alpha=0.05):
    """Function Selection Procedure for fractional polynomials (closed test). Returns the selected model name and its predictor."""
    u = rescale(x, lo, hi); n = len(y)
    fits = {c.name: c.fit(u, y) for c in LIB[:2] + FP_LIB}
    rss = {k: float(np.sum((y - f(u)) ** 2)) for k, f in fits.items()}
    best1 = min((c.name for c in FP_LIB if c.family == "fp1"), key=rss.get)
    best2 = min((c.name for c in FP_LIB if c.family == "fp2"), key=rss.get)
    den = rss[best2] / (n - 5)
    pF = lambda r_red, dfn: float(stats.f.sf(max(((r_red - rss[best2]) / dfn) / den, 0.0), dfn, n - 5))
    if   pF(rss["const"], 4) > alpha:  sel = "const"
    elif pF(rss["linear"], 3) > alpha: sel = "linear"
    elif pF(rss[best1], 2) > alpha:    sel = best1
    else:                              sel = best2
    return sel, (lambda xn: fits[sel](rescale(xn, lo, hi)))

_FP1_FAMILY = {0: "log", 0.5: "sqrt", -0.5: "inv_sqrt", -1: "inv", 2: "sq", 3: "cube", 1: "linear"}
def fp_family(name):
    """Map an FP model to a library family where the two coincide (used only for the recovery metric)."""
    if name in ("const", "linear"): return name
    if name.startswith("FP1("): return _FP1_FAMILY.get(float(name[4:-1]), "fp1_other")
    if name.startswith("FP2("): return "quad" if set(name[4:-1].split(",")) == {"1", "2"} else "fp2"
    return name

# --- demonstration: FSP vs the proposed pipeline on the same saturating data
sel, pred_fsp = fsp(x_demo, y_demo, probe_demo["lo"], probe_demo["hi"])
print(f"FSP selects {sel}  ->  family '{fp_family(sel)}'   (proposed pipeline: '{res['decision']['selected']}')")


def pick_k(sub, padj, alpha):          # identical to the definition used in A1.1 (diag2.py)
    acc = sub[padj <= alpha]
    return None if not len(acc) else acc.sort_values(["k", "rank", "cv_loss"]).iloc[0]["name"]
