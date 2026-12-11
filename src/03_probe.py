# %% [markdown]
# ## 3. The Shape Probe
#
# The probe answers *"what shape does the relationship have?"*, not *"what predicts best?"* (proposal §3.2). It is a **penalised B-spline**
# (P-spline: cubic B-spline basis with a second-order difference penalty $\lambda\,\|D^{2}\beta\|^{2}$) whose smoothing parameter $\lambda$ is chosen by
# generalised cross-validation. This is the computationally cheaper relative of the smoothing spline in the proposal's formula
# $\hat f = \arg\min \sum (y_i - f(x_i))^2 + \lambda \int (f'')^2$; the proposal explicitly allows "a comparable flexible estimator" and a P-spline
# makes the repeated refits needed for bootstrap bands and cross-validation affordable.
#
# **Uncertainty.** Pairs are resampled with replacement and the spline is **refitted with its own GCV $\lambda$** each time, so the bands include
# smoothing-parameter uncertainty. Percentile bands are produced for $f$, $f'$ and $f''$. Derivatives converge more slowly than the function itself
# (proposal §3.3, literature review §4.3), which is why every shape decision below uses a significance band, a minimum region width, and boundary trimming.

# %%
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

# %% [markdown]
# ## 4. Shape characterisation and shape-guided candidate generation
#
# From the bands we extract the properties listed in proposal §3.3. A derivative is called *significantly positive* (negative) at a grid point when its whole
# 95 % band lies above (below) zero. To protect against noise-driven sign changes:
#
# * the outer 5 % of the range is **trimmed** (spline derivatives are least reliable at the boundaries);
# * a sign region counts only if it covers at least `min_region` of the trimmed range;
# * **turning points** are sign changes of $f'$ between counted regions: $(-,+)$ is a U-shape, $(+,-)$ an inverted U;
# * **curvature** comes from the counted signs of $f''$: none, convex, concave, or mixed (several curvature changes);
# * **trend** for a monotone relationship compares the mean $|f'|$ in the first and last third: *diminishing* (saturating, log-like) or *accelerating*;
# * **abrupt change** and **localised change** flag a narrow interior spike in $|f'|$ (jump) or $|f''|$ (kink) relative to its median.
#
# The last two detectors are an addition to the proposal's table: a jump or a kink is *not* captured by monotonicity or smooth curvature alone, so without
# them the proposal's "abrupt change → threshold / piecewise" row could never fire. Their ratios (`abrupt_ratio`, `localized_ratio`) are calibrated on a
# small pilot (below), then frozen.
#
# **Shape-guided generation** follows the table in proposal §4.2, with one pilot-driven addition: a monotone *accelerating* or *diminishing* relationship also
# receives the one-knot piecewise form (`pw1`), because a hinge produces exactly that pattern and a kink is hard to detect from derivatives alone (see §8.2). Two anchors, `const` and `linear`, are **always** evaluated: they cost almost nothing, they are
# the reference for the false-acceptance rate on linear data, and the acceptance rule needs the simplest forms available.

# %%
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
