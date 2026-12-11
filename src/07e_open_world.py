# %% [markdown]
# ### 8.14 Open-world extension: shape-generated candidates after abstention
#
# **Idea.** The library of §1 is fixed in advance. When it contains no adequate form, the method currently abstains. The open-world extension asks whether the **Shape Probe can then propose new parametric forms** that the fixed library lacks, built from what the probe saw (where the turning points are and how far apart, where the steepest slope or the peak is), and whether those forms can pass **the same adequacy test**.
#
# **Design (stage-wise, so the safety of the closed-library method is untouched).**
# 1. *Stage 1* is the pre-specified method of §8.12 (shape-guided library, signal-scale tolerance, BH). If it returns a form, that is the answer and stage 2 never runs.
# 2. *Stage 2* runs **only after an abstention.** The probe generates up to six candidates (below) whose *hyper-parameters* (frequency, location, width, steepness) are searched on a grid **inside each training fold**, centred on the probe's estimate. Their cost enters $k(g)$: every searched hyper-parameter counts as one parameter.
# 3. The stage-2 candidates are tested with the same non-inferiority test, the same tolerance and BH (over the stage-2 family only). A form can reach the output only after stage 1 abstained, so false acceptance by stage 2 can happen only on datasets where stage 1 already abstained.
#
# | Generated form | Triggered when the probe shows | Form (in $t = (u-1)/9 \in [0,1]$) | $k$ |
# |---|---|---|---|
# | `osc` | ≥ 2 turning points | $a + b\sin\omega t + c\cos\omega t$, $\omega$ from the mean turning-point spacing ($\pm40\%$ grid) | 4 |
# | `osc+trend` | same | `osc` $+\,d\,t$ | 5 |
# | `bump` | ≥ 1 turning point | $a + b\,\exp\{-(t-m)^2/2s^2\}$, $m$ from the peak ($\pm0.08$), $s \in [0.04, 0.25]$ | 4 |
# | `bump+trend` | same | `bump` $+\,d\,t$ | 5 |
# | `sigm` | steepest interior slope | $a + b/(1+e^{-\kappa(t-m)})$, $m$ from the steepest point ($\pm0.05$), $\kappa \in [8,50]$ | 4 |
# | `sigm+trend` | same | `sigm` $+\,d\,t$ | 5 |
#
# **Known risk (stated in advance).** The hyper-parameter grids are centred on the probe fitted to *all* the data, so stage 2 reintroduces mild selection circularity (the generation sees the data the test later uses). The grids are wide and the search is repeated inside folds, but this is a limitation until a split-sample generation variant has been run. Evaluation therefore reports false simplification as the primary safety measure.

# %%
def _gen_cols(kind, a, b, trend):
    def cols(u):
        t = (u - 1.0) / 9.0
        if kind == "osc": c = [np.sin(a * t), np.cos(a * t)]
        elif kind == "bump": c = [np.exp(-(t - a) ** 2 / (2 * b ** 2))]
        else: c = [1.0 / (1.0 + np.exp(-np.clip(b * (t - a), -50, 50)))]
        return np.column_stack([np.ones_like(u)] + ([t] if trend else []) + c)
    return cols

def _fit_grid(kind, grid, trend):
    def fit(u, y):
        best = None
        for a, b in grid:
            C = _gen_cols(kind, a, b, trend); B = C(u); co = _ols(B, y); sse = float(np.sum((y - B @ co) ** 2))
            if best is None or sse < best[0]: best = (sse, C, co)
        _, C, co = best; return lambda un: C(un) @ co
    return fit

def generate_candidates(probe, shape, cfg=CFG):
    g, f, d1 = probe["grid"], probe["f"], probe["d1"]; inner = (g > 0.05) & (g < 0.95); out = []
    sgn = np.sign(d1[inner]); turns = g[inner][:-1][np.diff(sgn) != 0] if inner.sum() > 2 else np.array([])
    if len(turns) >= 2:
        w0 = 2 * np.pi / max(2 * float(np.mean(np.diff(turns))), 0.05)
        grid = [(w0 * r, 0.0) for r in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4)]
        out += [Cand("osc", "osc", 4, 6, _fit_grid("osc", grid, False)), Cand("osc+trend", "osc", 5, 6, _fit_grid("osc", grid, True))]
    if len(turns) >= 1:
        m0 = float(g[inner][np.argmax(np.abs(f[inner] - np.median(f[inner])))]); grid = [(m0 + dm, s) for dm in (-0.08, -0.04, 0.0, 0.04, 0.08) for s in (0.04, 0.06, 0.08, 0.12, 0.18, 0.25)]
        out += [Cand("bump", "bump", 4, 6, _fit_grid("bump", grid, False)), Cand("bump+trend", "bump", 5, 6, _fit_grid("bump", grid, True))]
    if inner.sum() > 2:
        m0 = float(g[inner][np.argmax(np.abs(d1[inner]))]); grid = [(m0 + dm, kk) for dm in (-0.05, 0.0, 0.05) for kk in (8, 12, 20, 30, 50)]
        out += [Cand("sigm", "sigm", 4, 6, _fit_grid("sigm", grid, False)), Cand("sigm+trend", "sigm", 5, 6, _fit_grid("sigm", grid, True))]
    return out

def select_open(x, y, cfg, rng, sig=0.05):
    """Stage 1 (closed library, signal-scale tolerance) then, only after an abstention, stage 2 (probe-generated candidates)."""
    probe = shape_probe(x, y, cfg, rng); shape = characterize(probe, cfg); guided = propose(shape); lo, hi = probe["lo"], probe["hi"]; t = (x - lo) / (hi - lo)
    tab = evaluate_candidates(t, y, LIB, cfg, rng); J, fl = tab.attrs["J"], tab.attrs["flex_loss"]; vf = max(float(np.var(y)) - fl, 0.0)
    sub = tab[tab["name"].isin(guided)]; p = stats.t.cdf((sub["diff"].values - sig * vf) / sub["se"].values, J - 1); s1 = pick_k(sub, bh_adjust(p), cfg.alpha)
    if s1 is not None: return dict(stage=1, selected=s1, predictor=fit_selected(s1, x, y, lo, hi), n_generated=0)
    gens = generate_candidates(probe, shape, cfg)
    if not gens: return dict(stage=0, selected=None, predictor=None, n_generated=0)
    tab2 = evaluate_candidates(t, y, gens, cfg, rng); J2 = tab2.attrs["J"]; p2 = stats.t.cdf((tab2["diff"].values - sig * vf) / tab2["se"].values, J2 - 1); s2 = pick_k(tab2, bh_adjust(p2), cfg.alpha)
    if s2 is None: return dict(stage=2, selected=None, predictor=None, n_generated=len(gens))
    cand = {c.name: c for c in gens}[s2]; pr = cand.fit(rescale(x, lo, hi), y)
    return dict(stage=2, selected=s2, predictor=lambda xn: pr(rescale(xn, lo, hi)), n_generated=len(gens))
