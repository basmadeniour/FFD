# %% [markdown]
# ## 6. Baselines
#
# Three baselines from the proposal (§10.2) can be run in pure Python. They are chosen to separate *where* the proposal's value comes from:
#
# | Method | Candidates | Guidance | Adequacy test vs flexible reference | Abstains |
# |---|---|---|---|---|
# | **FSP**: Fractional Polynomials with the Function Selection Procedure | null, linear, FP1, FP2 | none | no (tests against null / linear / FP1 only) | no |
# | **B, blind search** | full library (13) | none | yes (same rule as the proposal) | yes |
# | **G, FP + adequacy** | const, linear, FP1, FP2 (46) | none | yes (same rule) | yes |
# | **A, proposed method** | shape-guided subset of the library | probe | yes | yes |
#
# `G` answers the question a supervisor is most likely to ask: *if we simply bolt the adequacy check onto Fractional Polynomials, do we still need the Shape Probe?*
#
# **FSP** here is the classical closed test at $\alpha = 0.05$ (F-version for normal errors): best FP2 against the null (4 df), then against linear (3 df), then against the best FP1 (2 df);
# the first non-significant comparison stops the procedure and returns the simpler model. **Not implemented in this notebook:** MARS, lack-of-fit tests, wavelet/MDL selection and
# PySR (the last needs a Julia runtime). They are listed in proposal §10.2 and left for the full study.

# %%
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
