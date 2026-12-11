# %% [markdown]
# ## 2. Synthetic data with known ground truth
#
# Synthetic data allow the quantities the proposal calls *primary evidence* (recovery, false acceptance, abstention quality) to be measured directly,
# because the true curve is known. Each curve is standardised to unit variance on $x \in [0, 10]$ and noise is set through the signal-to-noise ratio
# $\mathrm{SNR} = \mathrm{Var}(f)/\sigma^2$ (so $R^2 = \mathrm{SNR}/(1+\mathrm{SNR})$). The predictor is drawn $x \sim U(0,10)$.
#
# **Three classes of truth**, because an evaluation that only contains forms the library can represent exactly is too easy (the pilot's main weakness):
#
# | Class | Purpose | Truths |
# |---|---|---|
# | **exact** | the library contains the true form; tests *recovery* and false acceptance | `constant`, `linear`, `quadratic`, `log`, `saturating`, `threshold`, `piecewise` |
# | **near** | the truth is *close to* the library but not in it; tests whether acceptance and abstention are **calibrated** | `gompertz`, `michaelis_menten`, `log_shift`, `exp_growth`, `cubic_S`, `sigmoid_steep`, `pw_mild`, and three graded departures from linearity `curve_low`, `curve_mid`, `curve_high` |
# | **far** | the library cannot represent the truth; the correct answer is to abstain | `sine` (two periods), `bump` (narrow Gaussian) |
#
# **Representability oracle.** For *near* truths there is no single "correct family", so we ask an objective question instead: *is there any library member whose best possible fit to the noiseless truth has
# relative approximation error ≤ 5 % of the signal variance?* If yes, abstaining is **lost power**; if no, abstaining is **justified** and returning a form is a **false simplification**.
# This is computed by fitting every candidate to the noiseless curve on a dense grid (no noise, so it measures the library, not the sample). It is evaluated separately for the proposal's library and for the FP library used by the baselines.

# %%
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
