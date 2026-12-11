# %% [markdown]
# ## 9. Real-data benchmark: nested cross-validation and selection stability
#
# On real data the true form is unknown, so **recovery cannot be measured**. What can be measured is (i) out-of-sample error of the returned form relative to a flexible reference and to the linear fit, with the whole pipeline
# inside the training folds, (ii) how often the method abstains, and (iii) **selection stability** over bootstrap resamples (RQ4). Informal prior expectations are written down *before* the run, so that the results can be compared
# with something other than hindsight.
#
# **Pre-stated inclusion rules** (applied before looking at any result): a single numeric predictor and numeric response, $n \ge 30$, at least 15 distinct predictor values, complete cases only, no hand-picking among eligible pairs
# from the bundled sources below. The pairs are the classical single-predictor relations from sources available offline (`pydataset`, scikit-learn). The set is small, it is a **benchmark of behaviour, not a sample of "real-world regressions"**.
#
# * **Nested CV.** Probe, shape, candidates and acceptance all run inside each outer training fold; the outer test fold only scores. When the pipeline returns `UNRESOLVED`, the proposal's alternative output is the plotted shape function (§6.3), so the outer score uses the flexible curve (and the table counts how often).
# * **Stability.** The selection is repeated on bootstrap resamples; $\mathrm{Stability}(g)$ is the share of resamples returning $g$.
# * **Reading the error ratio.** `A / flex` below 1 means the returned form predicted *better* than the flexible curve out of sample (a simple form can beat a flexible one at small n); above 1 means it lost accuracy.

# %%
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold
from pydataset import data as pyd

DATA_DIR = Path("data"); DATA_DIR.mkdir(exist_ok=True)
# (dataset, source, x, y, informal expected shape written before the run)
REAL_SPECS = [
    ("diabetes_bmi",  "sklearn", "bmi",       "target",   "roughly linear, increasing"),
    ("diabetes_s5",   "sklearn", "s5",        "target",   "increasing, mild curvature"),
    ("boston_lstat",  "Boston",  "lstat",     "medv",     "decreasing, convex (diminishing)"),
    ("boston_rm",     "Boston",  "rm",        "medv",     "increasing, accelerating or linear"),
    ("mtcars_wt",     "mtcars",  "wt",        "mpg",      "decreasing, convex"),
    ("mtcars_hp",     "mtcars",  "hp",        "mpg",      "decreasing, convex"),
    ("cars_speed",    "cars",    "speed",     "dist",     "increasing, accelerating"),
    ("trees_girth",   "trees",   "Girth",     "Volume",   "increasing, accelerating"),
    ("airq_temp",     "airquality", "Temp",   "Ozone",    "increasing, accelerating"),
    ("airq_wind",     "airquality", "Wind",   "Ozone",    "decreasing, convex"),
    ("prestige_inc",  "Prestige", "income",   "prestige", "increasing, diminishing"),
    ("faithful_wait", "faithful", "waiting",  "eruptions", "S-shaped / two regimes"),
    ("diamonds_carat", "diamonds", "carat",   "price",    "increasing, accelerating"),
]
def load_pair(name, src, xc, yc):
    f = DATA_DIR / f"{name}.csv"
    if not f.exists():
        if src == "sklearn": d = load_diabetes(as_frame=True).frame
        else: d = pyd(src)
        d = d[[xc, yc]].dropna()
        if src == "diamonds": d = d.sample(1500, random_state=0)
        d.columns = ["x", "y"]; d.to_csv(f, index=False)
    d = pd.read_csv(f); return d["x"].values.astype(float), d["y"].values.astype(float)

REAL_MODE = dict(smoke=dict(pairs=3, B=4, outer=3, reps=1, boot=30), demo=dict(pairs=99, B=15, outer=5, reps=1, boot=40),
                 full=dict(pairs=99, B=50, outer=5, reps=3, boot=60))[RUN_MODE]
REAL_CFG = Config(n_boot=REAL_MODE["boot"])
specs = REAL_SPECS[:REAL_MODE["pairs"]]; loaded = {s[0]: load_pair(*s[:4]) for s in specs}
elig = pd.DataFrame([dict(dataset=s[0], n=len(loaded[s[0]][0]), unique_x=len(np.unique(loaded[s[0]][0])), eligible=len(loaded[s[0]][0]) >= 30 and len(np.unique(loaded[s[0]][0])) >= 15) for s in specs])
assert elig["eligible"].all(); print("All pairs meet the pre-stated rules (n >= 30, >= 15 distinct x):"); print(elig.to_string(index=False))

def nested_cv(x, y, cfg=REAL_CFG, outer=5, reps=1, seed=0):
    rows = []
    for rp in range(reps):
        for f, (tr, te) in enumerate(KFold(outer, shuffle=True, random_state=seed + rp).split(x)):
            rng = np.random.default_rng([cfg.seed, seed, rp, f]); res = select_form(x[tr], y[tr], cfg, rng); lo, hi = res["probe"]["lo"], res["probe"]["hi"]
            flex = lambda xn, p=res["probe"]["fit"]: p.predict((xn - lo) / (hi - lo)); a_pred = res["predictor"] if res["predictor"] is not None else flex
            lin = np.polyfit(x[tr], y[tr], 1); sel_fsp, fsp_pred = fsp(x[tr], y[tr], lo, hi); mse = lambda p: float(np.mean((y[te] - p(x[te])) ** 2))
            rows.append(dict(rep=rp, fold=f, selected=res["decision"]["selected"] or "UNRESOLVED", A=mse(a_pred), flex=mse(flex), linear=mse(lambda xn: np.polyval(lin, xn)), FSP=mse(fsp_pred), FSP_form=sel_fsp))
    return pd.DataFrame(rows)

def stability(x, y, B, cfg, seed=0):
    rng = np.random.default_rng([cfg.seed, 4242, seed]); picks = []
    for _ in range(B):
        idx = rng.integers(0, len(x), len(x)); picks.append(select_form(x[idx], y[idx], cfg, rng)["decision"]["selected"] or "UNRESOLVED")
    return pd.Series(picks).value_counts(normalize=True)

def one_real(spec):
    name, src, xc, yc, expect = spec; x, y = loaded[name]; res = select_form(x, y, REAL_CFG, np.random.default_rng(11))
    cvr = nested_cv(x, y, REAL_CFG, REAL_MODE["outer"], REAL_MODE["reps"]); stab = stability(x, y, REAL_MODE["B"], Config(n_boot=min(REAL_MODE["boot"], 40)))
    top = stab.index[0]
    return dict(dataset=name, n=len(x), expected=expect, shape=shape_label(res["shape"]), selected=res["decision"]["selected"] or "UNRESOLVED", k=res["decision"]["k"],
                abstain_share_outer=float((cvr["selected"] == "UNRESOLVED").mean()), A_over_flex=float(cvr["A"].mean() / cvr["flex"].mean()),
                lin_over_flex=float(cvr["linear"].mean() / cvr["flex"].mean()), FSP_over_flex=float(cvr["FSP"].mean() / cvr["flex"].mean()),
                FSP_form=cvr["FSP_form"].mode().iloc[0], top_stable=top, stability=float(stab.iloc[0]), stab_unres=float(stab.get("UNRESOLVED", 0.0))), res

real_out = Parallel(n_jobs=N_JOBS)(delayed(one_real)(s) for s in specs)
REAL = pd.DataFrame([r for r, _ in real_out]).set_index("dataset"); REAL.to_csv(RESULTS_DIR / f"real_{RUN_MODE}.csv")
print(REAL[["n", "expected", "shape", "selected", "abstain_share_outer", "A_over_flex", "lin_over_flex", "FSP_over_flex", "top_stable", "stability"]].round(2).to_string())

# %% [markdown]
# ### 9.1 Reading the benchmark
#
# *Ratios* are out-of-sample MSE relative to the flexible reference (nested CV). `abstain_share_outer` is the share of outer training sets on which the pipeline returned `UNRESOLVED` (the flexible curve was then used for scoring).
# `stability` is the share of bootstrap resamples returning the most frequent outcome (`top_stable`). A low value means the selected form should not be trusted as *the* form; the evidence supports only *"a form in this family is adequate"*, if at all.

# %%
ncol = 5; nrow = int(np.ceil(len(specs) / ncol)); fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.1 * nrow)); axes = np.atleast_1d(axes).ravel()
for ax, (spec, (row, res)) in zip(axes, zip(specs, real_out)):
    x, y = loaded[spec[0]]; plot_probe(res["probe"], x, y, ax, "")
    if res["predictor"] is not None:
        xx = np.linspace(x.min(), x.max(), 300); ax.plot(xx, res["predictor"](xx), color=WIN, lw=2.2, ls="--")
    ax.set_title(f"{spec[0]}: {row['selected']}", fontsize=9); ax.set_xlabel(spec[2], fontsize=8); ax.set_ylabel(spec[3], fontsize=8); ax.legend().set_visible(False) if ax.get_legend() else None
for ax in axes[len(specs):]: ax.axis("off")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig06_real_data.png"); plt.show()
agg = pd.Series({"datasets": len(REAL), "returned a form (full data)": int((REAL["selected"] != "UNRESOLVED").sum()),
                 "median A/flex": REAL["A_over_flex"].median(), "median linear/flex": REAL["lin_over_flex"].median(), "median FSP/flex": REAL["FSP_over_flex"].median(),
                 "A beats linear": int((REAL["A_over_flex"] < REAL["lin_over_flex"]).sum()), "median stability": REAL["stability"].median()})
print(agg.round(2).to_string())
