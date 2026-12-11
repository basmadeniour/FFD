# %% [markdown]
# #### 8.18.3 A2 results (analysis fixed in the protocol above; intervals from the stratified paired bootstrap)

# %%
from sklearn.linear_model import LogisticRegression
A2["ret"] = A2["selected"].notna(); A2["ad_prop"] = A2["ret"] & (A2["rae_prop"] <= CFG.rae_tol)
for m in ("fsp", "gam", "mars", "flex"): A2[f"ad_{m}"] = A2[f"rae_{m}"] <= CFG.rae_tol
A2["gap"] = A2["rae_prop"] - A2["rae_gam"]; KEY = ["truth", "n", "snr"]
_cells = [np.where((A2["truth"] == t) & (A2["n"] == n) & (A2["snr"] == s))[0] for (t, n, s), _ in A2.groupby(KEY)]
CLS_OF = A2.drop_duplicates("truth").set_index("truth")["cls"]

def hier(cellval):
    """cellval: Series indexed by (truth, n, snr) -> equal weight over cells within a truth, then equal weight over truths."""
    pt = cellval.groupby(level=0).mean().dropna(); return float(pt.mean()), pt
def stat_all(D):
    out = {}
    g = D.groupby(KEY).agg(ret=("ret", "sum"), ad=("ad_prop", "sum")); v = (g["ad"] / g["ret"].where(g["ret"] > 0)); out["H1"], pt1 = hier(v)
    for c in ("exact", "near", "open"): out[f"H1_{c}"] = float(pt1[[t for t in pt1.index if CLS_OF.get(t) == c]].mean()) if any(CLS_OF.get(t) == c for t in pt1.index) else np.nan
    D2 = D[D["ret"] & ~D["fp_repr"]]; g = D2.groupby(KEY).agg(a=("ad_prop", "mean"), b=("ad_fsp", "mean")); out["H2"], _ = hier(g["a"] - g["b"])
    for c in ("closed", "open"):
        Dc = D2[D2["cls"].eq("open") if c == "open" else ~D2["cls"].eq("open")]
        if len(Dc): g = Dc.groupby(KEY).agg(a=("ad_prop", "mean"), b=("ad_fsp", "mean")); out[f"H2_{c}"], _ = hier(g["a"] - g["b"])
        else: out[f"H2_{c}"] = np.nan
    D3 = D[D["ret"] & (D["n"] >= 300) & D["cls"].isin(["exact", "near"])]; out["H3"], _ = hier(D3.groupby(KEY)["gap"].mean())
    return out
def h5_fit(D, C=100):
    X = pd.get_dummies(D[["truth", "n", "snr"]].astype(str), dtype=float); X["abstain"] = (~D["ret"]).astype(float).values; y = (~D["ad_fsp"]).astype(int).values
    if y.min() == y.max() or X["abstain"].nunique() < 2: return np.nan, np.nan
    m = LogisticRegression(C=C, max_iter=3000).fit(X.values, y); j = list(X.columns).index("abstain"); X1, X0 = X.copy(), X.copy(); X1["abstain"] = 1.0; X0["abstain"] = 0.0
    return float(m.coef_[0][j]), float((m.predict_proba(X1.values)[:, 1] - m.predict_proba(X0.values)[:, 1]).mean())

B = dict(smoke=30, demo=100, full=2000)[RUN_MODE]; B5 = dict(smoke=10, demo=40, full=300)[RUN_MODE]; brng = np.random.default_rng(5772)
est = stat_all(A2); boots = pd.DataFrame([stat_all(A2.iloc[np.concatenate([brng.choice(ix, len(ix)) for ix in _cells])]) for _ in range(B)])
ci = boots.quantile([0.025, 0.975]).T.rename(columns={0.025: "lo", 0.975: "hi"}); ci["estimate"] = pd.Series(est)
coef, rd = h5_fit(A2); h5b = np.array([h5_fit(A2.iloc[np.concatenate([brng.choice(ix, len(ix)) for ix in _cells])]) for _ in range(B5)]); h5b = h5b[~np.isnan(h5b).any(axis=1)]
print(f"Bootstrap draws: {B} (H1–H3), {B5} (H5); stratified over replicates within truth × n × SNR cells, pairing between methods kept.\n")
print(ci[["estimate", "lo", "hi"]].round(3).to_string())
print(f"\nH5 logistic coefficient (abstain → FSP inadequate): {coef:.3f}  (95% CI {np.percentile(h5b[:,0], 2.5):.3f} to {np.percentile(h5b[:,0], 97.5):.3f}); adjusted risk difference: {rd:+.3f}  (95% CI {np.percentile(h5b[:,1], 2.5):+.3f} to {np.percentile(h5b[:,1], 97.5):+.3f})")

# %%
def verdict(kind, est_, lo, hi, thr):
    if kind == "H1": return "supported" if est_ >= thr[0] and lo >= thr[1] else "not supported" if est_ < thr[0] else "inconclusive"
    if kind == "H2": return "supported" if est_ >= thr and lo > 0 else "not supported" if hi < thr else "inconclusive"
    if kind == "H3": return "supported" if hi <= thr else "not supported" if lo > thr else "inconclusive"
    if kind == "H5": return "supported" if lo > 0 else "not supported" if hi <= 0 else "inconclusive"
r = lambda k: ci.loc[k]; h5lo, h5hi = np.percentile(h5b[:, 1], [2.5, 97.5])
rows = [("A2-H1 safety of decisions (returned runs adequate)", f"{r('H1').estimate:.1%} [{r('H1').lo:.1%}, {r('H1').hi:.1%}]", "≥ 95 % and lower ≥ 90 %", verdict("H1", r("H1").estimate, r("H1").lo, r("H1").hi, (0.95, 0.90))),
        ("A2-H2 advantage over FSP-like (non-FP truths, returned datasets)", f"{r('H2').estimate:+.1%} [{r('H2').lo:+.1%}, {r('H2').hi:+.1%}]", "≥ +10 pts and lower > 0", verdict("H2", r("H2").estimate, r("H2").lo, r("H2").hi, 0.10)),
        ("A2-H3 cost of simplicity vs GAM (RAE difference, n ≥ 300, exact + near)", f"{r('H3').estimate:+.4f} [{r('H3').lo:+.4f}, {r('H3').hi:+.4f}]", "upper ≤ 0.01", verdict("H3", r("H3").estimate, r("H3").lo, r("H3").hi, 0.01)),
        ("A2-H5 abstention informative (adjusted risk difference, FSP-like inadequate)", f"{rd:+.3f} [{h5lo:+.3f}, {h5hi:+.3f}]", "lower > 0", verdict("H5", rd, h5lo, h5hi, None))]
V = pd.DataFrame(rows, columns=["hypothesis", "estimate [95 % CI]", "criterion", "verdict"]); print(V.to_string(index=False))
print("\nH1 by class:", {c: f"{r('H1_' + c).estimate:.1%}" for c in ("exact", "near", "open") if f"H1_{c}" in ci.index and not np.isnan(r(f"H1_{c}").estimate)})
print("H2 closed-world vs open-world truths:", {c: (f"{r('H2_' + c).estimate:+.1%} [{r('H2_' + c).lo:+.1%}, {r('H2_' + c).hi:+.1%}]" if not np.isnan(r("H2_" + c).estimate) else "n/a") for c in ("closed", "open")})
from IPython.display import Markdown, display
display(Markdown("**A2 verdicts: " + "; ".join(f"{k.split()[0]} {v}" for k, v in zip(V["hypothesis"], V["verdict"])) + ".** Verdicts are mechanical (protocol 8.18); *inconclusive* means the interval crosses the threshold, not that the hypothesis failed."))

# %%
# A2-H4 (description) and MARS-like disclosure
ex = A2[A2["ret"] & A2["cls"].eq("exact")]; cst = A2[A2["truth"].eq("constant")]
print("A2-H4 description, returned runs on exact truths: median parameters of the returned form %.1f | median GAM effective df %.1f | median MARS-like terms %.1f" % (ex["k"].median(), ex["gam_edf"].median(), ex["mars_terms"].median()))
print("MARS-like on the constant truth: intercept-only in %.0f %% of datasets (more terms in %.0f %%)" % (100 * (cst["mars_terms"] == 1).mean(), 100 * (cst["mars_terms"] > 1).mean()))
# A2-H6 risk-coverage (equal weight per truth)
def rc(D):
    out = {}
    for m, ad in (("Proposed", "ad_prop"), ("FSP-like", "ad_fsp"), ("GAM", "ad_gam"), ("MARS-like", "ad_mars"), ("P-spline", "ad_flex")):
        cov = D.groupby("truth")["ret"].mean() if m == "Proposed" else pd.Series(1.0, index=D["truth"].unique())
        if m == "Proposed": risk = D.groupby("truth").apply(lambda d: (d["ret"] & ~d["ad_prop"]).sum() / d["ret"].sum() if d["ret"].sum() else np.nan)
        else: risk = D.groupby("truth")[ad].apply(lambda s: 1 - s.mean())
        out[m] = dict(coverage=float(cov.mean()), selective_risk=float(risk.dropna().mean()))
    return out
RC = pd.DataFrame({c: pd.DataFrame(rc(A2[A2["cls"].isin(g)])).stack() for c, g in {"all 26 truths": list(A2["cls"].unique()), "exact": ["exact"], "near": ["near"], "far": ["far"], "open-world": ["open"]}.items() if A2["cls"].isin(g).any()}).unstack(0)
print("\nA2-H6 coverage and selective risk (share inadequate among answers), equal weight per truth:"); print(RC.round(3).to_string())
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, (nm, g) in zip(axes, {"all 26 truths": list(A2["cls"].unique()), "exact + near": ["exact", "near"], "open-world": ["open"]}.items()):
    for m, v in rc(A2[A2["cls"].isin(g)]).items(): ax.scatter(v["coverage"], v["selective_risk"], s=70, label=m)
    ax.set_title(nm); ax.set_xlabel("coverage (share of datasets answered)"); ax.set_xlim(-0.05, 1.05)
axes[0].set_ylabel("selective risk (share of answers inadequate)"); axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_a2_risk_coverage.png"); plt.show()
