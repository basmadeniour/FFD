# %% [markdown]
# ## 5. Statistical acceptance, multiple-comparison control and abstention
#
# **Flexible reference.** For every candidate $g$ and for the flexible estimator, the loss is the out-of-fold mean squared error from repeated $K$-fold
# cross-validation ($K=10$, 2 repeats, so $J=20$ fold-level losses). Fitting everything inside the training folds is what prevents *selection circularity*
# (proposal §6.2, §9): a candidate generated from the probe is judged on data the probe did not see.
#
# **Non-inferiority test.** With $D_{g,j} = L_{g,j} - L_{\text{flex},j}$ over the $J$ folds and a pre-specified tolerance $\delta = \texttt{delta\_rel} \times \overline{L}_{\text{flex}}$,
#
# $$H_0:\ \mathbb{E}[D_g] \ge \delta \qquad\text{vs}\qquad H_1:\ \mathbb{E}[D_g] < \delta .$$
#
# Fold losses are correlated because training sets overlap, so the ordinary $t$-test is anti-conservative. We use the **corrected resampled $t$-test** of
# Nadeau & Bengio (2003), which inflates the variance by $(1/J + n_{\text{test}}/n_{\text{train}})$, with $J-1$ degrees of freedom.
# *(Literature review ◇: check the bibliographic details of this reference before citing it.)*
#
# **Multiplicity.** The tests for all candidates in the tested set are adjusted with **Benjamini–Hochberg** at level $\alpha$.
#
# **Decision.** Among the candidates with adjusted $p \le \alpha$, pick the smallest $k(g)$ (ties: rank, then lower CV loss). If none passes, return **`UNRESOLVED`**:
# *no adequate representation in the current library*, which is not the same as *no simple form exists*.
#
# The ablation switches `acceptance`, `fdr`, `abstain` (proposal §11.2) are arguments of `decide`.

# %%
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
