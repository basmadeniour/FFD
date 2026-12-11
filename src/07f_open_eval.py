# %% [markdown]
# #### Evaluation design
#
# **Circularity of the benchmark.** The generators above were written knowing the far truths of §2 (`sine`, `bump`), so recovering *those* proves nothing: the method was built for them. The evidence therefore comes from **held-out truths** (chosen with the generators fixed; none of them is exactly a generated form) and from the closed-world truths, on which the extension must do no harm.
#
# | Group | Truths | Purpose |
# |---|---|---|
# | matched (sanity only) | `sine`, `bump`, `sine_trend` ($2t + 0.7\sin 4\pi t$), `sigm_trend` (steep sigmoid at 0.3 plus $0.5t$) | each is a generated form: a necessary check, **not** evidence |
# | **held-out** | `damped_sine` ($e^{-2t}\sin 6\pi t$), `two_bumps` (Gaussians at 0.3 and 0.7), `triangle` (two periods of a triangle wave), `skew_peak` ($t^{1.5}e^{-6t}$), `log_osc` ($\log(1+9t) + 0.3\sin 8\pi t$) | does stage 2 find an *adequate* form, or abstain, but never return an inadequate one? |
# | closed-world | the 19 truths of §2 | the extension must not hurt: no new false simplification, no new false acceptance |
#
# **Pre-specified hypotheses** (seed 4242, untouched; $n \in \{100, 300, 1000\}$, SNR $\in \{2, 8, 32\}$, 15 replicates per cell):
#
# * **O1 (matched, sanity).** Stage 2 returns an adequate form in ≥ 70 % of runs with $n \ge 300$ on the four matched truths.
# * **O2 (held-out, safety).** On held-out truths, false simplification ≤ 5 % of runs (returning *no* form is acceptable; returning an inadequate one is not).
# * **O3 (held-out, usefulness).** On held-out truths with $n \ge 300$ and SNR ≥ 8, stage 2 returns an adequate form in ≥ 30 % of runs. (If not, the extension abstains where the library abstains and adds nothing there.)
# * **O4 (no harm).** On the 19 closed-world truths the extension raises false simplification by ≤ 1 percentage point relative to stage 1 alone, and false acceptance on `constant`/`linear` stays ≤ 5 %.
#
# Failed hypotheses are reported as failed.

# %%
OPEN_FN = {
    "sine_trend":  lambda t: 2 * t + 0.7 * np.sin(4 * np.pi * t),
    "sigm_trend":  lambda t: 1 / (1 + np.exp(-25 * (t - 0.3))) + 0.5 * t,
    "damped_sine": lambda t: np.exp(-2 * t) * np.sin(6 * np.pi * t),
    "two_bumps":   lambda t: np.exp(-(t - 0.3) ** 2 / (2 * 0.06 ** 2)) + np.exp(-(t - 0.7) ** 2 / (2 * 0.06 ** 2)),
    "triangle":    lambda t: np.abs(((4 * t) % 2) - 1),
    "skew_peak":   lambda t: t ** 1.5 * np.exp(-6 * t),
    "log_osc":     lambda t: np.log1p(9 * t) + 0.3 * np.sin(8 * np.pi * t),
}
OPEN_GROUP = {"sine": "matched", "bump": "matched", "sine_trend": "matched", "sigm_trend": "matched",
              "damped_sine": "held-out", "two_bumps": "held-out", "triangle": "held-out", "skew_peak": "held-out", "log_osc": "held-out"}
_OSTD = {k: (fn(_TG).mean(), fn(_TG).std()) for k, fn in OPEN_FN.items()}
def open_curve(name, x):
    if name in OPEN_FN:
        mu, sd = _OSTD[name]; return (OPEN_FN[name](np.asarray(x, float) / 10.0) - mu) / sd
    return true_curve(name, x)
def open_dataset(name, n, snr, rng):
    x = rng.uniform(0, 10, n); sigma = 1.0 if name == "constant" else 1.0 / np.sqrt(snr); return x, open_curve(name, x) + rng.normal(0, sigma, n), sigma

OW_SEED = 4242
OW = dict(smoke=dict(n=[300], snr=[8], reps=2), demo=dict(n=[300, 1000], snr=[8, 32], reps=4), full=dict(n=[100, 300, 1000], snr=[2, 8, 32], reps=15))[RUN_MODE]
OW_CFG = Config(seed=OW_SEED, n_boot=GRID["n_boot"]); ALL_OW = list(TRUTH_FN) + list(OPEN_FN)

def run_ow(truth, n, snr, rep, cfg=OW_CFG):
    key = (ALL_OW.index(truth), n, int(snr * 10), rep); rng = dataset_rng(*key, seed=cfg.seed); x, y, sigma = open_dataset(truth, n, snr, rng)
    r = select_open(x, y, cfg, dataset_rng(*key, 999, seed=cfg.seed)); xg = np.linspace(0, 10, 400); f = open_curve(truth, xg); den = f.var() if truth != "constant" else sigma ** 2
    rae = np.nan if r["predictor"] is None else float(np.mean((r["predictor"](xg) - f) ** 2) / den)
    return dict(truth=truth, grp=OPEN_GROUP.get(truth, TRUTH_CLASS.get(truth)), n=n, snr=snr, rep=rep, stage=r["stage"], selected=r["selected"], rae=rae)

ow_cache = RESULTS_DIR / f"openworld_{RUN_MODE}.csv"
if ow_cache.exists(): O = pd.read_csv(ow_cache, keep_default_na=False, na_values=[""]); print("loaded", ow_cache)
else:
    t0 = time.time(); jobs = [(tr, n, s, r) for tr in ALL_OW for n in OW["n"] for s in OW["snr"] for r in range(OW["reps"])]
    O = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(run_ow)(*j) for j in jobs)); O.to_csv(ow_cache, index=False); print(f"{len(jobs)} datasets in {(time.time() - t0) / 60:.1f} min (seed {OW_SEED})")
O["abstain"] = O["selected"].isna(); O["ok"] = ~O["abstain"] & (O["rae"] <= CFG.rae_tol); O["fs"] = ~O["abstain"] & (O["rae"] > CFG.rae_tol)
O["stage2_ret"] = O["stage"].eq(2) & ~O["abstain"]; O["stage1_ret"] = O["stage"].eq(1)
O["grp2"] = O["grp"].replace({"exact": "closed-world", "near": "closed-world", "far": "closed-world"})
pt = O.groupby("truth", sort=False).apply(lambda d: pd.Series(dict(group=d["grp"].iloc[0], stage1_adequate=(d["stage1_ret"] & d["ok"]).mean(), stage2_adequate=(d["stage2_ret"] & d["ok"]).mean(),
                                                                  inadequate=d["fs"].mean(), abstain=d["abstain"].mean())))
print("Per truth: share of runs returning an adequate form from stage 1 / stage 2, an inadequate form, or abstaining"); print(pt.round(3).to_string())
print("\nForms returned by stage 2, by truth:"); print(O[O["stage2_ret"]].groupby("truth", sort=False)["selected"].agg(lambda s: s.value_counts().to_dict()).to_string())

# %%
pass
m = O[O["grp"] == "matched"]; h = O[O["grp"] == "held-out"]; cw = O[O["grp2"] == "closed-world"]
mb = m[m["n"] >= 300]; hb = h[(h["n"] >= 300) & (h["snr"] >= 8)]
s1_fs = (cw["stage1_ret"] & cw["fs"]).mean(); all_fs = cw["fs"].mean()
lin = cw[cw["truth"].isin(["constant", "linear"])]; far_ev = (~lin["abstain"] & ~lin["selected"].isin(["const", "linear"])).mean()
a1 = (mb["stage2_ret"] & mb["ok"]).mean(); a3 = (hb["stage2_ret"] & hb["ok"]).mean()
rows = [("O1 matched truths, n ≥ 300: adequate returns by stage 2", f"{a1:.1%}", "≥ 70 %", a1 >= 0.70),
        ("O2 held-out truths: false simplification", f"{h['fs'].mean():.1%}", "≤ 5 %", h["fs"].mean() <= 0.05),
        ("O3 held-out, n ≥ 300 & SNR ≥ 8: adequate returns by stage 2", f"{a3:.1%}", "≥ 30 %", a3 >= 0.30),
        ("O4a closed-world: false simplification added by stage 2", f"{(all_fs - s1_fs) * 100:+.2f} pts (stage 1 alone {s1_fs:.1%}, with stage 2 {all_fs:.1%})", "≤ +1 pt", all_fs - s1_fs <= 0.01),
        ("O4b false acceptance on constant/linear", f"{far_ev:.1%}", "≤ 5 %", far_ev <= 0.05)]
OWH = pd.DataFrame(rows, columns=["hypothesis", "observed", "pre-specified", "supported"]); print(OWH.to_string(index=False))
from IPython.display import Markdown, display
display(Markdown(f"**{int(OWH['supported'].sum())} of {len(OWH)} pre-specified open-world hypotheses supported.** Matched truths are a sanity check; the held-out truths (O2, O3) carry the evidence."))
print("\nHeld-out truths by n and SNR (adequate returns by stage 2):"); print(h.assign(a=h["stage2_ret"] & h["ok"]).pivot_table(index="truth", columns=["n", "snr"], values="a", aggfunc="mean").round(2).to_string())
