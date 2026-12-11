# %% [markdown]
# ### 8.16 A0b: pre-registered refinement after the C5 failure
#
# **Why.** §8.15 failed C5: with $c = 0.05$ the margin equals the scoring tolerance, so under a stricter 2 % standard of adequacy the method accepts too many inadequate forms. The refinement lowers the signal-scale margin $c$ (keeping a noise floor $c_0$ for the null).
#
# **Protocol, fixed before running.**
#
# *Stage D2 (seed 2026, development).* Grid $c \in \{0.01, 0.02, 0.03\}$, $c_0 \in \{0.02, 0.05\}$. A rule is eligible if it meets D1–D4 of §8.15 **and** D5: false simplification at the 2 % scoring tolerance is at most 5 points above `noise_scale`. Among eligible rules the one with the **lowest lost power on exact + near truths** is selected; ties go to the smaller $c$. If none is eligible, the refinement is **no-go** and no confirmation is run.
#
# *Stage C2 (seed 7919, untouched, 20 replicates).* The selected rule is run next to `noise_scale` and the §8.15 rule ($c = c_0 = 0.05$). Criteria C1–C5 of §8.15 apply unchanged, plus **C6**: lost power on exact + near truths is at most 10 %. Failed criteria are reported as failed; nothing is retuned on seed 7919.

# %%
R_C = [0.01, 0.02, 0.03]; R_C0 = [0.02, 0.05]; R_SEEDS = dict(dev=2026, conf=7919)
rd_variants = {f"c={c},c0={c0}": (c, c0) for c in R_C for c0 in R_C0}; rd_variants["noise_scale"] = (0.0, 0.05); rd_variants["A0 (c=.05,c0=.05)"] = (0.05, 0.05)
rd_cache = RESULTS_DIR / f"a0b_dev_{RUN_MODE}.csv"
if rd_cache.exists(): RD = pd.read_csv(rd_cache, keep_default_na=False, na_values=[""]); print("loaded", rd_cache)
else:
    t0 = time.time(); RD, nd = run_a0_grid(A0_DEV, R_SEEDS["dev"], rd_variants); RD.to_csv(rd_cache, index=False); print(f"stage D2: {nd} datasets in {(time.time() - t0) / 60:.1f} min")
RDM = a0_metrics(score_a0(RD)); RDM["fs_2pct"] = score_a0(RD, tol=0.02).groupby("rule", sort=False)["fs"].mean()
print("Stage D2 (development):"); print(RDM[["constant_lost", "fs_all", "fs_far", "far_linear", "lost_exact_near", "fs_2pct"]].astype(float).round(3).to_string())
elig = [r for r in rd_variants if r.startswith("c=") and RDM.loc[r, "constant_lost"] <= 0.20 and RDM.loc[r, "fs_all"] <= 0.02 and RDM.loc[r, "far_linear"] <= 0.05
        and RDM.loc[r, "lost_exact_near"] <= 0.12 and RDM.loc[r, "fs_2pct"] - RDM.loc["noise_scale", "fs_2pct"] <= 0.05]
rd_sel = min(elig, key=lambda r: (RDM.loc[r, "lost_exact_near"], rd_variants[r][0])) if elig else None
print(f"\nEligible: {elig}\nSelected: {rd_sel}" if rd_sel else "\nNo rule satisfies D1–D5: refinement is NO-GO; stage C2 is not run.")

# %%
if rd_sel:
    cv = {rd_sel: rd_variants[rd_sel], "noise_scale": (0.0, 0.05), "A0 (c=.05,c0=.05)": (0.05, 0.05)}; cc = RESULTS_DIR / f"a0b_conf_{RUN_MODE}.csv"
    if cc.exists(): RC = pd.read_csv(cc, keep_default_na=False, na_values=[""]); print("loaded", cc)
    else:
        t0 = time.time(); RC, nc = run_a0_grid(A0_CONF, R_SEEDS["conf"], cv); RC.to_csv(cc, index=False); print(f"stage C2: {nc} datasets in {(time.time() - t0) / 60:.1f} min (seed {R_SEEDS['conf']})")
    RCM = a0_metrics(score_a0(RC)); fs2r = score_a0(RC, tol=0.02).groupby("rule")["fs"].mean()
    print("Stage C2 (seed 7919), pooled proportions:"); print(RCM[["constant_lost", "fs_all", "fs_far", "far_linear", "lost_exact_near"]].astype(float).round(3).to_string())
    print("\n95 % Wilson: false simplification (all) and lost power (exact+near)"); print(RCM[["fs_all_ci", "lost_ci"]].map(lambda t: f"[{t[0]:.3f}, {t[1]:.3f}]").to_string())
    print("\nFalse simplification at 2 % scoring tolerance:"); print(fs2r.round(3).to_string())
    m = RCM.loc[rd_sel]
    rows = [("C1 lost power on constant", f"{m['constant_lost']:.1%}", "≤ 20 %", m["constant_lost"] <= 0.20), ("C2a false simplification, all", f"{m['fs_all']:.1%}", "≤ 2 %", m["fs_all"] <= 0.02),
            ("C2b false simplification, far", f"{m['fs_far']:.1%}", "= 0", m["fs_far"] == 0), ("C3 false acceptance constant/linear", f"{m['far_linear']:.1%}", "≤ 5 %", m["far_linear"] <= 0.05),
            ("C4 lost power exact+near", f"{m['lost_exact_near']:.1%}", "≤ 15 %", m["lost_exact_near"] <= 0.15), ("C5 fs at 2 % vs noise_scale", f"{fs2r[rd_sel]:.1%} vs {fs2r['noise_scale']:.1%}", "≤ +5 pts", fs2r[rd_sel] - fs2r["noise_scale"] <= 0.05),
            ("C6 lost power exact+near", f"{m['lost_exact_near']:.1%}", "≤ 10 %", m["lost_exact_near"] <= 0.10)]
    A0B = pd.DataFrame(rows, columns=["criterion", "observed", "pre-specified", "met"]); print("\n" + A0B.to_string(index=False))
    from IPython.display import Markdown, display
    display(Markdown(f"**A0b confirmation: {int(A0B['met'].sum())} of {len(A0B)} criteria met** (rule `{rd_sel}`, seed 7919)."))
