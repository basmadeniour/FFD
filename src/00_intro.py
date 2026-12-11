# %% [markdown]
# # Automated Functional-Form Discovery for Interpretable Regression
# ### Reference implementation and validation study
#
# **Author:** Basma Nabil Mohammed Deniour · Computer Science (4th year) · deniourbasma@gmail.com
# **Companion documents:** *Research Proposal* (16 Oct 2026) and *Literature Review* (16 Oct 2026)
# **Status:** research code accompanying a proposal. Results are a simulation validation plus a small real-data benchmark; they are not a final evaluation of the proposal.
#
# ---
#
# ## Abstract
#
# Choosing *how* a predictor relates to the response (its functional form) is often harder than choosing a prediction algorithm.
# Flexible models (splines, GAMs) capture the relationship but yield no compact equation; symbolic regression searches for equations
# without first characterising the relationship. This notebook implements the pipeline proposed in the accompanying proposal:
#
# 1. fit a **Shape Probe** (a penalised spline with bootstrap uncertainty bands),
# 2. **characterise the shape** (monotonicity, curvature, turning points, saturation, localised change),
# 3. generate a small **shape-guided candidate set** of closed-form functions,
# 4. **accept the simplest candidate** whose cross-validated loss is non-inferior to the flexible reference within a pre-specified
#    tolerance $\delta$, with Benjamini–Hochberg control over the candidates tested,
# 5. otherwise **abstain** (`UNRESOLVED`) instead of forcing a simplification.
#
# It also implements the baselines and ablations defined in the proposal that can be run in pure Python (Fractional Polynomials with the
# Function Selection Procedure, blind search over the full library, and an FP variant equipped with the same acceptance rule).
#
# ## Contents
#
# | § | Section | Proposal reference |
# |---|---|---|
# | 0 | Setup, configuration, reproducibility | §10 |
# | 1 | Candidate library and complexity measure $k(g)$ | §4.1, §5 |
# | 2 | Synthetic data with known ground truth | §10.1 |
# | 3 | Shape Probe | §3.2, §3.3 |
# | 4 | Shape characterisation and shape-guided generation | §3.3, §4.2 |
# | 5 | Statistical acceptance, multiple-comparison control, abstention | §6 |
# | 6 | Baselines: FSP, blind search, FP + adequacy | §10.2 |
# | 7 | Verification of the components (unit, property and calibration tests) | §10 |
| 8 | Validation experiments: protocol, routing, outcomes, operating characteristic, power, sensitivity, efficiency, ablation (8.1–8.9); robustness extensions on untouched seeds (8.10–8.14: split-sample, multiplicity, bands, signal-scale tolerance, library size, open-world pilot, margin-floor repair and calibration diagnostic 8.15–8.17) | §11 |
| 9 | Real-data benchmark with nested cross-validation and stability | §9, §11 |
| 10 | Phase 2 prototype: additive model via backfitting | §8 |
| 11 | Deviations, limitations, reproduction, references, declarations | §12 |

### How to run
#
# * Python ≥ 3.10 with `numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`, `joblib`.
# * `FFD_MODE=smoke` (about 1 min), `demo` (default, about 10–15 min on 2 cores) or `full` (the frozen validation grid, seed 90210; hours).
# * All randomness derives from one seed through `numpy.random.SeedSequence`, so every table below can be regenerated exactly.

# %% [markdown]
# ## 0. Setup, configuration and reproducibility
#
# Every tunable quantity lives in one frozen `Config`. Following the proposal's pre-registration principle (§5, §6), the tolerance
# $\delta$, the FDR level, and the complexity measure are fixed **before** any evaluation and are not tuned on results.
#
# | Parameter | Value | Meaning |
# |---|---|---|
# | `delta_rel` | 0.05 | $\delta = 0.05 \times L_{\text{flex}}$: a candidate may be at most 5 % worse than the flexible reference (relative to its CV loss, i.e. close to the noise level) |
# | `alpha` | 0.05 | FDR level for Benjamini–Hochberg across the candidates tested |
# | `cv_folds`, `cv_repeats` | 10, 2 | repeated $K$-fold CV; the corrected resampled $t$-test is applied across the $J=20$ fold-level differences |
# | `n_boot` | 100 | bootstrap replicates for the Shape Probe bands |
# | `min_region` | 0.10 | a derivative-sign region must cover ≥ 10 % of the trimmed range to count (guards against noise-driven sign flips) |
# | `rae_tol` | 0.05 | tolerance used **only for evaluation** on synthetic data: an accepted form is a *false simplification* if its error against the true curve exceeds 5 % of the signal variance |

# %%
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
