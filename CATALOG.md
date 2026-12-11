# Catalogue and index of the repository

This file lists what is in the repository and where to find it. The status of the work (what is done and what is not) is in `README.md`. Counts and sizes were taken from the folder when this file was written.

## 1. Index by purpose

| If you want to… | Go to |
|---|---|
| Read the method and results | `docs/Paper_A_Reliable_Functional-Form_Selection.pdf` |
| See the plan for both papers | `docs/Roadmap_Paper_A_and_Paper_B.pdf` |
| Re-run or inspect everything | `notebook/FFD_Two_Papers_Notebook.ipynb` |
| See what was fixed before each run | `specs/` and `freeze/` |
| Find the code of a stage | `stages/` (large runs), `src/` (notebook chapter sources) |
| Find a result table | `notebook/results/` |
| Find the real-data files and their sources | `notebook/data/` (`data/` is an identical copy), `DATA_SOURCES.md` |
| Check licences | `LICENSE`, `LICENSE-DOCS.md`, `DATA_SOURCES.md` |
| See the literature search | `docs/Literature_Review_addendum_A6.1.md`, `docs/a61_working_notes.md` |
| Present the work | `docs/slides_source/` |

## 2. Top-level files

| File | Content |
|---|---|
| `README.md` | Status snapshot, method summary, layout, run instructions, what is not done |
| `CATALOG.md` | This file |
| `DATA_SOURCES.md` | Source, variables and row count of each real-data pair; licence caveats |
| `LICENSE` | MIT, for the code |
| `LICENSE-DOCS.md` | CC BY 4.0, for texts and figures; data keep their own terms |
| `requirements.txt` | Python package versions |
| `.gitignore` | Ignores caches and checkpoints |

## 3. `notebook/`: the main notebook and everything it reads

The notebook reads its inputs by relative path, so the folders below must stay next to it.

| Path | Content |
|---|---|
| `FFD_Two_Papers_Notebook.ipynb` | The whole study: 216 cells. Part 0 foundations, Paper A (stages A0 to A7), Paper B (stages B0 to B6) |
| `results/` | Summaries of all runs (73 files, about 56 MB): CSV and JSON, `*_demo` and `*_full` variants, per-stage folders `a13_full` … `a31_full`, `a2_frozen_src`, `run_manifest.json` |
| `data/` | 13 real-data pairs, columns `x`, `y` |
| `figures/` | 9 figures used in the notebook (`fig01` … `fig08`, `fig_a2_risk_coverage`) |
| `probe_value/` | Probe-Value study (Paper B, stage B3): scripts `pilot*.py`, `lib*.py`, `freeze_keys.py`, logs and `chunks/` of partial results |
| `a13/` | Runner and library of stage A1.3 (kept here because the notebook calls them from this path) |

### Notebook map

| Part / stage | Cells | Topic |
|---|---|---|
| 0.1 to 0.9 | 6 to 35 | Setup, candidate library, synthetic data, Shape Probe, shape-guided generation, acceptance and abstention, baselines, component checks, open-world generators |
| A0 | 37 to 92 | Tolerance rule: primary validation (seed 90210), robustness (27182), signal-scale tolerance (16180), library growth (8675), margin floor (2026 and 11235), refinement A0b, gate decision |
| A1 | 93 to 119 | Calibration of the bound: diagnostic, formal claim, A1.3 confirmation, A1.4 decomposition, A1.5 cross-fitting, A1.6 nested SE (seed 30103), A1.7 margin aligned with the tolerance (seed 40121) |
| A2 | 120 to 136 | Comparison with GAM, MARS-like and FSP-like (seed 5772); A2.6 lack-of-fit tests and `mfp` check (not done, needs R); A2.7 decision rules on the same data (seed 35711) |
| A3 | 137 to 141 | Robustness to departures from the base error model |
| A4 | 142 to 150 | Real data: pilot, pre-specified tolerance and blind search; A4.3 full study (not done) |
| A5 | 151 to 155 | Multi-predictor prototype (outside Paper A) |
| A6 | 156 to 158 | Literature search protocol and novelty table (A6.1) |
| A7 | 159 to 165 | Deviations, limitations, reproduction, references, declarations |
| B0 to B6 | 166 to 216 | Paper B, open-world discovery (deferred) |

Seed 7919 is reserved and has not been used.

## 4. `specs/`: written before each run (8 files)

| File | Stage | State |
|---|---|---|
| `a14_spec_v2.md`, `a14_spec_v3.md` | A1.4 decomposition of the coverage gap | v2 draft after review; v3 frozen 2026-12-03 |
| `a15_spec_v2.md`, `a15_spec_v3.md` | A1.5 cross-fitted bound | v2 draft; v3 frozen |
| `a16_spec_v2.md` | A1.6 nested-CV standard error | frozen |
| `a17_spec_v2.md` | A1.7 margin aligned with the tolerance | frozen |
| `a27_spec_v2.md` | A2.7 decision rules from the literature | frozen |
| `a31_spec_v2.md` | A3.1 robustness to error-model departures | frozen |

## 5. `freeze/`: machine-readable frozen settings (8 files)

`a13_freeze.json`, `a14_freeze.json`, `a15_freeze.json`, `a16_freeze.json`, `a17_freeze.json`, `a27_freeze.json`, `a2_freeze.json`, `a31_freeze.json`. Each holds the seeds, grids and thresholds fixed for that stage. Copies of most of them are also in `notebook/results/`.

## 6. `stages/`: runners for the large runs (13 files)

| Folder | Files |
|---|---|
| `a13/` | `a13_run.py`, `lib_a13.py` |
| `a14/` | `a14_run.py`, `lib_a14.py` |
| `a15/` | `a15_run.py`, `lib_a15.py` |
| `a16/` | `a16_run.py`, `lib_a16.py` |
| `a27_a17/` | `a17_run.py`, `a27_run.py`, `lib_a27.py` |
| `a31/` | `a31_run.py`, `lib_a31.py` |

Each runner resumes per dataset from its stored files.

## 7. `src/`: chapter sources of the notebook (27 files)

Percent-format Python files, one per chapter of an earlier version of the notebook. **Their headings and cross-references still use the old numbering (§8.x, §9, §10, §11).** The notebook has the unified numbering (A0 to A7).

| Files | Content |
|---|---|
| `00_intro` | Title and overview |
| `01_library` | Candidate library and complexity measure |
| `02_data` | Synthetic data with known truth |
| `03_probe` | Shape Probe |
| `04_accept` | Acceptance, multiplicity control, abstention |
| `05_baselines`, `05b_tests` | Baselines and component checks |
| `06_experiments`, `07_analysis` | Validation protocol and probe routing |
| `07b_extensions` to `07d_scaling` | Robustness extensions, signal-scale confirmation, library scaling |
| `07e_open_world`, `07f_open_eval` | Open-world extension and its evaluation design |
| `07g_a0_floor`, `07h_a0_refine`, `07i_calibration` | Margin floor, refinement A0b, calibration diagnostic |
| `07j_a2_protocol` to `07n_a2_reading` | A2 protocol, baselines, run, results, reading |
| `08_realdata`, `08b_realdata2` | Real-data pilot |
| `09_phase2` | Additive-model prototype |
| `10_end` | Limitations, deviations, reproduction |
| `tools.py` | Helper that turns these sources into a notebook |

## 8. `docs/`

| File | Content |
|---|---|
| `Paper_A_Reliable_Functional-Form_Selection.pdf` | Paper A draft, 19 pages |
| `Roadmap_Paper_A_and_Paper_B.pdf` | Plan for both papers, 13 pages |
| `Research_Proposal_original_2026-11-23.pdf` | Original proposal, not updated |
| `Literature_Review_original_2026-11-23.pdf` | Original literature review, not updated |
| `Literature_Review_addendum_A6.1.md` | Search protocol and novelty table (A6.1), generated from the notebook |
| `a61_working_notes.md` | Working notes of the literature reading |
| `slides_source/project/` | Source of the 28-slide deck: `deck.json` (order), `deck.css`, `slides/*.html` |
| `README.md` | Status of each file in this folder |

## 9. `data/` and `notebook/data/`

Same 13 files in both places: `airq_temp`, `airq_wind`, `boston_lstat`, `boston_rm`, `cars_speed`, `diabetes_bmi`, `diabetes_s5`, `diamonds_carat`, `faithful_wait`, `mtcars_hp`, `mtcars_wt`, `prestige_inc`, `trees_girth` (`.csv`). Details in `DATA_SOURCES.md`.

## 10. Not in this repository

* Per-dataset outputs of A1.7 and A2.7 (`a17_full_run_outputs.zip`, `a27_full_run_outputs.zip`): intended as release assets.
* The cited third-party papers (not redistributed).
* R scripts for A2.6 and the A4.3 real-data study (not written yet).
