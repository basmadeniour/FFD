# Automated Functional-Form Discovery for Interpretable Regression

Research notebook and code for two papers.

* **Paper A.** Reliable functional-form selection under a closed world: an abstaining decision procedure.
* **Paper B.** Open-world discovery. Deferred; only a pilot design and pilot results exist.

> **Status: work in progress, a snapshot, not a final version.** Paper A is not closed. See "What is not done".

See `CATALOG.md` for the full catalogue and index of the repository.

## What the method does

Shape Probe → shape-guided candidates from a 13-family library → repeated cross-validation (10 folds × 2 repeats) against a P-spline flexible reference → Nadeau–Bengio corrected-t non-inferiority test with margin δ = τ·(V̂_f + L_flex) → Benjamini–Hochberg at 0.05 → the simplest accepted candidate is returned, or the procedure abstains.

The tolerance τ is chosen by the user. The headline standard of Paper A is **5 %** of the signal variance (τ = 0.05, method version 1). A stricter **2 %** standard (τ = 0.02, method version 2) is reported alongside, with its costs (more abstention, lower power in the hardest stratum). The 5 % level is a design choice, not a statistical law. Results under both standards had been seen when this choice was made.

The upper bound used for acceptance is an **empirically evaluated approximate bound**, not a certificate and not a 95 % guarantee: its measured coverage of the true excess error among accepted candidates was about 89–91 % against a nominal 95 %.

## Layout

| Path | Content |
|---|---|
| `notebook/FFD_Two_Papers_Notebook.ipynb` | The notebook (executed, 216 cells). Start here. |
| `notebook/results/` | Summaries of every run (CSV and JSON). Per-dataset files of A1.7 and A2.7 are not included (see Releases). |
| `notebook/data/`, `notebook/figures/` | The 13 real-data pairs used in the pilot; figures. |
| `notebook/probe_value/`, `notebook/a13/` | Pilots of the Probe-Value study (Paper B) and the A1.3 code, read by the notebook. Keep them next to the notebook. |
| `src/` | Pipeline modules of the notebook (`00_` to `10_`). |
| `stages/` | Run code of each frozen stage: A1.3 (`a13`), A1.4 (`a14`), A1.5 (`a15`), A1.6 (`a16`), A3.1 (`a31`), A2.7 and A1.7 (`a27_a17`). |
| `specs/` | The specification of each stage, frozen before its run. |
| `docs/` | Paper A draft (PDF), roadmap (PDF), original proposal and literature review, slide source. See `docs/README.md` for what is current. |
| `freeze/` | Freeze records: seeds, spec hashes, code hashes. |

## Method of work

* Hypotheses and criteria are written before each run; failed criteria are reported as failures.
* Confirmation runs use fresh seeds. Thresholds and methods are not retuned after results.
* Seed 7919 is reserved and unused.
* Datasets and regimes are not selected by method performance.
* "Adequate" means a sufficient approximation to the truth, not recovery of the true law.

## Running

```
pip install -r requirements.txt
cd notebook
FFD_MODE=smoke jupyter nbconvert --to notebook --execute FFD_Two_Papers_Notebook.ipynb   # about 1 minute
```

The notebook uses the `python3` kernel. A smoke run of this repository copy finished without errors (216 cells).

Modes: `smoke`, `demo` (default), `full` (frozen grids). Cached results are read from `results/`; delete a result file to force re-simulation. Container restarts can stop long runs; the stage runners resume per dataset from their stored files.

## Reproducing a frozen stage

Each `stages/*/` folder holds the run code. Compare the spec and code hashes with the records in `freeze/` before comparing results. The environment of the recorded runs: Python with numpy 2.5.3, scipy 1.16.3, pandas 3.0.5, scikit-learn 1.9.1, 2 CPU cores.

## What is not done

* **Real-data benchmark (A4.3):** only a 13-pair pilot exists.
* **Verification of the FSP-like baseline against R `mfp`, and of the MARS-like baseline against `earth` (A2.6):** needs R, not done.
* **Literature review (A6.1):** two passes (abstract level, then full text of 9 papers). Not a systematic review in the PRISMA sense.
* **Declarations (A7.5):** to be completed by the author.
* **Known limits:** the bound under-covers; author-designed truth functions; one variance function, one heavy-tailed law and one design density in the robustness study; the margin depends on a tolerance that the user must choose.

## Author

Basma Nabil Mohammed Deniour, Computer Science (4th year).

Licence: code under MIT (`LICENSE`); texts and figures under CC BY 4.0 (`LICENSE-DOCS.md`); the real-data files keep the terms of their sources (`DATA_SOURCES.md`).
