# Literature review: addendum (stage A6.1)

This addendum extends the original literature review (`Literature_Review_original_2026-11-23.pdf`). It is the text of notebook stage A6.1, written 2026-12-10.

**Status: two passes (2026-12-06 to 2026-12-10).** Pass 1 read abstracts through a fetch tool. Pass 2 (2026-12-10) read **the full text of 9 papers** supplied by the author as PDFs (marked FT in the table). It is still not a systematic review in the PRISMA sense: web search only, no Scholar, Scopus or Web of Science. The claim is "no work found in this search that combines all four elements", not a claim of priority.

**Elements judged (written before reading results).**
(i) a non-inferiority test of a named parametric form against a flexible reference, with a tolerance;
(ii) abstention when no candidate passes;
(iii) shape-guided candidates with multiplicity control across them;
(iv) an empirical audit of bound coverage conditional on acceptance.

**Search axes (standard web search, 2026-12-06 and 2026-12-10).**

| Axis | Query idea |
|---|---|
| a | equivalence / practical significance of lack of fit in regression |
| b | non-inferiority of a simple model against a flexible model under cross-validation |
| c | confidence sets of models, specification (lack-of-fit) tests |
| d | selective regression, abstention |
| e | cross-validation inference for differences of models |
| f | symbolic regression with statistical guarantees or uncertainty |
| g | shape-constrained tests of regression functions |

**Inclusion.** A paper is included if it tests or selects regression models with a formal criterion. **Exclusion.** Pure prediction benchmarks and symbolic search without a statistical criterion.

**Counts.** 18 records read at abstract level in pass 1. In pass 2, 9 of the earlier unverified items were read in full text (Cecil & Mentch; Dette 1999; Härdle & Mammen 1993; Horowitz & Spokoiny 2001; Zheng 1996; SHAREs; SymbolFit; SAFE; AI Feynman). Still not opened: PROTEST, and the Bayle et al. 2020 full text. Härdle & Mammen was read from the opening pages only (scanned PDF).

**Novelty table (abstract-level reading; "?" = not stated in the abstract).**

| Work | (i) NI vs flexible reference with tolerance | (ii) Abstains | (iii) Named forms + multiplicity | (iv) Coverage audit | Note |
|---|---|---|---|---|---|
| Cecil & Mentch (2025), Model Class Selection (arXiv 2511.11355) **FT** | **partly**: tolerance ε on multi-fold test error, tests whether a model *class* contains a near-optimal model | no (returns a confidence set of classes) | classes are additive linear models and random forests, not a library of named forms; multiplicity only discussed (α/d, BH, left to future work) | no | **closest found**. Target: the class contains an ε-optimal model, not adequacy of a named form against a flexible reference |
| Dette (1999), Ann. Statist. 27(3) **FT** | no (H0: exact parametric form; "tests for precise hypotheses" mentioned) | no | no | no | variance-estimator difference test |
| Härdle & Mammen (1993), Ann. Statist. 21(4) **FT (first pages)** | no (L2 distance of parametric vs kernel fit, null = parametric model correct) | no | no | no | wild bootstrap for critical values |
| Horowitz & Spokoiny (2001) **FT** | no (H0: f in parametric family) | no | no | no | adaptive rate-optimal test |
| Zheng (1996), J. Econometrics 75 **FT** | no (H0: parametric model correct) | no | no | no | consistent specification test |
| Hansen, Lunde & Nason (2011), MCS | no | set, not abstention | multiplicity yes | no | no reference model, no tolerance |
| Lei, CV with Confidence (arXiv 1703.07904) | no | set | multiplicity yes | no | CV p-values |
| Pavone et al. (arXiv 2004.13118), projpred | similar to a reference (elpd) | no | no | no | smallest submodel similar to reference |
| Dette, Möllenhoff, Volgushev & Bretz (JASA 2018) | equivalence of two parametric curves, ε | no | no | no | fixed pair of models |
| Guerre & Lavergne (2005) | no (exact fit null) | no | no | no | lack-of-fit test |
| Komarova & Hidalgo (arXiv 1909.01675) | no | no | several shapes | no | shape tests, no model choice |
| Zhang, Ding & Yang, Targeted CV (arXiv 2109.06949) | no | no | ? | no | best candidate for a region |
| Campbell (arXiv 2002.08476) | NI test of R² against a margin | no | no | no | one parameter, no reference model |
| Bayle et al. (2020); Austern & Zhou (arXiv 2001.11111); Bayle, Janson & Mackey (arXiv 2508.04409) | no | no | no | partly | CV inference; the last shows CV intervals for model differences can undercover without relative stability |
| Sokol et al. (arXiv 2402.16300); Pugnana et al. (arXiv 2311.09145) | no | **yes**, per prediction | no | conformal coverage | not per model choice |
| Kacprzyk & van der Schaar (2024), SHAREs (arXiv 2404.09788) **FT** | no | no | no | no | model class (GAM shapes + expression structure); no testing procedure in the paper (keyword search of the text) |
| SymbolFit (2025) **FT** | no | no | no | parameter-uncertainty coverage | χ²/NDF and p-value of each candidate (exact fit), parameter uncertainties |
| Gosiewska et al. (SAFE ML) **FT** | no | no | no | no | feature engineering, no test |
| Udrescu & Tegmark (2020), AI Feynman 2.0 **FT** | no | no | no | no | uses hypothesis testing for separability and noise tolerance in the search, not adequacy against a reference |
| Desmond (arXiv 2507.13033), ESR with MDL | ? | no | no | no | description-length ranking |
| Semenova, Rudin & Parr (arXiv 1908.01755) | no | no | no | no | Rashomon sets |
| Reuter & de Franca (arXiv 2606.06567) | not addressed | not addressed | not addressed | not addressed | survey |

**Reading.** The four papers on testing a parametric model against a nonparametric one (Härdle & Mammen, Zheng, Dette, Horowitz & Spokoiny) all test the **exact** null "the parametric model is correct", with no tolerance and no abstention outcome; ours tests approximate adequacy within a tolerance against a flexible reference. Cecil & Mentch is the closest on (i): same ingredients (cross-validation, studentised test, tolerance ε), but a different target (a class contains an ε-optimal model), without a library of named forms, without abstention as a decision outcome, and without a coverage audit; they leave uniform coverage to future work (α/d or BH). The symbolic-regression papers read in full (SHAREs, SymbolFit, SAFE, AI Feynman) contain no adequacy test against a flexible reference. Element (iv) is supported by Bayle et al. (2026), who show CV intervals for model differences can undercover. This is consistent with our contribution being the combination and the audit, not any single component. **Cecil & Mentch must be cited and differentiated in Paper A (already done).**

**Limits.** Full text was read through keyword search plus targeted reading of the method sections, so a mention in an unread passage could be missed. Abstract-level items may hide closer work. The search covered the web only.

**Gate:** all items marked ◇ in this table were read; PROTEST and the Bayle et al. 2020 full text remain unread, so A6.1 is closed as "first full pass done", not as complete coverage.
