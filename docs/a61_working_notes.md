# A6.1 literature search: working notes (2026-12-06, interrupted by rate limit at 5 of ~10 planned fetches)

Planned axes (written before reading results): (a) non-inferiority/equivalence of a named parametric form vs flexible reference; (b) confidence sets of models / near-optimal model sets; (c) specification (lack-of-fit) tests of parametric vs nonparametric; (d) abstention / selective regression; (e) CV inference for differences of models. Novelty claim is judged against our elements (i) NI test vs flexible reference with tolerance, (ii) abstention when none passes, (iii) shape-guided candidates + multiplicity control, (iv) empirical check of bound coverage.

Opened and read (abstract level, via fetch tool):
- Hansen, Lunde, Nason (2011), Model Confidence Set, Econometrica 79(2), 453-497, DOI 10.3982/ECTA5771. Set of models containing the best at a confidence level; no reference model assumed. Closest in spirit to (ii) (a set, not one model) but no tolerance vs a flexible reference.
- Lei, Cross-Validation with Confidence (arXiv 1703.07904; year not stated on the page opened). Returns a confidence set of competitive models via CV p-values; level alpha; no tolerance or reference described in the part read (page truncated at 100k of 599k chars).
- Cecil and Mentch, Model Class Selection (arXiv 2511.11355, 17 Nov 2025). Confidence set of model CLASSES containing a risk-optimal model; tolerance epsilon; compares each class to a chosen comparator class (e.g. most complex); CV-based studentised test over k_n=10 splits; BH/alpha-split for uniform coverage. CLOSEST found so far to (i) and (v): must be cited and differentiated (target: class contains an optimal model, not adequacy of a named form vs a P-spline with 5% of signal variance; no abstention, no shape probe).
- Guerre and Lavergne (2005), Ann. Statist. 33(2), 840-870: data-driven smooth lack-of-fit test of a parametric regression vs nonparametric alternatives. Testing exact fit (null = parametric), unlike our approximate non-inferiority.

Not opened (candidates, unverified): Hardle and Mammen (1993), Zheng (1996), Horowitz and Spokoiny (2001), Dette (1999, Ann. Statist. 27(3), page blocked by bot protection), Selective regression papers (arXiv 2311.09145, 2402.16300; fetch blocked by rate limit).

Status: not complete; no novelty conclusion yet. Resume: fetch the selective-regression and specification-test items, add a search on equivalence/non-inferiority tests for lack of fit ("practical significance of lack of fit", "relevant hypotheses" Dette/Munk), then fill the table and write the Related-work addendum to Paper A.

## Update 2026-12-06 evening
Also read (abstract level): Pavone et al. 2020 (arXiv 2004.13118, projpred reference model, smallest submodel with elpd similar to reference, prob. rule alpha=0.16 default, no abstention); Dette, Mollenhoff, Volgushev, Bretz (arXiv 1505.05266, equivalence of two PARAMETRIC regression curves, L2 and sup distance); Semenova, Rudin, Parr (arXiv 1908.01755, Rashomon sets); Reuter and de Franca (arXiv 2606.06567, UQ in SR survey: abstention and test vs flexible reference not addressed).
Paper A: related-work paragraph + softened Gap sentence + 8 reference entries added (doc rev 66+).
Candidate strengthening (not yet specified, needs user go-ahead and fresh seed): (1) A1.6 nested-CV bound for the DIFFERENCE of two models (BHT 2024 leave this as future work) ; (2) A2.7 baselines: projpred-style rule, one-SE rule, CVC/MCS-style set, Dette-type equivalence test, same data, rules fixed before run.
