# Final results: hallucination-aware review prioritization (Section 4)

All scores come from the frozen pipeline (`results/section4/section4_methodology_freeze.json`, created before test D was computed). Percentiles were fitted on dev only; test was evaluated once. Before the freeze, a partial test run (NLL, semantic entropy, finding entropy; no image disagreement) was seen; no setting was changed afterwards.

## Setup in brief
- Error E (per study): any of five findings (atelectasis, cardiomegaly, consolidation, edema, pleural effusion) that the greedy draft states as present while the reference denies or omits it (unsupported), or that the reference states as present while the draft denies or omits it (omission). Uncertain statements are excluded. Labels: CheXbert on reference and draft reports.
- Signals: NLL (mean token NLL of the greedy draft), S (normalized semantic entropy over 5 samples), F (mean finding-state entropy), D (image-report disagreement from the separate CheXpert verifier, primary score = cardiomegaly, calibrated on prob_cal). Q = (percentile(S) + percentile(D)) / 2.
- Budgets 10/20/30% of reports flagged for extra review; 20% is primary. Paired bootstrap (1000 reps) 95% intervals.

## Results at the 20% review budget (error capture)
| Method | dev (n=367, 70 errors) | risk_cal (n=367, 58) | **test (n=550, 98)** |
|---|---|---|---|
| Random | 0.20 | 0.20 | 0.20 |
| NLL | 0.49 | 0.41 | 0.49 (0.42-0.59) |
| Semantic entropy S | 0.37 | 0.45 | 0.35 (0.26-0.43) |
| Finding entropy F | 0.33 | 0.29 | 0.27 (0.19-0.34) |
| Image disagreement D | 0.47 | 0.47 | 0.51 (0.42-0.60) |
| **Combined Q (S + D)** | 0.50 | 0.55 | **0.51 (0.43-0.60)** |
| Combined S, D, F | 0.47 | 0.45 | 0.52 (0.43-0.60) |
| Combined NLL, S, F, D | 0.54 | 0.45 | 0.50 (0.43-0.59) |

Test, Q: warning precision 0.455, residual risk 0.109 (random: 0.176, 0.179).

Paired differences on test (Q minus method, 95% interval): random +0.22 to +0.40; S +0.08 to +0.25; F +0.14 to +0.36; NLL -0.09 to +0.11; D -0.09 to +0.09; S+D+F -0.08 to +0.07; all four -0.08 to +0.08.

## Conclusions
1. Every review-prioritization signal except finding entropy catches roughly 2.5 times as many errors as random selection at a 20% budget. This holds on all three splits.
2. Combining semantic entropy with image disagreement is clearly better than semantic entropy alone, but it is not distinguishable from image disagreement alone, from NLL, or from the other combinations. The research hypothesis that the combination finds more errors than either method alone is therefore not supported by this data. On risk_cal the combination looked better (0.55 vs 0.47), but that did not replicate on test (0.51 vs 0.51).
3. Semantic entropy is weak on its own because the generator reproduces one normal-report template for roughly three quarters of studies, so sampled reports rarely differ in meaning.
4. Errors are almost entirely omissions (none unsupported in dev or risk_cal, 1 of 98 on test): the generator rarely asserts abnormal findings. Cardiomegaly and atelectasis omissions dominate; the verifier only covers cardiomegaly in its primary score, so atelectasis and other omissions are mostly missed.

## Risk calibration (Q, risk_cal; applied once to test)
Fixed-sequence binomial test on risk_cal, candidate thresholds from dev quantiles, confidence 90%.
| Target error rate among accepted | Accepted share of test reports | Observed error rate among accepted (test) |
|---|---|---|
| <= 10% | 14.0% | 1.3% |
| <= 12% | 77.3% | 10.4% |
| <= 15% | 81.1% | 11.2% |
The target held on test at all three levels. The guarantee applies only to the reference-defined error E and assumes risk_cal and test are exchangeable.

## Limitations
- E is a proxy from CheXbert labels of reports, not an image-based or clinician judgment; labeler errors and findings the radiologist simply did not mention both affect it.
- One generator (FLAN-T5 Small with LoRA), one dataset, fewer than 100 errors per split: intervals are wide, and small differences between methods cannot be resolved.
- No patient identifiers, so patients may appear in more than one split.
- D covers cardiomegaly only in its primary form; the exploratory two-finding score was not used for the headline results.
- The generator's template repetition limits what semantic entropy can show. A generator with more varied outputs could change the conclusion.
- Study-level equal-weight percentile combination was fixed in advance and not tuned.
