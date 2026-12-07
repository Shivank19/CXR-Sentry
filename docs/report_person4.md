# Hallucination Assessment and Combined Evaluation (Person 4 section)


## Overview

On the held-out test split, image-report disagreement and our combined score each flag about 51% of faulty reports when only 20% of reports can receive extra review, against 20% for random selection. Combining semantic entropy with image disagreement does not beat image disagreement alone.

This section covers the evaluation stage of the pipeline. It takes the greedy chest X-ray reports from the generator (Participant 1), the verifier disagreement scores (Participant 2) and the CheXbert labels and uncertainty scores (Participant 3), and tests whether these signals identify reports whose findings disagree with the reference radiology report. All reports would still receive standard radiologist review. The question is how well each signal prioritizes reports for closer examination, and whether combining signals helps.

## Methods

**Error definition.** We compare each greedy generated report with its reference report using CheXbert labels (positive, negative, uncertain, not mentioned) for five findings: atelectasis, cardiomegaly, consolidation, edema and pleural effusion. A finding is unsupported when the generated report says it is present and the reference denies or omits it. It is an omission when the reference says it is present and the generated report denies or omits it. Uncertain statements are excluded. A study has E = 1 if at least one finding is unsupported or omitted, and E = 0 otherwise.

**Signals.** Four scores rank reports, with higher meaning review first:

- NLL: mean token negative log-likelihood of the greedy report.
- S: normalized semantic entropy over five sampled reports (temperature 0.7, top-p 0.9), clustered by bidirectional entailment with a DeBERTa model.
- F: finding-state entropy, the mean over the five findings of the entropy of CheXbert states across the five samples.
- D: image-report disagreement. A separate CheXpert-trained DenseNet-121 gives a probability, calibrated by Platt scaling on the probability-calibration split, for cardiomegaly. D is 1 minus that probability if the report says the finding is present, and the probability itself if the report denies or omits it.

**Combination.** Each score is converted to an empirical percentile fitted on the development split only. The primary combined score is Q = (percentile of S + percentile of D) / 2, as specified in the proposal. Secondary variants average S, D and F, and NLL, S, F and D, with equal weights.

**Review budgets and metrics.** At budgets of 10%, 20% (primary) and 30%, the highest-scoring reports are flagged. We report error capture (flagged errors over all errors), warning precision (flagged errors over flagged reports), residual risk (errors among unflagged reports) and AUPRC. Ties are broken by one fixed random key per study, shared by all methods. Random selection is the average of 200 random draws. Confidence intervals are 95% paired bootstrap intervals over studies (1000 resamples), and paired differences are computed against Q.

**Risk calibration.** For Q, reports below a threshold are auto-accepted. Candidate thresholds are the 5th to 95th percentile of development scores in steps of five points. On the risk-calibration split, fixed-sequence testing with exact binomial p-values certifies the largest acceptance rate whose error rate stays at or below a target of 10%, 12% or 15% with 90% confidence (Learn then Test). The certified threshold is then applied to the test split once.

**Freeze and data splits.** The splits are 2,018 training, 367 development, 367 probability-calibration, 367 risk-calibration and 550 test studies. All rules above were fixed before test disagreement scores were computed, and the freeze file records hashes of the code and inputs. A partial test run (NLL, S and F only, without D) was seen before the freeze. No setting changed afterwards.

**Test disagreement scores.** The verifier scripts of Participant 2 are written to refuse the test split. We therefore recomputed D for test from the raw verifier logits and the saved calibrators, using the same formula. The same code reproduces their published development and risk-calibration scores to within 1e-15.

## Results

At the 20% review budget on the test split (550 studies, 98 with errors, 17.8%), image disagreement and Q both capture 51% of errors, NLL captures 49%, and random selection captures 20%. Errors are almost entirely omissions: all of them in the development and risk-calibration splits, and 97 of 98 on test, where one study has an unsupported finding. At the 10% budget, Q captures 33.7% of errors (D alone 31.6%, NLL 29.6%, random 9.7%), and at 30% it captures 64.3% (D alone 63.3%, NLL 60.2%, random 30.4%).

| Method | Dev error capture | Risk-cal error capture | Test error capture (95% CI) | Test warning precision | Test residual risk |
| --- | --- | --- | --- | --- | --- |
| Random | 0.20 | 0.20 | 0.197 (0.183-0.216) | 0.176 | 0.179 |
| NLL | 0.49 | 0.41 | 0.490 (0.415-0.585) | 0.436 | 0.114 |
| Semantic entropy S | 0.37 | 0.45 | 0.347 (0.260-0.427) | 0.309 | 0.145 |
| Finding entropy F | 0.33 | 0.29 | 0.265 (0.186-0.338) | 0.236 | 0.164 |
| Image disagreement D | 0.47 | 0.47 | 0.510 (0.420-0.598) | 0.455 | 0.109 |
| Q: S and D combined | 0.50 | 0.55 | 0.510 (0.426-0.595) | 0.455 | 0.109 |
| S, D and F combined | 0.47 | 0.45 | 0.520 (0.430-0.604) | 0.464 | 0.107 |
| NLL, S, F and D combined | 0.54 | 0.45 | 0.500 (0.425-0.589) | 0.445 | 0.111 |

On test, the paired 95% intervals for Q minus each method exclude zero for random (+0.22 to +0.40), semantic entropy alone (+0.08 to +0.25) and finding entropy alone (+0.14 to +0.36). They include zero for NLL (-0.09 to +0.11), image disagreement (-0.09 to +0.09), the S, D and F variant (-0.08 to +0.07) and the four-signal variant (-0.08 to +0.08).

The combination looked better on the risk-calibration split (0.55 against 0.47 for D alone), but that did not hold on test (0.51 against 0.51).

**Risk calibration.** Thresholds certified on the risk-calibration split held on test at all three targets.

| Target error rate among accepted reports | Share of test reports accepted | Observed error rate among accepted (test) |
| --- | --- | --- |
| 10% or less | 14.0% | 1.3% |
| 12% or less | 77.3% | 10.4% |
| 15% or less | 81.1% | 11.2% |

At the 12% target, 77% of reports are auto-accepted with an observed 10.4% error rate, and the remaining 23% are flagged for extra review. These bounds apply only to errors defined against the reference report.

## Discussion

The signals work, but the combination adds nothing over the best single signal. Image disagreement, NLL and the combined scores all catch about 50% of faulty reports at a 20% budget, roughly 2.5 times the random rate, on all three splits. Their intervals overlap heavily, so no method can be declared the winner. Our hypothesis, that combining semantic entropy with image disagreement finds more errors than either alone, is supported only against semantic entropy.

Semantic entropy is weak on its own because the generator reproduces one normal-report template for about 76% of development studies. Sampled reports then rarely differ in meaning, even when the reference report contains an abnormal finding. This is a limit of the generator, not of the entropy measure, and a generator with more varied output could change the picture.

**Failure cases.** On the risk-calibration split, the 20% budget with Q flags 74 reports: 32 contain an error and 42 do not, and 26 faulty reports are missed. Three patterns stand out:

- Nearly every error is an omission. The generator rarely asserts an abnormal finding, so no unsupported finding appeared in the development or risk-calibration splits, and only one appeared on test.
- Cardiomegaly accounts for 37 of the 58 errors, and the verifier's primary score covers only cardiomegaly. Of the 14 errors that involve neither cardiomegaly nor pleural effusion, only 6 were flagged, so atelectasis and other omissions are largely invisible to the image signal.
- Errors score higher on image disagreement (median 0.25 against 0.08 for error-free reports), while semantic entropy separates them weakly (median 0.66 against 0.59). The top-ranked reports without errors show both high entropy and high disagreement scores; the manual review below separates the causes.

The flagged and missed reports for each split are saved in the result folders for case-by-case review.

## Additional analyses

**Uncertain statements as omissions.** The generator never writes an uncertain finding, so no study has an uncertain generated statement about a reference-positive finding. The error indicator that counts such statements as omissions is therefore identical to E on the development, risk-calibration and test splits, and every result above is unchanged. As an exploratory variant, we also counted a reference-uncertain finding that the generator denies or omits as an error. Errors then rise from 98 to 118 on test. At the 20% budget on test, Q captures 49.2% of errors, against 46.6% for both D and NLL, 34.7% for S, 24.6% for F and 19.8% for random selection. On the development split, NLL (47.5%) and D (46.2%) are slightly ahead of Q (45.0%), so the ranking of the top methods is not stable.

**Clinical finding agreement.** We compared the labels of the greedy and reference reports for the five findings, counting a finding as positive when CheXbert says positive. The reference reports contain 119 positive findings across the 550 test studies, and the generator produced 1. Recall and F1 are 0 for atelectasis, cardiomegaly, consolidation and edema, and kappa is about 0 for every finding. Agreement looks high (accuracy of positive against not positive 0.956, exact-state agreement 0.676) only because most findings are negative or unmentioned. The generator behaves almost as a normal-report template, which also explains the weak semantic entropy.

**Failure-case review (development split).** Greedy report text was available for the development split only, so we read the top-ranked 20% by Q by hand: 20 false alarms and 20 missed errors. Of the 20 false alarms, 13 pair a normal reference with a normal generated report. The other 7 have an abnormality in the reference outside the five scored findings (a hilar nodular opacity, bronchitis, cystic fibrosis, calcified nodes, dextrocardia, aortic calcification, emphysema) that the generated report calls normal. The flag was reasonable, but the error proxy cannot count it. Of the 20 missed errors, 12 are real: the reference clearly states the finding (6 cardiomegaly, 4 atelectasis, 1 consolidation, 1 pleural effusion). Four are likely CheXbert labelling artefacts, where the reference says the heart is normal but the label says cardiomegaly, and 4 are ambiguous (heart size at the upper limit of normal, or atelectasis versus scar). About a third of the missed errors are therefore not clear model failures. The review sheet is in the repository.

## Limitations and reproducibility

The results rest on a proxy for report errors and on a small sample, so they show how well each signal predicts disagreement with the reference report, not clinical harm.

- **Proxy error.** E compares CheXbert labels of two reports. Labeler mistakes affect it, and a finding the radiologist did not mention counts as absent even if it was present.
- **Sample size.** One generator, one dataset and fewer than 100 errors per split give wide intervals. Differences of a few points between methods cannot be resolved.
- **No patient identifiers.** The same patient may appear in more than one split, and the bootstrap treats studies as independent.
- **Narrow image signal.** The primary disagreement score covers cardiomegaly only. A two-finding variant (cardiomegaly and pleural effusion) exists but was not used for the headline results.
- **Fixed combination.** The equal-weight percentile average was set in advance and not tuned.
- **Risk bound.** The certified error rates assume the risk-calibration and test splits are exchangeable, and they apply only to errors defined against the reference report.
- **Early look at test.** A partial test run without disagreement scores was seen before the methodology freeze. No setting was changed afterwards.

**Reproducibility.** The evaluation code is in the `cxr_sentry.evaluation` package. `run_eval` produces the comparison tables, plots and failure-case lists for a split. `test_disagreement` recomputes the verifier disagreement scores from raw logits. `risk_control` produces the risk calibration, and `freeze` records the methodology with file hashes. Inputs are the handoffs of Participants 1 to 3. Random seeds are fixed at 0, and the bootstrap uses 1000 resamples.
