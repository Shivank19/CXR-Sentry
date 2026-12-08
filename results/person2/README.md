# Participant 2 Results — CXR-Sentry

This directory contains selected aggregate results and configuration records from the original group experiment: dataset preparation, CheXpert image verification, probability calibration and image–report disagreement. The original cohort contains **3,669 studies** (split seed `5526`). These are publication copies of the frozen Participant 2 artifacts, not a new experiment.

For methodology, implementation and interpretation, see [Participant 2 report](../../docs/report_person2.md).

## Key results

| Metric | Result |
| --- | --- |
| Train / dev / prob_cal / risk_cal / test | 2,018 / 367 / 367 / 367 / 550 |
| Primary finding | Cardiomegaly |
| Exploratory finding | Pleural effusion |
| Primary calibration support | 40 positive, 247 negative |
| Exploratory calibration support | 11 positive, 252 negative |
| Cardiomegaly Brier score (raw → OOF) | 0.130936 → 0.105821 |
| Pleural effusion Brier score (raw → OOF) | 0.104751 → 0.033903 |
| Non-test studies scored | 3,119 |
| Primary raw vs calibrated development review overlap | 74/74 (20% budget) |

OOF = out-of-fold. These internal diagnostics assess report-derived proxy labels and do not establish clinical accuracy.

## File guide

| Directory / file | Contents |
| --- | --- |
| [`dataset/split_config.json`](dataset/split_config.json) | Cohort size, split seed, ratios, counts and manifest checksum |
| [`calibration/calibration_target_config.json`](calibration/calibration_target_config.json) | Eligible reference states, finding support and primary/exploratory roles |
| [`calibration/calibrator_parameters.json`](calibration/calibrator_parameters.json) | Exact final Platt coefficients, intercepts and fitting metadata |
| [`calibration/diagnostics/calibration_comparison.csv`](calibration/diagnostics/calibration_comparison.csv) | Raw versus OOF probability-quality comparisons |
| [`calibration/diagnostics/calibration_metrics.csv`](calibration/diagnostics/calibration_metrics.csv) | Raw, in-sample, OOF and prevalence-baseline metrics |
| [`calibration/diagnostics/calibration_diagnostics_config.json`](calibration/diagnostics/calibration_diagnostics_config.json) | Cross-validation, reliability binning and diagnostics configuration |
| [`calibration/diagnostics/cross_validation_folds.csv`](calibration/diagnostics/cross_validation_folds.csv) | Aggregate fold support and fitted coefficients |
| [`calibration/diagnostics/reliability_bins.csv`](calibration/diagnostics/reliability_bins.csv) | Reliability-bin statistics |
| [`calibration/diagnostics/reliability_cardiomegaly.svg`](calibration/diagnostics/reliability_cardiomegaly.svg) | Primary reliability diagram |
| [`calibration/diagnostics/reliability_pleural_effusion.svg`](calibration/diagnostics/reliability_pleural_effusion.svg) | Exploratory reliability diagram |
| [`calibrated_probabilities/calibrated_probability_summary.csv`](calibrated_probabilities/calibrated_probability_summary.csv) | Aggregate probability distributions by split and finding |
| [`calibrated_probabilities/probability_export_config.json`](calibrated_probabilities/probability_export_config.json) | Frozen probability-export settings and provenance |
| [`disagreement/disagreement_config.json`](disagreement/disagreement_config.json) | Score definition, eligible finding states and aggregation rules |
| [`disagreement/disagreement_score_summary.csv`](disagreement/disagreement_score_summary.csv) | Aggregate primary and exploratory scores, raw and calibrated |
| [`disagreement/sensitivity/disagreement_sensitivity_comparison.csv`](disagreement/sensitivity/disagreement_sensitivity_comparison.csv) | Rank correlations and review-set overlap |
| [`disagreement/sensitivity/disagreement_sensitivity_config.json`](disagreement/sensitivity/disagreement_sensitivity_config.json) | Development sensitivity protocol and review-budget settings |
| [`disagreement/sensitivity/disagreement_sensitivity_summary.csv`](disagreement/sensitivity/disagreement_sensitivity_summary.csv) | Score distributions and eligible-study counts for each variant |
| [`disagreement/sensitivity/generated_finding_state_distribution.csv`](disagreement/sensitivity/generated_finding_state_distribution.csv) | Aggregate generated finding-state counts |
| [`reproducibility/verifier_methodology_freeze.json`](reproducibility/verifier_methodology_freeze.json) | Original methodology and artifact SHA-256 records |

## Provenance and reproduction

The files are copied without changing their contents from `MLH/data/splits/` and `MLH/outputs/verifier/`. The 19 listed files should retain their original filenames. Source scripts are under [`src/`](../../src/). Figures are in [`docs/figures/`](../../docs/figures/).

The original runtime expects `data/manifests/`, `data/splits/`, `outputs/chexbert/`, `outputs/generator/` and `outputs/verifier/`. Reproduction requires the original group split assignments, raw dataset, pretrained checkpoints and participant handoffs. The published copies do not replace those inputs. The freeze includes hashes for local artifacts that are intentionally not published; missing local inputs cannot be verified from this directory alone.

Original Participant 2 scripts score train, development, probability calibration and risk calibration only. Participant 4 applies frozen verifier parameters on test; see [group evaluation results](../../docs/final_results.md). The six verifier inputs in the group methodology freeze matched the source archive hashes during integration review.

## Data-use and scope

Obtain images and XML reports from the [official NLM Open-i source](https://openi.nlm.nih.gov/faq) and follow its data-use conditions. Do not publish raw images, reference reports, report-bearing manifests, individual clinical labels, model weights or study-level handoff files through this directory. Review the aggregate and configuration files for unintended sensitive contents before publication.

The primary score covers cardiomegaly only. Pleural effusion is exploratory because of limited positive calibration support. Patient-level independence and independent clinical ground truth are not established. This is a research prototype, not a clinical decision system.
