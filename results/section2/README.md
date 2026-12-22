# Section 2 Results: CXR Sentry

This directory holds selected aggregate results and configuration records from the original group experiment. It covers dataset preparation, CheXpert image verification, probability calibration, and image and report disagreement. The original cohort contains **3,669 studies** using split seed `5526`. These files are publication copies of the frozen Section 2 artifacts rather than a new experiment.

For full methodology, implementation details, and interpretation, read the [Section 2 report](../../docs/report_person2.md).

## Key results

| Metric                                               | Result                        |
| ---------------------------------------------------- | ----------------------------- |
| Train / dev / prob_cal / risk_cal / test             | 2,018 / 367 / 367 / 367 / 550 |
| Primary finding                                      | Cardiomegaly                  |
| Exploratory finding                                  | Pleural effusion              |
| Primary calibration support                          | 40 positive, 247 negative     |
| Exploratory calibration support                      | 11 positive, 252 negative     |
| Cardiomegaly Brier score (raw to OOF)                | 0.130936 to 0.105821          |
| Pleural effusion Brier score (raw to OOF)            | 0.104751 to 0.033903          |
| Non test studies scored                              | 3,119                         |
| Primary raw vs calibrated development review overlap | 74/74 (20% budget)            |

OOF stands for out of fold. These internal diagnostics evaluate proxy labels derived from radiology reports and do not establish clinical accuracy.

## File guide

| Directory / file                                             | Contents                                                     |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| [`splits/split_config.json`](splits/split_config.json)     | Cohort size, split seed, ratios, counts, and manifest checksum |
| [`verifier/calibration/calibration_target_config.json`](verifier/calibration/calibration_target_config.json) | Eligible reference states, finding support, and primary or exploratory roles |
| [`verifier/calibration/calibrator_parameters.json`](verifier/calibration/calibrator_parameters.json) | Exact final Platt coefficients, intercepts, and fitting metadata |
| [`verifier/calibration/diagnostics/calibration_comparison.csv`](verifier/calibration/diagnostics/calibration_comparison.csv) | Raw versus OOF probability quality comparisons               |
| [`verifier/calibration/diagnostics/calibration_metrics.csv`](verifier/calibration/diagnostics/calibration_metrics.csv) | Raw, in sample, OOF, and prevalence baseline metrics         |
| [`verifier/calibration/diagnostics/calibration_diagnostics_config.json`](verifier/calibration/diagnostics/calibration_diagnostics_config.json) | Cross validation, reliability binning, and diagnostics configuration |
| [`verifier/calibration/diagnostics/cross_validation_folds.csv`](verifier/calibration/diagnostics/cross_validation_folds.csv) | Aggregate fold support and fitted coefficients               |
| [`verifier/calibration/diagnostics/reliability_bins.csv`](verifier/calibration/diagnostics/reliability_bins.csv) | Reliability bin statistics                                   |
| [`verifier/calibration/diagnostics/reliability_cardiomegaly.svg`](verifier/calibration/diagnostics/reliability_cardiomegaly.svg) | Primary reliability diagram                                  |
| [`verifier/calibration/diagnostics/reliability_pleural_effusion.svg`](verifier/calibration/diagnostics/reliability_pleural_effusion.svg) | Exploratory reliability diagram                              |
| [`verifier/calibrated_probabilities/calibrated_probability_summary.csv`](verifier/calibrated_probabilities/calibrated_probability_summary.csv) | Aggregate probability distributions by split and finding     |
| [`verifier/calibrated_probabilities/probability_export_config.json`](verifier/calibrated_probabilities/probability_export_config.json) | Frozen probability export settings and provenance            |
| [`verifier/disagreement/disagreement_config.json`](verifier/disagreement/disagreement_config.json) | Score definition, eligible finding states, and aggregation rules |
| [`verifier/disagreement/disagreement_score_summary.csv`](verifier/disagreement/disagreement_score_summary.csv) | Aggregate primary and exploratory scores for raw and calibrated outputs |
| [`verifier/disagreement/sensitivity/disagreement_sensitivity_comparison.csv`](verifier/disagreement/sensitivity/disagreement_sensitivity_comparison.csv) | Rank correlations and review set overlap                     |
| [`verifier/disagreement/sensitivity/disagreement_sensitivity_config.json`](verifier/disagreement/sensitivity/disagreement_sensitivity_config.json) | Development sensitivity protocol and review budget settings  |
| [`verifier/disagreement/sensitivity/disagreement_sensitivity_summary.csv`](verifier/disagreement/sensitivity/disagreement_sensitivity_summary.csv) | Score distributions and eligible study counts for each variant |
| [`verifier/disagreement/sensitivity/generated_finding_state_distribution.csv`](verifier/disagreement/sensitivity/generated_finding_state_distribution.csv) | Aggregate generated finding state counts                     |
| [`verifier/verifier_methodology_freeze.json`](verifier/verifier_methodology_freeze.json) | Original methodology and artifact SHA 256 records            |

## Provenance and reproduction

All 19 files were copied directly from `MLH/data/splits/` and `MLH/outputs/verifier/` without modifying their contents, and they should keep their original filenames. Source scripts live in [`src/`](../../src/) and figures are stored in [`docs/figures/`](../../docs/figures/).

The original runtime expects `data/manifests/`, `data/splits/`, `outputs/chexbert/`, `outputs/generator/`, and `outputs/verifier/`. Reproducing the pipeline requires the original group split assignments, raw dataset, pretrained checkpoints, and team handoffs. These published copies do not replace those inputs. Because the methodology freeze includes hashes for local artifacts that are intentionally kept private, missing local inputs cannot be verified from this directory alone.

Original Section 2 scripts score the train, development, probability calibration, and risk calibration splits only. Section 4 applies the frozen verifier parameters to the test split, documented in [group evaluation results](../../docs/final_results.md). During integration review, all six verifier inputs in the group methodology freeze matched the source archive hashes.

## Data use and scope

Download images and XML reports from the [official NLM Open i source](https://openi.nlm.nih.gov/faq) and follow their data use terms. Never publish raw images, reference reports, manifests containing reports, individual clinical labels, model weights, or study level handoff files in this directory. Review all aggregate and configuration files for unintended sensitive data before publishing.

The primary score covers cardiomegaly only. Pleural effusion remains exploratory because positive calibration support is limited. Patient level independence and independent clinical ground truth are not established. This project is a research prototype and not a clinical decision system.
