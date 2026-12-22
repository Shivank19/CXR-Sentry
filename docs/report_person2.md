# Participant 2 — Dataset Preparation and Image–Report Verification

**Project:** CXR-Sentry | **Status:** Completed for the original group experiment

## 1. Objective

Participant 2 prepares a reproducible frontal chest X-ray dataset and implements an independent image verifier to quantify disagreement between image-based pathology probabilities and generated radiology reports. The resulting disagreement score, $D$, is supplied to the group evaluation alongside generation uncertainty. It is a research signal for prioritizing additional review, not a clinical diagnosis or substitute for radiologist review.

## 2. Workflow

```mermaid
flowchart TD
    A[IU Chest X-ray images and XML reports] --> B[Parse reports and audit images]
    B --> C[Resolve views and select frontal studies]
    C --> D[Create fixed study-level partitions]
    D --> E[Preprocess images]
    E --> F[CheXpert DenseNet-121 raw logits]
    D --> G[CheXbert reference labels from Participant 3]
    F --> H[Platt scaling on prob_cal]
    G --> H
    H --> I[Apply frozen calibrators]
    J[CheXbert greedy report labels] --> K[Image–report disagreement]
    I --> K
    K --> L[Development sensitivity analysis and methodology freeze]
    L --> M[Participant 4 evaluation]
```

## 3. Dataset preparation

The [IU Chest X-ray / NLM Open-i collection](https://openi.nlm.nih.gov/faq) provides chest radiographs and XML radiology reports. Preparation includes XML parsing, report–image matching, image integrity and duplicate audits, official view-label resolution, frontal-image selection and construction of a study-level manifest.

Raw images and reports must be obtained from the original dataset provider and stored locally in `data/raw/images/` and `data/raw/reports/`. Follow the provider's data-use and redistribution conditions; the repository does not need to distribute the raw dataset or report-bearing manifests.

The final group cohort contains **3,669 studies**, partitioned using seed `5526`.

| Partition | Studies | Target fraction | Purpose |
| --- | ---: | ---: | --- |
| `train` | 2,018 | 55% | Generator training |
| `dev` | 367 | 10% | Development and sensitivity analysis |
| `prob_cal` | 367 | 10% | Image probability calibration |
| `risk_cal` | 367 | 10% | Downstream review-risk calibration |
| `test` | 550 | 15% | Group test evaluation |
| **Total** | **3,669** | **100%** | |

![Dataset partition sizes](figures/03_partition_sizes.png)

Splits are grouped by `study_id`; patient-level independence is not verified. The original split configuration and manifest checksum are retained in [`split_config.json`](../results/section2/splits/split_config.json).

## 4. Image verifier

The independent image classifier is TorchXRayVision DenseNet-121 with CheXpert weights (`densenet121-res224-chex`). Images are converted to grayscale, normalized to the TorchXRayVision intensity range, center-cropped and resized to `224 × 224`. The classifier receives a float32 tensor of shape `(1, 224, 224)` per image and runs in evaluation mode without gradient updates. Raw logits are exported with sigmoid and operating-point rescaling disabled.

The reference calibration targets come from Participant 3's CheXbert labels. Explicit positive and negative states map to 1 and 0; uncertain and not-mentioned reference states are excluded from fitting.

| Finding | Positive | Negative | Eligible | Role |
| --- | ---: | ---: | ---: | --- |
| Cardiomegaly | 40 | 247 | 287 | Primary |
| Pleural effusion | 11 | 252 | 263 | Exploratory |

The minimum primary support rule (30 examples per class) was established after inspecting calibration counts. Pleural effusion is therefore exploratory, rather than a primary verifier finding. The two findings yield 550 eligible finding-level records across 343 unique studies.

## 5. Probability calibration

Fit L2-regularized Platt scaling on `prob_cal` only (`C=1`, `lbfgs`, no class weighting, maximum 1,000 iterations). For raw image logit $z_j$, the calibrated probability is:

$$p_j = \sigma(a_j z_j+b_j), \qquad \sigma(x)=\frac{1}{1+e^{-x}}$$

| Finding | Coefficient $a_j$ | Intercept $b_j$ |
| --- | ---: | ---: |
| Cardiomegaly | 0.474760 | -1.077951 |
| Pleural effusion | 0.995901 | -2.607201 |

Both final calibrators converged. The exact coefficients are stored in [`calibrator_parameters.json`](../results/section2/verifier/calibration/calibrator_parameters.json); the rounded values above are for presentation only.

### Internal calibration diagnostics

Five-fold stratified out-of-fold (OOF) diagnostics use seed `42`. Reliability diagrams and expected calibration error (ECE) use five equal-width bins. Lower Brier score, log loss and ECE are better.

| Finding | Metric | Raw | Calibrated OOF |
| --- | --- | ---: | ---: |
| Cardiomegaly | Brier score | 0.130936 | 0.105821 |
| Cardiomegaly | Log loss | 0.417463 | 0.352558 |
| Cardiomegaly | ECE | 0.108388 | 0.005419 |
| Pleural effusion | Brier score | 0.104751 | 0.033903 |
| Pleural effusion | Log loss | 0.313931 | 0.124123 |
| Pleural effusion | ECE | 0.178481 | 0.001880 |

![Brier score comparison](figures/06_brier.png)

[Reliability: cardiomegaly](figures/18_reliability_cardiomegaly.png) · [Reliability: pleural effusion](figures/18_reliability_pleural_effusion.png) · [Full calibration metrics](../results/section2/verifier/calibration/diagnostics/calibration_metrics.csv)

Calibration improved internal probability-quality metrics for both findings. These OOF diagnostics are distinct from the final export, which applies the calibrators fitted on the full probability-calibration partition to all non-test studies. Probability estimates on `prob_cal` in that export are in-sample, not OOF.

## 6. Image–report disagreement

The generated greedy report is labeled by CheXbert. For each eligible finding, disagreement is defined as:

| Generated finding state | Finding disagreement $d_j$ |
| --- | --- |
| Positive | $1-p_j$ |
| Negative | $p_j$ |
| Not mentioned | $p_j$ |
| Uncertain | Excluded |

The study-level score is the maximum over eligible findings, $D=\max_j d_j$. The primary score uses cardiomegaly only; the exploratory score includes both findings. If none is eligible, the score is zero and a no-eligible-finding flag is retained. The zero is a computational fallback, not evidence of a correct report.

### Non-test results

| Partition | Studies | Mean raw disagreement | Mean calibrated disagreement |
| --- | ---: | ---: | ---: |
| Train | 2,018 | 0.223154 | 0.142956 |
| Dev | 367 | 0.215109 | 0.139098 |
| Prob_cal | 367 | 0.216323 | 0.139410 |
| Risk_cal | 367 | 0.234023 | 0.146014 |

All **3,119 non-test studies** have eligible primary scores. Lower mean disagreement alone does not demonstrate improved error detection.

### Development sensitivity analysis

The top-20% review set contains 74 of 367 development studies (ceiling rounding). Each alternative is compared with the primary calibrated score.

| Alternative | Spearman correlation (all studies) | Top-20% overlap |
| --- | ---: | ---: |
| Primary uncalibrated | 1.0000 | 74/74 |
| Two-finding calibrated | 0.9989 | 72/74 |
| Two-finding uncalibrated | 0.9579 | 65/74 |
| Primary explicit-only | 0.7060 | 57/74 |
| Two-finding explicit-only | 0.9356 | 62/74 |

![Development review-set overlap](figures/16_review_overlap.png)

The primary raw and calibrated rankings are identical on development. This is consistent with the positive Platt coefficient and the absence of generated positive or uncertain cardiomegaly states in that partition. Calibration improves probability quality here but does not improve the primary ranking by itself. The explicit-only variant excludes 28 studies from eligible primary scoring.

## 7. Source files and execution

All original Participant 2 scripts retain their filenames under [`src/`](../src/) to preserve relative paths and source fingerprints.

| Files | Responsibility |
| --- | --- |
| `1.inspect_views.py` – `12.create_splits.py` | Dataset inspection, auditing, view resolution, cleaning and splitting |
| `preprocessing.py`, `dataset.py` | Reusable image preprocessing and dataset utilities |
| `13.test_preprocessing.py`, `14.test_dataloader.py` | Preprocessing and loader verification |
| `15.test_chexpert_model.py` – `17.validate_chexpert_logits.py` | Classifier verification, logit export and validation |
| `18.prepare_calibration_labels.py` | Reference-derived calibration targets |
| `40.fit_probability_calibrators.py` | Fit final calibrators |
| `41.evaluate_probability_calibration.py` | OOF and reliability diagnostics |
| `42.export_calibrated_probabilities.py` | Apply frozen calibrators |
| `43.compute_image_report_disagreement.py` | Construct primary and exploratory scores |
| `44.analyze_disagreement_sensitivity.py` | Development ranking and review-set sensitivity |
| `45.freeze_verifier_methodology.py` | Freeze methodology and artifact checksums |

Run from the repository root using a compatible environment. Execute scripts 1–17 in numeric order after obtaining the raw dataset and required metadata; then supply the original Participant 1 greedy outputs and Participant 3 CheXbert handoffs before script 18 and scripts 40–45. Keep the original `data/` and `outputs/` paths for execution; the published `results/section2/` files are documentation copies, not runtime inputs. Do not rerun the frozen experiment in place or overwrite existing group artifacts. The verifier scripts select XPU when available and may fall back to CPU; confirm the desired device before inference.

## 8. Group integration and reproducibility

Participant 1 supplies greedy reports; Participant 3 supplies reference and greedy CheXbert labels. Participant 2 provides the frozen calibrators and split-specific disagreement scores to Participant 4. All six original verifier handoff checksums in the group evaluation freeze (four non-test disagreement CSVs, the disagreement summary and the calibrator parameters) match the artifacts in the supplied Participant 2 archive.

Participant 2's original scoring scripts exclude `test`. Participant 4 computes test disagreement using the frozen coefficients and the same disagreement rule, without refitting. See the [group evaluation report](report_person4.md) for held-out results. Its reported 20% test error capture is 0.510 for both image disagreement and the primary combined score. That is a downstream group result, not an independent Participant 2 experiment. The evaluation report also discloses partial test exposure to NLL and uncertainty signals before its freeze.

## 9. Limitations and future work

- Reference CheXbert labels are report-derived proxies, not independently adjudicated image-level truth.
- The primary verifier covers cardiomegaly only; low positive support limits the exploratory pleural effusion finding.
- Internal calibration estimates do not establish external calibration or clinical safety. Patient-level independence is unverified.
- Complete reproduction requires local datasets, participant handoffs, and model checkpoints; the exact original classifier weight-file fingerprint was not established in the verifier freeze.
- Future work: independently adjudicate findings, expand calibration support, validate on an external cohort, and assess additional verifier findings under a separately specified protocol.

**Results:** [Participant 2 result guide](../results/section2/README.md) · [Calibration and disagreement methodology freeze](../results/section2/verifier/verifier_methodology_freeze.json)
