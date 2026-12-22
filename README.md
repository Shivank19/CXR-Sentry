# CXR-Sentry

**Risk-aware chest X-ray report generation and review prioritization**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-IU%20%2F%20Open--i-176B87)
![Status](https://img.shields.io/badge/Status-Retrospective%20Research-467A5D)

CXR-Sentry investigates whether **semantic uncertainty and independently calibrated image–report disagreement** can identify automatically generated radiology reports that merit additional review. The framework combines a vision-conditioned language model, an image-based verifier, stochastic report sampling, and statistical risk calibration.

Developed as a collaborative Machine Learning for Healthcare research project, the system prioritizes review rather than replacing routine radiologist assessment. It is a research prototype, not a clinically validated diagnostic system.

[Overview](#research-overview) · [Architecture](#system-architecture) · [Team](#team-members-and-research-contributions) · [Dataset](#dataset) · [Methodology](#methodology) · [Results](#experimental-results) · [Repository](#repository-structure) · [Setup](#installation) · [Reproduction](#reproducing-the-experiment) · [Limitations](#reproducibility-and-limitations) · [Future Work](#future-work) · [References](#references)

## Research overview

**Research question:** Does combining semantic uncertainty with image-based verification improve the detection of unsupported findings and omissions compared with either signal alone?

| Cohort | Test studies | Primary review budget | Error capture (combined) |
| :---: | :---: | :---: | :---: |
| **3,669** studies | **550** | **20%** | **51.02%** |

At the primary review budget, the combined score captured 50 of 98 reference-defined error-positive test reports while flagging 110 of 550 reports. Image disagreement alone captured the same number. The combined approach improved on semantic entropy and random selection, but the experiment did **not** establish superiority over image disagreement alone.

## System architecture

```mermaid
flowchart TD
    A[IU / Open-i chest X-rays and reports] --> B[Dataset preparation and fixed study splits]
    B --> C[Frozen NIH DenseNet-121]
    C --> D[16 trainable visual tokens]
    D --> E[FLAN-T5 Small + LoRA]
    E --> G[Greedy report and token NLL]
    E --> H[Five sampled reports]
    B --> I[Independent CheXpert DenseNet-121]
    I --> J[Platt probability calibration]
    G --> K[CheXbert finding states]
    H --> L[Bidirectional NLI semantic clustering]
    H --> M[CheXbert finding-state entropy]
    L --> S[Semantic entropy S]
    K --> N[Image-report disagreement D]
    J --> N
    S --> Q[Development-percentile combined score Q]
    N --> Q
    G --> R[Baseline comparison]
    M --> R
    Q --> R
    B --> T[Reference report labels]
    T --> U[Reference-defined error outcomes]
    K --> U
    U --> R
    R --> W[Review-budget metrics and paired bootstrap]
    Q --> Y[Risk-calibration thresholds]
    U --> Y
    Y --> Z[Test risk and coverage]
```

### Team members and research contributions

| Team member and component | Responsibility | Implementation |
| --- | --- | --- |
| **Shivank — Report generator** | Vision-conditioned report generation, training, inference and image-dependence analysis | [Generator guide](docs/generator.md) |
| **Samarth — Data and verification** | Cohort preparation, image classification, probability calibration and disagreement sensitivity | [Samarth’s report](docs/report_person2.md) · [Samarth’s results](results/section2/README.md) |
| **Vedangi — Uncertainty** | Stochastic sampling, CheXbert labeling, semantic clustering and finding-state entropy | [Sampling and uncertainty notebook](notebooks/person3_Final_Sampling_and_Uncertainty.ipynb) |
| **Shivani — Evaluation** | Error definitions, combined risk, budget comparisons, paired bootstrap and Learn-then-Test risk control | [Evaluation guide](docs/evaluation.md) · [Final results](docs/final_results.md) |

## Dataset

The experiment uses the **Indiana University chest X-ray collection (IU/Open-i)**. Each retained study is represented by one frontal image and its Findings and Impression report sections. Preparation includes XML parsing, report–image matching, image integrity checks, duplicate detection, official view resolution and cohort filtering.

### Obtain the dataset

Download the original archives from the National Library of Medicine rather than redistributing the images or reports in this repository:

| Resource | Official source |
| --- | --- |
| Dataset information and access terms | [NLM Open-i FAQ](https://openi.nlm.nih.gov/faq) |
| Chest X-ray PNG images | [NLMCXR_png.tgz](https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz) |
| XML radiology reports | [NLMCXR_reports.tgz](https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz) |
| Dataset publication | [Demner-Fushman et al., JAMIA](https://doi.org/10.1093/jamia/ocv080) |

Follow the dataset provider's use and redistribution conditions. Raw data, report-containing manifests and pretrained checkpoints must be obtained separately; do not commit them to Git.

### Study-level partitions

| Partition | Studies | Purpose |
| --- | ---: | --- |
| `train` | 2,018 | Generator training |
| `dev` | 367 | Model development and sampling sensitivity; percentile reference |
| `prob_cal` | 367 | Image probability calibration |
| `risk_cal` | 367 | Statistical risk threshold selection |
| `test` | 550 | Final reported evaluation |
| **Total** | **3,669** | |

The split assignment uses seed **5526**. Study-level separation does not establish patient-level independence, since reliable patient identifiers were unavailable. Reproduction requires the original split assignments, not a fresh random split.

## Methodology

### Report generation

A frozen NIH-trained DenseNet-121 (`densenet121-res224-nih`) extracts spatial features from a frontal radiograph. A trainable visual tokenizer converts those features into 16 tokens, which condition FLAN-T5 Small alongside a fixed report-generation prompt. LoRA adapts the attention query and value projections. The generator exports greedy reports and mean token negative log-likelihood (NLL).

### Semantic and finding-state uncertainty

Five stochastic reports are generated per study using the development-selected sampling configuration (temperature 0.7, top-p 0.9). A DeBERTa NLI model groups reports by mutual entailment using complete-link clustering. Semantic entropy is normalized by the logarithm of the number of samples:

$$S=-\frac{\sum_c p_c\log p_c}{\log K},\qquad p_c=\frac{n_c}{K},\quad K=5.$$

CheXbert also maps reports into positive, negative, uncertain or unmentioned finding states. Finding-state entropy (F) averages normalized state entropies over the selected findings.

### Image verification and probability calibration

An independent CheXpert-trained DenseNet-121 supplies image logits. L2-regularized Platt scaling is fitted on explicitly positive or negative reference labels from `prob_cal`:

$$p_j=\sigma(a_j z_j+b_j).$$

Cardiomegaly is the primary calibrated finding (40 positive, 247 negative examples). Pleural effusion is exploratory (11 positive, 252 negative examples). Uncertain and unmentioned reference states are not treated as negative calibration labels.

For a generated finding state, disagreement is:

| Generated state | Disagreement |
| --- | --- |
| Positive | $1-p_j$ |
| Negative or unmentioned | $p_j$ |
| Uncertain | Excluded |

The maximum eligible finding disagreement defines the study score D. The headline experiment uses cardiomegaly alone; the two-finding verifier is a sensitivity analysis.

### Combined risk and evaluation

Development-only empirical midrank percentile normalization puts S and D on a common scale:

$$P_{dev}(x)=\frac{N_{\lt x}+0.5N_{=x}}{N_{dev}},\qquad Q=\frac{P_{dev}(S)+P_{dev}(D)}{2}$$

The evaluation defines a report-level error when at least one selected finding (atelectasis, cardiomegaly, consolidation, edema or pleural effusion) is unsupported or omitted relative to the reference report. Comparisons involving uncertain states are excluded from the primary definition. These CheXbert-based outcomes are **proxies**, not clinician-confirmed errors.

Methods are evaluated at 10%, 20% and 30% additional-review budgets, with 20% primary. Metrics include error capture, warning precision, residual risk and average precision. Paired study-level bootstrap intervals use 1,000 repetitions. A fixed-sequence exact binomial test on `risk_cal` evaluates candidate risk-control thresholds derived from development score quantiles.

## Experimental results

### Generator and image dependence

The original 100-epoch generator experiment reports development loss decreasing from **2.3626** to **1.3144**. Reference-token NLL is lower with matched images (1.3144) than shuffled images (1.3373) or constant inputs (1.3586). This supports image dependence but does not establish clinical correctness.

### Probability calibration

Five-fold out-of-fold diagnostics from the probability-calibration partition show improved probability quality for both candidate findings. Lower values are better.

| Finding | Brier score (raw → calibrated) | Log loss (raw → calibrated) | ECE (raw → calibrated) |
| --- | ---: | ---: | ---: |
| **Cardiomegaly** | 0.1309 → 0.1058 | 0.4175 → 0.3526 | 0.1084 → 0.0054 |
| Pleural effusion (exploratory) | 0.1048 → 0.0339 | 0.3139 → 0.1241 | 0.1785 → 0.0019 |

Calibration improves probability estimates but does not necessarily improve ranking: primary raw and calibrated development disagreement selected the same 74 studies at the 20% budget.

### Test review prioritization

Reported test results at a 20% budget (110 reports flagged; 98 error-positive studies). The random baseline is averaged across random selections.

| Method | Error capture ↑ | Warning precision ↑ | Residual risk ↓ | AP ↑ |
| --- | ---: | ---: | ---: | ---: |
| Random | 19.71% | 17.56% | 17.88% | 0.1782 |
| Token NLL | 48.98% | 43.64% | 11.36% | 0.4833 |
| Semantic entropy S | 34.69% | 30.91% | 14.55% | 0.3117 |
| Finding entropy F | 26.53% | 23.64% | 16.36% | 0.2308 |
| Image disagreement D | 51.02% | 45.45% | 10.91% | 0.4951 |
| **Combined Q (S + D)** | **51.02%** | **45.45%** | **10.91%** | **0.4909** |
| Combined S, D, F | 52.04% | 46.36% | 10.68% | 0.4605 |
| Combined NLL, S, F, D | 50.00% | 44.55% | 11.14% | 0.5022 |

The paired 95% confidence interval for the difference in error capture between Q and D is approximately −9 to +9 percentage points. The primary hypothesis of improvement over either individual signal is therefore not supported by this experiment. Nearly all reference-defined errors were omissions; the normal-report repetition and limited verifier coverage constrain the benefits of uncertainty estimation.

Source: [test budget metrics](results/section4/budget_comparison_E_test.csv) and [final results](docs/final_results.md).

### Statistical risk control

Learn-then-Test calibration reports the following results for Q. Coverage is the proportion of test reports not selected for additional review; routine review remains necessary.

| Target residual error | Test coverage | Observed test residual error |
| ---: | ---: | ---: |
| ≤ 10% | 14.0% | 1.3% |
| ≤ 12% | 77.3% | 10.4% |
| ≤ 15% | 81.1% | 11.2% |

All three observed test rates are below their respective targets. The risk-control claim concerns the reference-defined outcome, assumes exchangeability, and does not establish clinical safety or a simultaneous guarantee across all three targets.

## Repository structure

The repository layout organizes documentation, notebooks, research results, source code and tests. Paths below describe the intended research artifact layout; documentation links require the corresponding files to be present.

```text
CXR-Sentry/
├── docs/
│   ├── figures/                          # Experimental figures
│   ├── generator.md                      # Generator documentation
│   ├── report_person2.md                 # Dataset and verifier methodology
│   ├── evaluation.md                     # Evaluation protocol
│   ├── final_results.md                   # Reported group results
│   └── report_person4.md                  # Evaluation report
├── notebooks/
│   ├── person3_Final_Sampling_and_Uncertainty.ipynb
│   └── person4_evaluation.ipynb
├── results/
│   ├── person2/                          # Aggregate verifier results and provenance
│   └── person4/                          # Evaluation results
├── src/
│   ├── 1.*.py ... 18.*.py                # Data preparation and classifier scripts
│   ├── 40.*.py ... 45.*.py               # Calibration and disagreement scripts
│   ├── dataset.py                         # Dataset utilities
│   ├── preprocessing.py                   # Image preprocessing
│   └── cxr_sentry/
│       ├── generator/                     # Training, generation and export
│       └── evaluation/                    # Scoring, budgets and risk control
├── tests/
│   ├── check_flan_t5_forward.py
│   └── check_evaluation_synthetic.py
├── requirements.txt
├── .gitignore
└── README.md
```

<details>
<summary><strong>Source-code guide</strong></summary>

| Source | Purpose |
| --- | --- |
| `src/1.*.py`–`src/12.*.py` | Data inventory, XML parsing, image audits, view resolution, cohort construction and splits |
| `src/13.*.py`–`src/18.*.py` | Preprocessing checks, data loading, CheXpert logits and calibration targets |
| `src/40.fit_probability_calibrators.py` | Fit frozen Platt calibrators |
| `src/41.evaluate_probability_calibration.py` | Out-of-fold calibration diagnostics |
| `src/42.export_calibrated_probabilities.py` | Export calibrated image probabilities |
| `src/43.compute_image_report_disagreement.py` | Calculate image–report disagreement |
| `src/44.analyze_disagreement_sensitivity.py` | Evaluate alternative disagreement definitions |
| `src/45.freeze_verifier_methodology.py` | Record verifier choices and artifact fingerprints |
| `src/cxr_sentry/generator/prepare_manifest.py` | Convert prepared data to the generator manifest contract |
| `src/cxr_sentry/generator/dataset.py`, `visual_tokenizer.py`, `model.py` | Dataset, visual tokens and generator model |
| `src/cxr_sentry/generator/train.py`, `generate.py`, `export.py` | Training, inference and draft/NLL export |
| `src/cxr_sentry/generator/evaluate_image_dependence.py`, plotting modules | Image-dependence experiment and visualizations |
| `src/cxr_sentry/evaluation/errors.py`, `scoring.py`, `budget.py` | Error labels, score normalization and review metrics |
| `src/cxr_sentry/evaluation/run_eval.py` | Main evaluation entry point |
| `src/cxr_sentry/evaluation/risk_control.py` | Fixed-sequence risk calibration |
| `src/cxr_sentry/evaluation/test_disagreement.py`, `freeze.py` | Test verifier application and methodology freeze |

</details>

## Installation

The generator workflow uses Python 3.13 and supports CPU/CUDA configurations. The verifier uses an accelerator-specific environment; consult [the verifier documentation](docs/report_person2.md) for its requirements. The documented setup covers the generator workflow; end-to-end environment compatibility is outside the scope of the reported verification.

```cmd
git clone https://github.com/Shivank19/CXR-Sentry.git
cd CXR-Sentry
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
set "PYTHONPATH=%CD%\src"
```

Install a compatible `torch` and `torchvision` pair using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the shared dependencies:

```cmd
python -m pip install -r requirements.txt
python -m pip check
```

For the generator, prepare a local manifest with one row per study containing `study_id`, `image_path`, `split` and `reference_text`. Image paths are relative to the supplied image root. See [generator data contract](docs/generator.md#dataset-and-run-paths).

## Reproducing the experiment

The published result files document the experiment. Reproduction uses the original model checkpoints, fixed data partitions, finding-label artifacts, sampling settings and verifier artifacts, obtained through the approved research data-sharing process.

### 1. Prepare the data and verifier inputs (Samarth)

Follow [Samarth’s report](docs/report_person2.md) for numbered script order, required directory structure and the two-phase verifier workflow. Scripts 1–18 prepare data, image predictions and calibration labels; scripts 40–45 require generated and reference finding-label artifacts. Retain the original `data/` and `outputs/` locations when executing them; `results/section2/` contains published research artifacts.

### 2. Train and export reports (Shivank)

Quick-start configuration (three epochs on CPU). Use the original 100-epoch configuration to reproduce the reported generator experiment:

```cmd
python -m cxr_sentry.generator.train --manifest data/iu/manifest.csv --image-root data/iu/images --run-dir runs/baseline-01 --device cpu --epochs 3 --batch-size 2 --learning-rate 0.0001 --seed 42
python -m cxr_sentry.generator.plot_metrics --run-dir runs/baseline-01
python -m cxr_sentry.generator.export --checkpoint runs/baseline-01/best_checkpoint --checkpoint-id baseline-01 --manifest data/iu/manifest.csv --image-root data/iu/images --split dev --output runs/baseline-01/greedy_dev.csv --device cpu --max-new-tokens 128
```

For an image-dependence check and full generation settings, consult [generator.md](docs/generator.md).

### 3. Extract labels and uncertainty (Vedangi)

Run [the sampling and uncertainty notebook](notebooks/person3_Final_Sampling_and_Uncertainty.ipynb) with the original checkpoint and manifest. It exports CheXbert labels, entropy scores and frozen sampling settings. Provide reference labels to the verifier for probability calibration and greedy labels for disagreement scoring.

### 4. Complete verifier calibration and disagreement (Samarth)

Run scripts 40–45 in sequence after the required label files are available. Preserve the fitted parameters and split-specific disagreement files for Shivani; do not refit using test outcomes.

### 5. Evaluate and control risk (Shivani)

The following commands use the original evaluation input directory structure. Use development and risk-calibration inputs for verification before any new test evaluation.

```cmd
python -m cxr_sentry.evaluation.run_eval --handoff handoff_person4 --disagreement-dir outputs/verifier/disagreement --out runs/evaluation/dev --split dev
python tests/check_evaluation_synthetic.py
```

See [evaluation.md](docs/evaluation.md) for the exact test-disagreement, freeze and risk-control commands. The existing results are already reported; rerunning them is a reproduction, not a new untouched test experiment.

## Reproducibility and limitations

- Preserve the original study assignments, checkpoint identity, preprocessing settings, calibration coefficients, sampling configuration, Git commit and artifact checksums.
- Six original verifier artifacts match the frozen evaluation input checksums. Full reproduction requires access to the original generator and CheXbert checkpoints and intermediate research artifacts, which are not included in the supplied repository materials.
- An initial test evaluation using NLL and entropy (without D) was examined before the evaluation methodology freeze; the authors report that no setting changed afterward. The test set should not be described as entirely unseen before freezing.
- Report-derived labels are imperfect error proxies. No independent clinician or image-based ground truth establishes clinical validity.
- One dataset, limited pathology coverage, a repetitive generator and unavailable patient identifiers limit generalizability.
- The primary verifier uses cardiomegaly only, limiting the scope of image-based verification.

## Future work

The completed retrospective experiment provides a foundation for further research in risk-aware radiology report generation and review prioritization. Potential extensions include:

- **Broader pathology verification:** Extend independently calibrated image verification beyond cardiomegaly to additional clinically relevant findings.
- **Clinician-led evaluation:** Compare reference-defined error proxies with independent expert assessments of generated reports.
- **External validation:** Evaluate generalizability across independent datasets, institutions and patient populations.
- **Report generation improvements:** Investigate approaches that reduce repetitive normal reports and improve finding coverage.
- **Uncertainty and risk modeling:** Explore alternative sampling, uncertainty estimation and score-combination methods, with independent evaluation of their incremental value.

## References

- Demner-Fushman et al. *Preparing a collection of radiology examinations for distribution and retrieval*. [JAMIA, 2016](https://doi.org/10.1093/jamia/ocv080).
- [TorchXRayVision](https://github.com/mlmed/torchxrayvision) — pretrained chest X-ray classifiers.
- [FLAN-T5 Small](https://huggingface.co/google/flan-t5-small) — language model.
- [CheXbert / RRG scorers](https://huggingface.co/StanfordAIMI/RRG_scorers) — report finding labels.
- [DeBERTa NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) — semantic equivalence estimation.
- Angelopoulos et al. [Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control](https://arxiv.org/abs/2110.01052).

## Contributing and responsible use

Use focused branches and pull requests. Include verification commands and document changes to methodology or input contracts. Do not silently replace results from the original experiment with results from a different cohort or generator checkpoint.

Keep datasets, checkpoints, intermediate research artifacts, credentials and intermediate outputs out of Git. Review existing study-level results and notebook outputs against source-data redistribution conditions before public release. Consult the applicable repository and third-party licensing terms before redistributing code, weights or data. The supplied repository materials do not specify a project license.

For issues and contributions, use the [CXR-Sentry repository](https://github.com/Shivank19/CXR-Sentry).
