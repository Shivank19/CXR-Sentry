# Section 4: hallucination assessment and combined evaluation

Code: `src/cxr_sentry/evaluation/` (`errors.py`, `scoring.py`, `budget.py`, `run_eval.py`, `risk_control.py`, `test_disagreement.py`, `freeze.py`). Results and conclusions: `docs/final_results.md`.

## Definitions
- Findings: Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion (CheXbert states of the reference report and the greedy draft).
- Unsupported: draft positive, reference negative or not mentioned. Omission: reference positive, draft negative or not mentioned. Uncertain statements are excluded from E (sensitivity: `E_with_uncertain`).
- E = 1 if any finding is unsupported or omitted.
- Percentile normalisation is fitted on `dev` only (mid-rank ties). Q = (percentile(S) + percentile(D)) / 2. Secondary variants: `combined3` (S, D, F) and `combined4` (NLL, S, F, D).
- Metrics at 10/20/30% budgets: error capture, warning precision, residual risk, AUPRC; paired bootstrap (1000 reps, seed 0) 95% intervals; ties broken by one fixed random key per study shared by all methods.
- Risk calibration (`risk_control.py`): fixed-sequence exact binomial test on `risk_cal`, candidate thresholds = dev score quantiles 0.05 to 0.95, delta = 0.10.

## Running
```text
python -m cxr_sentry.evaluation.run_eval --handoff <handoff_person4> --disagreement-dir <verifier/disagreement> --out results/<split> --split <dev|risk_cal|test>
```
Inputs: `labels_reference.csv`, `labels_greedy.csv`, `uncertainty_<split>_<tag>.csv`, `frozen_sampling_settings.json` (Person 3) and `<split>.csv` with `disagreement_score` (Person 2). `test_disagreement.py` recomputes D for the test split from raw verifier logits and the frozen calibrators, because the verifier scripts refuse the test split; it reproduces the dev and risk_cal files to within 1e-15. `freeze.py` writes the methodology and file hashes before test is evaluated.
