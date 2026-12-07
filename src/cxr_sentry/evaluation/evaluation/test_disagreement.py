"""Compute Person 2's image-report disagreement D for any split from raw verifier logits.

Re-implements 43.compute_image_report_disagreement.py with the FROZEN calibrators
(calibrator_parameters.json); nothing is refit. Used for the test split, because Person 2's scripts
refuse to touch test. Validate on dev/risk_cal: output must equal their dev.csv / risk_cal.csv.

python -m cxr_sentry.evaluation.test_disagreement --raw-logits raw_logits/test.csv \
   --greedy-labels handoff_person4/labels_greedy.csv --calibrators calibrator_parameters.json \
   --split test --out disagreement/test.csv
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit

LOGIT = {"cardiomegaly": "logit_cardiomegaly", "pleural_effusion": "logit_effusion"}
CHEX = {"cardiomegaly": "Cardiomegaly", "pleural_effusion": "Pleural Effusion"}


def finding_disagreement(p, states):
    p, states = np.asarray(p, float), np.asarray(states)
    out = np.full(len(p), np.nan)
    pos = states == "positive"
    absent = np.isin(states, ["negative", "not_mentioned", "unmentioned"])
    out[pos] = 1 - p[pos]
    out[absent] = p[absent]          # uncertain stays NaN (excluded)
    return out


def compute(raw, greedy, params, split):
    raw = raw[raw.split == split].copy()
    g = greedy[greedy.split == split].set_index("study_id")
    out = raw[["study_id", "image_id", "split"]].copy()
    prim, expl = params["primary_findings"], params["primary_findings"] + params["exploratory_findings"]
    for f, col in LOGIT.items():
        c = params["calibrators"][f]
        p = expit(c["coefficient"] * raw[col].astype(float).to_numpy() + c["intercept"])
        states = g.loc[raw.study_id, CHEX[f]].replace({"unmentioned": "not_mentioned"}).to_numpy()
        out[f"report_state_{f}"] = states
        out[f"calibrated_prob_{f}"] = p
        out[f"disagreement_{f}"] = finding_disagreement(p, states)
    for name, fs in (("", prim), ("exploratory_", expl)):
        m = np.column_stack([out[f"disagreement_{f}"] for f in fs])
        out[f"{name}no_eligible"] = np.isnan(m).all(axis=1)
        out[f"{name}disagreement_score"] = np.where(np.isnan(m).all(axis=1), 0.0, np.nanmax(np.where(np.isnan(m), -1, m), axis=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-logits", type=Path, required=True)
    ap.add_argument("--greedy-labels", type=Path, required=True)
    ap.add_argument("--calibrators", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    raw = pd.read_csv(a.raw_logits, dtype={"study_id": str})
    greedy = pd.read_csv(a.greedy_labels, dtype=str, keep_default_na=False)
    out = compute(raw, greedy, json.load(a.calibrators.open()), a.split)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{a.split}: {len(out)} studies -> {a.out}")

if __name__ == "__main__":
    main()
