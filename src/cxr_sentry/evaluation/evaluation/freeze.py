"""Write the Person 4 methodology freeze (hashes of code + inputs + all fixed choices). Run BEFORE test.

python -m cxr_sentry.evaluation.freeze --handoff H --disagreement-dir D --calibrators C.json --out freeze.json
"""
import argparse, hashlib, json, datetime
from pathlib import Path

CHOICES = {
    "findings": ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"],
    "error_E": "any unsupported (draft positive, ref negative/not_mentioned) or omission (ref positive, draft negative/not_mentioned); uncertain excluded",
    "scores": {"nll": "greedy mean token NLL", "S": "normalized semantic entropy", "F": "mean finding-state entropy",
               "D": "Person 2 primary disagreement (cardiomegaly), calibrated"},
    "normalisation": "empirical percentile (mid-rank ties) fitted on dev only",
    "Q_primary": "(pct(S) + pct(D)) / 2  (proposal 4.5)",
    "secondary": {"combined3": "mean pct(S, D, F)", "combined4": "mean pct(NLL, S, F, D)"},
    "budgets": [0.1, 0.2, 0.3], "primary_budget": 0.2,
    "tie_break": "fixed per-study random key, seed 0", "bootstrap": {"reps": 1000, "seed": 0, "level": 0.95, "paired": True},
    "risk_control": {"method": "fixed-sequence binomial LTT on risk_cal, candidates = dev quantiles 0.05..0.95", "alphas": [0.10, 0.12, 0.15], "delta": 0.10, "score": "Q"},
    "test_policy": "evaluated once, no setting changed after viewing test results",
}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", type=Path, required=True); ap.add_argument("--disagreement-dir", type=Path, required=True)
    ap.add_argument("--calibrators", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    code = {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    files = [*a.handoff.glob("*.csv"), *a.handoff.glob("*.json"), *a.disagreement_dir.glob("*.csv"), a.calibrators]
    out = {"created": datetime.datetime.now(datetime.timezone.utc).isoformat(), "choices": CHOICES,
           "code_sha256": code, "input_sha256": {f"{f.parent.name}/{f.name}": sha(f) for f in files},
           "test_accessed_before_freeze": False}
    a.out.write_text(json.dumps(out, indent=2)); print("wrote", a.out, "| files hashed:", len(out["input_sha256"]))

if __name__ == "__main__":
    main()
