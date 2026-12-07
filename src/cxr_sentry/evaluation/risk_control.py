"""Risk calibration (proposal 4.6, Learn-then-Test style) of an auto-accept threshold.

Reports below a score threshold are auto-accepted for the standard (non-extra) review path;
the rest are flagged. Candidate thresholds come from DEV score quantiles (increasing coverage).
On risk_cal, fixed-sequence testing with exact binomial p-values certifies the largest coverage whose
accepted-set error rate is <= alpha with confidence 1 - delta. The bound holds only for the
reference-defined error E and under the exchangeability assumption of risk_cal vs test.

python -m cxr_sentry.evaluation.risk_control --handoff H --disagreement-dir D --out OUT [--apply-split test]
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binom
from .run_eval import load_split
from .scoring import build_scores


def ltt_threshold(dev_score, cal_score, cal_err, alpha, delta, grid=np.arange(0.05, 1.0, 0.05)):
    """Return (threshold, table). Candidates: dev-score quantiles in `grid` (accept score <= q)."""
    cal_score, cal_err = np.asarray(cal_score, float), np.asarray(cal_err, bool)
    rows, best = [], None
    for q in grid:                                   # ascending coverage = fixed sequence
        t = float(np.quantile(dev_score, q))
        acc = cal_score <= t
        n, k = int(acc.sum()), int((cal_err & acc).sum())
        p = float(binom.cdf(k, n, alpha)) if n else 1.0     # H0: true risk > alpha
        rows.append({"dev_quantile": round(float(q), 2), "threshold": t, "n_accepted": n, "errors_accepted": k,
                     "empirical_risk": k / n if n else np.nan, "p_value": p})
        if p > delta:
            break                                       # fixed-sequence testing: stop at first failure
        best = rows[-1]
    return best, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", type=Path, required=True)
    ap.add_argument("--disagreement-dir", type=Path, required=True)
    ap.add_argument("--disagreement-col", default="disagreement_score")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--score", default="score_combined")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10, 0.12, 0.15])
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--apply-split", default=None)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    tag = json.load((a.handoff / "frozen_sampling_settings.json").open())["sampling_tag"]
    ld = lambda sp: load_split(a.handoff, sp, tag, a.disagreement_dir, a.disagreement_col)
    dev, cal = ld("dev"), ld("risk_cal")
    dev_s, cal_s = build_scores(dev, dev), build_scores(dev, cal)
    app = build_scores(dev, ld(a.apply_split)) if a.apply_split else None
    out = []
    for alpha in a.alphas:
        best, tab = ltt_threshold(dev_s[a.score], cal_s[a.score], cal_s["E"], alpha, a.delta)
        tab.insert(0, "alpha", alpha); tab.to_csv(a.out / f"ltt_table_alpha{alpha}.csv", index=False)
        row = {"alpha": alpha, "delta": a.delta, "score": a.score}
        if best is None:
            row["certified"] = False
        else:
            row.update({"certified": True, "threshold": best["threshold"], "risk_cal_coverage": best["n_accepted"] / len(cal_s),
                        "risk_cal_empirical_risk": best["empirical_risk"]})
            if app is not None:
                acc = app[a.score] <= best["threshold"]
                row.update({f"{a.apply_split}_coverage": float(acc.mean()),
                            f"{a.apply_split}_accepted_error_rate": float(app.loc[acc, "E"].mean()) if acc.any() else np.nan})
        out.append(row)
    res = pd.DataFrame(out); res.to_csv(a.out / "risk_control_summary.csv", index=False)
    print(res.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
