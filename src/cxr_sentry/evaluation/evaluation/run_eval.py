"""Person 4 entry point: error proxies -> scores -> budget comparison -> tables/plots.

python -m cxr_sentry.evaluation.run_eval --handoff DIR --disagreement D.csv --out OUT [--split test]
Inputs (handoff_person4 from Person 3 plus Person 2's disagreement file):
  labels_reference.csv, labels_greedy.csv (mean_nll), uncertainty_{split}_{tag}.csv,
  disagreement csv with study_id + a disagreement column (default name: disagreement).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .errors import error_table, FINDINGS
from .scoring import build_scores, METHODS
from .budget import evaluate, paired_bootstrap

rd = lambda p: pd.read_csv(p, dtype={"study_id": str}, keep_default_na=False)


def load_split(h: Path, split, tag, ddir, dcol):
    ref, gre = rd(h / "labels_reference.csv"), rd(h / "labels_greedy.csv")
    ref, gre = ref[ref.split == split], gre[gre.split == split]
    df = error_table(ref, gre).merge(gre[["study_id", "mean_nll"]], on="study_id")
    up = h / f"uncertainty_{split}_{tag}.csv"          # Person 3 (optional until delivered)
    if up.exists():
        df = df.merge(rd(up)[["study_id", "semantic_entropy", "finding_state_entropy"]], on="study_id", how="left")
    else:
        print(f"[warn] {up.name} missing: semantic/finding entropy skipped for {split}")
    dp = ddir / f"{split}.csv"                         # Person 2 (no test file until test is unlocked)
    if dp.exists():
        df = df.merge(rd(dp)[["study_id", dcol]].rename(columns={dcol: "disagreement"}), on="study_id", how="left")
    else:
        print(f"[warn] {dp} missing: image disagreement skipped for {split}")
    for c in ("semantic_entropy", "finding_state_entropy", "mean_nll", "disagreement"):
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", type=Path, required=True)
    ap.add_argument("--disagreement-dir", type=Path, required=True, help="folder with <split>.csv from Person 2")
    ap.add_argument("--disagreement-col", default="disagreement_score")
    ap.add_argument("--fit-split", default="dev")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--error-col", default="E", choices=["E", "unsupported", "omission", "E_with_uncertain"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tag = json.load((a.handoff / "frozen_sampling_settings.json").open())["sampling_tag"]
    dev, test = (load_split(a.handoff, sp, tag, a.disagreement_dir, a.disagreement_col) for sp in (a.fit_split, a.split))
    sc = build_scores(dev, test)
    sc.to_csv(a.out / f"scores_{a.split}.csv", index=False)
    cols = {"random": None, "nll": "score_nll", "semantic_entropy": "score_semantic_entropy",
            "finding_entropy": "score_finding_entropy", "image_disagreement": "score_image_disagreement",
            "combined": "score_combined", "combined3": "score_combined3",
            "combined4": "score_combined4"}
    scores = {m: (np.zeros(len(sc)) if c is None else sc[c].to_numpy()) for m, c in cols.items()
              if c is None or c in sc}
    print("methods:", list(scores))
    y = sc[a.error_col].to_numpy()
    print(f"{a.split}: n={len(y)}, errors={int(y.sum())} ({y.mean():.1%})")
    ref_m = "combined" if "combined" in scores else "image_disagreement"
    res = pd.DataFrame(paired_bootstrap(y, scores, reps=a.reps, reference=ref_m))
    res.to_csv(a.out / f"budget_comparison_{a.error_col}_{a.split}.csv", index=False)
    for ec in ("unsupported", "omission"):    # separate reporting required by the proposal
        pd.DataFrame(paired_bootstrap(sc[ec].to_numpy(), scores, reps=a.reps, reference=ref_m)).to_csv(
            a.out / f"budget_comparison_{ec}_{a.split}.csv", index=False)
    # error-capture curve
    fig, ax = plt.subplots(figsize=(6, 4))
    grid = np.linspace(0.05, 0.5, 10)
    for m in scores:
        r = pd.DataFrame(evaluate(y, scores, grid, seed=0, tiebreak=np.random.default_rng(0).random(len(y))))
        r = r[r.method == m]; ax.plot(r.budget, r.error_capture, marker="o", label=m)
    ax.set(xlabel="review budget", ylabel="error capture", title=f"Error capture ({a.error_col}, {a.split})")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(a.out / "error_capture_curve.png", dpi=150)
    # risk-coverage
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in scores:
        r = pd.DataFrame(evaluate(y, scores, grid, seed=0, tiebreak=np.random.default_rng(0).random(len(y))))
        r = r[r.method == m]; ax.plot(1 - r.budget, r.residual_risk, marker="o", label=m)
    ax.set(xlabel="coverage (unflagged fraction)", ylabel="residual risk", title="Risk-coverage")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(a.out / "risk_coverage.png", dpi=150)
    # failure cases at the 20% budget for the combined score
    k = int(np.ceil(0.2 * len(sc)))
    best = "score_combined" if "score_combined" in sc else [c for c in sc if c.startswith("score_")][-1]
    order = sc.sort_values(best, ascending=False)
    order.head(k).query(f"{a.error_col} == False").to_csv(a.out / "false_alarms_20.csv", index=False)
    order.iloc[k:].query(f"{a.error_col} == True").to_csv(a.out / "missed_errors_20.csv", index=False)
    print(res[res.budget == 0.2][["method", "error_capture", "error_capture_lo", "error_capture_hi",
                                  "warning_precision", "residual_risk", "auprc"]].round(3).to_string(index=False))

if __name__ == "__main__":
    main()
