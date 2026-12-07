"""Score assembly and combination (proposal 4.5, work plan Person 4 item 4)."""
import numpy as np
import pandas as pd


class Percentile:
    """Empirical CDF fitted on dev only; ties get mid-rank so mass at 0 maps to a mid value."""
    def __init__(self, dev_values):
        self.v = np.sort(np.asarray(dev_values, float))

    def __call__(self, x):
        x = np.asarray(x, float)
        lo = np.searchsorted(self.v, x, "left")
        hi = np.searchsorted(self.v, x, "right")
        return (lo + hi) / 2 / len(self.v)


def build_scores(dev: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Columns used when present: mean_nll, semantic_entropy (S), finding_state_entropy, disagreement (D).
    Percentiles are fitted on `dev` only. Higher score = review first. Missing signals are skipped."""
    out = df.copy()
    has = lambda c: c in out and out[c].notna().any() and c in dev
    pct = {c: Percentile(dev[c].dropna()) for c in ("semantic_entropy", "disagreement", "finding_state_entropy") if has(c)}
    if has("mean_nll"): out["score_nll"] = out["mean_nll"]
    if has("semantic_entropy"): out["score_semantic_entropy"] = out["semantic_entropy"]
    if has("finding_state_entropy"): out["score_finding_entropy"] = out["finding_state_entropy"]
    if has("disagreement"): out["score_image_disagreement"] = out["disagreement"]
    P = lambda c: pct[c](out[c].fillna(0))
    if "semantic_entropy" in pct and "disagreement" in pct:
        out["score_combined"] = (P("semantic_entropy") + P("disagreement")) / 2          # Q, equal weights
    if len(pct) == 3:
        out["score_combined3"] = sum(P(c) for c in pct) / 3
        if has("mean_nll"):          # work-plan variant: NLL, S, F, D with equal weights
            nllp = Percentile(dev["mean_nll"].dropna())
            out["score_combined4"] = (nllp(out["mean_nll"].fillna(dev["mean_nll"].median())) + sum(P(c) for c in pct)) / 4
    return out

METHODS = ["random", "nll", "semantic_entropy", "finding_entropy", "image_disagreement", "combined", "combined3"]
