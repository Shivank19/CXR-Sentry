"""Review-budget metrics, AUPRC and paired bootstrap."""
import math
import numpy as np
from sklearn.metrics import average_precision_score


def top_k_mask(score, k, tiebreak):
    # sort by score desc; ties broken by a fixed per-study random key (paired across methods)
    order = np.lexsort((tiebreak, -np.nan_to_num(np.asarray(score, float), nan=-np.inf)))
    m = np.zeros(len(score), bool)
    m[order[:k]] = True
    return m


def budget_metrics(y, flagged):
    y = np.asarray(y, bool)
    tp, nf, ne = (y & flagged).sum(), flagged.sum(), y.sum()
    nu = (~flagged).sum()
    return {"error_capture": tp / ne if ne else np.nan,
            "warning_precision": tp / nf if nf else np.nan,
            "residual_risk": (y & ~flagged).sum() / nu if nu else np.nan}


def evaluate(y, scores: dict, budgets=(0.1, 0.2, 0.3), tiebreak=None, n_random=200, seed=0):
    """scores: method -> array (higher = review first). 'random' handled by averaging draws."""
    y = np.asarray(y, bool); n = len(y)
    rng = np.random.default_rng(seed)
    tiebreak = rng.random(n) if tiebreak is None else tiebreak
    rows = []
    for b in budgets:
        k = max(1, math.ceil(b * n))
        for name, s in scores.items():
            if name == "random":
                ms = [budget_metrics(y, top_k_mask(rng.random(n), k, tiebreak)) for _ in range(n_random)]
                m = {key: float(np.nanmean([d[key] for d in ms])) for key in ms[0]}
                auprc = float(y.mean())
            else:
                m = budget_metrics(y, top_k_mask(s, k, tiebreak))
                auprc = average_precision_score(y, np.nan_to_num(s, nan=-1e9)) if y.any() else np.nan
            rows.append({"method": name, "budget": b, "n_flagged": k, **m, "auprc": auprc})
    return rows


def paired_bootstrap(y, scores: dict, budgets=(0.1, 0.2, 0.3), reps=1000, seed=0, groups=None,
                     reference=None):
    """Percentile CIs for every metric, and paired differences vs `reference`.
    `groups`: optional patient ids to resample by cluster (otherwise per study)."""
    y = np.asarray(y, bool); n = len(y)
    rng = np.random.default_rng(seed)
    tb = rng.random(n)
    if not y.any():
        return []   # no positive cases: metrics undefined
    base = {(r["method"], r["budget"]): r for r in evaluate(y, scores, budgets, tb, seed=seed)}
    if groups is not None:
        g = np.asarray(groups); uniq = np.unique(g); idx_by = {u: np.where(g == u)[0] for u in uniq}
    samples = {key: [] for key in base}
    for _ in range(reps):
        if groups is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([idx_by[u] for u in rng.choice(uniq, len(uniq))])
        if not y[idx].any():
            continue
        sub = {k: np.asarray(v)[idx] for k, v in scores.items()}
        for r in evaluate(y[idx], sub, budgets, tb[idx], n_random=20, seed=int(rng.integers(1 << 30))):
            samples[(r["method"], r["budget"])].append(r)
    out = []
    for (meth, b), rs in samples.items():
        row = {"method": meth, "budget": b}
        for key in ("error_capture", "warning_precision", "residual_risk", "auprc"):
            pt = base[(meth, b)][key]; v = np.array([r[key] for r in rs], float)
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            row.update({key: pt, f"{key}_lo": lo, f"{key}_hi": hi})
            if meth != reference and (reference, b) in samples:
                ref_v = np.array([r[key] for r in samples[(reference, b)]], float)
                d = ref_v - v   # reference minus method
                row[f"{key}_diff_vs_{reference}_lo"], row[f"{key}_diff_vs_{reference}_hi"] = np.nanpercentile(d, [2.5, 97.5])
        out.append(row)
    return out
