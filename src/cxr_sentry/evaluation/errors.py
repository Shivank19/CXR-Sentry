"""Study-level error proxies (proposal 4.6) from shared CheXbert labels."""
import pandas as pd

FINDINGS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
ABSENT = {"negative", "not_mentioned", "unmentioned"}


def _norm(df):
    return df.replace({"unmentioned": "not_mentioned"})


def error_table(ref: pd.DataFrame, gen: pd.DataFrame, findings=FINDINGS) -> pd.DataFrame:
    """One row per study with per-finding flags and study-level indicators.

    unsupported: draft says positive, reference negative / not mentioned.
    omission: reference positive, draft negative / not mentioned.
    omission_uncertain (sensitivity): reference positive, draft uncertain.
    E = unsupported | omission. Uncertain draft statements are excluded from E.
    """
    ref = _norm(ref.set_index("study_id")[findings])
    gen = _norm(gen.set_index("study_id")[findings])
    ref, gen = ref.align(gen, join="inner", axis=0)
    uns = (gen == "positive") & ref.isin(ABSENT)
    omi = (ref == "positive") & gen.isin(ABSENT)
    omu = (ref == "positive") & (gen == "uncertain")
    out = pd.DataFrame({
        "unsupported": uns.any(axis=1), "omission": omi.any(axis=1),
        "omission_uncertain": omu.any(axis=1),
        "ref_has_positive": (ref == "positive").any(axis=1)})
    out["E"] = out.unsupported | out.omission
    out["E_with_uncertain"] = out.E | out.omission_uncertain
    for f in findings:
        out[f"unsup_{f}"], out[f"omit_{f}"] = uns[f], omi[f]
    return out.reset_index()
