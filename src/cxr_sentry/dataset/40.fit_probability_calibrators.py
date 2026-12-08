from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import sklearn

from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


ROOT = Path(__file__).resolve().parent.parent

CALIBRATION_DIR = (
    ROOT / "outputs" / "verifier" / "calibration"
)

TARGETS_FILE = (
    CALIBRATION_DIR / "calibration_targets.csv"
)

TARGET_CONFIG_FILE = (
    CALIBRATION_DIR / "calibration_target_config.json"
)

OUTPUT_FILE = (
    CALIBRATION_DIR / "calibrator_parameters.json"
)

KEYS = ["study_id", "image_id"]

EXPECTED_STUDIES = 367

TARGET_MAPPING = {
    "positive": 1,
    "negative": 0
}

FINDING_LOGITS = {
    "cardiomegaly": "logit_cardiomegaly",
    "pleural_effusion": "logit_effusion"
}

REGULARIZATION_C = 1.0
MAX_ITERATIONS = 1000
TOLERANCE = 1e-10


def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("FINDING-SPECIFIC PROBABILITY CALIBRATION")
    print("Calibration partition: prob_cal")
    print("Method: L2-regularized Platt scaling")
    print("Regularization C:", REGULARIZATION_C)

    # Verify calibration target artifacts.
    config = json.loads(
        TARGET_CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    assert config["validation_passed"] is True
    assert config["calibration_split"] == "prob_cal"
    assert config["total_studies"] == EXPECTED_STUDIES
    assert config["test_accessed"] is False

    assert config["target_mapping"] == TARGET_MAPPING

    assert config["finding_logit_mapping"] == (
        FINDING_LOGITS
    )

    assert config["primary_findings"] == [
        "cardiomegaly"
    ]

    assert config["exploratory_findings"] == [
        "pleural_effusion"
    ]

    assert sha256_file(TARGETS_FILE) == (
        config["output_sha256"][TARGETS_FILE.name]
    )

    print("Calibration target fingerprint: VERIFIED")

    # Verify the original calibration input files.
    for relative_path, fingerprint in (
        config["input_sha256"].items()
    ):

        path = ROOT / relative_path

        assert path.is_file(), (
            f"Missing calibration input: {path}"
        )

        assert sha256_file(path) == fingerprint, (
            f"Calibration input changed: {path}"
        )

    print("Original input fingerprints: VERIFIED")

    input_hashes = {
        TARGETS_FILE.relative_to(ROOT).as_posix():
            sha256_file(TARGETS_FILE),

        TARGET_CONFIG_FILE.relative_to(ROOT).as_posix():
            sha256_file(TARGET_CONFIG_FILE)
    }

    # Load the prepared calibration observations.
    targets = pd.read_csv(
        TARGETS_FILE,
        dtype={key: str for key in KEYS},
        keep_default_na=False
    )

    required_columns = KEYS + [
        "split",
        "finding",
        "reference_state",
        "target",
        "raw_logit",
        "calibration_usage"
    ]

    assert set(required_columns).issubset(
        targets.columns
    )

    assert len(targets) == (
        config["total_calibration_records"]
    )

    assert targets["split"].eq("prob_cal").all()

    assert targets[KEYS].ne("").all().all()

    assert not targets.isna().any().any()

    assert not targets.duplicated(
        KEYS + ["finding"]
    ).any()

    assert targets["target"].isin([0, 1]).all()

    assert targets["reference_state"].isin(
        TARGET_MAPPING
    ).all()

    assert targets["target"].eq(
        targets["reference_state"].map(TARGET_MAPPING)
    ).all()

    assert np.isfinite(
        targets["raw_logit"].to_numpy(dtype=float)
    ).all()

    assert targets["study_id"].nunique() == (
        config["unique_eligible_studies"]
    )

    # Verify expected calibration findings.
    primary_findings = config["primary_findings"]

    exploratory_findings = config["exploratory_findings"]

    selected_findings = (
        primary_findings + exploratory_findings
    )

    assert set(targets["finding"]) == set(
        selected_findings
    )

    support_lookup = {
        record["finding"]: record
        for record in config["finding_support"]
    }

    print("Calibration target validation: PASSED")
    print("Partition restriction: PASSED")

    calibrators = {}

    summary_records = []

    # Fit one independent calibrator per finding.
    for finding in selected_findings:

        records = targets.loc[
            targets["finding"].eq(finding)
        ].copy()

        support = support_lookup[finding]

        usage = (
            "primary"
            if finding in primary_findings
            else "exploratory"
        )

        assert records["calibration_usage"].eq(
            usage
        ).all()

        positive = int(records["target"].eq(1).sum())

        negative = int(records["target"].eq(0).sum())

        assert positive == support["positive"]

        assert negative == support["negative"]

        assert len(records) == support["eligible_records"]

        assert positive > 0 and negative > 0

        if usage == "primary":

            assert min(positive, negative) >= (
                config["minimum_primary_class_support"]
            )

        # Use raw logits as the single predictor.
        x = records["raw_logit"].to_numpy(
            dtype=np.float64
        ).reshape(-1, 1)

        y = records["target"].to_numpy(
            dtype=np.int64
        )

        assert np.unique(x).size > 1

        model = LogisticRegression(
            C=REGULARIZATION_C,
            solver="lbfgs",
            fit_intercept=True,
            class_weight=None,
            max_iter=MAX_ITERATIONS,
            tol=TOLERANCE
        )

        # Do not accept unconverged calibration models.
        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                ConvergenceWarning
            )

            model.fit(x, y)

        assert np.array_equal(
            model.classes_,
            np.array([0, 1])
        )

        coefficient = float(model.coef_[0, 0])

        intercept = float(model.intercept_[0])

        iterations = int(model.n_iter_[0])

        assert np.isfinite(coefficient)
        assert np.isfinite(intercept)

        assert 0 < iterations <= MAX_ITERATIONS

        # Verify the portable probability formula.
        probabilities = expit(
            coefficient * x.ravel() + intercept
        )

        sklearn_probabilities = (
            model.predict_proba(x)[:, 1]
        )

        assert np.allclose(
            probabilities,
            sklearn_probabilities,
            atol=1e-12,
            rtol=0
        )

        assert np.isfinite(probabilities).all()

        assert (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all()

        # Record whether calibration preserves ranking.
        ranking_preserved = bool(coefficient > 0)

        if not ranking_preserved:

            print(
                f"WARNING: {finding} has a nonpositive "
                "calibration coefficient. Review before "
                "downstream use."
            )

        calibrators[finding] = {
            "finding": finding,
            "logit_column": FINDING_LOGITS[finding],
            "calibration_usage": usage,
            "coefficient": coefficient,
            "intercept": intercept,
            "positive_class": 1,
            "fitting_records": len(records),
            "positive_records": positive,
            "negative_records": negative,
            "positive_prevalence": positive / len(records),
            "iterations": iterations,
            "converged": True,
            "ranking_preserved": ranking_preserved,
            "portable_probability_formula_verified": True
        }

        summary_records.append({
            "finding": finding,
            "usage": usage,
            "records": len(records),
            "positive": positive,
            "negative": negative,
            "coefficient": coefficient,
            "intercept": intercept,
            "iterations": iterations,
            "ranking_preserved": ranking_preserved
        })

        print(f"{finding}: FITTED")
        print("  Probability formula: VERIFIED")
        print("  Convergence: PASSED")

    assert set(calibrators) == set(selected_findings)

    # Record portable calibration parameters.
    result = {
        "calibration_method":
            "l2_regularized_platt_scaling",

        "calibration_split": "prob_cal",

        "candidate_findings":
            list(FINDING_LOGITS),

        "primary_findings":
            primary_findings,

        "exploratory_findings":
            exploratory_findings,

        "probability_formula":
            "expit(coefficient * raw_logit + intercept)",

        "estimator": {
            "name": "LogisticRegression",
            "penalty": "l2",
            "C": REGULARIZATION_C,
            "solver": "lbfgs",
            "fit_intercept": True,
            "class_weight": None,
            "max_iter": MAX_ITERATIONS,
            "tol": TOLERANCE
        },

        "target_mapping": TARGET_MAPPING,

        "excluded_reference_states": [
            "not_mentioned",
            "uncertain"
        ],

        "calibrators": calibrators,

        "total_fitting_records": int(
            len(targets)
        ),

        "unique_fitting_studies": int(
            targets["study_id"].nunique()
        ),

        "software": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__
        },

        "input_sha256": input_hashes,

        "script_sha256": sha256_file(
            Path(__file__)
        ),

        "independent_clinical_ground_truth": False,

        "hyperparameter_tuning_performed": False,

        "calibration_diagnostics_performed": False,

        "probability_export_performed": False,

        "disagreement_scoring_performed": False,

        "probability_calibration_performed": True,

        "final_evaluation_performed": False,

        "test_accessed": False,

        "validation_passed": True
    }

    # Confirm that source artifacts remain unchanged.
    for relative_path, fingerprint in input_hashes.items():

        assert sha256_file(
            ROOT / relative_path
        ) == fingerprint

    for relative_path, fingerprint in (
        config["input_sha256"].items()
    ):

        assert sha256_file(
            ROOT / relative_path
        ) == fingerprint

    print("Original input preservation: PASSED")

    # Save without overwriting inconsistent artifacts.
    output_bytes = json.dumps(
        result,
        indent=4,
        allow_nan=False
    ).encode("utf-8")

    if OUTPUT_FILE.exists():

        if OUTPUT_FILE.read_bytes() != output_bytes:

            raise FileExistsError(
                f"Existing calibrator parameters differ: "
                f"{OUTPUT_FILE}"
            )

        print("Existing calibrator parameters: VERIFIED")

    else:

        temporary_file = OUTPUT_FILE.with_suffix(
            ".json.tmp"
        )

        temporary_file.write_bytes(output_bytes)

        temporary_file.replace(OUTPUT_FILE)

        print("Calibrator parameters: SAVED")

    saved_result = json.loads(
        OUTPUT_FILE.read_text(encoding="utf-8")
    )

    assert saved_result == result

    print("Saved parameters validation: PASSED")

    # Display fitting results.
    summary = pd.DataFrame(summary_records)

    print("\nCALIBRATION FITTING SUMMARY")

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}"
        )
    )

    print("\nVALIDATION SUMMARY")
    print("Calibration partition: prob_cal")
    print("Calibrators fitted:", len(calibrators))
    print("Primary findings:", primary_findings)
    print("Exploratory findings:", exploratory_findings)
    print("Total fitting records:", len(targets))
    print("Unique fitting studies:", targets.study_id.nunique())

    print(
        "All rankings preserved:",
        all(
            record["ranking_preserved"]
            for record in calibrators.values()
        )
    )

    print("Probability formula validation: PASSED")
    print("Original inputs: PRESERVED")
    print("Probability calibration: COMPLETED")
    print("Calibration diagnostics: NOT PERFORMED")
    print("Calibrated probability export: NOT PERFORMED")
    print("Disagreement scoring: NOT PERFORMED")
    print("Additional model inference: NOT PERFORMED")
    print("Final evaluation: NOT PERFORMED")
    print("Test partition: NOT ACCESSED")
    print("Output fingerprint:", sha256_file(OUTPUT_FILE))
    print("Results saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()