from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import sklearn
import scipy

from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score
)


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

PARAMETERS_FILE = (
    CALIBRATION_DIR / "calibrator_parameters.json"
)

OUTPUT_DIR = CALIBRATION_DIR / "diagnostics"

KEYS = ["study_id", "image_id"]

NUM_FOLDS = 5
NUM_BINS = 5
RANDOM_SEED = 42

TOLERANCE = 1e-12

METHOD_COLUMNS = {
    "uncalibrated": "uncalibrated_probability",
    "calibrated_in_sample": "calibrated_probability",
    "calibrated_oof": "oof_probability"
}


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reliability_bins(y, probabilities):

    edges = np.linspace(0, 1, NUM_BINS + 1)

    bin_ids = np.searchsorted(
        edges[1:-1],
        probabilities,
        side="right"
    )

    rows = []

    for index in range(NUM_BINS):

        mask = bin_ids == index
        count = int(mask.sum())

        rows.append({
            "bin": index + 1,
            "lower_bound": float(edges[index]),
            "upper_bound": float(edges[index + 1]),
            "count": count,
            "mean_probability": (
                float(probabilities[mask].mean())
                if count else None
            ),
            "observed_positive_rate": (
                float(y[mask].mean())
                if count else None
            )
        })

    assert sum(row["count"] for row in rows) == len(y)

    return rows


def evaluate_probabilities(y, probabilities):

    assert len(y) == len(probabilities)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    bins = reliability_bins(y, probabilities)

    ece = sum(
        row["count"] / len(y)
        * abs(
            row["mean_probability"]
            - row["observed_positive_rate"]
        )
        for row in bins
        if row["count"] > 0
    )

    metrics = {
        "records": len(y),
        "positive": int(y.sum()),
        "negative": int(len(y) - y.sum()),
        "positive_prevalence": float(y.mean()),
        "mean_probability": float(probabilities.mean()),
        "brier_score": float(
            brier_score_loss(y, probabilities)
        ),
        "log_loss": float(
            log_loss(y, probabilities, labels=[0, 1])
        ),
        "ece": float(ece),
        "auroc": float(
            roc_auc_score(y, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y, probabilities)
        )
    }

    assert np.isfinite(
        list(metrics.values())
    ).all()

    return metrics, bins


def create_reliability_plot(finding, records):

    """Create a portable SVG reliability diagram."""

    width = 760
    height = 610

    left = 95
    top = 70
    size = 400

    colors = {
        "uncalibrated": "#64748b",
        "calibrated_in_sample": "#2563eb",
        "calibrated_oof": "#0d9488"
    }

    labels = {
        "uncalibrated": "Uncalibrated",
        "calibrated_in_sample": "Calibrated (in-sample)",
        "calibrated_oof": "Calibrated (out-of-fold)"
    }

    title = finding.replace("_", " ").title()

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',

        '<rect width="100%" height="100%" fill="white"/>',

        '<g font-family="Arial, sans-serif" fill="#172033">',

        f'<text x="{left}" y="30" font-size="21" '
        f'font-weight="bold">{title}: reliability diagram</text>',

        f'<text x="{left}" y="50" font-size="12" '
        f'fill="#64748b">Probability calibration partition</text>'
    ]

    for value in np.linspace(0, 1, 6):

        x = left + size * value
        y = top + size * (1 - value)

        svg.append(
            f'<line x1="{x}" y1="{top}" '
            f'x2="{x}" y2="{top + size}" '
            f'stroke="#e2e8f0"/>'
        )

        svg.append(
            f'<line x1="{left}" y1="{y}" '
            f'x2="{left + size}" y2="{y}" '
            f'stroke="#e2e8f0"/>'
        )

        svg.append(
            f'<text x="{x}" y="{top + size + 22}" '
            f'text-anchor="middle" font-size="12">'
            f'{value:.1f}</text>'
        )

        svg.append(
            f'<text x="{left - 12}" y="{y + 4}" '
            f'text-anchor="end" font-size="12">'
            f'{value:.1f}</text>'
        )

    svg.append(
        f'<rect x="{left}" y="{top}" width="{size}" '
        f'height="{size}" fill="none" stroke="#334155"/>'
    )

    svg.append(
        f'<line x1="{left}" y1="{top + size}" '
        f'x2="{left + size}" y2="{top}" '
        f'stroke="#334155" stroke-dasharray="6 5"/>'
    )

    for method, color in colors.items():

        subset = records.loc[
            records["method"].eq(method)
            & records["count"].gt(0)
        ].sort_values("bin")

        points = []

        for row in subset.itertuples(index=False):

            x = left + size * row.mean_probability

            y = top + size * (
                1 - row.observed_positive_rate
            )

            points.append(f"{x:.3f},{y:.3f}")

        if points:

            coordinates = " ".join(points)

            svg.append(
                f'<polyline points="{coordinates}" '
                f'fill="none" stroke="{color}" '
                f'stroke-width="2.5"/>'
            )

        for row in subset.itertuples(index=False):

            x = left + size * row.mean_probability

            y = top + size * (
                1 - row.observed_positive_rate
            )

            svg.append(
                f'<circle cx="{x}" cy="{y}" r="4" '
                f'fill="{color}">'
                f'<title>Bin observations: {row.count}; '
                f'Mean probability: {row.mean_probability:.4f}; '
                f'Observed positive rate: '
                f'{row.observed_positive_rate:.4f}</title>'
                f'</circle>'
            )

    svg.append(
        f'<text x="{left + size / 2}" y="520" '
        f'text-anchor="middle" font-size="14">'
        f'Mean predicted probability</text>'
    )

    svg.append(
        f'<text x="30" y="{top + size / 2}" '
        f'transform="rotate(-90 30 {top + size / 2})" '
        f'text-anchor="middle" font-size="14">'
        f'Observed positive rate</text>'
    )

    for index, (method, color) in enumerate(colors.items()):

        y = 105 + index * 28

        svg.append(
            f'<line x1="515" y1="{y}" '
            f'x2="540" y2="{y}" '
            f'stroke="{color}" stroke-width="3"/>'
        )

        svg.append(
            f'<text x="550" y="{y + 4}" '
            f'font-size="12">{labels[method]}</text>'
        )

    svg.append(
        '<line x1="515" y1="189" x2="540" y2="189" '
        'stroke="#334155" stroke-dasharray="6 5"/>'
    )

    svg.append(
        '<text x="550" y="193" font-size="12">'
        'Perfect calibration</text>'
    )

    svg.append(
        f'<text x="{left}" y="555" font-size="12" '
        f'fill="#64748b">'
        f'{NUM_BINS} equal-width probability bins; '
        f'empty bins omitted.</text>'
    )

    svg.append(
        f'<text x="{left}" y="577" font-size="12" '
        f'fill="#64748b">'
        f'Reference report-derived targets, '
        f'not independent clinical ground truth.</text>'
    )

    svg.extend(["</g>", "</svg>"])

    return "\n".join(svg)


def main():

    print("PROBABILITY CALIBRATION DIAGNOSTICS")
    print("Partition: prob_cal")
    print("Stratified folds:", NUM_FOLDS)
    print("Reliability bins:", NUM_BINS)
    print("Random seed:", RANDOM_SEED)

    # Verify required calibration artifacts.
    input_files = [
        TARGETS_FILE,
        TARGET_CONFIG_FILE,
        PARAMETERS_FILE
    ]

    input_hashes = {
        path.relative_to(ROOT).as_posix():
            sha256_file(path)
        for path in input_files
    }

    target_config = json.loads(
        TARGET_CONFIG_FILE.read_text(encoding="utf-8")
    )

    parameters = json.loads(
        PARAMETERS_FILE.read_text(encoding="utf-8")
    )

    assert target_config["validation_passed"] is True
    assert parameters["validation_passed"] is True

    assert target_config["calibration_split"] == "prob_cal"
    assert parameters["calibration_split"] == "prob_cal"

    assert target_config["test_accessed"] is False
    assert parameters["test_accessed"] is False

    assert parameters["probability_calibration_performed"]

    assert parameters["hyperparameter_tuning_performed"] is False

    assert sha256_file(TARGETS_FILE) == (
        target_config["output_sha256"][TARGETS_FILE.name]
    )

    for metadata in [target_config, parameters]:

        for relative_path, fingerprint in (
            metadata["input_sha256"].items()
        ):

            assert sha256_file(
                ROOT / relative_path
            ) == fingerprint, relative_path

    fitting_script = (
        ROOT / "src" / "40.fit_probability_calibrators.py"
    )

    assert sha256_file(fitting_script) == (
        parameters["script_sha256"]
    )

    input_hashes[
        fitting_script.relative_to(ROOT).as_posix()
    ] = sha256_file(fitting_script)

    print("Input fingerprints: VERIFIED")
    print("Fitting script fingerprint: VERIFIED")

    # Load calibration targets.
    targets = pd.read_csv(
        TARGETS_FILE,
        dtype={key: str for key in KEYS},
        keep_default_na=False
    )

    assert len(targets) == (
        target_config["total_calibration_records"]
    )

    assert len(targets) == (
        parameters["total_fitting_records"]
    )

    assert targets["split"].eq("prob_cal").all()

    assert not targets.isna().any().any()

    assert not targets.duplicated(
        KEYS + ["finding"]
    ).any()

    assert targets["target"].isin([0, 1]).all()

    assert targets["target"].eq(
        targets["reference_state"].map(
            target_config["target_mapping"]
        )
    ).all()

    assert np.isfinite(
        targets["raw_logit"].to_numpy(dtype=float)
    ).all()

    print("Calibration target validation: PASSED")

    # Verify saved finding eligibility.
    primary_findings = parameters["primary_findings"]

    exploratory_findings = parameters["exploratory_findings"]

    assert primary_findings == (
        target_config["primary_findings"]
    )

    assert exploratory_findings == (
        target_config["exploratory_findings"]
    )

    findings = primary_findings + exploratory_findings

    assert set(targets["finding"]) == set(findings)

    assert set(parameters["calibrators"]) == set(findings)

    estimator = parameters["estimator"]

    assert estimator["name"] == "LogisticRegression"
    assert estimator["penalty"] == "l2"
    assert estimator["solver"] == "lbfgs"
    assert estimator["C"] == 1.0
    assert estimator["fit_intercept"] is True
    assert estimator["class_weight"] is None

    assert parameters["calibration_method"] == (
        "l2_regularized_platt_scaling"
    )

    # Match the final calibrator settings.
    model_settings = {
        "C": estimator["C"],
        "solver": estimator["solver"],
        "fit_intercept": estimator["fit_intercept"],
        "class_weight": estimator["class_weight"],
        "max_iter": estimator["max_iter"],
        "tol": estimator["tol"]
    }

    print("Calibration configuration: VERIFIED")

    metric_records = []
    reliability_records = []
    fold_records = []
    prediction_frames = []

    # Evaluate each finding independently.
    for finding in findings:

        print(f"\nEvaluating {finding}...")

        records = targets.loc[
            targets["finding"].eq(finding)
        ].copy()

        records = records.sort_values(
            KEYS
        ).reset_index(drop=True)

        assert records["study_id"].is_unique

        calibrator = parameters["calibrators"][finding]

        usage = calibrator["calibration_usage"]

        assert records["calibration_usage"].eq(usage).all()

        x = records["raw_logit"].to_numpy(
            dtype=np.float64
        ).reshape(-1, 1)

        y = records["target"].to_numpy(dtype=np.int64)

        positive = int(y.sum())
        negative = len(y) - positive

        assert len(records) == calibrator["fitting_records"]
        assert positive == calibrator["positive_records"]
        assert negative == calibrator["negative_records"]

        assert min(positive, negative) >= NUM_FOLDS

        # Original uncalibrated probabilities.
        uncalibrated = expit(x.ravel())

        # Final saved calibrator evaluated on fitting data.
        calibrated = expit(
            calibrator["coefficient"] * x.ravel()
            + calibrator["intercept"]
        )

        assert np.isfinite(calibrated).all()

        # Generate held-out probabilities within prob_cal.
        oof_probabilities = np.full(
            len(records),
            np.nan,
            dtype=np.float64
        )

        oof_prevalence = np.full(
            len(records),
            np.nan,
            dtype=np.float64
        )

        fold_ids = np.zeros(
            len(records),
            dtype=np.int64
        )

        splitter = StratifiedKFold(
            n_splits=NUM_FOLDS,
            shuffle=True,
            random_state=RANDOM_SEED
        )

        for fold, (fit_index, validation_index) in enumerate(
            splitter.split(x, y),
            start=1
        ):

            assert np.intersect1d(
                fit_index,
                validation_index
            ).size == 0

            assert np.unique(y[fit_index]).size == 2

            assert np.unique(y[validation_index]).size == 2

            assert np.isnan(
                oof_probabilities[validation_index]
            ).all()

            model = LogisticRegression(
                **model_settings
            )

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    ConvergenceWarning
                )

                model.fit(
                    x[fit_index],
                    y[fit_index]
                )

            assert np.array_equal(
                model.classes_,
                np.array([0, 1])
            )

            coefficient = float(model.coef_[0, 0])
            intercept = float(model.intercept_[0])

            fold_probabilities = model.predict_proba(
                x[validation_index]
            )[:, 1]

            expected_probabilities = expit(
                coefficient * x[validation_index].ravel()
                + intercept
            )

            assert np.allclose(
                fold_probabilities,
                expected_probabilities,
                atol=TOLERANCE,
                rtol=0
            )

            oof_probabilities[validation_index] = (
                fold_probabilities
            )

            oof_prevalence[validation_index] = (
                y[fit_index].mean()
            )

            fold_ids[validation_index] = fold

            fold_records.append({
                "finding": finding,
                "calibration_usage": usage,
                "fold": fold,
                "fit_records": len(fit_index),
                "fit_positive": int(y[fit_index].sum()),
                "fit_negative": int(
                    len(fit_index) - y[fit_index].sum()
                ),
                "validation_records": len(validation_index),
                "validation_positive": int(
                    y[validation_index].sum()
                ),
                "validation_negative": int(
                    len(validation_index)
                    - y[validation_index].sum()
                ),
                "coefficient": coefficient,
                "intercept": intercept,
                "iterations": int(model.n_iter_[0]),
                "ranking_preserved": bool(coefficient > 0)
            })

        # Verify every eligible record received one OOF score.
        assert np.isfinite(oof_probabilities).all()

        assert np.isfinite(oof_prevalence).all()

        assert set(fold_ids) == set(
            range(1, NUM_FOLDS + 1)
        )

        records["uncalibrated_probability"] = uncalibrated

        records["calibrated_probability"] = calibrated

        records["oof_probability"] = oof_probabilities

        records["oof_prevalence_probability"] = oof_prevalence

        records["fold"] = fold_ids

        prediction_frames.append(records)

        print("  Out-of-fold coverage: PASSED")

        # Calculate metrics for each probability method.
        for method, column in METHOD_COLUMNS.items():

            probabilities = records[column].to_numpy(
                dtype=np.float64
            )

            metrics, bins = evaluate_probabilities(
                y,
                probabilities
            )

            metric_records.append({
                "finding": finding,
                "calibration_usage": usage,
                "method": method,
                **metrics
            })

            for row in bins:

                reliability_records.append({
                    "finding": finding,
                    "calibration_usage": usage,
                    "method": method,
                    **row
                })

        # Compare against a fold-specific prevalence baseline.
        baseline_metrics, _ = evaluate_probabilities(
            y,
            oof_prevalence
        )

        metric_records.append({
            "finding": finding,
            "calibration_usage": usage,
            "method": "prevalence_oof",
            **baseline_metrics
        })

        # Check rank preservation for the final fitted model.
        if calibrator["coefficient"] > 0:

            assert np.isclose(
                roc_auc_score(y, uncalibrated),
                roc_auc_score(y, calibrated),
                atol=TOLERANCE,
                rtol=0
            )

            assert np.isclose(
                average_precision_score(y, uncalibrated),
                average_precision_score(y, calibrated),
                atol=TOLERANCE,
                rtol=0
            )

            print("  Final calibrator ranking: PRESERVED")

        print("  Probability metrics: COMPUTED")

    # Consolidate diagnostic results.
    metrics = pd.DataFrame(metric_records)

    reliability = pd.DataFrame(reliability_records)

    folds = pd.DataFrame(fold_records)

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    assert len(predictions) == len(targets)

    assert len(folds) == len(findings) * NUM_FOLDS

    assert len(metrics) == len(findings) * 4

    assert len(reliability) == (
        len(findings) * len(METHOD_COLUMNS) * NUM_BINS
    )

    assert not predictions.isna().any().any()

    assert not predictions.duplicated(
        KEYS + ["finding"]
    ).any()

    probability_columns = list(
        METHOD_COLUMNS.values()
    ) + ["oof_prevalence_probability"]

    assert predictions[probability_columns].ge(
        0
    ).all().all()

    assert predictions[probability_columns].le(
        1
    ).all().all()

    # Record differences relative to uncalibrated predictions.
    comparison_records = []

    for finding in findings:

        subset = metrics.loc[
            metrics["finding"].eq(finding)
        ].set_index("method")

        raw = subset.loc["uncalibrated"]

        fitted = subset.loc["calibrated_in_sample"]

        oof = subset.loc["calibrated_oof"]

        comparison_records.append({
            "finding": finding,
            "calibration_usage":
                raw["calibration_usage"],
            "raw_brier": float(raw["brier_score"]),
            "in_sample_brier": float(
                fitted["brier_score"]
            ),
            "oof_brier": float(oof["brier_score"]),
            "oof_brier_improvement": float(
                raw["brier_score"]
                - oof["brier_score"]
            ),
            "raw_log_loss": float(raw["log_loss"]),
            "oof_log_loss": float(oof["log_loss"]),
            "oof_log_loss_improvement": float(
                raw["log_loss"] - oof["log_loss"]
            ),
            "raw_ece": float(raw["ece"]),
            "oof_ece": float(oof["ece"]),
            "oof_ece_improvement": float(
                raw["ece"] - oof["ece"]
            ),
            "oof_prevalence_brier": float(
                subset.loc[
                    "prevalence_oof",
                    "brier_score"
                ]
            )
        })

    comparison = pd.DataFrame(comparison_records)

    print("\nCALIBRATION METRICS")

    print(
        metrics[[
            "finding",
            "method",
            "brier_score",
            "log_loss",
            "ece",
            "auroc",
            "average_precision"
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nOUT-OF-FOLD CALIBRATION COMPARISON")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    # Prepare diagnostic artifacts.
    tables = {
        "calibration_metrics.csv": metrics,
        "calibration_comparison.csv": comparison,
        "reliability_bins.csv": reliability,
        "cross_validation_folds.csv": folds,
        "calibration_predictions.csv": predictions
    }

    output_contents = {
        filename: table.to_csv(
            index=False,
            lineterminator="\n"
        ).encode("utf-8")
        for filename, table in tables.items()
    }

    # Generate finding-specific reliability diagrams.
    for finding in findings:

        subset = reliability.loc[
            reliability["finding"].eq(finding)
        ]

        filename = (
            f"reliability_{finding}.svg"
        )

        output_contents[filename] = (
            create_reliability_plot(
                finding,
                subset
            ).encode("utf-8")
        )

    output_hashes = {
        filename: hashlib.sha256(content).hexdigest()
        for filename, content in output_contents.items()
    }

    # Record the diagnostic configuration.
    diagnostics_config = {
        "diagnostic_split": "prob_cal",
        "primary_findings": primary_findings,
        "exploratory_findings": exploratory_findings,
        "total_records": len(predictions),
        "unique_studies": int(
            predictions["study_id"].nunique()
        ),
        "methods": [
            "uncalibrated",
            "calibrated_in_sample",
            "calibrated_oof",
            "prevalence_oof"
        ],
        "cross_validation": {
            "method": "StratifiedKFold",
            "n_splits": NUM_FOLDS,
            "shuffle": True,
            "random_state": RANDOM_SEED,
            "finding_specific": True,
            "fold_specific_prevalence_baseline": True
        },
        "calibration_estimator": estimator,
        "reliability": {
            "number_of_bins": NUM_BINS,
            "binning": "equal_width",
            "empty_bin_metrics": None,
            "empty_bins_excluded_from_ece": True
        },
        "comparison": comparison_records,
        "calibrator_parameters_sha256":
            sha256_file(PARAMETERS_FILE),
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
        "script_sha256": sha256_file(Path(__file__)),
        "software": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__
        },
        "limitations": [
            "Reference labels are report-derived proxy targets.",
            "In-sample diagnostics may be optimistic.",
            "Out-of-fold diagnostics are internal estimates.",
            "Out-of-fold discrimination may change because "
            "different calibrators are fitted across folds.",
            "Pleural effusion has limited positive support.",
            "Calibration is fitted on explicitly mentioned "
            "positive and negative reference states."
        ],
        "final_calibrators_modified": False,
        "hyperparameter_tuning_performed": False,
        "calibration_diagnostics_performed": True,
        "final_evaluation_performed": False,
        "test_accessed": False,
        "validation_passed": True
    }

    output_contents[
        "calibration_diagnostics_config.json"
    ] = json.dumps(
        diagnostics_config,
        indent=4,
        allow_nan=False
    ).encode("utf-8")

    # Confirm original artifacts remain unchanged.
    for relative_path, fingerprint in input_hashes.items():

        assert sha256_file(
            ROOT / relative_path
        ) == fingerprint, relative_path

    for metadata in [target_config, parameters]:

        for relative_path, fingerprint in (
            metadata["input_sha256"].items()
        ):

            assert sha256_file(
                ROOT / relative_path
            ) == fingerprint, relative_path

    print("\nOriginal input preservation: PASSED")
    print("Final fitted calibrators: PRESERVED")

    # Prevent overwriting inconsistent diagnostic outputs.
    for filename, content in output_contents.items():

        path = OUTPUT_DIR / filename

        if path.exists() and path.read_bytes() != content:

            raise FileExistsError(
                f"Existing diagnostic output differs: {path}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, content in output_contents.items():

        path = OUTPUT_DIR / filename

        if not path.exists():

            path.write_bytes(content)

            print(f"Output saved: {filename}")

        else:

            print(f"Existing output verified: {filename}")

    # Verify every saved artifact.
    for filename, content in output_contents.items():

        assert (OUTPUT_DIR / filename).read_bytes() == (
            content
        ), filename

    saved_config = json.loads(
        (
            OUTPUT_DIR
            / "calibration_diagnostics_config.json"
        ).read_text(encoding="utf-8")
    )

    assert saved_config == diagnostics_config

    for filename, fingerprint in output_hashes.items():

        assert sha256_file(
            OUTPUT_DIR / filename
        ) == fingerprint

    print("\nVALIDATION SUMMARY")
    print("Partition: prob_cal")
    print("Findings evaluated:", len(findings))
    print("Calibration observations:", len(predictions))
    print("Unique studies:", predictions.study_id.nunique())
    print("Cross-validation folds:", len(folds))
    print("Out-of-fold predictions:", len(predictions))
    print("Metric records:", len(metrics))
    print("Reliability bin records:", len(reliability))
    print("Reliability diagrams:", len(findings))
    print("Missing probability scores: 0")
    print("Duplicate study-finding predictions: 0")
    print("Output fingerprints: VERIFIED")
    print("Final calibrators: PRESERVED")
    print("Calibration diagnostics: COMPLETED")
    print("Hyperparameter tuning: NOT PERFORMED")
    print("Additional model inference: NOT PERFORMED")
    print("Final evaluation: NOT PERFORMED")
    print("Test partition: NOT ACCESSED")
    print("Results saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()