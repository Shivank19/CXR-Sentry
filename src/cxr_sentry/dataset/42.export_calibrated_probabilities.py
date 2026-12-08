from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import scipy

from scipy.special import expit


ROOT = Path(__file__).resolve().parent.parent

VERIFIER_DIR = ROOT / "outputs" / "verifier"

RAW_LOGITS_DIR = VERIFIER_DIR / "raw_logits"

CALIBRATION_DIR = VERIFIER_DIR / "calibration"

DIAGNOSTICS_DIR = CALIBRATION_DIR / "diagnostics"

OUTPUT_DIR = VERIFIER_DIR / "calibrated_probabilities"

TARGET_CONFIG_FILE = (
    CALIBRATION_DIR / "calibration_target_config.json"
)

PARAMETERS_FILE = (
    CALIBRATION_DIR / "calibrator_parameters.json"
)

DIAGNOSTICS_CONFIG_FILE = (
    DIAGNOSTICS_DIR / "calibration_diagnostics_config.json"
)

DIAGNOSTIC_PREDICTIONS_FILE = (
    DIAGNOSTICS_DIR / "calibration_predictions.csv"
)

ASSIGNMENTS_FILE = (
    ROOT / "data" / "splits" / "split_assignments.csv"
)

EXPECTED_ASSIGNMENTS_HASH = (
    "c586bfa9493dbca7a366bce17ad903ccb"
    "ca99c0708878ad240ce41948eee14a9"
)

EXPECTED_COUNTS = {
    "train": 2018,
    "dev": 367,
    "prob_cal": 367,
    "risk_cal": 367
}

FINDING_LOGITS = {
    "cardiomegaly": "logit_cardiomegaly",
    "pleural_effusion": "logit_effusion"
}

KEYS = ["study_id", "image_id"]

TOLERANCE = 1e-12


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():

    print("CALIBRATED IMAGE PROBABILITY EXPORT")
    print("Calibration source: prob_cal")
    print("Output partitions:", list(EXPECTED_COUNTS))

    # Verify the frozen dataset assignments.
    assert sha256_file(ASSIGNMENTS_FILE) == (
        EXPECTED_ASSIGNMENTS_HASH
    )

    print("Frozen split assignments: VERIFIED")

    # Load calibration artifacts.
    target_config = json.loads(
        TARGET_CONFIG_FILE.read_text(encoding="utf-8")
    )

    parameters = json.loads(
        PARAMETERS_FILE.read_text(encoding="utf-8")
    )

    diagnostics = json.loads(
        DIAGNOSTICS_CONFIG_FILE.read_text(encoding="utf-8")
    )

    for metadata in [
        target_config,
        parameters,
        diagnostics
    ]:

        assert metadata["validation_passed"] is True

        assert metadata["test_accessed"] is False

        assert metadata["final_evaluation_performed"] is False

        # Verify the source artifacts recorded by earlier stages.
        for relative_path, fingerprint in (
            metadata["input_sha256"].items()
        ):

            path = ROOT / relative_path

            assert path.is_file(), relative_path

            assert sha256_file(path) == fingerprint, (
                f"Calibration input changed: {relative_path}"
            )

    assert target_config["calibration_split"] == "prob_cal"

    assert parameters["calibration_split"] == "prob_cal"

    assert diagnostics["diagnostic_split"] == "prob_cal"

    assert parameters[
        "probability_calibration_performed"
    ] is True

    assert diagnostics[
        "calibration_diagnostics_performed"
    ] is True

    assert diagnostics[
        "final_calibrators_modified"
    ] is False

    assert parameters[
        "hyperparameter_tuning_performed"
    ] is False

    assert diagnostics[
        "hyperparameter_tuning_performed"
    ] is False

    # Verify the saved calibration parameters.
    parameters_hash = sha256_file(PARAMETERS_FILE)

    assert parameters_hash == (
        diagnostics["calibrator_parameters_sha256"]
    )

    assert parameters["calibration_method"] == (
        "l2_regularized_platt_scaling"
    )

    assert parameters["probability_formula"] == (
        "expit(coefficient * raw_logit + intercept)"
    )

    assert target_config["finding_logit_mapping"] == (
        FINDING_LOGITS
    )

    primary_findings = parameters["primary_findings"]

    exploratory_findings = parameters["exploratory_findings"]

    assert primary_findings == ["cardiomegaly"]

    assert exploratory_findings == ["pleural_effusion"]

    for metadata in [target_config, diagnostics]:

        assert metadata["primary_findings"] == (
            primary_findings
        )

        assert metadata["exploratory_findings"] == (
            exploratory_findings
        )

    findings = primary_findings + exploratory_findings

    calibrators = parameters["calibrators"]

    assert set(calibrators) == set(findings)

    for finding in findings:

        calibrator = calibrators[finding]

        assert calibrator["logit_column"] == (
            FINDING_LOGITS[finding]
        )

        assert calibrator["converged"] is True

        assert calibrator["ranking_preserved"] is True

        assert calibrator["positive_class"] == 1

        assert np.isfinite(calibrator["coefficient"])

        assert np.isfinite(calibrator["intercept"])

        assert calibrator["coefficient"] > 0

    print("Calibration configuration: VERIFIED")
    print("Calibrator parameters: VERIFIED")

    # Verify the calibration target output fingerprints.
    for filename, fingerprint in (
        target_config["output_sha256"].items()
    ):

        assert sha256_file(
            CALIBRATION_DIR / filename
        ) == fingerprint

    # Verify every diagnostic output.
    for filename, fingerprint in (
        diagnostics["output_sha256"].items()
    ):

        assert sha256_file(
            DIAGNOSTICS_DIR / filename
        ) == fingerprint

    print("Calibration target fingerprints: VERIFIED")
    print("Diagnostic output fingerprints: VERIFIED")

    # Verify the earlier implementation scripts.
    fitting_script = (
        ROOT / "src" / "40.fit_probability_calibrators.py"
    )

    diagnostics_script = (
        ROOT / "src" / "41.evaluate_probability_calibration.py"
    )

    assert sha256_file(fitting_script) == (
        parameters["script_sha256"]
    )

    assert sha256_file(diagnostics_script) == (
        diagnostics["script_sha256"]
    )

    print("Calibration implementation fingerprints: VERIFIED")

    # Record input fingerprints before probability export.
    input_files = [
        ASSIGNMENTS_FILE,
        TARGET_CONFIG_FILE,
        PARAMETERS_FILE,
        DIAGNOSTICS_CONFIG_FILE,
        DIAGNOSTIC_PREDICTIONS_FILE,
        fitting_script,
        diagnostics_script
    ]

    for split in EXPECTED_COUNTS:

        input_files.extend([
            ROOT / "data" / "splits" / f"{split}.csv",
            RAW_LOGITS_DIR / f"{split}.csv"
        ])

    input_hashes = {
        path.relative_to(ROOT).as_posix():
            sha256_file(path)
        for path in input_files
    }

    partition_frames = {}

    summary_records = []

    # Apply the saved calibrators to each non-test partition.
    for split, expected_count in EXPECTED_COUNTS.items():

        print(f"\nProcessing {split}...")

        split_file = (
            ROOT / "data" / "splits" / f"{split}.csv"
        )

        logits_file = RAW_LOGITS_DIR / f"{split}.csv"

        studies = pd.read_csv(
            split_file,
            dtype={key: str for key in KEYS},
            keep_default_na=False
        )

        logits = pd.read_csv(
            logits_file,
            dtype={key: str for key in KEYS},
            keep_default_na=False
        )

        expected_keys = set(
            studies[KEYS].itertuples(
                index=False,
                name=None
            )
        )

        # Validate partition coverage and study-image alignment.
        for records in [studies, logits]:

            assert len(records) == expected_count

            assert records["study_id"].is_unique

            assert records["image_id"].is_unique

            assert not records.duplicated(KEYS).any()

            assert records[KEYS].ne("").all().all()

            assert not records[KEYS].isna().any().any()

            assert set(
                records[KEYS].itertuples(
                    index=False,
                    name=None
                )
            ) == expected_keys

            if "split" in records.columns:

                assert records["split"].eq(split).all()

        logit_columns = list(FINDING_LOGITS.values())

        assert set(logit_columns).issubset(
            logits.columns
        )

        exported = logits[
            KEYS + logit_columns
        ].copy()

        exported["split"] = split

        output_columns = KEYS + ["split"]

        # Transform each finding independently.
        for finding in findings:

            logit_column = FINDING_LOGITS[finding]

            calibrator = calibrators[finding]

            z = pd.to_numeric(
                exported[logit_column],
                errors="raise"
            ).to_numpy(dtype=np.float64)

            assert np.isfinite(z).all()

            coefficient = calibrator["coefficient"]

            intercept = calibrator["intercept"]

            raw_probability = expit(z)

            calibrated_probability = expit(
                coefficient * z + intercept
            )

            raw_column = (
                f"uncalibrated_prob_{finding}"
            )

            calibrated_column = (
                f"calibrated_prob_{finding}"
            )

            exported[logit_column] = z

            exported[raw_column] = raw_probability

            exported[calibrated_column] = (
                calibrated_probability
            )

            output_columns.extend([
                logit_column,
                raw_column,
                calibrated_column
            ])

            # Verify valid probability ranges.
            for probabilities in [
                raw_probability,
                calibrated_probability
            ]:

                assert np.isfinite(probabilities).all()

                assert np.all(
                    (probabilities >= 0)
                    & (probabilities <= 1)
                )

            # Verify the monotonic calibration transformation.
            order = np.argsort(z, kind="stable")

            assert np.all(
                np.diff(
                    calibrated_probability[order]
                ) >= -TOLERANCE
            )

            summary_records.append({
                "split": split,
                "finding": finding,
                "calibration_usage":
                    calibrator["calibration_usage"],
                "studies": expected_count,
                "mean_raw_logit": float(z.mean()),
                "mean_uncalibrated_probability":
                    float(raw_probability.mean()),
                "mean_calibrated_probability":
                    float(calibrated_probability.mean()),
                "std_calibrated_probability":
                    float(calibrated_probability.std(ddof=1)),
                "min_calibrated_probability":
                    float(calibrated_probability.min()),
                "median_calibrated_probability":
                    float(np.median(calibrated_probability)),
                "max_calibrated_probability":
                    float(calibrated_probability.max())
            })

            print(f"  {finding}: EXPORTED")
            print("    Probability range: PASSED")
            print("    Monotonicity: PASSED")

        exported = (
            exported[output_columns]
            .sort_values(KEYS)
            .reset_index(drop=True)
        )

        assert len(exported) == expected_count

        assert len(exported.columns) == 9

        assert not exported.isna().any().any()

        assert not exported.duplicated(KEYS).any()

        partition_frames[split] = exported

        print(f"  Studies validated: {len(exported)}")

    # Verify probability-calibration exports against diagnostics.
    diagnostic_predictions = pd.read_csv(
        DIAGNOSTIC_PREDICTIONS_FILE,
        dtype={key: str for key in KEYS},
        keep_default_na=False
    )

    assert diagnostic_predictions["split"].eq(
        "prob_cal"
    ).all()

    assert len(diagnostic_predictions) == (
        parameters["total_fitting_records"]
    )

    assert not diagnostic_predictions.duplicated(
        KEYS + ["finding"]
    ).any()

    verified_diagnostic_records = 0

    for finding in findings:

        diagnostic_subset = diagnostic_predictions.loc[
            diagnostic_predictions["finding"].eq(finding),
            KEYS + [
                "raw_logit",
                "uncalibrated_probability",
                "calibrated_probability"
            ]
        ]

        exported_subset = partition_frames["prob_cal"][
            KEYS + [
                FINDING_LOGITS[finding],
                f"uncalibrated_prob_{finding}",
                f"calibrated_prob_{finding}"
            ]
        ]

        comparison = diagnostic_subset.merge(
            exported_subset,
            on=KEYS,
            how="left",
            validate="one_to_one"
        )

        assert len(comparison) == (
            calibrators[finding]["fitting_records"]
        )

        assert not comparison.isna().any().any()

        for original_column, exported_column in [
            ("raw_logit", FINDING_LOGITS[finding]),
            (
                "uncalibrated_probability",
                f"uncalibrated_prob_{finding}"
            ),
            (
                "calibrated_probability",
                f"calibrated_prob_{finding}"
            )
        ]:

            assert np.allclose(
                comparison[original_column],
                comparison[exported_column],
                atol=TOLERANCE,
                rtol=0
            ), f"Diagnostic reproduction failed: {finding}"

        verified_diagnostic_records += len(comparison)

    assert verified_diagnostic_records == (
        parameters["total_fitting_records"]
    )

    print("\nCalibration diagnostic reproduction: PASSED")
    print(
        "Diagnostic observations verified:",
        verified_diagnostic_records
    )

    # Validate cross-partition coverage.
    combined = pd.concat(
        partition_frames.values(),
        ignore_index=True
    )

    assert len(combined) == sum(
        EXPECTED_COUNTS.values()
    )

    assert combined["study_id"].is_unique

    assert combined["image_id"].is_unique

    assert not combined.isna().any().any()

    assert set(combined["split"]) == set(
        EXPECTED_COUNTS
    )

    assert not combined.duplicated(KEYS).any()

    print("Cross-partition consistency: PASSED")

    # Summarize calibrated probability distributions.
    summary = pd.DataFrame(summary_records)

    assert len(summary) == (
        len(EXPECTED_COUNTS) * len(findings)
    )

    print("\nCALIBRATED PROBABILITY SUMMARY")

    print(
        summary[[
            "split",
            "finding",
            "studies",
            "mean_uncalibrated_probability",
            "mean_calibrated_probability",
            "min_calibrated_probability",
            "max_calibrated_probability"
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    # Prepare deterministic probability outputs.
    output_contents = {
        f"{split}.csv": records.to_csv(
            index=False,
            lineterminator="\n"
        ).encode("utf-8")
        for split, records in partition_frames.items()
    }

    output_contents[
        "calibrated_probability_summary.csv"
    ] = summary.to_csv(
        index=False,
        lineterminator="\n"
    ).encode("utf-8")

    output_hashes = {
        filename: hashlib.sha256(content).hexdigest()
        for filename, content in output_contents.items()
    }

    # Document the probability transformation and provenance.
    export_config = {
        "calibration_method":
            parameters["calibration_method"],

        "calibration_split": "prob_cal",

        "exported_partitions": list(EXPECTED_COUNTS),

        "partition_counts": EXPECTED_COUNTS,

        "primary_findings": primary_findings,

        "exploratory_findings": exploratory_findings,

        "finding_logit_mapping": FINDING_LOGITS,

        "probability_formula":
            parameters["probability_formula"],

        "uncalibrated_probability_formula":
            "expit(raw_logit)",

        "probability_source":
            "final_full_prob_cal_fitted_calibrators",

        "prob_cal_probabilities_are_in_sample": True,

        "out_of_fold_probabilities_used_for_export": False,

        "all_reference_states_included_in_export": True,

        "reference_labels_used_during_export": False,

        "total_studies": len(combined),

        "total_calibrated_finding_probabilities":
            len(combined) * len(findings),

        "diagnostic_records_verified":
            verified_diagnostic_records,

        "output_columns": list(combined.columns),

        "calibrator_parameters_sha256":
            parameters_hash,

        "frozen_split_assignments_sha256":
            EXPECTED_ASSIGNMENTS_HASH,

        "input_sha256": input_hashes,

        "output_sha256": output_hashes,

        "script_sha256": sha256_file(Path(__file__)),

        "software": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__
        },

        "independent_clinical_ground_truth": False,

        "missing_probability_scores": 0,

        "duplicate_studies": 0,

        "duplicate_images": 0,

        "final_calibrators_modified": False,

        "calibrators_refitted": False,

        "additional_model_inference_performed": False,

        "probability_export_performed": True,

        "disagreement_scoring_performed": False,

        "final_evaluation_performed": False,

        "test_accessed": False,

        "validation_passed": True
    }

    output_contents[
        "probability_export_config.json"
    ] = json.dumps(
        export_config,
        indent=4,
        allow_nan=False
    ).encode("utf-8")

    # Confirm original inputs remain unchanged.
    for relative_path, fingerprint in input_hashes.items():

        assert sha256_file(
            ROOT / relative_path
        ) == fingerprint, relative_path

    for metadata in [
        target_config,
        parameters,
        diagnostics
    ]:

        for relative_path, fingerprint in (
            metadata["input_sha256"].items()
        ):

            assert sha256_file(
                ROOT / relative_path
            ) == fingerprint, relative_path

    print("\nOriginal input preservation: PASSED")
    print("Final calibrators: PRESERVED")

    # Protect existing probability artifacts.
    for filename, content in output_contents.items():

        path = OUTPUT_DIR / filename

        if path.exists() and path.read_bytes() != content:

            raise FileExistsError(
                f"Existing probability artifact differs: {path}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save only missing artifacts.
    for filename, content in output_contents.items():

        path = OUTPUT_DIR / filename

        if path.exists():

            print(f"Existing output verified: {filename}")

        else:

            temporary = path.with_suffix(
                path.suffix + ".tmp"
            )

            temporary.write_bytes(content)

            temporary.replace(path)

            print(f"Output saved: {filename}")

    # Verify saved probability tables.
    for split, original in partition_frames.items():

        saved = pd.read_csv(
            OUTPUT_DIR / f"{split}.csv",
            dtype={key: str for key in KEYS},
            keep_default_na=False
        )

        pd.testing.assert_frame_equal(
            saved,
            original,
            check_dtype=False,
            check_exact=False,
            atol=TOLERANCE,
            rtol=0
        )

    # Verify every saved output fingerprint.
    for filename, fingerprint in output_hashes.items():

        assert sha256_file(
            OUTPUT_DIR / filename
        ) == fingerprint, filename

    saved_config = json.loads(
        (
            OUTPUT_DIR / "probability_export_config.json"
        ).read_text(encoding="utf-8")
    )

    assert saved_config == export_config

    print("\nVALIDATION SUMMARY")
    print("Partitions exported:", len(partition_frames))
    print("Studies exported:", len(combined))
    print("Findings per study:", len(findings))

    print(
        "Calibrated finding probabilities:",
        len(combined) * len(findings)
    )

    print("Primary findings:", primary_findings)
    print("Exploratory findings:", exploratory_findings)
    print("Output columns:", len(combined.columns))
    print("Probability range validation: PASSED")
    print("Diagnostic reproduction: PASSED")
    print("Cross-partition consistency: PASSED")
    print("Missing probability scores: 0")
    print("Duplicate studies: 0")
    print("Duplicate images: 0")
    print("Output fingerprints: VERIFIED")
    print("Final calibrators: PRESERVED")
    print("Probability export: COMPLETED")
    print("Calibrator refitting: NOT PERFORMED")
    print("Disagreement scoring: NOT PERFORMED")
    print("Additional model inference: NOT PERFORMED")
    print("Final evaluation: NOT PERFORMED")
    print("Test partition: NOT ACCESSED")
    print("Results saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()