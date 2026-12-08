from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parent.parent

VERIFIER_DIR = ROOT / "outputs" / "verifier"

CALIBRATION_DIR = VERIFIER_DIR / "calibration"

DIAGNOSTICS_DIR = CALIBRATION_DIR / "diagnostics"

PROBABILITY_DIR = (
    VERIFIER_DIR / "calibrated_probabilities"
)

DISAGREEMENT_DIR = VERIFIER_DIR / "disagreement"

SENSITIVITY_DIR = DISAGREEMENT_DIR / "sensitivity"

UNCERTAINTY_FREEZE_FILE = (
    ROOT / "outputs" / "uncertainty"
    / "methodology_freeze.json"
)

OUTPUT_FILE = (
    VERIFIER_DIR / "verifier_methodology_freeze.json"
)

EXPECTED_UNCERTAINTY_HASH = (
    "7ab23ff1e7f56ef80a143d908224e8b7"
    "a3f347deb26b2cc6dfef2ebe446e8b19"
)

EXPECTED_ASSIGNMENTS_HASH = (
    "c586bfa9493dbca7a366bce17ad903ccb"
    "ca99c0708878ad240ce41948eee14a9"
)

EXPECTED_PARAMETERS_HASH = (
    "81b1a092c5608449a7bc65b5c9d005df70"
    "ca30b68a8448dc0e72208ec77d5601"
)

EXPECTED_COUNTS = {
    "train": 2018,
    "dev": 367,
    "prob_cal": 367,
    "risk_cal": 367
}

PRIMARY_FINDINGS = ["cardiomegaly"]

EXPLORATORY_FINDINGS = ["pleural_effusion"]

DISAGREEMENT_RULE = {
    "positive": "1 - probability",
    "negative": "probability",
    "not_mentioned": "probability",
    "uncertain": "excluded"
}

TARGET_MAPPING = {
    "positive": 1,
    "negative": 0
}


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify_file(path, fingerprints, expected=None):

    """Verify and register an existing artifact."""

    if not path.is_file():

        raise FileNotFoundError(
            f"Required artifact missing: {path}"
        )

    relative_path = path.relative_to(ROOT).as_posix()

    fingerprint = sha256_file(path)

    if expected is not None:

        assert fingerprint == expected, (
            f"Fingerprint mismatch: {relative_path}"
        )

    if relative_path in fingerprints:

        assert fingerprints[relative_path] == fingerprint, (
            f"Artifact changed during validation: {relative_path}"
        )

    fingerprints[relative_path] = fingerprint

    return fingerprint


def main():

    print("VERIFIER METHODOLOGY FREEZE")
    print("Methodology version: 1.0")

    fingerprints = {}

    # Verify the existing uncertainty methodology.
    verify_file(
        UNCERTAINTY_FREEZE_FILE,
        fingerprints,
        EXPECTED_UNCERTAINTY_HASH
    )

    uncertainty_freeze = json.loads(
        UNCERTAINTY_FREEZE_FILE.read_text(
            encoding="utf-8"
        )
    )

    uncertainty_hashes = uncertainty_freeze["file_sha256"]

    assert len(uncertainty_hashes) == 50

    for relative_path, fingerprint in (
        uncertainty_hashes.items()
    ):

        verify_file(
            ROOT / relative_path,
            fingerprints,
            fingerprint
        )

    print(
        "Frozen uncertainty artifacts verified:",
        len(uncertainty_hashes)
    )

    print("Uncertainty methodology: PRESERVED")

    # Verify frozen dataset assignments.
    assignments_file = (
        ROOT / "data" / "splits"
        / "split_assignments.csv"
    )

    verify_file(
        assignments_file,
        fingerprints,
        EXPECTED_ASSIGNMENTS_HASH
    )

    print("Frozen split assignments: VERIFIED")

    # Identify completed calibration and disagreement stages.
    stages = {
        "calibration_targets": {
            "config": (
                CALIBRATION_DIR
                / "calibration_target_config.json"
            ),
            "script": (
                ROOT / "src"
                / "18.prepare_calibration_labels.py"
            )
        },

        "calibrator_fitting": {
            "config": (
                CALIBRATION_DIR
                / "calibrator_parameters.json"
            ),
            "script": (
                ROOT / "src"
                / "40.fit_probability_calibrators.py"
            )
        },

        "calibration_diagnostics": {
            "config": (
                DIAGNOSTICS_DIR
                / "calibration_diagnostics_config.json"
            ),
            "script": (
                ROOT / "src"
                / "41.evaluate_probability_calibration.py"
            )
        },

        "probability_export": {
            "config": (
                PROBABILITY_DIR
                / "probability_export_config.json"
            ),
            "script": (
                ROOT / "src"
                / "42.export_calibrated_probabilities.py"
            )
        },

        "disagreement_scoring": {
            "config": (
                DISAGREEMENT_DIR
                / "disagreement_config.json"
            ),
            "script": (
                ROOT / "src"
                / "43.compute_image_report_disagreement.py"
            )
        },

        "disagreement_sensitivity": {
            "config": (
                SENSITIVITY_DIR
                / "disagreement_sensitivity_config.json"
            ),
            "script": (
                ROOT / "src"
                / "44.analyze_disagreement_sensitivity.py"
            )
        }
    }

    metadata = {}

    stage_records = {}

    # Verify configuration, input and output fingerprints.
    for stage, paths in stages.items():

        config_path = paths["config"]

        script_path = paths["script"]

        config_hash = verify_file(
            config_path,
            fingerprints
        )

        config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        assert config["validation_passed"] is True

        assert config["test_accessed"] is False

        assert config[
            "final_evaluation_performed"
        ] is False

        # Script 18 did not record its execution fingerprint.
        expected_script_hash = config.get(
            "script_sha256"
        )

        script_hash = verify_file(
            script_path,
            fingerprints,
            expected_script_hash
        )

        for relative_path, fingerprint in (
            config.get("input_sha256", {}).items()
        ):

            verify_file(
                ROOT / relative_path,
                fingerprints,
                fingerprint
            )

        for filename, fingerprint in (
            config.get("output_sha256", {}).items()
        ):

            verify_file(
                config_path.parent / filename,
                fingerprints,
                fingerprint
            )

        metadata[stage] = config

        stage_records[stage] = {
            "configuration_file":
                config_path.relative_to(ROOT).as_posix(),

            "configuration_sha256":
                config_hash,

            "implementation_file":
                script_path.relative_to(ROOT).as_posix(),

            "implementation_sha256":
                script_hash,

            "implementation_fingerprint_source": (
                "execution_metadata"
                if expected_script_hash is not None
                else "recorded_at_freeze"
            ),

            "verified_input_records": len(
                config.get("input_sha256", {})
            ),

            "verified_output_records": len(
                config.get("output_sha256", {})
            ),

            "validation_passed": True
        }

        print(f"{stage}: VERIFIED")

    # Retrieve validated stage metadata.
    targets = metadata["calibration_targets"]

    parameters = metadata["calibrator_fitting"]

    diagnostics = metadata["calibration_diagnostics"]

    export = metadata["probability_export"]

    disagreement = metadata["disagreement_scoring"]

    sensitivity = metadata["disagreement_sensitivity"]

    # Verify the saved fitted calibrator artifact.
    parameters_hash = sha256_file(
        stages["calibrator_fitting"]["config"]
    )

    assert parameters_hash == EXPECTED_PARAMETERS_HASH

    assert parameters_hash == (
        diagnostics["calibrator_parameters_sha256"]
    )

    assert parameters_hash == (
        export["calibrator_parameters_sha256"]
    )

    assert parameters_hash == (
        disagreement["calibrator_parameters_sha256"]
    )

    print("Final calibrator fingerprints: VERIFIED")

    # Verify calibration fitting restrictions.
    assert targets["calibration_split"] == "prob_cal"

    assert parameters["calibration_split"] == "prob_cal"

    assert diagnostics["diagnostic_split"] == "prob_cal"

    assert export["calibration_split"] == "prob_cal"

    assert disagreement["calibration_split"] == "prob_cal"

    assert targets["target_mapping"] == TARGET_MAPPING

    assert parameters["target_mapping"] == TARGET_MAPPING

    assert set(targets["excluded_reference_states"]) == {
        "uncertain",
        "not_mentioned"
    }

    assert targets["minimum_primary_class_support"] == 30

    assert targets["total_studies"] == 367

    assert targets["total_calibration_records"] == 550

    assert targets["primary_calibration_records"] == 287

    assert targets["exploratory_calibration_records"] == 263

    assert targets["unique_eligible_studies"] == 343

    assert parameters["total_fitting_records"] == 550

    assert parameters["unique_fitting_studies"] == 343

    assert parameters[
        "probability_calibration_performed"
    ] is True

    assert parameters[
        "hyperparameter_tuning_performed"
    ] is False

    assert diagnostics[
        "hyperparameter_tuning_performed"
    ] is False

    assert diagnostics[
        "final_calibrators_modified"
    ] is False

    print("Calibration partition restrictions: PASSED")
    print("Calibration class support: VERIFIED")

    # Verify finding eligibility and calibrator settings.
    for config in [
        targets,
        parameters,
        diagnostics,
        export
    ]:

        assert config["primary_findings"] == (
            PRIMARY_FINDINGS
        )

        assert config["exploratory_findings"] == (
            EXPLORATORY_FINDINGS
        )

    assert parameters["calibration_method"] == (
        "l2_regularized_platt_scaling"
    )

    estimator = parameters["estimator"]

    assert estimator["name"] == "LogisticRegression"
    assert estimator["penalty"] == "l2"
    assert estimator["solver"] == "lbfgs"
    assert estimator["C"] == 1.0
    assert estimator["class_weight"] is None
    assert estimator["fit_intercept"] is True

    calibrators = parameters["calibrators"]

    assert set(calibrators) == set(
        PRIMARY_FINDINGS + EXPLORATORY_FINDINGS
    )

    for finding, calibrator in calibrators.items():

        assert calibrator["converged"] is True

        assert calibrator["ranking_preserved"] is True

        assert calibrator["coefficient"] > 0

        assert calibrator["positive_class"] == 1

        print(f"  {finding}: PARAMETERS VERIFIED")

    print("Calibration methodology: VERIFIED")

    # Verify internal calibration diagnostics.
    assert diagnostics[
        "calibration_diagnostics_performed"
    ] is True

    assert diagnostics["cross_validation"]["n_splits"] == 5

    assert diagnostics[
        "cross_validation"
    ]["random_state"] == 42

    assert diagnostics[
        "reliability"
    ]["number_of_bins"] == 5

    assert diagnostics["total_records"] == 550

    assert diagnostics["unique_studies"] == 343

    assert len(diagnostics["comparison"]) == 2

    for record in diagnostics["comparison"]:

        assert record["oof_brier_improvement"] > 0

        assert record["oof_log_loss_improvement"] > 0

        assert record["oof_brier"] < (
            record["oof_prevalence_brier"]
        )

    print("Calibration diagnostic results: VERIFIED")

    # Verify probability export coverage.
    assert export[
        "probability_export_performed"
    ] is True

    assert export["partition_counts"] == EXPECTED_COUNTS

    assert export["total_studies"] == 3119

    assert export[
        "total_calibrated_finding_probabilities"
    ] == 6238

    assert export["diagnostic_records_verified"] == 550

    assert export["missing_probability_scores"] == 0

    assert export["duplicate_studies"] == 0

    assert export["duplicate_images"] == 0

    assert export["prob_cal_probabilities_are_in_sample"]

    assert export[
        "out_of_fold_probabilities_used_for_export"
    ] is False

    assert export["calibrators_refitted"] is False

    print("Calibrated probability coverage: PASSED")

    # Verify disagreement scoring methodology.
    assert disagreement[
        "disagreement_scoring_performed"
    ] is True

    assert disagreement["partition_counts"] == (
        EXPECTED_COUNTS
    )

    assert disagreement["total_studies"] == 3119

    assert disagreement["primary_findings"] == (
        PRIMARY_FINDINGS
    )

    assert disagreement["exploratory_findings"] == (
        PRIMARY_FINDINGS + EXPLORATORY_FINDINGS
    )

    assert disagreement["primary_score"] == (
        "disagreement_score"
    )

    assert disagreement["finding_disagreement_rule"] == (
        DISAGREEMENT_RULE
    )

    assert disagreement["aggregation"] == "maximum"

    assert disagreement["no_eligible_findings_score"] == 0.0

    assert disagreement["no_eligible_findings_flag_retained"]

    assert disagreement["missing_study_level_scores"] == 0

    assert disagreement["primary_no_eligible_studies"] == 0

    assert disagreement[
        "exploratory_no_eligible_studies"
    ] == 0

    assert disagreement["methodology_sha256"] == (
        EXPECTED_UNCERTAINTY_HASH
    )

    assert disagreement[
        "probability_export_config_sha256"
    ] == sha256_file(
        stages["probability_export"]["config"]
    )

    print("Disagreement methodology: VERIFIED")

    # Verify development-only sensitivity analysis.
    assert sensitivity["analysis_split"] == "dev"

    assert sensitivity["studies"] == 367

    assert sensitivity["primary_variant"] == (
        "primary_calibrated"
    )

    assert sensitivity["primary_methodology_modified"] is False

    assert sensitivity["calibrators_modified"] is False

    assert sensitivity["reference_error_labels_used"] is False

    assert sensitivity["sensitivity_analysis_performed"]

    assert sensitivity["review_budget"] == 0.20

    assert sensitivity["review_count"] == 74

    assert len(sensitivity["variants"]) == 6

    assert sensitivity["ranking_comparisons"] == 5

    assert sensitivity["disagreement_config_sha256"] == (
        sha256_file(
            stages["disagreement_scoring"]["config"]
        )
    )

    print("Disagreement sensitivity policy: VERIFIED")

    # Record existing verifier implementation files.
    verifier_sources = [
        "src/13.test_preprocessing.py",
        "src/14.test_dataloader.py",
        "src/15.test_chexpert_model.py",
        "src/16.predict_chexpert.py",
        "src/17.validate_chexpert_logits.py",
        "src/18.prepare_calibration_labels.py",
        "src/dataset.py",
        "src/preprocessing.py"
    ]

    for relative_path in verifier_sources:

        verify_file(
            ROOT / relative_path,
            fingerprints
        )

    # Record the freeze implementation itself.
    verify_file(
        Path(__file__),
        fingerprints
    )

    # Prepare the final methodology manifest.
    freeze = {
        "methodology_version": "1.0",

        "status": "frozen",

        "scope":
            "image_verifier_calibration_and_disagreement",

        "uncertainty_methodology_sha256":
            EXPECTED_UNCERTAINTY_HASH,

        "frozen_split_assignments_sha256":
            EXPECTED_ASSIGNMENTS_HASH,

        "processed_partitions": list(EXPECTED_COUNTS),

        "partition_counts": EXPECTED_COUNTS,

        "total_studies": 3119,

        "calibration": {
            "fitting_split": "prob_cal",

            "method": parameters["calibration_method"],

            "estimator": estimator,

            "target_mapping": TARGET_MAPPING,

            "excluded_reference_states": [
                "uncertain",
                "not_mentioned"
            ],

            "primary_findings": PRIMARY_FINDINGS,

            "exploratory_findings":
                EXPLORATORY_FINDINGS,

            "finding_logit_mapping":
                targets["finding_logit_mapping"],

            "minimum_primary_class_support": 30,

            "support_rule_established_after_count_inspection":
                targets[
                    "support_rule_established_after_count_inspection"
                ],

            "finding_support":
                targets["finding_support"],

            "total_fitting_records": 550,

            "unique_fitting_studies": 343,

            "probability_formula":
                parameters["probability_formula"],

            "calibrators": calibrators,

            "calibrator_parameters_sha256":
                parameters_hash
        },

        "calibration_diagnostics": {
            "analysis_split": "prob_cal",

            "cross_validation":
                diagnostics["cross_validation"],

            "reliability":
                diagnostics["reliability"],

            "comparison":
                diagnostics["comparison"],

            "independent_external_validation": False
        },

        "probability_export": {
            "probability_source":
                export["probability_source"],

            "studies": 3119,

            "calibrated_finding_probabilities": 6238,

            "output_columns":
                export["output_columns"],

            "prob_cal_probabilities_are_in_sample": True,

            "out_of_fold_probabilities_used_for_export":
                False
        },

        "disagreement": {
            "report_label_source":
                disagreement["report_label_source"],

            "image_probability_source":
                disagreement["image_probability_source"],

            "primary_findings": PRIMARY_FINDINGS,

            "exploratory_findings":
                PRIMARY_FINDINGS + EXPLORATORY_FINDINGS,

            "primary_score": "disagreement_score",

            "exploratory_score":
                "exploratory_disagreement_score",

            "finding_disagreement_rule":
                DISAGREEMENT_RULE,

            "aggregation": "maximum",

            "no_eligible_findings_score": 0.0,

            "no_eligible_findings_flag_retained": True,

            "uncalibrated_scores_retained": True,

            "omission_policy_is_operational_proxy": True,

            "label_provenance":
                disagreement["label_provenance"],

            "output_columns":
                disagreement["output_columns"]
        },

        "sensitivity_analysis": {
            "analysis_split": "dev",

            "studies": 367,

            "variants": sensitivity["variants"],

            "primary_variant":
                sensitivity["primary_variant"],

            "review_budget": 0.20,

            "review_count": 74,

            "review_count_rounding":
                sensitivity["review_count_rounding"],

            "tie_breaking":
                sensitivity["tie_breaking"],

            "primary_methodology_modified": False
        },

        "software": {
            "calibrator_fitting":
                parameters["software"],

            "calibration_diagnostics":
                diagnostics["software"],

            "probability_export":
                export["software"],

            "sensitivity_analysis":
                sensitivity["software"]
        },

        "validated_stages": stage_records,

        "source_scripts_recorded_at_freeze":
            verifier_sources,

        "limitations": [
            "Reference labels are report-derived proxy targets, "
            "not independently verified clinical ground truth.",

            "Calibration excludes uncertain and unmentioned "
            "reference findings during fitting.",

            "Calibration validity on unmentioned or uncertain "
            "reference cases has not been independently established.",

            "Pleural effusion has only 11 positive calibration "
            "observations and remains exploratory.",

            "Out-of-fold diagnostics provide internal estimates, "
            "not independent external validation.",

            "Probability calibration does not improve the "
            "within-finding ranking of a monotonic transformation.",

            "Generated development greedy reports contain no "
            "CheXbert-positive mentions of either calibrated finding.",

            "Primary development disagreement reduces to "
            "calibrated cardiomegaly probability.",

            "Unmentioned findings are treated as potential "
            "omissions rather than confirmed report errors.",

            "Zero scores without eligible findings are "
            "fallback values, not confirmed agreement.",

            "Disagreement scores are not validated "
            "hallucination probabilities.",

            "Some earlier source fingerprints were recorded "
            "at freeze rather than during original execution.",

            "The exact original image verifier weight-file "
            "fingerprint is not established by this manifest.",

            "Final evaluation and test inference remain pending."
        ],

        "probability_calibration_completed": True,

        "calibration_diagnostics_completed": True,

        "probability_export_completed": True,

        "disagreement_scoring_completed": True,

        "sensitivity_analysis_completed": True,

        "hyperparameter_tuning_performed": False,

        "additional_model_inference_performed": False,

        "original_uncertainty_methodology_modified": False,

        "final_evaluation_performed": False,

        "test_accessed": False,

        "validation_passed": True,

        "file_sha256": dict(
            sorted(fingerprints.items())
        )
    }

    # Confirm all recorded artifacts remain unchanged.
    for relative_path, fingerprint in fingerprints.items():

        assert sha256_file(
            ROOT / relative_path
        ) == fingerprint, relative_path

    print("Final artifact integrity: PASSED")

    # Save the independent verifier methodology manifest.
    content = json.dumps(
        freeze,
        indent=4,
        allow_nan=False
    ).encode("utf-8")

    if OUTPUT_FILE.exists():

        if OUTPUT_FILE.read_bytes() != content:

            raise FileExistsError(
                "Existing verifier methodology freeze differs. "
                "Do not overwrite frozen methodology."
            )

        print("Existing verifier freeze: VERIFIED")

    else:

        temporary = OUTPUT_FILE.with_suffix(
            ".json.tmp"
        )

        temporary.write_bytes(content)

        temporary.replace(OUTPUT_FILE)

        print("Verifier methodology freeze: SAVED")

    saved_freeze = json.loads(
        OUTPUT_FILE.read_text(encoding="utf-8")
    )

    assert saved_freeze == freeze

    assert saved_freeze["status"] == "frozen"

    assert sha256_file(UNCERTAINTY_FREEZE_FILE) == (
        EXPECTED_UNCERTAINTY_HASH
    )

    print("\nVERIFIER METHODOLOGY FREEZE SUMMARY")

    print("Methodology version: 1.0")
    print("Methodology status: FROZEN")
    print("Validated stages:", len(stage_records))
    print("Processed partitions:", len(EXPECTED_COUNTS))
    print("Processed studies: 3119")
    print("Calibration fitting records: 550")
    print("Primary findings:", PRIMARY_FINDINGS)
    print("Exploratory findings:", EXPLORATORY_FINDINGS)
    print("Calibrated finding probabilities: 6238")
    print("Primary disagreement scores: 3119")
    print("Sensitivity variants: 6")
    print("Frozen artifact fingerprints:", len(fingerprints))
    print("Artifact integrity: PASSED")
    print("Original uncertainty freeze: PRESERVED")
    print("Probability calibration: COMPLETED")
    print("Disagreement scoring: COMPLETED")
    print("Sensitivity analysis: COMPLETED")
    print("Verifier methodology: FROZEN")
    print("Additional model inference: NOT PERFORMED")
    print("Final evaluation: NOT PERFORMED")
    print("Test partition: NOT ACCESSED")
    print("Freeze fingerprint:", sha256_file(OUTPUT_FILE))
    print("Results saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()