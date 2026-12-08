from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

SPLIT_FILE = ROOT / "data" / "splits" / "prob_cal.csv"

REFERENCE_FILE = (
    ROOT / "outputs" / "chexbert"
    / "reference" / "prob_cal.csv"
)

LOGITS_FILE = (
    ROOT / "outputs" / "verifier"
    / "raw_logits" / "prob_cal.csv"
)

SELECTION_FILE = (
    ROOT / "outputs" / "chexbert"
    / "validation" / "finding_selection.json"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "verifier" / "calibration"
)

TARGETS_FILE = OUTPUT_DIR / "calibration_targets.csv"

CONFIG_FILE = OUTPUT_DIR / "calibration_target_config.json"

EXPECTED_STUDIES = 367

MIN_PRIMARY_CLASS_SUPPORT = 30

KEYS = ["study_id", "image_id"]

FINDING_LOGITS = {
    "cardiomegaly": "logit_cardiomegaly",
    "pleural_effusion": "logit_effusion"
}

VALID_STATES = [
    "not_mentioned",
    "positive",
    "negative",
    "uncertain"
]

TARGET_MAPPING = {
    "positive": 1,
    "negative": 0
}

OUTPUT_COLUMNS = [
    "study_id",
    "image_id",
    "split",
    "finding",
    "reference_state",
    "target",
    "raw_logit",
    "calibration_usage"
]


def main():

    print("PROBABILITY CALIBRATION TARGET PREPARATION")
    print("Partition: prob_cal")
    print("Expected studies:", EXPECTED_STUDIES)

    # Verify required input files.
    input_files = [
        SPLIT_FILE,
        REFERENCE_FILE,
        LOGITS_FILE,
        SELECTION_FILE
    ]

    for path in input_files:

        if not path.is_file():
            raise FileNotFoundError(
                f"Required input missing: {path}"
            )

    input_hashes = {
        path.relative_to(ROOT).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()
        for path in input_files
    }

    print("Required input files: AVAILABLE")

    # Verify the existing finding selection policy.
    selection = json.loads(
        SELECTION_FILE.read_text(encoding="utf-8")
    )

    assert selection["selection_split"] == "train"

    assert selection["calibration_candidate_findings"] == (
        list(FINDING_LOGITS)
    )

    assert set(selection["calibration_eligible_states"]) == {
        "positive",
        "negative"
    }

    assert set(selection["calibration_excluded_states"]) == {
        "uncertain",
        "not_mentioned"
    }

    assert selection["test_accessed"] is False

    print("Finding selection: VERIFIED")

    # Load existing probability-calibration datasets.
    studies = pd.read_csv(
        SPLIT_FILE,
        dtype={key: str for key in KEYS},
        keep_default_na=False
    )

    reference = pd.read_csv(
        REFERENCE_FILE,
        dtype={key: str for key in KEYS},
        keep_default_na=False
    )

    logits = pd.read_csv(
        LOGITS_FILE,
        dtype={key: str for key in KEYS},
        keep_default_na=False,
        float_precision="round_trip"
    )

    # Validate required columns.
    findings = list(FINDING_LOGITS)

    logit_columns = list(FINDING_LOGITS.values())

    for name, records, required_columns in [
        ("Frozen partition", studies, KEYS),
        ("Reference labels", reference, KEYS + findings),
        ("Raw logits", logits, KEYS + logit_columns)
    ]:

        missing_columns = (
            set(required_columns) - set(records.columns)
        )

        assert not missing_columns, (
            f"{name}: missing columns {missing_columns}"
        )

    print("Required columns: VERIFIED")

    # Validate study and image alignment.
    expected_keys = set(
        studies[KEYS].itertuples(
            index=False,
            name=None
        )
    )

    for name, records in [
        ("Frozen partition", studies),
        ("Reference labels", reference),
        ("Raw logits", logits)
    ]:

        assert len(records) == EXPECTED_STUDIES, (
            f"Incorrect study count: {name}"
        )

        assert records["study_id"].is_unique, name

        assert records["image_id"].is_unique, name

        assert not records.duplicated(KEYS).any(), name

        assert records[KEYS].ne("").all().all(), name

        assert not records[KEYS].isna().any().any(), name

        current_keys = set(
            records[KEYS].itertuples(
                index=False,
                name=None
            )
        )

        assert current_keys == expected_keys, (
            f"Study/image alignment failed: {name}"
        )

        if "split" in records.columns:

            assert records["split"].eq(
                "prob_cal"
            ).all(), name

    print("Study and image alignment: PASSED")

    # Validate descriptive CheXbert reference states.
    for finding in findings:

        invalid_states = reference.loc[
            ~reference[finding].isin(VALID_STATES),
            KEYS + [finding]
        ]

        if not invalid_states.empty:

            print(invalid_states.to_string(index=False))

            raise ValueError(
                f"Invalid reference states: {finding}"
            )

    print("Reference label validation: PASSED")

    # Validate raw image logits.
    for column in logit_columns:

        logits[column] = pd.to_numeric(
            logits[column],
            errors="raise"
        )

        assert np.isfinite(
            logits[column].to_numpy(dtype=float)
        ).all(), f"Invalid logits: {column}"

    print("Raw logit validation: PASSED")

    # Align reference states with corresponding logits.
    aligned = reference[
        KEYS + findings
    ].merge(
        logits[KEYS + logit_columns],
        on=KEYS,
        how="inner",
        validate="one_to_one"
    )

    assert len(aligned) == EXPECTED_STUDIES

    assert not aligned.isna().any().any()

    print("Reference-logit alignment: PASSED")

    target_frames = []

    support_records = []

    primary_findings = []

    exploratory_findings = []

    excluded_findings = []

    # Evaluate finding-specific calibration class support.
    for finding, logit_column in FINDING_LOGITS.items():

        counts = (
            aligned[finding]
            .value_counts()
            .reindex(VALID_STATES, fill_value=0)
        )

        positive = int(counts["positive"])

        negative = int(counts["negative"])

        uncertain = int(counts["uncertain"])

        not_mentioned = int(counts["not_mentioned"])

        eligible = positive + negative

        excluded = uncertain + not_mentioned

        assert eligible + excluded == EXPECTED_STUDIES

        # Determine primary or exploratory eligibility.
        if min(positive, negative) >= MIN_PRIMARY_CLASS_SUPPORT:

            usage = "primary"

            primary_findings.append(finding)

        elif positive > 0 and negative > 0:

            usage = "exploratory"

            exploratory_findings.append(finding)

        else:

            usage = "excluded"

            excluded_findings.append(finding)

        support_records.append({
            "finding": finding,
            "logit_column": logit_column,
            "positive": positive,
            "negative": negative,
            "uncertain": uncertain,
            "not_mentioned": not_mentioned,
            "eligible_records": eligible,
            "excluded_records": excluded,
            "positive_prevalence": (
                positive / eligible if eligible else None
            ),
            "calibration_usage": usage
        })

        if usage == "excluded":
            continue

        # Retain only explicit positive and negative labels.
        targets = aligned.loc[
            aligned[finding].isin(TARGET_MAPPING),
            KEYS + [finding, logit_column]
        ].copy()

        targets = targets.rename(columns={
            finding: "reference_state",
            logit_column: "raw_logit"
        })

        targets["split"] = "prob_cal"

        targets["finding"] = finding

        targets["target"] = (
            targets["reference_state"]
            .map(TARGET_MAPPING)
            .astype(int)
        )

        targets["calibration_usage"] = usage

        targets = targets[OUTPUT_COLUMNS]

        # Validate finding-specific binary targets.
        assert len(targets) == eligible

        assert targets["target"].eq(1).sum() == positive

        assert targets["target"].eq(0).sum() == negative

        assert targets["reference_state"].isin(
            TARGET_MAPPING
        ).all()

        assert targets["target"].isin([0, 1]).all()

        target_frames.append(targets)

    if not primary_findings:

        raise RuntimeError(
            "No finding satisfies primary calibration "
            "class support requirements."
        )

    # Consolidate all eligible study-finding observations.
    calibration_targets = pd.concat(
        target_frames,
        ignore_index=True
    )

    calibration_targets = (
        calibration_targets
        .sort_values(["finding", "study_id", "image_id"])
        .reset_index(drop=True)
    )

    assert list(calibration_targets.columns) == OUTPUT_COLUMNS

    assert not calibration_targets.isna().any().any()

    assert not calibration_targets.duplicated(
        KEYS + ["finding"]
    ).any()

    assert calibration_targets["split"].eq("prob_cal").all()

    assert calibration_targets["target"].isin([0, 1]).all()

    assert calibration_targets["reference_state"].isin(
        TARGET_MAPPING
    ).all()

    assert np.isfinite(
        calibration_targets["raw_logit"].to_numpy(dtype=float)
    ).all()

    expected_targets = (
        calibration_targets["reference_state"]
        .map(TARGET_MAPPING)
    )

    assert calibration_targets["target"].eq(
        expected_targets
    ).all()

    # Verify final study-finding record counts.
    expected_records = sum(
        record["eligible_records"]
        for record in support_records
        if record["calibration_usage"] != "excluded"
    )

    assert len(calibration_targets) == expected_records

    primary_records = int(
        calibration_targets["calibration_usage"]
        .eq("primary")
        .sum()
    )

    exploratory_records = int(
        calibration_targets["calibration_usage"]
        .eq("exploratory")
        .sum()
    )

    assert primary_records + exploratory_records == (
        len(calibration_targets)
    )

    support = pd.DataFrame(support_records)

    print("\nCALIBRATION CLASS SUPPORT")

    print(
        support.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nBinary target validation: PASSED")
    print("Missing values: 0")
    print("Duplicate study-finding records: 0")

    # Prepare deterministic CSV output.
    targets_bytes = calibration_targets.to_csv(
        index=False,
        lineterminator="\n"
    ).encode("utf-8")

    targets_hash = hashlib.sha256(
        targets_bytes
    ).hexdigest()

    # Record calibration eligibility and provenance.
    config = {
        "calibration_split": "prob_cal",

        "total_studies": EXPECTED_STUDIES,

        "candidate_findings": findings,

        "primary_findings": primary_findings,

        "exploratory_findings": exploratory_findings,

        "excluded_findings": excluded_findings,

        "minimum_primary_class_support":
            MIN_PRIMARY_CLASS_SUPPORT,

        "support_rule_established_after_count_inspection":
            True,

        "target_mapping": TARGET_MAPPING,

        "excluded_reference_states": [
            "not_mentioned",
            "uncertain"
        ],

        "finding_logit_mapping": FINDING_LOGITS,

        "finding_support": support_records,

        "total_calibration_records":
            len(calibration_targets),

        "primary_calibration_records":
            primary_records,

        "exploratory_calibration_records":
            exploratory_records,

        "unique_eligible_studies": int(
            calibration_targets["study_id"].nunique()
        ),

        "reference_label_source":
            "CheXbert reference report labels",

        "independent_clinical_ground_truth": False,

        "input_sha256": input_hashes,

        "output_sha256": {
            TARGETS_FILE.name: targets_hash
        },

        "reference_labels_modified": False,

        "finding_selection_modified": False,

        "raw_logits_modified": False,

        "probability_calibration_performed": False,

        "final_evaluation_performed": False,

        "test_accessed": False,

        "validation_passed": True
    }

    config_bytes = json.dumps(
        config,
        indent=4,
        allow_nan=False
    ).encode("utf-8")

    # Verify source files remain unchanged.
    for relative_path, fingerprint in input_hashes.items():

        current_hash = hashlib.sha256(
            (ROOT / relative_path).read_bytes()
        ).hexdigest()

        assert current_hash == fingerprint, (
            f"Input file changed: {relative_path}"
        )

    print("Original input preservation: PASSED")

    # Prevent overwriting inconsistent existing outputs.
    outputs = [
        (TARGETS_FILE, targets_bytes),
        (CONFIG_FILE, config_bytes)
    ]

    for path, content in outputs:

        if path.exists() and path.read_bytes() != content:

            raise FileExistsError(
                f"Existing output differs: {path}. "
                "Review the existing artifact before replacing it."
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save only missing outputs.
    for path, content in outputs:

        if path.exists():

            print(f"Existing output verified: {path.name}")

        else:

            path.write_bytes(content)

            print(f"Output saved: {path.name}")

    # Verify saved calibration targets.
    saved_targets = pd.read_csv(
        TARGETS_FILE,
        dtype={key: str for key in KEYS},
        keep_default_na=False,
        float_precision="round_trip"
    )

    pd.testing.assert_frame_equal(
        saved_targets,
        calibration_targets,
        check_dtype=False,
        check_exact=False,
        atol=1e-12,
        rtol=0
    )

    saved_config = json.loads(
        CONFIG_FILE.read_text(encoding="utf-8")
    )

    assert saved_config == config

    assert hashlib.sha256(
        TARGETS_FILE.read_bytes()
    ).hexdigest() == targets_hash

    print("Saved output validation: PASSED")
    print("Output fingerprint: VERIFIED")

    print("\nCALIBRATION TARGET SUMMARY")

    print("Partition: prob_cal")
    print("Source studies:", EXPECTED_STUDIES)
    print("Primary findings:", primary_findings)
    print("Exploratory findings:", exploratory_findings)
    print("Excluded candidate findings:", excluded_findings)
    print("Primary calibration records:", primary_records)
    print("Exploratory calibration records:", exploratory_records)
    print("Total calibration records:", len(calibration_targets))

    print(
        "Unique eligible studies:",
        calibration_targets["study_id"].nunique()
    )

    print("Missing values: 0")
    print("Duplicate study-finding records: 0")
    print("Target preparation: COMPLETED")
    print("Probability calibration: NOT PERFORMED")
    print("Additional model inference: NOT PERFORMED")
    print("Final evaluation: NOT PERFORMED")
    print("Test partition: NOT ACCESSED")
    print("Results saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()