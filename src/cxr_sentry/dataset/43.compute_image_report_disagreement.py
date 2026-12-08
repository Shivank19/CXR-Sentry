from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from scipy.special import expit


ROOT = Path(__file__).resolve().parent.parent

VERIFIER_DIR = ROOT / "outputs" / "verifier"

PROBABILITY_DIR = (
    VERIFIER_DIR / "calibrated_probabilities"
)

CALIBRATION_DIR = VERIFIER_DIR / "calibration"

OUTPUT_DIR = VERIFIER_DIR / "disagreement"

UNCERTAINTY_DIR = ROOT / "outputs" / "uncertainty"

EXPORT_CONFIG_FILE = (
    PROBABILITY_DIR / "probability_export_config.json"
)

PARAMETERS_FILE = (
    CALIBRATION_DIR / "calibrator_parameters.json"
)

FREEZE_FILE = (
    UNCERTAINTY_DIR / "methodology_freeze.json"
)

EXPECTED_METHODOLOGY_HASH = (
    "7ab23ff1e7f56ef80a143d908224e8b7"
    "a3f347deb26b2cc6dfef2ebe446e8b19"
)

EXPECTED_COUNTS = {
    "train": 2018,
    "dev": 367,
    "prob_cal": 367,
    "risk_cal": 367
}

KEYS = ["study_id", "image_id"]

PRIMARY_FINDINGS = ["cardiomegaly"]

EXPLORATORY_FINDINGS = [
    "cardiomegaly",
    "pleural_effusion"
]

FINDING_LOGITS = {
    "cardiomegaly": "logit_cardiomegaly",
    "pleural_effusion": "logit_effusion"
}

STATE_MAPPING = {
    "0": "not_mentioned",
    "1": "positive",
    "2": "negative",
    "3": "uncertain",
    "not_mentioned": "not_mentioned",
    "positive": "positive",
    "negative": "negative",
    "uncertain": "uncertain"
}

ELIGIBLE_STATES = [
    "positive",
    "negative",
    "not_mentioned"
]

TOLERANCE = 1e-12


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finding_disagreement(probabilities, states):

    """Calculate disagreement and exclude uncertain states."""

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    states = np.asarray(states)

    assert len(probabilities) == len(states)

    assert np.isfinite(probabilities).all()

    assert np.all(
        (probabilities >= 0)
        & (probabilities <= 1)
    )

    assert np.isin(
        states,
        ELIGIBLE_STATES + ["uncertain"]
    ).all()

    scores = np.full(
        len(probabilities),
        np.nan,
        dtype=np.float64
    )

    positive = states == "positive"

    negative_or_omitted = np.isin(
        states,
        ["negative", "not_mentioned"]
    )

    scores[positive] = (
        1.0 - probabilities[positive]
    )

    scores[negative_or_omitted] = (
        probabilities[negative_or_omitted]
    )

    return scores


def main():

    print("IMAGE-REPORT DISAGREEMENT SCORING")

    print("Primary findings:", PRIMARY_FINDINGS)

    print(
        "Exploratory findings:",
        EXPLORATORY_FINDINGS
    )

    print("Aggregation: maximum")

    # Verify the disagreement formula.
    test_scores = finding_disagreement(
        [0.8, 0.8, 0.8, 0.8, 0.0, 1.0],
        [
            "positive",
            "negative",
            "not_mentioned",
            "uncertain",
            "positive",
            "negative"
        ]
    )

    np.testing.assert_allclose(
        test_scores,
        [0.2, 0.8, 0.8, np.nan, 1.0, 1.0],
        atol=TOLERANCE,
        rtol=0,
        equal_nan=True
    )

    print("Disagreement mathematical tests: PASSED")

    # Verify existing probability export metadata.
    export_config = json.loads(
        EXPORT_CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    parameters = json.loads(
        PARAMETERS_FILE.read_text(
            encoding="utf-8"
        )
    )

    assert export_config["validation_passed"] is True

    assert export_config[
        "probability_export_performed"
    ] is True

    assert export_config["test_accessed"] is False

    assert export_config[
        "final_evaluation_performed"
    ] is False

    assert export_config["calibration_split"] == "prob_cal"

    assert export_config["partition_counts"] == EXPECTED_COUNTS

    assert export_config["primary_findings"] == (
        PRIMARY_FINDINGS
    )

    assert export_config["exploratory_findings"] == [
        "pleural_effusion"
    ]

    assert export_config["finding_logit_mapping"] == (
        FINDING_LOGITS
    )

    assert export_config[
        "out_of_fold_probabilities_used_for_export"
    ] is False

    assert parameters["validation_passed"] is True

    assert parameters["test_accessed"] is False

    assert parameters["calibration_split"] == "prob_cal"

    assert sha256_file(PARAMETERS_FILE) == (
        export_config["calibrator_parameters_sha256"]
    )

    # Verify recorded probability export inputs.
    for relative_path, fingerprint in (
        export_config["input_sha256"].items()
    ):

        assert sha256_file(
            ROOT / relative_path
        ) == fingerprint, relative_path

    # Verify existing probability export outputs.
    for filename, fingerprint in (
        export_config["output_sha256"].items()
    ):

        assert sha256_file(
            PROBABILITY_DIR / filename
        ) == fingerprint, filename

    export_script = (
        ROOT / "src"
        / "42.export_calibrated_probabilities.py"
    )

    assert sha256_file(export_script) == (
        export_config["script_sha256"]
    )

    print("Probability export fingerprints: VERIFIED")

    print("Calibrator parameters: VERIFIED")

    # Verify frozen methodology metadata.
    assert sha256_file(FREEZE_FILE) == (
        EXPECTED_METHODOLOGY_HASH
    )

    freeze = json.loads(
        FREEZE_FILE.read_text(encoding="utf-8")
    )

    frozen_hashes = {
        name.replace("\\", "/"): fingerprint
        for name, fingerprint
        in freeze["file_sha256"].items()
    }

    print("Frozen methodology metadata: VERIFIED")

    # Record input fingerprints.
    input_hashes = {
        path.relative_to(ROOT).as_posix():
            sha256_file(path)
        for path in [
            EXPORT_CONFIG_FILE,
            PARAMETERS_FILE,
            FREEZE_FILE,
            export_script
        ]
    }

    partition_frames = {}

    summary_records = []

    label_provenance = {}

    # Process all non-test partitions.
    for split, expected_count in EXPECTED_COUNTS.items():

        print(f"\nProcessing {split}...")

        split_file = (
            ROOT / "data" / "splits" / f"{split}.csv"
        )

        probability_file = (
            PROBABILITY_DIR / f"{split}.csv"
        )

        greedy_file = (
            ROOT / "outputs" / "generator"
            / split / "greedy.csv"
        )

        labels_file = (
            ROOT / "outputs" / "chexbert"
            / "generated" / split / "greedy_labels.csv"
        )

        uncertainty_file = (
            UNCERTAINTY_DIR / split / "uncertainty_scores.csv"
        )

        validation_file = (
            UNCERTAINTY_DIR / split
            / "uncertainty_validation.json"
        )

        partition_inputs = [
            split_file,
            probability_file,
            greedy_file,
            labels_file,
            uncertainty_file,
            validation_file
        ]

        # Record and verify relevant source fingerprints.
        for path in partition_inputs:

            relative_path = path.relative_to(
                ROOT
            ).as_posix()

            fingerprint = sha256_file(path)

            input_hashes[relative_path] = fingerprint

            if relative_path in frozen_hashes:

                assert fingerprint == (
                    frozen_hashes[relative_path]
                ), relative_path

        validation = json.loads(
            validation_file.read_text(
                encoding="utf-8"
            )
        )

        assert validation["split"] == split

        assert validation["studies"] == expected_count

        assert validation["validation_passed"] is True

        assert validation["test_accessed"] is False

        assert validation["methodology_sha256"] == (
            EXPECTED_METHODOLOGY_HASH
        )

        for relative_path, fingerprint in (
            validation["input_sha256"].items()
        ):

            assert sha256_file(
                ROOT / relative_path
            ) == fingerprint, relative_path

        assert sha256_file(uncertainty_file) == (
            validation["output_sha256"][
                uncertainty_file.name
            ]
        )

        label_relative_path = labels_file.relative_to(
            ROOT
        ).as_posix()

        if label_relative_path in frozen_hashes:

            label_provenance[split] = "frozen_fingerprint"

        elif label_relative_path in validation["input_sha256"]:

            label_provenance[split] = (
                "partition_validation_fingerprint"
            )

        else:

            label_provenance[split] = (
                "current_fingerprint_and_alignment"
            )

        # Load existing partition artifacts.
        studies = pd.read_csv(
            split_file,
            dtype={key: str for key in KEYS},
            keep_default_na=False
        )

        probabilities = pd.read_csv(
            probability_file,
            dtype={key: str for key in KEYS},
            keep_default_na=False
        )

        greedy = pd.read_csv(
            greedy_file,
            dtype={key: str for key in KEYS},
            keep_default_na=False
        )

        labels = pd.read_csv(
            labels_file,
            dtype=str,
            keep_default_na=False
        )

        uncertainty = pd.read_csv(
            uncertainty_file,
            dtype={key: str for key in KEYS},
            keep_default_na=False
        )

        expected_keys = set(
            studies[KEYS].itertuples(
                index=False,
                name=None
            )
        )

        # Validate study and image coverage.
        for name, records in [
            ("Frozen partition", studies),
            ("Calibrated probabilities", probabilities),
            ("Greedy reports", greedy),
            ("Generated labels", labels),
            ("Uncertainty scores", uncertainty)
        ]:

            assert len(records) == expected_count, name

            assert records["study_id"].is_unique, name

            assert records["image_id"].is_unique, name

            assert records[KEYS].ne("").all().all(), name

            assert not records[KEYS].isna().any().any(), name

            assert not records.duplicated(KEYS).any(), name

            assert set(
                records[KEYS].itertuples(
                    index=False,
                    name=None
                )
            ) == expected_keys, name

            if "split" in records.columns:

                assert records["split"].eq(split).all(), name

        print("  Study and image alignment: PASSED")

        # Verify generated report text where available.
        report_text_verified = False

        for text_column in ["generated_text", "report_text"]:

            if text_column not in labels.columns:
                continue

            text_check = greedy[
                KEYS + ["generated_text"]
            ].merge(
                labels[KEYS + [text_column]].rename(
                    columns={text_column: "label_source_text"}
                ),
                on=KEYS,
                how="inner",
                validate="one_to_one"
            )

            assert text_check["generated_text"].eq(
                text_check["label_source_text"]
            ).all()

            report_text_verified = True

        if report_text_verified:

            print("  Generated report text: VERIFIED")

        else:

            print(
                "  Label provenance:",
                label_provenance[split]
            )

            assert label_provenance[split] != (
                "current_fingerprint_and_alignment"
            ), (
                "Generated label provenance could not "
                f"be independently verified: {split}"
            )

        # Normalize the stored CheXbert label encoding.
        for finding in EXPLORATORY_FINDINGS:

            assert finding in labels.columns, (
                f"Missing generated finding: {finding}"
            )

            states = (
                labels[finding]
                .str.strip()
                .str.lower()
                .map(STATE_MAPPING)
            )

            if states.isna().any():

                invalid = labels.loc[
                    states.isna(),
                    KEYS + [finding]
                ]

                print(invalid.to_string(index=False))

                raise ValueError(
                    f"Invalid CheXbert state: {finding}"
                )

            labels[finding] = states

        label_columns = {
            finding: f"report_state_{finding}"
            for finding in EXPLORATORY_FINDINGS
        }

        aligned = probabilities.merge(
            labels[
                KEYS + EXPLORATORY_FINDINGS
            ].rename(columns=label_columns),
            on=KEYS,
            how="inner",
            validate="one_to_one"
        )

        assert len(aligned) == expected_count

        print("  Generated finding states: VERIFIED")

        calibrated_score_columns = []

        raw_score_columns = []

        output_columns = KEYS + ["split"]

        # Compute finding-level disagreement.
        for finding in EXPLORATORY_FINDINGS:

            state_column = f"report_state_{finding}"

            calibrated_column = (
                f"calibrated_prob_{finding}"
            )

            raw_column = (
                f"uncalibrated_prob_{finding}"
            )

            score_column = (
                f"disagreement_{finding}"
            )

            raw_score_column = (
                f"uncalibrated_disagreement_{finding}"
            )

            eligible_column = (
                f"eligible_{finding}"
            )

            logit_column = FINDING_LOGITS[finding]

            calibrator = parameters["calibrators"][finding]

            z = aligned[logit_column].to_numpy(
                dtype=np.float64
            )

            calibrated = aligned[calibrated_column].to_numpy(
                dtype=np.float64
            )

            uncalibrated = aligned[raw_column].to_numpy(
                dtype=np.float64
            )

            # Reproduce the original probability transformations.
            assert np.allclose(
                calibrated,
                expit(
                    calibrator["coefficient"] * z
                    + calibrator["intercept"]
                ),
                atol=TOLERANCE,
                rtol=0
            )

            assert np.allclose(
                uncalibrated,
                expit(z),
                atol=TOLERANCE,
                rtol=0
            )

            states = aligned[state_column].to_numpy()

            eligible = np.isin(
                states,
                ELIGIBLE_STATES
            )

            aligned[eligible_column] = eligible

            aligned[score_column] = finding_disagreement(
                calibrated,
                states
            )

            aligned[raw_score_column] = finding_disagreement(
                uncalibrated,
                states
            )

            # Missing finding scores are permitted only
            # for explicitly uncertain report states.
            assert np.array_equal(
                aligned[score_column].isna().to_numpy(),
                ~eligible
            )

            assert np.array_equal(
                aligned[raw_score_column].isna().to_numpy(),
                ~eligible
            )

            for column in [score_column, raw_score_column]:

                valid_scores = aligned[column].dropna()

                assert valid_scores.between(0, 1).all()

            calibrated_score_columns.append(score_column)

            raw_score_columns.append(raw_score_column)

            output_columns.extend([
                state_column,
                calibrated_column,
                raw_column,
                eligible_column,
                score_column,
                raw_score_column
            ])

            print(f"  {finding}: SCORED")

            print(
                "    Eligible studies:",
                int(eligible.sum())
            )

            print(
                "    Uncertain findings excluded:",
                int((~eligible).sum())
            )

        # Primary disagreement uses cardiomegaly.
        primary_columns = [
            f"disagreement_{finding}"
            for finding in PRIMARY_FINDINGS
        ]

        primary_raw_columns = [
            f"uncalibrated_disagreement_{finding}"
            for finding in PRIMARY_FINDINGS
        ]

        aligned["primary_eligible_count"] = (
            aligned[primary_columns]
            .notna()
            .sum(axis=1)
        )

        aligned["primary_no_eligible_findings"] = (
            aligned["primary_eligible_count"].eq(0)
        )

        aligned["disagreement_score"] = (
            aligned[primary_columns]
            .max(axis=1)
            .fillna(0.0)
        )

        aligned["uncalibrated_disagreement_score"] = (
            aligned[primary_raw_columns]
            .max(axis=1)
            .fillna(0.0)
        )

        # Exploratory disagreement incorporates both findings.
        aligned["exploratory_eligible_count"] = (
            aligned[calibrated_score_columns]
            .notna()
            .sum(axis=1)
        )

        aligned["exploratory_no_eligible_findings"] = (
            aligned["exploratory_eligible_count"].eq(0)
        )

        aligned["exploratory_disagreement_score"] = (
            aligned[calibrated_score_columns]
            .max(axis=1)
            .fillna(0.0)
        )

        aligned[
            "exploratory_uncalibrated_disagreement_score"
        ] = (
            aligned[raw_score_columns]
            .max(axis=1)
            .fillna(0.0)
        )

        study_score_columns = [
            "disagreement_score",
            "uncalibrated_disagreement_score",
            "exploratory_disagreement_score",
            "exploratory_uncalibrated_disagreement_score"
        ]

        output_columns.extend([
            "primary_eligible_count",
            "primary_no_eligible_findings",
            "exploratory_eligible_count",
            "exploratory_no_eligible_findings",
            *study_score_columns
        ])

        # Validate all study-level disagreement scores.
        score_values = aligned[
            study_score_columns
        ].to_numpy(dtype=float)

        assert np.isfinite(score_values).all()

        assert (
            (score_values >= 0)
            & (score_values <= 1)
        ).all()

        assert aligned.loc[
            aligned["primary_no_eligible_findings"],
            "disagreement_score"
        ].eq(0).all()

        assert aligned.loc[
            aligned["exploratory_no_eligible_findings"],
            "exploratory_disagreement_score"
        ].eq(0).all()

        assert (
            aligned["exploratory_disagreement_score"]
            >= aligned["disagreement_score"] - TOLERANCE
        ).all()

        assert (
            aligned[
                "exploratory_uncalibrated_disagreement_score"
            ]
            >= aligned[
                "uncalibrated_disagreement_score"
            ] - TOLERANCE
        ).all()

        # Verify study-level maximum aggregation.
        for row in aligned.itertuples(index=False):

            primary_values = [
                getattr(row, column)
                for column in primary_columns
                if pd.notna(getattr(row, column))
            ]

            exploratory_values = [
                getattr(row, column)
                for column in calibrated_score_columns
                if pd.notna(getattr(row, column))
            ]

            assert np.isclose(
                row.disagreement_score,
                max(primary_values, default=0.0),
                atol=TOLERANCE,
                rtol=0
            )

            assert np.isclose(
                row.exploratory_disagreement_score,
                max(exploratory_values, default=0.0),
                atol=TOLERANCE,
                rtol=0
            )

        exported = (
            aligned[output_columns]
            .sort_values(KEYS)
            .reset_index(drop=True)
        )

        assert len(exported) == expected_count

        assert not exported.duplicated(KEYS).any()

        assert not exported[
            study_score_columns
        ].isna().any().any()

        partition_frames[split] = exported

        # Summarize primary and exploratory scores.
        for score_column in study_score_columns:

            if score_column.startswith("exploratory"):

                flag_column = (
                    "exploratory_no_eligible_findings"
                )

            else:

                flag_column = (
                    "primary_no_eligible_findings"
                )

            values = exported[score_column]

            eligible_values = exported.loc[
                ~exported[flag_column],
                score_column
            ]

            summary_records.append({
                "split": split,
                "score": score_column,
                "studies": len(exported),
                "eligible_studies": len(eligible_values),
                "no_eligible_findings": int(
                    exported[flag_column].sum()
                ),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "min": float(values.min()),
                "q25": float(values.quantile(0.25)),
                "median": float(values.median()),
                "q75": float(values.quantile(0.75)),
                "max": float(values.max()),
                "mean_eligible_only": (
                    float(eligible_values.mean())
                    if len(eligible_values) else None
                )
            })

        print("  Maximum aggregation: PASSED")

        print("  Score range validation: PASSED")

        print("  Studies scored:", len(exported))

    # Validate cross-partition consistency.
    combined = pd.concat(
        partition_frames.values(),
        ignore_index=True
    )

    assert len(combined) == sum(
        EXPECTED_COUNTS.values()
    )

    assert combined["study_id"].is_unique

    assert combined["image_id"].is_unique

    assert not combined.duplicated(KEYS).any()

    assert set(combined["split"]) == set(
        EXPECTED_COUNTS
    )

    assert not combined[
        study_score_columns
    ].isna().any().any()

    assert all(
        list(records.columns) == list(combined.columns)
        for records in partition_frames.values()
    )

    print("\nCross-partition consistency: PASSED")

    summary = pd.DataFrame(summary_records)

    assert len(summary) == len(EXPECTED_COUNTS) * 4

    print("\nDISAGREEMENT SCORE SUMMARY")

    print(
        summary[[
            "split",
            "score",
            "studies",
            "eligible_studies",
            "no_eligible_findings",
            "mean",
            "median",
            "min",
            "max"
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    # Prepare deterministic output files.
    output_contents = {
        f"{split}.csv": records.to_csv(
            index=False,
            lineterminator="\n"
        ).encode("utf-8")
        for split, records in partition_frames.items()
    }

    output_contents[
        "disagreement_score_summary.csv"
    ] = summary.to_csv(
        index=False,
        lineterminator="\n"
    ).encode("utf-8")

    output_hashes = {
        filename: hashlib.sha256(content).hexdigest()
        for filename, content in output_contents.items()
    }

    # Record disagreement methodology and provenance.
    config = {
        "processed_partitions": list(EXPECTED_COUNTS),
        "partition_counts": EXPECTED_COUNTS,
        "total_studies": len(combined),
        "calibration_split": "prob_cal",
        "report_label_source": "generated_greedy_reports",
        "image_probability_source":
            "final_full_prob_cal_fitted_calibrators",
        "primary_findings": PRIMARY_FINDINGS,
        "exploratory_findings": EXPLORATORY_FINDINGS,
        "primary_score": "disagreement_score",
        "exploratory_score":
            "exploratory_disagreement_score",
        "finding_disagreement_rule": {
            "positive": "1 - probability",
            "negative": "probability",
            "not_mentioned": "probability",
            "uncertain": "excluded"
        },
        "aggregation": "maximum",
        "no_eligible_findings_score": 0.0,
        "no_eligible_findings_flag_retained": True,
        "uncertain_finding_scores_are_missing": True,
        "missing_study_level_scores": 0,
        "omission_policy_is_operational_proxy": True,
        "uncalibrated_scores_retained": True,
        "label_provenance": label_provenance,
        "primary_no_eligible_studies": int(
            combined["primary_no_eligible_findings"].sum()
        ),
        "exploratory_no_eligible_studies": int(
            combined["exploratory_no_eligible_findings"].sum()
        ),
        "output_columns": list(combined.columns),
        "methodology_sha256":
            EXPECTED_METHODOLOGY_HASH,
        "calibrator_parameters_sha256":
            sha256_file(PARAMETERS_FILE),
        "probability_export_config_sha256":
            sha256_file(EXPORT_CONFIG_FILE),
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
        "script_sha256": sha256_file(Path(__file__)),
        "independent_clinical_ground_truth": False,
        "final_calibrators_modified": False,
        "additional_model_inference_performed": False,
        "disagreement_scoring_performed": True,
        "sensitivity_analysis_performed": False,
        "final_evaluation_performed": False,
        "test_accessed": False,
        "validation_passed": True
    }

    output_contents[
        "disagreement_config.json"
    ] = json.dumps(
        config,
        indent=4,
        allow_nan=False
    ).encode("utf-8")

    # Verify original inputs remain unchanged.
    for relative_path, fingerprint in input_hashes.items():

        assert sha256_file(
            ROOT / relative_path
        ) == fingerprint, relative_path

    print("\nOriginal input preservation: PASSED")

    # Protect existing output files.
    for filename, content in output_contents.items():

        path = OUTPUT_DIR / filename

        if path.exists() and path.read_bytes() != content:

            raise FileExistsError(
                f"Existing disagreement artifact differs: {path}"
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

    # Verify saved output fingerprints.
    for filename, fingerprint in output_hashes.items():

        assert sha256_file(
            OUTPUT_DIR / filename
        ) == fingerprint, filename

    saved_config = json.loads(
        (
            OUTPUT_DIR / "disagreement_config.json"
        ).read_text(encoding="utf-8")
    )

    assert saved_config == config

    print("\nVALIDATION SUMMARY")

    print("Partitions processed:", len(partition_frames))

    print("Studies scored:", len(combined))

    print("Primary findings:", PRIMARY_FINDINGS)

    print("Exploratory findings:", EXPLORATORY_FINDINGS)

    print("Output columns:", len(combined.columns))

    print(
        "Primary no-eligible studies:",
        config["primary_no_eligible_studies"]
    )

    print(
        "Exploratory no-eligible studies:",
        config["exploratory_no_eligible_studies"]
    )

    print("Mathematical validation: PASSED")

    print("Study and image alignment: PASSED")

    print("Probability reproduction: PASSED")

    print("Score range validation: PASSED")

    print("Cross-partition consistency: PASSED")

    print("Missing study-level scores: 0")

    print("Duplicate studies: 0")

    print("Duplicate images: 0")

    print("Output fingerprints: VERIFIED")

    print("Original inputs: PRESERVED")

    print("Disagreement scoring: COMPLETED")

    print("Sensitivity analysis: NOT PERFORMED")

    print("Additional model inference: NOT PERFORMED")

    print("Final evaluation: NOT PERFORMED")

    print("Test partition: NOT ACCESSED")

    print("Results saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()