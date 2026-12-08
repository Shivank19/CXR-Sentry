from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DISAGREEMENT_DIR = (
    ROOT / "outputs" / "verifier" / "disagreement"
)

CONFIG_FILE = (
    DISAGREEMENT_DIR / "disagreement_config.json"
)

DEV_FILE = DISAGREEMENT_DIR / "dev.csv"

OUTPUT_DIR = DISAGREEMENT_DIR / "sensitivity"

SCORING_SCRIPT = (
    ROOT / "src"
    / "43.compute_image_report_disagreement.py"
)

EXPECTED_STUDIES = 367

REVIEW_BUDGET = 0.20

TOLERANCE = 1e-12

KEYS = ["study_id", "image_id"]

FINDINGS = [
    "cardiomegaly",
    "pleural_effusion"
]

VALID_STATES = [
    "not_mentioned",
    "positive",
    "negative",
    "uncertain"
]

PRIMARY_SCORE = "disagreement_score"


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_correlation(first, second):

    first = pd.Series(first).reset_index(drop=True)
    second = pd.Series(second).reset_index(drop=True)

    if len(first) < 2:
        return None

    if first.nunique() < 2 or second.nunique() < 2:
        return None

    correlation = first.rank(
        method="average"
    ).corr(
        second.rank(method="average")
    )

    return float(correlation)


def main():

    print("IMAGE-REPORT DISAGREEMENT SENSITIVITY")
    print("Analysis partition: dev")
    print("Review budget:", REVIEW_BUDGET)

    # Verify the existing disagreement configuration.
    config = json.loads(
        CONFIG_FILE.read_text(encoding="utf-8")
    )

    assert config["validation_passed"] is True

    assert config["disagreement_scoring_performed"] is True

    assert config["test_accessed"] is False

    assert config["final_evaluation_performed"] is False

    assert config["partition_counts"]["dev"] == (
        EXPECTED_STUDIES
    )

    assert config["primary_findings"] == [
        "cardiomegaly"
    ]

    assert config["exploratory_findings"] == FINDINGS

    assert config["aggregation"] == "maximum"

    assert config["primary_score"] == PRIMARY_SCORE

    assert config["no_eligible_findings_score"] == 0.0

    assert config["finding_disagreement_rule"] == {
        "positive": "1 - probability",
        "negative": "probability",
        "not_mentioned": "probability",
        "uncertain": "excluded"
    }

    assert sha256_file(SCORING_SCRIPT) == (
        config["script_sha256"]
    )

    # Verify all previously recorded source fingerprints.
    for relative_path, fingerprint in (
        config["input_sha256"].items()
    ):

        assert sha256_file(
            ROOT / relative_path
        ) == fingerprint, relative_path

    for filename, fingerprint in (
        config["output_sha256"].items()
    ):

        assert sha256_file(
            DISAGREEMENT_DIR / filename
        ) == fingerprint, filename

    print("Disagreement configuration: VERIFIED")
    print("Original input fingerprints: VERIFIED")
    print("Disagreement output fingerprints: VERIFIED")
    print("Scoring implementation: VERIFIED")

    input_hashes = {
        path.relative_to(ROOT).as_posix():
            sha256_file(path)
        for path in [
            CONFIG_FILE,
            DEV_FILE,
            SCORING_SCRIPT
        ]
    }

    # Load only development disagreement records.
    data = pd.read_csv(
        DEV_FILE,
        dtype={key: str for key in KEYS},
        keep_default_na=False
    )

    assert len(data) == EXPECTED_STUDIES

    assert data["split"].eq("dev").all()

    assert data["study_id"].is_unique

    assert data["image_id"].is_unique

    assert data[KEYS].ne("").all().all()

    assert not data.duplicated(KEYS).any()

    assert list(data.columns) == config["output_columns"]

    data = data.sort_values(
        KEYS
    ).reset_index(drop=True)

    print("Development study alignment: PASSED")

    # Verify existing finding-level scores.
    calibrated_scores = {}
    uncalibrated_scores = {}
    explicit_scores = {}

    state_records = []

    for finding in FINDINGS:

        state_column = f"report_state_{finding}"

        states = data[state_column]

        assert states.isin(VALID_STATES).all()

        positive = states.eq("positive").to_numpy()

        negative = states.eq("negative").to_numpy()

        omitted = states.eq("not_mentioned").to_numpy()

        eligible = positive | negative | omitted

        explicit = positive | negative

        for state in VALID_STATES:

            count = int(states.eq(state).sum())

            state_records.append({
                "finding": finding,
                "report_state": state,
                "studies": count,
                "proportion": count / len(data)
            })

        # Reproduce calibrated and uncalibrated scores.
        for probability_type in [
            "calibrated",
            "uncalibrated"
        ]:

            probability_column = (
                f"{probability_type}_prob_{finding}"
            )

            probability = data[
                probability_column
            ].to_numpy(dtype=np.float64)

            assert np.isfinite(probability).all()

            assert np.all(
                (probability >= 0)
                & (probability <= 1)
            )

            scores = np.full(
                len(data),
                np.nan,
                dtype=np.float64
            )

            scores[positive] = (
                1.0 - probability[positive]
            )

            scores[negative | omitted] = (
                probability[negative | omitted]
            )

            if probability_type == "calibrated":

                score_column = (
                    f"disagreement_{finding}"
                )

                calibrated_scores[finding] = scores

                # Exclude unmentioned and uncertain findings.
                explicit_scores[finding] = np.where(
                    explicit,
                    scores,
                    np.nan
                )

            else:

                score_column = (
                    f"uncalibrated_disagreement_{finding}"
                )

                uncalibrated_scores[finding] = scores

            stored = data[score_column]

            # Blank scores are allowed only for uncertain states.
            assert np.array_equal(
                stored.eq("").to_numpy(),
                ~eligible
            )

            stored = pd.to_numeric(
                stored.replace("", np.nan),
                errors="raise"
            ).to_numpy(dtype=np.float64)

            np.testing.assert_allclose(
                stored,
                scores,
                atol=TOLERANCE,
                rtol=0,
                equal_nan=True
            )

        print(f"{finding}: finding scores reproduced")

    print("Finding-level score reproduction: PASSED")

    calibrated = pd.DataFrame(calibrated_scores)

    uncalibrated = pd.DataFrame(uncalibrated_scores)

    explicit = pd.DataFrame(explicit_scores)

    # Define the primary score and sensitivity variants.
    variants = {
        "primary_calibrated": (
            calibrated[["cardiomegaly"]]
        ),

        "primary_uncalibrated": (
            uncalibrated[["cardiomegaly"]]
        ),

        "two_finding_calibrated": (
            calibrated[FINDINGS]
        ),

        "two_finding_uncalibrated": (
            uncalibrated[FINDINGS]
        ),

        "primary_explicit_only": (
            explicit[["cardiomegaly"]]
        ),

        "two_finding_explicit_only": (
            explicit[FINDINGS]
        )
    }

    scores = data[KEYS + ["split"]].copy()

    summary_records = []

    # Aggregate each variant using the same maximum rule.
    for name, finding_scores in variants.items():

        eligible_count = finding_scores.notna().sum(
            axis=1
        )

        no_eligible = eligible_count.eq(0)

        values = finding_scores.max(
            axis=1
        ).fillna(0.0)

        assert values.between(0, 1).all()

        assert np.isfinite(values).all()

        assert values.loc[no_eligible].eq(0).all()

        scores[name] = values

        scores[f"{name}_eligible_count"] = (
            eligible_count
        )

        scores[f"{name}_no_eligible"] = (
            no_eligible
        )

        eligible_values = values.loc[~no_eligible]

        summary_records.append({
            "variant": name,
            "studies": len(values),
            "eligible_studies": int((~no_eligible).sum()),
            "no_eligible_studies": int(no_eligible.sum()),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "min": float(values.min()),
            "median": float(values.median()),
            "max": float(values.max()),
            "mean_eligible_only": (
                float(eligible_values.mean())
                if len(eligible_values) else None
            )
        })

    # Reproduce all existing study-level disagreement variants.
    existing_columns = {
        "primary_calibrated":
            "disagreement_score",

        "primary_uncalibrated":
            "uncalibrated_disagreement_score",

        "two_finding_calibrated":
            "exploratory_disagreement_score",

        "two_finding_uncalibrated":
            "exploratory_uncalibrated_disagreement_score"
    }

    for variant, original_column in existing_columns.items():

        np.testing.assert_allclose(
            scores[variant],
            data[original_column],
            atol=TOLERANCE,
            rtol=0
        )

    assert (
        scores["two_finding_calibrated"]
        >= scores["primary_calibrated"] - TOLERANCE
    ).all()

    assert (
        scores["primary_explicit_only"]
        <= scores["primary_calibrated"] + TOLERANCE
    ).all()

    assert (
        scores["two_finding_explicit_only"]
        <= scores["two_finding_calibrated"] + TOLERANCE
    ).all()

    assert not scores.isna().any().any()

    print("Study-level score reproduction: PASSED")
    print("Sensitivity score range validation: PASSED")
    print("Eligibility flag validation: PASSED")

    # Use a fixed review budget for rank comparisons.
    review_count = math.ceil(
        EXPECTED_STUDIES * REVIEW_BUDGET
    )

    assert review_count == 74

    top_sets = {}

    cutoff_ties = {}

    # Break equal-score ties deterministically by study ID.
    for variant in variants:

        ranked = scores.sort_values(
            [variant, "study_id", "image_id"],
            ascending=[False, True, True]
        )

        selected = ranked.head(review_count)

        top_sets[variant] = set(
            selected["study_id"]
        )

        assert len(top_sets[variant]) == review_count

        cutoff = selected[variant].iloc[-1]

        cutoff_ties[variant] = int(
            ranked[variant].eq(cutoff).sum()
        )

        scores[f"{variant}_top20"] = (
            scores["study_id"].isin(top_sets[variant])
        )

    baseline = "primary_calibrated"

    baseline_scores = scores[baseline]

    baseline_top = top_sets[baseline]

    comparison_records = []

    # Compare each alternative against the primary definition.
    for variant in variants:

        if variant == baseline:
            continue

        alternative = scores[variant]

        difference = (
            alternative - baseline_scores
        ).abs()

        common_eligible = (
            ~scores[f"{baseline}_no_eligible"]
            & ~scores[f"{variant}_no_eligible"]
        )

        overlap = len(
            baseline_top & top_sets[variant]
        )

        union = len(
            baseline_top | top_sets[variant]
        )

        comparison_records.append({
            "baseline": baseline,
            "alternative": variant,

            "spearman_all_studies": rank_correlation(
                baseline_scores,
                alternative
            ),

            "common_eligible_studies": int(
                common_eligible.sum()
            ),

            "spearman_common_eligible": rank_correlation(
                baseline_scores.loc[common_eligible],
                alternative.loc[common_eligible]
            ),

            "mean_absolute_difference": float(
                difference.mean()
            ),

            "max_absolute_difference": float(
                difference.max()
            ),

            "studies_with_changed_scores": int(
                difference.gt(TOLERANCE).sum()
            ),

            "top20_review_count": review_count,

            "top20_overlap_count": overlap,

            "top20_overlap_fraction": (
                overlap / review_count
            ),

            "top20_jaccard": overlap / union,

            "baseline_cutoff_ties": cutoff_ties[baseline],

            "alternative_cutoff_ties": cutoff_ties[variant],

            "alternative_selected_no_eligible": int(
                (
                    scores[f"{variant}_top20"]
                    & scores[f"{variant}_no_eligible"]
                ).sum()
            )
        })

    summary = pd.DataFrame(summary_records)

    comparison = pd.DataFrame(comparison_records)

    states = pd.DataFrame(state_records)

    assert len(summary) == 6

    assert len(comparison) == 5

    assert len(states) == 8

    assert states.groupby(
        "finding"
    )["studies"].sum().eq(EXPECTED_STUDIES).all()

    assert comparison[
        "top20_overlap_fraction"
    ].between(0, 1).all()

    assert comparison[
        "top20_jaccard"
    ].between(0, 1).all()

    print("\nGENERATED FINDING STATE DISTRIBUTION")

    print(
        states.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nSENSITIVITY SCORE SUMMARY")

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nRANKING SENSITIVITY COMPARISON")

    print(
        comparison[[
            "alternative",
            "spearman_all_studies",
            "spearman_common_eligible",
            "mean_absolute_difference",
            "studies_with_changed_scores",
            "top20_overlap_count",
            "top20_overlap_fraction",
            "top20_jaccard",
            "alternative_selected_no_eligible"
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    # Prepare deterministic diagnostic artifacts.
    tables = {
        "disagreement_sensitivity_scores.csv": scores,
        "disagreement_sensitivity_summary.csv": summary,
        "disagreement_sensitivity_comparison.csv": comparison,
        "generated_finding_state_distribution.csv": states
    }

    output_contents = {
        filename: table.to_csv(
            index=False,
            lineterminator="\n"
        ).encode("utf-8")
        for filename, table in tables.items()
    }

    output_hashes = {
        filename: hashlib.sha256(content).hexdigest()
        for filename, content in output_contents.items()
    }

    # Record the sensitivity analysis policy.
    sensitivity_config = {
        "analysis_split": "dev",

        "studies": EXPECTED_STUDIES,

        "primary_variant": baseline,

        "variants": list(variants),

        "primary_findings": ["cardiomegaly"],

        "exploratory_findings": FINDINGS,

        "aggregation": "maximum",

        "standard_eligible_states": [
            "positive",
            "negative",
            "not_mentioned"
        ],

        "explicit_only_eligible_states": [
            "positive",
            "negative"
        ],

        "uncertain_states_excluded": True,

        "no_eligible_findings_score": 0.0,

        "no_eligible_flags_retained": True,

        "review_budget": REVIEW_BUDGET,

        "review_count": review_count,

        "review_count_rounding": "ceiling",

        "ranking_direction": "descending",

        "tie_breaking": [
            "study_id ascending",
            "image_id ascending"
        ],

        "cutoff_ties": cutoff_ties,

        "ranking_comparisons": len(comparison),

        "rank_correlation": "spearman",

        "constant_score_correlation": None,

        "score_change_tolerance": TOLERANCE,

        "disagreement_config_sha256":
            sha256_file(CONFIG_FILE),

        "input_sha256": input_hashes,

        "output_sha256": output_hashes,

        "script_sha256": sha256_file(Path(__file__)),

        "software": {
            "numpy": np.__version__,
            "pandas": pd.__version__
        },

        "primary_methodology_modified": False,

        "calibrators_modified": False,

        "reference_error_labels_used": False,

        "hyperparameter_tuning_performed": False,

        "additional_model_inference_performed": False,

        "sensitivity_analysis_performed": True,

        "final_evaluation_performed": False,

        "test_accessed": False,

        "validation_passed": True,

        "limitations": [
            "Disagreement is not a validated hallucination probability.",
            "Omitted findings may be clinically appropriate.",
            "Zero scores with no eligible findings are fallback values.",
            "Pleural effusion has limited positive calibration support.",
            "Rank overlap does not measure error detection performance.",
            "Equal scores can make review selection dependent on tie-breaking."
        ]
    }

    output_contents[
        "disagreement_sensitivity_config.json"
    ] = json.dumps(
        sensitivity_config,
        indent=4,
        allow_nan=False
    ).encode("utf-8")

    # Confirm all original disagreement artifacts are unchanged.
    for relative_path, fingerprint in input_hashes.items():

        assert sha256_file(
            ROOT / relative_path
        ) == fingerprint, relative_path

    for filename, fingerprint in (
        config["output_sha256"].items()
    ):

        assert sha256_file(
            DISAGREEMENT_DIR / filename
        ) == fingerprint, filename

    print("\nOriginal disagreement outputs: PRESERVED")

    # Prevent overwriting inconsistent existing results.
    for filename, content in output_contents.items():

        path = OUTPUT_DIR / filename

        if path.exists() and path.read_bytes() != content:

            raise FileExistsError(
                f"Existing sensitivity artifact differs: {path}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save only missing sensitivity artifacts.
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

    for filename, fingerprint in output_hashes.items():

        assert sha256_file(
            OUTPUT_DIR / filename
        ) == fingerprint

    saved_config = json.loads(
        (
            OUTPUT_DIR
            / "disagreement_sensitivity_config.json"
        ).read_text(encoding="utf-8")
    )

    assert saved_config == sensitivity_config

    print("\nVALIDATION SUMMARY")
    print("Analysis partition: dev")
    print("Studies analyzed:", len(scores))
    print("Disagreement variants:", len(variants))
    print("Ranking comparisons:", len(comparison))
    print("Review budget:", REVIEW_BUDGET)
    print("Studies per review selection:", review_count)
    print("Finding-state distribution records:", len(states))
    print("Missing study-level scores: 0")
    print("Duplicate studies: 0")
    print("Score reproduction: PASSED")
    print("Eligibility validation: PASSED")
    print("Output fingerprints: VERIFIED")
    print("Original disagreement scores: PRESERVED")
    print("Primary methodology: PRESERVED")
    print("Sensitivity analysis: COMPLETED")
    print("Calibrator refitting: NOT PERFORMED")
    print("Additional model inference: NOT PERFORMED")
    print("Final evaluation: NOT PERFORMED")
    print("Test partition: NOT ACCESSED")
    print("Results saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()