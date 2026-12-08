import json

import pytest

from app.evaluation.calibration_metrics import (
    calibrate_exam_score_bands,
    calibrate_retrieval_distances,
    compute_adjacent_agreement,
    compute_mae,
    compute_pearson_r,
    compute_rmse,
    compute_threshold_stability,
)
from app.evaluation.m5_calibration_runner import (
    build_synthetic_m5_bundle,
    run_m5_calibration_suite,
)
from app.evaluation.provider_comparison import (
    DeterministicMockProvider,
    ProviderPricing,
    compare_llm_providers,
)
from app.schemas.evaluation_schema import (
    CalibrationDatasetBundle,
    DataProvenance,
    load_and_validate_dataset,
    validate_anonymization,
)
from app.services.llm_provider import LLMRequest


def test_dataset_anonymization_rejects_pii_and_secrets(tmp_path):
    base_bundle = build_synthetic_m5_bundle(seed=7)

    # Inject email PII into a copy
    bad_dict = base_bundle.model_dump()
    bad_dict["performance_records"][0]["payload"]["student_id"] = "alice.smith@example.edu"
    with pytest.raises(ValueError):
        CalibrationDatasetBundle(**bad_dict)

    # Inject phone PII into notes
    bad_phone = base_bundle.model_dump()
    bad_phone["provenance"]["annotator_notes"] = "Contact +1 (555) 234-5678 for keys"
    with pytest.raises(ValueError, match="anonymization"):
        validate_anonymization(CalibrationDatasetBundle(**bad_phone))

    # Inject secret token into JSON file and verify load_and_validate_dataset blocks it
    bad_secret = base_bundle.model_dump()
    bad_secret["exam_records"][0]["reference_answer"] = "AIzaSyDummySecretToken1234567890ABCD"
    json_path = tmp_path / "leaky_dataset.json"
    json_path.write_text(json.dumps(bad_secret), encoding="utf-8")
    with pytest.raises(ValueError, match="anonymization"):
        load_and_validate_dataset(json_path)


def test_load_and_validate_clean_json_dataset_file(tmp_path):
    bundle = build_synthetic_m5_bundle(seed=11)
    json_path = tmp_path / "clean_bundle.json"
    json_path.write_text(json.dumps(bundle.model_dump()), encoding="utf-8")

    loaded = load_and_validate_dataset(json_path)
    assert loaded.provenance.seed == 11
    assert len(loaded.exam_records) == len(bundle.exam_records)


def test_statistical_and_calibration_metrics_behavior():
    y_true = [10.0, 50.0, 90.0]
    y_pred = [12.0, 48.0, 88.0]

    assert compute_mae(y_true, y_pred) == 2.0
    assert compute_rmse(y_true, y_pred) == 2.0
    assert compute_pearson_r(y_true, y_pred) == 0.9995
    assert compute_pearson_r(y_true, y_true) == 1.0
    assert compute_adjacent_agreement(y_true, y_pred, tolerance=5.0) == 1.0

    # Synthetic or small datasets must NEVER report calibrated=True
    uncal_bands = calibrate_exam_score_bands(
        [10.0, 50.0, 90.0],
        ["Incorrect", "Partially Correct", "Correct"],
        is_real_data=False,
    )
    assert uncal_bands["calibrated"] is False
    assert uncal_bands["status"] == "insufficient_real_data"

    # Simulated real-data calibration with n=30 samples finds optimal bands
    scores = [float(i * 3) for i in range(1, 31)]  # 3..90
    labels = [
        "Correct" if s >= 80 else ("Partially Correct" if s >= 40 else "Incorrect")
        for s in scores
    ]
    cal_bands = calibrate_exam_score_bands(scores, labels, is_real_data=True)
    assert cal_bands["calibrated"] is True
    assert cal_bands["recommended_thresholds"]["agreement"] >= cal_bands["current_human_label_agreement"]

    # Retrieval calibration requires >= 20 relevant and >= 20 irrelevant real distances
    uncal_ret = calibrate_retrieval_distances([0.1, 0.2], [0.8, 0.9], is_real_data=True)
    assert uncal_ret["calibrated"] is False

    cal_ret = calibrate_retrieval_distances(
        [0.1 + 0.005 * i for i in range(20)],
        [0.65 + 0.01 * i for i in range(20)],
        is_real_data=True,
    )
    assert cal_ret["calibrated"] is True
    assert 0.19 <= cal_ret["recommended_max_distance"] <= 0.65
    assert cal_ret["youden_j"] == 1.0

    # Performance band threshold stability check
    stable = compute_threshold_stability([95.0, 82.0, 68.0], perturbation=1.0)
    assert stable["stability_rate"] == 1.0
    unstable = compute_threshold_stability([90.0, 75.0, 60.0], perturbation=1.0)
    assert unstable["band_flip_rate"] == 1.0


def test_provider_comparison_enforces_offline_policy_and_calculates_cost():
    p_a = DeterministicMockProvider(
        "p_alpha",
        "alpha-1",
        lambda req: (
            json.dumps({
                "result": "Correct",
                "answer_score": 90,
                "detected_language": "Python",
                "overall_assessment": "correct",
                "overall_performance": "Good",
                "progress": "Stable",
            })
            if req.json_mode
            else "LEFT JOIN keeps left rows [Reference 1].",
            {"input_tokens": 1000, "output_tokens": 250},
        ),
    )

    comp = compare_llm_providers(
        providers=[p_a],
        pricing={"p_alpha": ProviderPricing(input_usd_per_1m=1.0, output_usd_per_1m=2.0)},
        allow_live_calls=False,
    )

    assert comp["allow_live_calls"] is False
    assert len(comp["skipped_live_providers"]) >= 4
    assert all(
        item["status"] == "skipped_offline_policy"
        for item in comp["skipped_live_providers"]
    )
    row = comp["evaluated_providers"][0]
    assert row["json_validity_rate"] == 1.0
    assert row["quality_match_rate"] == 1.0
    assert row["token_accounting"] == "provider_metadata"
    assert row["estimated_cost_usd"] == pytest.approx(0.006, rel=1e-4)


def test_m5_runner_is_reproducible_and_blocks_pilot_readiness_on_synthetic_data():
    rep_1 = run_m5_calibration_suite(seed=42, allow_live_calls=False)
    rep_2 = run_m5_calibration_suite(seed=42, allow_live_calls=False)

    assert rep_1["provenance"]["source_type"] == "synthetic_mock_fixture"
    assert rep_1["provenance"]["is_calibrated_ground_truth"] is False
    assert rep_1["anonymization_verified"] is True
    assert rep_1["dataset_sizes"] == rep_2["dataset_sizes"]
    assert rep_1["metrics"]["rag"]["mrr_at_5"] == rep_2["metrics"]["rag"]["mrr_at_5"]
    assert rep_1["metrics"]["code_review"]["code_executed"] is False
    assert rep_1["pilot_readiness"]["ready_for_controlled_pilot"] is False
    assert rep_1["pilot_readiness"]["status"] == "NOT_READY_REQUIRES_REAL_CALIBRATION"
    assert len(rep_1["pilot_readiness"]["blocking_gaps"]) >= 5
