from app.evaluation.benchmark_runner import run_all_offline_evaluations


def test_bilingual_offline_evaluation_runner_metrics_and_caveats():
    report = run_all_offline_evaluations()

    assert report["dataset_version"] == "ai_m3_bilingual_v1"

    asag = report["asag"]
    assert asag["total_cases"] == 14
    assert "not statistically calibrated" in asag["statistical_caveat"]

    guarded = asag["guarded_pipeline_mocked"]
    assert guarded["score_band_consistency_rate"] == 1.0
    assert guarded["empty_input_rejection_rate"] == 1.0
    assert guarded["adversarial_invalid_output_rejection_rate"] == 1.0
    assert guarded["language_breakdown"]["ar"]["count"] >= 3
    assert guarded["language_breakdown"]["en"]["count"] >= 8
    assert guarded["language_breakdown"]["mixed"]["count"] >= 1

    chatbot = report["chatbot"]
    assert chatbot["total_cases"] == 12
    naive = chatbot["naive_rag_baseline"]
    gated = chatbot["gated_chatbot"]

    assert gated["correct_abstention_rate"] == 1.0
    assert gated["correct_abstention_rate"] > naive["correct_abstention_rate"]
    assert gated["false_abstention_rate"] == 0.0
    assert gated["grounded_answer_rate"] == 1.0
    assert gated["unsupported_answer_rate"] == 0.0
    assert gated["adversarial_invalid_citation_abstention_rate"] == 1.0
