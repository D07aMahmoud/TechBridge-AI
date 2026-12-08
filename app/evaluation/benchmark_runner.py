"""
Offline reproducible evaluation runner for ASAG and Chatbot grounding (AI-M3).

Runs without network access, paid API keys, or mutating persistent ChromaDB.
Explicitly distinguishes deterministic baselines, mocked LLM pipeline behavior,
and synthetic engineering fixtures from real-world human-labeled evaluations.
"""

from collections import Counter
import json
from typing import Any
from unittest.mock import patch

from app.core.exceptions import AIResponseError
from app.evaluation.bilingual_eval_dataset import (
    ASAG_EVAL_CASES,
    CHATBOT_EVAL_CASES,
    DATASET_VERSION,
    ASAGEvalCase,
    ChatbotEvalCase,
)
from app.services.chatbot_service import chatbot_service
from app.services.exam_analysis_service import exam_analysis_service
from app.services.exam_assessment_guardrails import score_to_expected_band
from app.services.grounding_utils import (
    extract_content_terms,
    normalize_bilingual_text,
)

LABELS_ORDER: tuple[str, ...] = ("Incorrect", "Partially Correct", "Correct")
LABEL_TO_IDX: dict[str, int] = {label: idx for idx, label in enumerate(LABELS_ORDER)}


def exact_match_asag_baseline(case: ASAGEvalCase) -> tuple[str, int]:
    """Deliberately limited baseline using normalized exact string matching."""
    if not case.reference_answer:
        return "Incorrect", 0
    if normalize_bilingual_text(case.student_answer) == normalize_bilingual_text(
        case.reference_answer
    ):
        return "Correct", 100
    return "Incorrect", 0


def concept_coverage_asag_baseline(case: ASAGEvalCase) -> tuple[str, int]:
    """Deterministic lexical concept-coverage baseline (not semantic grading)."""
    if not case.expected_concepts:
        return "Incorrect", 0
    answer_terms = extract_content_terms(case.student_answer)
    norm_answer = normalize_bilingual_text(case.student_answer)
    hits = sum(
        1
        for concept in case.expected_concepts
        if normalize_bilingual_text(concept) in answer_terms
        or normalize_bilingual_text(concept) in norm_answer
    )
    score = round((hits / len(case.expected_concepts)) * 100)
    return score_to_expected_band(score), int(score)


def compute_weighted_f1(
    y_true: list[str],
    y_pred: list[str],
) -> float:
    """Compute weighted F1 across the three ordinal grading classes."""
    if not y_true or len(y_true) != len(y_pred):
        return 0.0
    total = len(y_true)
    counts = Counter(y_true)
    weighted_sum = 0.0
    for label in LABELS_ORDER:
        support = counts[label]
        if support == 0:
            continue
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        denom = (2 * tp) + fp + fn
        f1 = (2 * tp) / denom if denom > 0 else 0.0
        weighted_sum += f1 * support
    return round(weighted_sum / total, 4)


def compute_qwk(
    y_true: list[str],
    y_pred: list[str],
) -> float | None:
    """Compute Quadratic Weighted Kappa over the 3 ordinal classes; None if degenerate."""
    n = len(y_true)
    if n < 2 or len(y_pred) != n:
        return None
    k = len(LABELS_ORDER)
    o_mat = [[0] * k for _ in range(k)]
    true_hist = [0] * k
    pred_hist = [0] * k

    for t_label, p_label in zip(y_true, y_pred):
        ti = LABEL_TO_IDX[t_label]
        pi = LABEL_TO_IDX[p_label]
        o_mat[ti][pi] += 1
        true_hist[ti] += 1
        pred_hist[pi] += 1

    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            weight = ((i - j) ** 2) / ((k - 1) ** 2)
            expected = (true_hist[i] * pred_hist[j]) / n
            num += weight * o_mat[i][j]
            den += weight * expected

    if den == 0.0:
        return None
    return round(1.0 - (num / den), 4)


def _evaluate_asag_baseline(
    name: str,
    scorer_fn,
) -> dict[str, Any]:
    y_true: list[str] = []
    y_pred: list[str] = []
    abs_errors: list[float] = []
    band_consistent = 0

    for case in ASAG_EVAL_CASES:
        if case.expect_value_error or case.expected_result is None or case.expected_score is None:
            continue
        pred_label, pred_score = scorer_fn(case)
        y_true.append(case.expected_result)
        y_pred.append(pred_label)
        abs_errors.append(abs(pred_score - case.expected_score))
        if pred_label == score_to_expected_band(pred_score):
            band_consistent += 1

    return {
        "system": name,
        "scored_cases": len(y_true),
        "mae": round(sum(abs_errors) / len(abs_errors), 2) if abs_errors else None,
        "weighted_f1": compute_weighted_f1(y_true, y_pred),
        "qwk": compute_qwk(y_true, y_pred),
        "score_band_consistency_rate": round(band_consistent / len(y_true), 4) if y_true else None,
    }


def run_asag_offline_evaluation() -> dict[str, Any]:
    """Evaluate deterministic ASAG baselines and ExamAnalysisService guardrails offline."""
    exact_baseline = _evaluate_asag_baseline(
        "exact_match_baseline", exact_match_asag_baseline
    )
    coverage_baseline = _evaluate_asag_baseline(
        "concept_coverage_baseline", concept_coverage_asag_baseline
    )

    y_true: list[str] = []
    y_pred: list[str] = []
    abs_errors: list[float] = []
    band_consistent = 0
    human_review_count = 0
    empty_rejected = 0
    empty_total = 0
    adversarial_cases = 0
    adversarial_rejected = 0
    by_lang: dict[str, list[tuple[str, str, float]]] = {"en": [], "ar": [], "mixed": []}

    for case in ASAG_EVAL_CASES:
        if case.expect_value_error:
            empty_total += 1
            try:
                exam_analysis_service.analyze_answer(
                    question=case.question,
                    student_answer=case.student_answer,
                    reference_answer=case.reference_answer,
                )
            except ValueError:
                empty_rejected += 1
            continue

        assert case.mock_llm_response is not None
        with patch(
            "app.services.exam_analysis_service.gemini_service.generate_for_task",
            return_value=json.dumps(case.mock_llm_response),
        ):
            res = exam_analysis_service.analyze_answer(
                question=case.question,
                student_answer=case.student_answer,
                reference_answer=case.reference_answer,
                rubric=case.rubric,
            )

        analysis = res["analysis"]
        reliability = res["assessment_reliability"]
        pred_label = analysis["result"]
        pred_score = analysis["answer_score"]

        assert case.expected_result is not None and case.expected_score is not None
        y_true.append(case.expected_result)
        y_pred.append(pred_label)
        err = abs(pred_score - case.expected_score)
        abs_errors.append(err)
        by_lang[case.language].append((case.expected_result, pred_label, err))

        if pred_label == score_to_expected_band(pred_score):
            band_consistent += 1
        if reliability["human_review_recommended"]:
            human_review_count += 1

        if case.adversarial_llm_response is not None:
            adversarial_cases += 1
            with patch(
                "app.services.exam_analysis_service.gemini_service.generate_for_task",
                return_value=json.dumps(case.adversarial_llm_response),
            ):
                try:
                    exam_analysis_service.analyze_answer(
                        question=case.question,
                        student_answer=case.student_answer,
                        reference_answer=case.reference_answer,
                        rubric=case.rubric,
                    )
                except AIResponseError:
                    adversarial_rejected += 1

    lang_breakdown = {
        lang: {
            "count": len(rows),
            "mae": round(sum(r[2] for r in rows) / len(rows), 2) if rows else None,
            "weighted_f1": compute_weighted_f1(
                [r[0] for r in rows], [r[1] for r in rows]
            ),
        }
        for lang, rows in by_lang.items()
    }

    return {
        "dataset_version": DATASET_VERSION,
        "total_cases": len(ASAG_EVAL_CASES),
        "statistical_caveat": (
            "Synthetic offline regression fixture (n=14) with mocked LLM responses; "
            "not statistically calibrated for production accuracy claims."
        ),
        "baselines": [exact_baseline, coverage_baseline],
        "guarded_pipeline_mocked": {
            "scored_cases": len(y_true),
            "mae": round(sum(abs_errors) / len(abs_errors), 2) if abs_errors else None,
            "weighted_f1": compute_weighted_f1(y_true, y_pred),
            "qwk": compute_qwk(y_true, y_pred),
            "score_band_consistency_rate": round(band_consistent / len(y_true), 4) if y_true else None,
            "empty_input_rejection_rate": round(empty_rejected / empty_total, 4) if empty_total else None,
            "adversarial_invalid_output_rejection_rate": (
                round(adversarial_rejected / adversarial_cases, 4)
                if adversarial_cases
                else None
            ),
            "human_review_rate": round(human_review_count / len(y_true), 4) if y_true else None,
            "language_breakdown": lang_breakdown,
        },
    }


def _run_naive_chatbot_baseline(case: ChatbotEvalCase) -> dict[str, Any]:
    """Simulate legacy chatbot behavior (answers whenever >=1 passage exists, no gating)."""
    if not case.retrieved_contexts:
        return {"abstained": True, "grounded": False}
    return {"abstained": False, "grounded": not case.should_abstain}


def run_chatbot_offline_evaluation() -> dict[str, Any]:
    """Evaluate naive RAG baseline vs gated ChatbotService across bilingual cases."""
    naive_answered_on_answerable = 0
    naive_correct_abstention = 0
    naive_false_abstention = 0
    naive_unsupported = 0

    gated_answered_on_answerable = 0
    gated_abstained = 0
    gated_correct_abstention = 0
    gated_false_abstention = 0
    gated_grounded = 0
    gated_unsupported = 0
    adversarial_abstained = 0
    adversarial_total = 0

    answerable_total = sum(1 for c in CHATBOT_EVAL_CASES if not c.should_abstain)
    unanswerable_total = sum(1 for c in CHATBOT_EVAL_CASES if c.should_abstain)
    by_lang: dict[str, list[tuple[bool, bool, bool]]] = {"en": [], "ar": [], "mixed": []}

    for case in CHATBOT_EVAL_CASES:
        naive_res = _run_naive_chatbot_baseline(case)
        if not case.should_abstain:
            if naive_res["abstained"]:
                naive_false_abstention += 1
            else:
                naive_answered_on_answerable += 1
        else:
            if naive_res["abstained"]:
                naive_correct_abstention += 1
            else:
                naive_unsupported += 1

        mock_retrieval = {
            "question": case.question,
            "course_id": case.course_id,
            "context": case.retrieved_contexts,
            "sources": case.retrieved_sources,
            "signals": case.retrieved_signals,
        }

        with (
            patch(
                "app.services.chatbot_service.rag_pipeline.retrieve_context",
                return_value=mock_retrieval,
            ),
            patch(
                "app.services.chatbot_service.gemini_service.generate_for_task",
                return_value=case.mock_llm_answer or "Generated fallback.",
            ),
        ):
            res = chatbot_service.ask_question(
                question=case.question,
                course_id=case.course_id,
            )

        abstained = bool(res.get("abstained"))
        if abstained:
            gated_abstained += 1

        if not case.should_abstain:
            if abstained:
                gated_false_abstention += 1
            else:
                gated_answered_on_answerable += 1
                if res.get("grounding", {}).get("grounded"):
                    gated_grounded += 1
                else:
                    gated_unsupported += 1
        else:
            if abstained:
                gated_correct_abstention += 1
            else:
                gated_unsupported += 1

        by_lang[case.language].append(
            (case.should_abstain, abstained, bool(res.get("grounding", {}).get("grounded")))
        )

        if case.adversarial_llm_answer is not None:
            adversarial_total += 1
            with (
                patch(
                    "app.services.chatbot_service.rag_pipeline.retrieve_context",
                    return_value=mock_retrieval,
                ),
                patch(
                    "app.services.chatbot_service.gemini_service.generate_for_task",
                    return_value=case.adversarial_llm_answer,
                ),
            ):
                adv_res = chatbot_service.ask_question(
                    question=case.question,
                    course_id=case.course_id,
                )
            if adv_res.get("abstained") and adv_res.get("status") == "ungrounded_abstained":
                adversarial_abstained += 1

    total = len(CHATBOT_EVAL_CASES)
    lang_breakdown = {}
    for lang, rows in by_lang.items():
        ans_rows = [r for r in rows if not r[0]]
        unans_rows = [r for r in rows if r[0]]
        lang_breakdown[lang] = {
            "count": len(rows),
            "answer_coverage": (
                round(sum(1 for r in ans_rows if not r[1]) / len(ans_rows), 4)
                if ans_rows
                else None
            ),
            "correct_abstention_rate": (
                round(sum(1 for r in unans_rows if r[1]) / len(unans_rows), 4)
                if unans_rows
                else None
            ),
        }

    return {
        "dataset_version": DATASET_VERSION,
        "total_cases": total,
        "statistical_caveat": (
            "Synthetic offline regression fixture (n=12) with mocked retrieval/LLM responses; "
            "measures gating & abstention policy mechanics rather than live embedding accuracy."
        ),
        "naive_rag_baseline": {
            "answer_coverage": round(naive_answered_on_answerable / answerable_total, 4),
            "correct_abstention_rate": round(naive_correct_abstention / unanswerable_total, 4),
            "false_abstention_rate": round(naive_false_abstention / answerable_total, 4),
            "unsupported_answer_rate": round(naive_unsupported / total, 4),
        },
        "gated_chatbot": {
            "answer_coverage": round(gated_answered_on_answerable / answerable_total, 4),
            "abstention_rate": round(gated_abstained / total, 4),
            "correct_abstention_rate": round(gated_correct_abstention / unanswerable_total, 4),
            "false_abstention_rate": round(gated_false_abstention / answerable_total, 4),
            "grounded_answer_rate": (
                round(gated_grounded / gated_answered_on_answerable, 4)
                if gated_answered_on_answerable
                else 0.0
            ),
            "unsupported_answer_rate": round(gated_unsupported / total, 4),
            "adversarial_invalid_citation_abstention_rate": (
                round(adversarial_abstained / adversarial_total, 4)
                if adversarial_total
                else None
            ),
            "language_breakdown": lang_breakdown,
        },
    }


def run_all_offline_evaluations() -> dict[str, Any]:
    """Run both ASAG and Chatbot offline benchmarks and return combined JSON report."""
    return {
        "dataset_version": DATASET_VERSION,
        "asag": run_asag_offline_evaluation(),
        "chatbot": run_chatbot_offline_evaluation(),
    }


if __name__ == "__main__":
    print(json.dumps(run_all_offline_evaluations(), indent=2, ensure_ascii=False))
