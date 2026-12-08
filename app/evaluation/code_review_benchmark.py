"""
Reproducible offline evaluation runner for AI-M4 static code pre-checks.

Measures deterministic syntax detection, heuristic rule precision/recall/F1,
false-positive rate on benign & trap inputs, and AI contradiction guardrails.
"""

import json
from typing import Any
from unittest.mock import patch

from app.core.exceptions import AIResponseError
from app.evaluation.code_review_eval_dataset import (
    DATASET_VERSION,
    STATIC_CODE_EVAL_CASES,
)
from app.services.code_review_service import code_review_service
from app.services.static_code_analyzer import analyze_code_statically


def run_static_code_review_evaluation() -> dict[str, Any]:
    """Run deterministic offline benchmark over the synthetic code-review dataset."""
    syntax_cases_total = 0
    syntax_cases_correct = 0

    tp = 0
    fp = 0
    fn = 0
    benign_cases_total = 0
    benign_false_positive_cases = 0
    malformed_handled = 0
    malformed_total = 0

    for case in STATIC_CODE_EVAL_CASES:
        if case.expect_value_error:
            malformed_total += 1
            try:
                analyze_code_statically(case.code, language=case.language)
            except ValueError:
                malformed_handled += 1
            continue

        report = analyze_code_statically(case.code, language=case.language)

        if case.category == "edge_malformed":
            malformed_total += 1
            actual_ids = tuple(
                f.rule_id
                for f in (*report.syntax_findings, *report.static_analysis_findings)
            )
            if (
                report.static_analysis_supported == case.expected_supported
                and report.syntax_valid == case.expected_syntax_valid
                and set(actual_ids) == set(case.expected_rule_ids)
            ):
                malformed_handled += 1
            continue

        if case.expected_syntax_valid is not None:
            syntax_cases_total += 1
            if report.syntax_valid == case.expected_syntax_valid:
                syntax_cases_correct += 1

        expected_heuristics = {
            r for r in case.expected_rule_ids if not r.startswith("PY_SYNTAX_") and not r.startswith("PY_MALFORMED_")
        }
        predicted_heuristics = {f.rule_id for f in report.static_analysis_findings}

        tp += len(expected_heuristics & predicted_heuristics)
        fp += len(predicted_heuristics - expected_heuristics)
        fn += len(expected_heuristics - predicted_heuristics)

        if case.category in ("valid_python", "benign_fp_trap"):
            benign_cases_total += 1
            if predicted_heuristics:
                benign_false_positive_cases += 1

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 1.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 1.0
    f1 = (
        round((2 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    benign_fpr = (
        round(benign_false_positive_cases / benign_cases_total, 4)
        if benign_cases_total > 0
        else 0.0
    )

    # Test structured AI non-contradiction guardrail on syntax error vs valid syntax
    guardrail_checks = 0
    guardrail_rejected = 0
    contradictory_cases = [
        (
            "def broken(x)\n    return x\n",
            {
                "detected_language": "Python",
                "overall_assessment": "correct",
                "summary": "Looks fine.",
                "findings": [],
                "suggested_improvements": [],
            },
        ),
        (
            "def valid(x):\n    return x\n",
            {
                "detected_language": "Python",
                "overall_assessment": "syntax_invalid",
                "summary": "Syntax invalid.",
                "findings": [],
                "suggested_improvements": [],
            },
        ),
    ]
    for code_snippet, bad_ai_json in contradictory_cases:
        guardrail_checks += 1
        with patch(
            "app.services.code_review_service.gemini_service.generate_for_task",
            return_value=json.dumps(bad_ai_json),
        ):
            try:
                code_review_service.review_code_structured(code_snippet, language="Python")
            except AIResponseError:
                guardrail_rejected += 1

    return {
        "dataset_version": DATASET_VERSION,
        "total_cases": len(STATIC_CODE_EVAL_CASES),
        "statistical_caveat": (
            "Synthetic offline benchmark (n=14) evaluating deterministic Python AST "
            "rules and mocked LLM guardrails; does NOT establish real-world accuracy "
            "or live LLM review quality."
        ),
        "syntax_detection_accuracy": (
            round(syntax_cases_correct / syntax_cases_total, 4)
            if syntax_cases_total > 0
            else None
        ),
        "heuristic_static_metrics": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "benign_false_positive_rate": benign_fpr,
        },
        "malformed_and_edge_pass_rate": (
            round(malformed_handled / malformed_total, 4)
            if malformed_total > 0
            else None
        ),
        "ai_contradiction_guardrail_rejection_rate": (
            round(guardrail_rejected / guardrail_checks, 4)
            if guardrail_checks > 0
            else None
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_static_code_review_evaluation(), indent=2))
