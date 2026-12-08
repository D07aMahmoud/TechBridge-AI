import json
from unittest.mock import patch

import pytest

from app.core.exceptions import AIProviderError, AIResponseError
from app.evaluation.code_review_benchmark import run_static_code_review_evaluation
from app.services.code_review_service import code_review_service
from app.services.static_code_analyzer import (
    StaticAnalyzerConfig,
    analyze_code_statically,
)


def test_ast_syntax_detection_reports_line_and_column():
    report = analyze_code_statically(
        "def broken(x)\n    return x\n",
        language="Python",
    )

    assert report.static_analysis_supported is True
    assert report.syntax_valid is False
    assert len(report.syntax_findings) == 1
    finding = report.syntax_findings[0]
    assert finding.rule_id == "PY_SYNTAX_ERROR"
    assert finding.severity == "error"
    assert finding.confidence == "confirmed"
    assert finding.line == 1
    assert finding.column is not None and finding.column >= 1


def test_configurable_heuristic_checks_and_confidence_distinction():
    code = (
        "def f(items=[]):\n"
        "    try:\n"
        "        return eval('1+1')\n"
        "    except:\n"
        "        return items\n"
    )
    default_report = analyze_code_statically(code, language="Python")
    rule_ids = {f.rule_id for f in default_report.static_analysis_findings}
    assert {"PY_DANGEROUS_CALL", "PY_BARE_EXCEPT", "PY_MUTABLE_DEFAULT_ARG"} <= rule_ids
    assert all(f.confidence == "heuristic" for f in default_report.static_analysis_findings)

    disabled_cfg = StaticAnalyzerConfig(
        check_dangerous_calls=False,
        check_bare_except=False,
        check_mutable_defaults=False,
    )
    disabled_report = analyze_code_statically(
        code,
        language="Python",
        config=disabled_cfg,
    )
    assert disabled_report.static_analysis_findings == ()


def test_benign_comments_strings_and_safe_calls_produce_zero_false_positives():
    benign = (
        "# Warning: never call eval(), exec(), or subprocess.run(..., shell=True)\n"
        "import subprocess\n"
        "def helper(items=None):\n"
        "    msg = 'os.system(\"rm -rf\") is dangerous'\n"
        "    if items is None:\n"
        "        items = []\n"
        "    subprocess.run(['echo', msg], shell=False, check=True)\n"
        "    return items\n"
    )
    report = analyze_code_statically(benign, language="Python")
    assert report.syntax_valid is True
    assert report.static_analysis_findings == ()


def test_submitted_code_is_never_executed(tmp_path):
    canary_file = tmp_path / "executed.txt"
    payload = (
        f"import pathlib\n"
        f"pathlib.Path({str(canary_file)!r}).write_text('PWNED')\n"
        "raise RuntimeError('Should never run')\n"
    )

    report = analyze_code_statically(payload, language="Python")
    assert report.syntax_valid is True
    assert not canary_file.exists()

    ai_json = {
        "detected_language": "Python",
        "overall_assessment": "has_issues",
        "summary": "Writes a file and raises RuntimeError.",
        "findings": [],
        "suggested_improvements": ["Avoid unconditional RuntimeError."],
    }
    with patch(
        "app.services.code_review_service.gemini_service.generate_for_task",
        return_value=json.dumps(ai_json),
    ):
        structured = code_review_service.review_code_structured(
            payload,
            language="Python",
        )
    assert structured["status"] == "success"
    assert not canary_file.exists()


def test_malformed_oversized_and_deeply_nested_inputs_handled_safely():
    with pytest.raises(ValueError):
        analyze_code_statically("   \n ", language="Python")

    null_report = analyze_code_statically("x = 1\x00\n", language="Python")
    assert null_report.syntax_valid is False
    assert null_report.syntax_findings[0].rule_id == "PY_MALFORMED_NULL_BYTE"

    oversized = "x = 1\n" * 100
    tight_cfg = StaticAnalyzerConfig(max_code_chars=100, max_code_lines=10)
    size_report = analyze_code_statically(oversized, language="Python", config=tight_cfg)
    assert size_report.truncated_or_rejected is True
    assert size_report.static_analysis_findings[0].rule_id == "CODE_SIZE_LIMIT"

    deep_nesting = "(" * 5000 + "1" + ")" * 5000
    deep_report = analyze_code_statically(deep_nesting, language="Python")
    assert deep_report.syntax_valid is False
    assert deep_report.syntax_findings[0].rule_id in {"PY_SYNTAX_ERROR", "PY_MALFORMED_AST"}


def test_non_python_and_auto_detect_skip_python_ast_safely():
    js_report = analyze_code_statically("console.log('Hello');", language="JavaScript")
    assert js_report.static_analysis_supported is False
    assert js_report.syntax_valid is None

    auto_js = analyze_code_statically("console.log('Hello');", language=None)
    assert auto_js.static_analysis_supported is False


def test_structured_code_review_integration_and_contradiction_guardrails():
    ai_valid = {
        "detected_language": "Python",
        "overall_assessment": "has_issues",
        "summary": "Syntax error on line 1 missing colon.",
        "findings": [
            {
                "title": "Missing colon",
                "category": "syntax",
                "severity": "error",
                "line": 1,
                "column": 14,
                "explanation": "Function header requires a trailing colon.",
                "suggested_remediation": "Add ':' after def f(x).",
                "confirmed": True,
            }
        ],
        "suggested_improvements": ["Fix the syntax error on line 1."],
        "improved_code": "def f(x):\n    return x",
    }

    with patch(
        "app.services.code_review_service.gemini_service.generate_for_task",
        return_value=json.dumps(ai_valid),
    ):
        res = code_review_service.review_code_structured(
            "def f(x)\n    return x\n",
            language="Python",
        )

    assert res["status"] == "syntax_error_detected"
    assert res["syntax_valid"] is False
    assert res["overall_severity"] == "error"
    assert res["confidence"]["static_syntax"] == "confirmed"
    assert res["confidence"]["ai_review"] == "uncalibrated"

    # Contradictory AI claiming syntax_invalid when AST succeeded must be rejected
    bad_ai = {
        "detected_language": "Python",
        "overall_assessment": "syntax_invalid",
        "summary": "Broken syntax",
        "findings": [],
        "suggested_improvements": [],
    }
    with patch(
        "app.services.code_review_service.gemini_service.generate_for_task",
        return_value=json.dumps(bad_ai),
    ):
        with pytest.raises(AIResponseError):
            code_review_service.review_code_structured(
                "def ok(x):\n    return x + 1\n",
                language="Python",
            )


def test_structured_review_fallback_on_provider_error_and_prompt_injection():
    with patch(
        "app.services.code_review_service.gemini_service.generate_for_task",
        side_effect=AIProviderError("Service unavailable"),
    ):
        with pytest.raises(AIProviderError):
            code_review_service.review_code_structured("def ok(x):\n    return x\n", language="Python")

        fallback = code_review_service.review_code_structured(
            "def f(x=[]):\n    return x\n",
            language="Python",
            fallback_on_ai_error=True,
        )

    assert fallback["status"] == "ai_unavailable_static_only"
    assert fallback["syntax_valid"] is True
    assert fallback["static_analysis_findings"][0]["rule_id"] == "PY_MUTABLE_DEFAULT_ARG"
    assert fallback["confidence"]["ai_review"] == "unavailable"


def test_review_code_legacy_prompt_includes_static_prechecks():
    captured: list[str] = []

    def fake_gen(prompt: str) -> str:
        captured.append(prompt)
        return "Language: Python\nSyntax error detected on line 1."

    with patch(
        "app.services.code_review_service.gemini_service.generate_response",
        side_effect=fake_gen,
    ):
        out = code_review_service.review_code(
            code="def bad(x)\n    return x\n",
            language="Python",
        )

    assert "Syntax error" in out
    assert "DETERMINISTIC STATIC PRE-CHECKS" in captured[0]
    assert "PY_SYNTAX_ERROR" in captured[0]


def test_oversized_code_never_reaches_llm_prompt():
    oversized = "x = 1\n" * 100
    tight_cfg = StaticAnalyzerConfig(max_code_chars=100, max_code_lines=10)

    with patch(
        "app.services.code_review_service.gemini_service.generate_for_task",
        side_effect=AssertionError("LLM must not be called for oversized code"),
    ):
        structured = code_review_service.review_code_structured(
            oversized,
            language="Python",
            analyzer_config=tight_cfg,
        )
        assert structured["status"] == "input_rejected"
        assert structured["confidence"]["ai_review"] == "skipped_input_rejected"

        with pytest.raises(ValueError, match="size"):
            code_review_service.review_code(
                oversized,
                language="Python",
                analyzer_config=tight_cfg,
            )


def test_legacy_review_code_rejects_contradictory_ai_responses():
    with patch(
        "app.services.code_review_service.gemini_service.generate_response",
        return_value="Python code is correct with no errors.",
    ):
        with pytest.raises(AIResponseError):
            code_review_service.review_code(
                code="def broken(x)\n    return x\n",
                language="Python",
            )

    with patch(
        "app.services.code_review_service.gemini_service.generate_response",
        return_value=json.dumps({
            "detected_language": "Python",
            "overall_assessment": "correct",
            "summary": "No issues.",
            "findings": [],
            "suggested_improvements": [],
        }),
    ):
        with pytest.raises(AIResponseError):
            code_review_service.review_code(
                code="def broken(x)\n    return x\n",
                language="Python",
            )


def test_static_code_review_benchmark_metrics():
    report = run_static_code_review_evaluation()
    assert report["dataset_version"] == "ai_m4_static_code_v1"
    assert report["syntax_detection_accuracy"] == 1.0
    assert report["heuristic_static_metrics"]["precision"] == 1.0
    assert report["heuristic_static_metrics"]["recall"] == 1.0
    assert report["heuristic_static_metrics"]["benign_false_positive_rate"] == 0.0
    assert report["malformed_and_edge_pass_rate"] == 1.0
    assert report["ai_contradiction_guardrail_rejection_rate"] == 1.0
