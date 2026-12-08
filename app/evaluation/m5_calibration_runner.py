"""
Unified AI-M5 Evaluation & Calibration Runner across all 6 TechBridge AI areas:
1. RAG Retrieval (Recall@K, MRR, relevance distance calibration)
2. Answer Assessment / ASAG (MAE, RMSE, Pearson r, QWK, Weighted F1, band calibration)
3. Automated Code Review (syntax accuracy, precision, recall, F1, benign FPR, severity agreement)
4. Chatbot Grounding (factual coverage, citation grounding, unsupported claims, bilingual breakdown)
5. Performance Analytics (deterministic MAE, band/progress accuracy, threshold stability)
6. LLM Providers (quality, latency, token usage, cost accounting)

Enforces strict provenance tagging and refuses to claim pilot readiness or
calibration completion on synthetic fixtures.
"""

import argparse
import json
from pathlib import Path
import random
import tempfile
from typing import Any
from unittest.mock import patch

import chromadb
from docx import Document

from app.evaluation.benchmark_runner import compute_qwk, compute_weighted_f1
from app.evaluation.bilingual_eval_dataset import ASAG_EVAL_CASES, CHATBOT_EVAL_CASES
from app.evaluation.calibration_metrics import (
    MIN_CALIBRATION_SAMPLES,
    MIN_RETRIEVAL_CALIBRATION_SAMPLES,
    calibrate_exam_score_bands,
    calibrate_retrieval_distances,
    compute_adjacent_agreement,
    compute_mae,
    compute_pearson_r,
    compute_rmse,
    compute_threshold_stability,
)
from app.evaluation.code_review_eval_dataset import STATIC_CODE_EVAL_CASES
from app.evaluation.provider_comparison import compare_llm_providers
from app.rag.rag_pipeline import rag_pipeline
from app.schemas.evaluation_schema import (
    CalibrationDatasetBundle,
    ChatbotEvalRecord,
    CodeReviewEvalRecord,
    DataProvenance,
    ExamEvalRecord,
    PerformanceEvalRecord,
    RagCorpusDocument,
    RagEvalRecord,
    load_and_validate_dataset,
    validate_anonymization,
)
from app.services.chatbot_service import chatbot_service
from app.services.code_review_service import code_review_service
from app.services.exam_analysis_service import exam_analysis_service
from app.services.performance_analysis_service import performance_analysis_service
from app.services.vector_store import vector_store
from tests.test_retrieval_benchmark import (
    CORPUS_DOCUMENTS,
    EVAL_QUERIES,
    coarse_concept_embedding,
)


def build_synthetic_m5_bundle(seed: int = 42) -> CalibrationDatasetBundle:
    """Build a seeded, reproducible synthetic evaluation bundle across all 6 areas."""
    rng = random.Random(seed)

    rag_corpus = [
        RagCorpusDocument(
            course_id="m5_eval_course",
            document_id=doc_id,
            paragraphs=list(paragraphs),
        )
        for doc_id, paragraphs in CORPUS_DOCUMENTS
    ]
    rag_records = [
        RagEvalRecord(
            query_id=f"rag_{idx:02d}",
            course_id="m5_eval_course",
            language="ar" if any("\u0600" <= ch <= "\u06FF" for ch in q) else "en",
            question=q,
            expected_document_ids=[expected_doc],
            expected_evidence_substrings=[expected_ev],
        )
        for idx, (q, expected_doc, expected_ev) in enumerate(EVAL_QUERIES, start=1)
    ]
    rng.shuffle(rag_records)

    exam_records = [
        ExamEvalRecord(
            case_id=c.case_id,
            language=c.language,
            question=c.question,
            student_answer=c.student_answer,
            reference_answer=c.reference_answer,
            human_score=float(c.expected_score),
            human_label=c.expected_result,
            rubric=c.rubric,
            mock_llm_response=c.mock_llm_response,
        )
        for c in ASAG_EVAL_CASES
        if not c.expect_value_error
        and c.expected_score is not None
        and c.expected_result is not None
    ]

    code_records: list[CodeReviewEvalRecord] = []
    for c in STATIC_CODE_EVAL_CASES:
        if c.expect_value_error or c.language != "Python":
            continue
        if c.expected_syntax_valid is False:
            sev = "error"
            summary = "Python syntax or malformed input error."
        elif "PY_DANGEROUS_CALL" in c.expected_rule_ids or "PY_SUBPROCESS_SHELL_TRUE" in c.expected_rule_ids:
            sev = "high"
            summary = "Heuristic dangerous call or shell=True pattern."
        elif c.expected_rule_ids:
            sev = "medium"
            summary = "Heuristic code quality or deserialization warning."
        else:
            sev = "info"
            summary = "Valid clean Python."

        code_records.append(
            CodeReviewEvalRecord(
                case_id=c.case_id,
                language=c.language,
                code=c.code,
                human_has_syntax_error=(c.expected_syntax_valid is False),
                human_rule_ids=list(c.expected_rule_ids),
                human_severity=sev,  # type: ignore[arg-type]
                human_issues_summary=summary,
                mock_llm_response={
                    "detected_language": "Python",
                    "overall_assessment": "syntax_invalid" if c.expected_syntax_valid is False else ("has_issues" if c.expected_rule_ids else "correct"),
                    "summary": summary,
                    "findings": [],
                    "suggested_improvements": [],
                },
            )
        )

    expected_facts_by_case: dict[str, list[str]] = {
        "chat_01_en_direct": ["left join", "null"],
        "chat_02_en_paraphrase": ["left join"],
        "chat_03_en_partial": ["event loop", "time.sleep"],
        "chat_10_ar_direct": ["الفهرسة"],
        "chat_12_mixed_direct": ["argon2id", "salt"],
    }

    chatbot_records = [
        ChatbotEvalRecord(
            case_id=c.case_id,
            language=c.language,
            course_id=c.course_id,
            question=c.question,
            contexts=list(c.retrieved_contexts),
            sources=list(c.retrieved_sources),
            signals=list(c.retrieved_signals) if c.retrieved_signals is not None else None,
            human_answerable=not c.should_abstain,
            expected_facts=expected_facts_by_case.get(c.case_id, []),
            mock_llm_answer=c.mock_llm_answer,
        )
        for c in CHATBOT_EVAL_CASES
    ]

    perf_records = [
        PerformanceEvalRecord(
            case_id="perf_01_improving_good",
            payload={
                "student_id": "anon_stu_001",
                "grades": [
                    {"subject": "Database", "score": 65, "max_score": 100},
                    {"subject": "Python", "score": 90, "max_score": 100},
                ],
                "submissions": [{"assignment": "Lab1", "status": "submitted", "score": 65}],
                "recurring_errors": ["SQL JOIN"],
                "previous_performance": {"average_score": 55},
            },
            human_overall_band="Good",
            human_progress="Improving",
            expected_average_score=77.5,
            mock_llm_response={
                "student_id": "anon_stu_001",
                "overall_performance": "Good",
                "average_score": 77.5,
                "strengths": ["Python"],
                "weaknesses": ["SQL"],
                "recurring_issues": ["SQL JOIN"],
                "progress": "Improving",
                "recommendations": ["Practice JOINs"],
                "summary": "Improving overall.",
            },
        ),
        PerformanceEvalRecord(
            case_id="perf_02_declining_avg",
            payload={
                "student_id": "anon_stu_002",
                "grades": [
                    {"subject": "Algorithms", "score": 32, "max_score": 50},
                    {"subject": "SQL", "score": 60, "max_score": 100},
                ],
                "submissions": [{"assignment": "HW1", "status": "missing"}],
                "previous_performance": {"average_score": 78},
            },
            human_overall_band="Average",
            human_progress="Declining",
            expected_average_score=62.0,
            mock_llm_response={
                "student_id": "anon_stu_002",
                "overall_performance": "Average",
                "average_score": 62.0,
                "strengths": [],
                "weaknesses": ["Missing HW1"],
                "recurring_issues": [],
                "progress": "Declining",
                "recommendations": ["Submit pending assignments"],
                "summary": "Score declined compared to previous average.",
            },
        ),
        PerformanceEvalRecord(
            case_id="perf_03_excellent_stable",
            payload={
                "student_id": "anon_stu_003",
                "grades": [{"subject": "Python", "score": 95, "max_score": 100}],
                "previous_performance": {"average_score": 94},
            },
            human_overall_band="Excellent",
            human_progress="Stable",
            expected_average_score=95.0,
            mock_llm_response={
                "student_id": "anon_stu_003",
                "overall_performance": "Excellent",
                "average_score": 95.0,
                "strengths": ["Python mastery"],
                "weaknesses": [],
                "recurring_issues": [],
                "progress": "Stable",
                "recommendations": ["Continue advanced exercises"],
                "summary": "Consistent excellent performance.",
            },
        ),
        PerformanceEvalRecord(
            case_id="perf_04_no_grades_insufficient",
            payload={
                "student_id": "anon_stu_004",
                "submissions": [{"assignment": "Lab1", "status": "submitted"}],
                "recurring_errors": ["Syntax error"],
            },
            human_overall_band="Insufficient Data",
            human_progress="Unknown",
            expected_average_score=None,
            mock_llm_response={
                "student_id": "anon_stu_004",
                "overall_performance": "Insufficient Data",
                "average_score": None,
                "strengths": ["Submitted Lab1"],
                "weaknesses": [],
                "recurring_issues": ["Syntax error"],
                "progress": "Unknown",
                "recommendations": ["Complete graded quiz"],
                "summary": "No graded items available.",
            },
        ),
    ]

    bundle = CalibrationDatasetBundle(
        provenance=DataProvenance(
            source_type="synthetic_mock_fixture",
            dataset_name="techbridge_m5_synthetic_bundle",
            dataset_version="ai_m5_v1",
            seed=seed,
            annotator_notes=(
                "Synthetic fallback fixtures constructed from AI-M1/M3/M4 regression "
                "cases because no human-labeled TechBridge dataset exists in repository."
            ),
            is_calibrated_ground_truth=False,
        ),
        rag_corpus=rag_corpus,
        rag_records=rag_records,
        exam_records=exam_records,
        code_review_records=code_records,
        chatbot_records=chatbot_records,
        performance_records=perf_records,
    )
    validate_anonymization(bundle)
    return bundle


def _evaluate_rag(bundle: CalibrationDatasetBundle, is_real: bool) -> dict[str, Any]:
    if not bundle.rag_records:
        return {"sample_count": 0, "status": "no_records"}

    with tempfile.TemporaryDirectory(
        prefix="tb_m5_rag_", ignore_cleanup_errors=True
    ) as tmp_dir:
        tmp_path = Path(tmp_dir)
        client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
        collection = client.get_or_create_collection(
            name="techbridge_knowledge",
            metadata={"hnsw:space": "cosine"},
        )

        with (
            patch.object(vector_store, "_client", client),
            patch.object(vector_store, "_collection", collection),
            patch(
                "app.rag.rag_pipeline.embedding_service.generate_embeddings",
                side_effect=lambda texts: [coarse_concept_embedding(t) for t in texts],
            ),
            patch(
                "app.rag.rag_pipeline.embedding_service.generate_embedding",
                side_effect=coarse_concept_embedding,
            ),
        ):
            for doc in bundle.rag_corpus:
                docx_path = tmp_path / f"{doc.course_id}_{doc.document_id}.docx"
                d = Document()
                for p in doc.paragraphs:
                    d.add_paragraph(p)
                d.save(docx_path)
                rag_pipeline.ingest_document(
                    file_path=str(docx_path),
                    course_id=doc.course_id,
                    document_id=doc.document_id,
                    instructor_id="eval_instructor",
                    chunk_size=180,
                    chunk_overlap=30,
                )

            hits_at_3 = 0
            hits_at_5 = 0
            mrr_sum = 0.0
            relevant_distances: list[float] = []
            irrelevant_distances: list[float] = []

            for rec in bundle.rag_records:
                res = rag_pipeline.retrieve_context_with_signals(
                    question=rec.question,
                    course_id=rec.course_id,
                    n_results=5,
                )
                found_rank: int | None = None
                for rank, (text, meta, sig) in enumerate(
                    zip(res["context"], res["sources"], res["signals"]),
                    start=1,
                ):
                    doc_match = meta.get("document_id") in rec.expected_document_ids
                    ev_match = (
                        not rec.expected_evidence_substrings
                        or any(sub in text for sub in rec.expected_evidence_substrings)
                    )
                    is_rel = doc_match and ev_match
                    dist = sig.get("dense_distance")
                    if isinstance(dist, (int, float)):
                        if is_rel:
                            relevant_distances.append(float(dist))
                        else:
                            irrelevant_distances.append(float(dist))

                    if is_rel and found_rank is None:
                        found_rank = rank

                if found_rank is not None:
                    if found_rank <= 3:
                        hits_at_3 += 1
                    if found_rank <= 5:
                        hits_at_5 += 1
                    mrr_sum += 1.0 / found_rank

    n = len(bundle.rag_records)
    return {
        "sample_count": n,
        "embedding_mode": "offline_coarse_concept_projection",
        "recall_at_3": round(hits_at_3 / n, 4),
        "recall_at_5": round(hits_at_5 / n, 4),
        "mrr_at_5": round(mrr_sum / n, 4),
        "distance_calibration": calibrate_retrieval_distances(
            relevant_distances,
            irrelevant_distances,
            is_real_data=is_real,
        ),
    }


def _evaluate_exam_assessment(bundle: CalibrationDatasetBundle, is_real: bool) -> dict[str, Any]:
    if not bundle.exam_records:
        return {"sample_count": 0, "status": "no_records"}

    human_scores: list[float] = []
    ai_scores: list[float] = []
    human_labels: list[str] = []
    ai_labels: list[str] = []
    human_review_flags = 0

    for rec in bundle.exam_records:
        mock_payload = rec.mock_llm_response or {
            "result": rec.human_label,
            "answer_score": int(round(rec.human_score)),
            "evaluation_confidence": 80,
            "correct_points": ["Evaluated."],
            "mistakes": [],
            "correct_answer": rec.reference_answer or "N/A",
            "explanation": "Evaluated.",
            "suggested_improvement": "None.",
        }
        with patch(
            "app.services.exam_analysis_service.gemini_service.generate_for_task",
            return_value=json.dumps(mock_payload),
        ):
            res = exam_analysis_service.analyze_answer(
                question=rec.question,
                student_answer=rec.student_answer,
                reference_answer=rec.reference_answer,
                rubric=rec.rubric,
            )

        human_scores.append(float(rec.human_score))
        ai_scores.append(float(res["analysis"]["answer_score"]))
        human_labels.append(rec.human_label)
        ai_labels.append(res["analysis"]["result"])
        if res["assessment_reliability"]["human_review_recommended"]:
            human_review_flags += 1

    n = len(human_scores)
    exact_label_agreement = round(
        sum(1 for h, a in zip(human_labels, ai_labels) if h == a) / n, 4
    )
    return {
        "sample_count": n,
        "mae": compute_mae(human_scores, ai_scores),
        "rmse": compute_rmse(human_scores, ai_scores),
        "pearson_r": compute_pearson_r(human_scores, ai_scores),
        "qwk": compute_qwk(human_labels, ai_labels),
        "weighted_f1": compute_weighted_f1(human_labels, ai_labels),
        "exact_label_agreement": exact_label_agreement,
        "adjacent_score_agreement_within_10pt": compute_adjacent_agreement(
            human_scores, ai_scores, tolerance=10.0
        ),
        "human_review_rate": round(human_review_flags / n, 4),
        "band_calibration": calibrate_exam_score_bands(
            human_scores, human_labels, is_real_data=is_real
        ),
    }


def _evaluate_code_review(bundle: CalibrationDatasetBundle) -> dict[str, Any]:
    if not bundle.code_review_records:
        return {"sample_count": 0, "status": "no_records"}

    syntax_total = 0
    syntax_correct = 0
    tp = fp = fn = 0
    benign_total = 0
    benign_fp = 0
    severity_matches = 0

    for rec in bundle.code_review_records:
        mock_payload = rec.mock_llm_response or {
            "detected_language": rec.language or "Python",
            "overall_assessment": "syntax_invalid" if rec.human_has_syntax_error else "correct",
            "summary": rec.human_issues_summary or "Reviewed.",
            "findings": [],
            "suggested_improvements": [],
        }
        with patch(
            "app.services.code_review_service.gemini_service.generate_for_task",
            return_value=json.dumps(mock_payload),
        ):
            res = code_review_service.review_code_structured(
                code=rec.code,
                language=rec.language,
            )

        if rec.human_has_syntax_error is not None and res["syntax_valid"] is not None:
            syntax_total += 1
            if (not res["syntax_valid"]) == rec.human_has_syntax_error:
                syntax_correct += 1

        expected_heur = {
            r for r in rec.human_rule_ids if not r.startswith(("PY_SYNTAX_", "PY_MALFORMED_"))
        }
        pred_heur = {f["rule_id"] for f in res["static_analysis_findings"]}
        tp += len(expected_heur & pred_heur)
        fp += len(pred_heur - expected_heur)
        fn += len(expected_heur - pred_heur)

        if not rec.human_has_syntax_error and not expected_heur:
            benign_total += 1
            if pred_heur:
                benign_fp += 1

        if res["overall_severity"] == rec.human_severity:
            severity_matches += 1

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 1.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 1.0
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    n = len(bundle.code_review_records)

    return {
        "sample_count": n,
        "code_executed": False,
        "syntax_detection_accuracy": round(syntax_correct / syntax_total, 4) if syntax_total else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": round(benign_fp / benign_total, 4) if benign_total else 0.0,
        "severity_agreement": round(severity_matches / n, 4),
    }


def _evaluate_chatbot(bundle: CalibrationDatasetBundle) -> dict[str, Any]:
    if not bundle.chatbot_records:
        return {"sample_count": 0, "status": "no_records"}

    answerable_total = sum(1 for r in bundle.chatbot_records if r.human_answerable)
    unanswerable_total = sum(1 for r in bundle.chatbot_records if not r.human_answerable)

    correct_abstentions = 0
    false_abstentions = 0
    grounded_answers = 0
    factual_hits = 0
    unsupported_answers = 0
    by_lang: dict[str, list[bool]] = {"en": [], "ar": [], "mixed": []}

    for rec in bundle.chatbot_records:
        mock_ret = {
            "question": rec.question,
            "course_id": rec.course_id,
            "context": rec.contexts,
            "sources": rec.sources,
            "signals": rec.signals,
        }
        with (
            patch("app.services.chatbot_service.rag_pipeline.retrieve_context", return_value=mock_ret),
            patch(
                "app.services.chatbot_service.gemini_service.generate_for_task",
                return_value=rec.mock_llm_answer or "Fallback answer.",
            ),
        ):
            res = chatbot_service.ask_question(rec.question, rec.course_id)

        abstained = bool(res.get("abstained"))
        if rec.human_answerable:
            if abstained:
                false_abstentions += 1
                by_lang[rec.language].append(False)
            else:
                is_grounded = bool(res.get("grounding", {}).get("grounded"))
                if is_grounded:
                    grounded_answers += 1
                else:
                    unsupported_answers += 1
                ans_lower = res["answer"].lower()
                fact_ok = all(f.lower() in ans_lower for f in rec.expected_facts)
                if fact_ok:
                    factual_hits += 1
                by_lang[rec.language].append(is_grounded and fact_ok)
        else:
            if abstained:
                correct_abstentions += 1
                by_lang[rec.language].append(True)
            else:
                unsupported_answers += 1
                by_lang[rec.language].append(False)

    n = len(bundle.chatbot_records)
    return {
        "sample_count": n,
        "factual_correctness_on_answerable": (
            round(factual_hits / answerable_total, 4) if answerable_total else None
        ),
        "citation_grounding_rate": (
            round(grounded_answers / answerable_total, 4) if answerable_total else None
        ),
        "correct_abstention_rate": (
            round(correct_abstentions / unanswerable_total, 4) if unanswerable_total else None
        ),
        "false_abstention_rate": (
            round(false_abstentions / answerable_total, 4) if answerable_total else None
        ),
        "unsupported_claim_rate": round(unsupported_answers / n, 4),
        "bilingual_pass_rate": {
            lang: (round(sum(1 for x in vals if x) / len(vals), 4) if vals else None)
            for lang, vals in by_lang.items()
        },
    }


def _evaluate_performance_analytics(bundle: CalibrationDatasetBundle) -> dict[str, Any]:
    if not bundle.performance_records:
        return {"sample_count": 0, "status": "no_records"}

    expected_avgs: list[float] = []
    computed_avgs: list[float] = []
    band_hits = 0
    progress_hits = 0

    for rec in bundle.performance_records:
        mock_payload = rec.mock_llm_response or {
            "student_id": rec.payload["student_id"],
            "overall_performance": rec.human_overall_band,
            "average_score": rec.expected_average_score,
            "strengths": [],
            "weaknesses": [],
            "recurring_issues": [],
            "progress": rec.human_progress,
            "recommendations": [],
            "summary": "Summary.",
        }
        with patch(
            "app.services.performance_analysis_service.gemini_service.generate_response",
            return_value=json.dumps(mock_payload),
        ):
            res = performance_analysis_service.analyze_performance(rec.payload)

        metrics = res["metrics"]
        if rec.expected_average_score is not None and metrics["average_score"] is not None:
            expected_avgs.append(float(rec.expected_average_score))
            computed_avgs.append(float(metrics["average_score"]))
        if metrics["overall_performance"] == rec.human_overall_band:
            band_hits += 1
        if metrics["progress"] == rec.human_progress:
            progress_hits += 1

    n = len(bundle.performance_records)
    return {
        "sample_count": n,
        "average_score_mae": compute_mae(expected_avgs, computed_avgs),
        "band_accuracy": round(band_hits / n, 4),
        "progress_accuracy": round(progress_hits / n, 4),
        "threshold_stability": compute_threshold_stability(computed_avgs, perturbation=1.0),
    }


def evaluate_pilot_readiness(
    bundle: CalibrationDatasetBundle,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Strict readiness gate: blocks pilot sign-off unless calibrated on real labeled data."""
    blockers: list[str] = []

    if bundle.provenance.source_type != "human_labeled_real":
        blockers.append(
            "Dataset provenance is synthetic_mock_fixture; human_labeled_real data is required."
        )
    if not bundle.provenance.is_calibrated_ground_truth:
        blockers.append("Dataset is not marked as calibrated ground truth.")

    if len(bundle.exam_records) < MIN_CALIBRATION_SAMPLES:
        blockers.append(
            f"Answer assessment has {len(bundle.exam_records)} samples; minimum {MIN_CALIBRATION_SAMPLES} real labeled items required."
        )
    if len(bundle.rag_records) < MIN_RETRIEVAL_CALIBRATION_SAMPLES:
        blockers.append(
            f"RAG evaluation has {len(bundle.rag_records)} queries; minimum {MIN_RETRIEVAL_CALIBRATION_SAMPLES} real queries required."
        )

    rag_cal = metrics["rag"].get("distance_calibration", {})
    if not rag_cal.get("calibrated"):
        blockers.append("RAG cosine-distance abstention thresholds remain uncalibrated.")

    band_cal = metrics["exam_assessment"].get("band_calibration", {})
    if not band_cal.get("calibrated"):
        blockers.append("ASAG score-band thresholds (35/85) remain uncalibrated on real human labels.")

    if metrics["providers"].get("allow_live_calls") is False:
        blockers.append(
            "Live LLM provider quality/latency/cost comparison was not run (offline policy)."
        )

    return {
        "ready_for_controlled_pilot": len(blockers) == 0,
        "status": "APPROVED_FOR_CONTROLLED_PILOT" if not blockers else "NOT_READY_REQUIRES_REAL_CALIBRATION",
        "blocking_gaps": blockers,
    }


def run_m5_calibration_suite(
    dataset_path: str | Path | None = None,
    *,
    seed: int = 42,
    allow_live_calls: bool = False,
) -> dict[str, Any]:
    """Execute the full AI-M5 evaluation and calibration report."""
    bundle = (
        load_and_validate_dataset(dataset_path)
        if dataset_path is not None
        else build_synthetic_m5_bundle(seed=seed)
    )
    is_real = bundle.provenance.source_type == "human_labeled_real"

    component_metrics = {
        "rag": _evaluate_rag(bundle, is_real=is_real),
        "exam_assessment": _evaluate_exam_assessment(bundle, is_real=is_real),
        "code_review": _evaluate_code_review(bundle),
        "chatbot": _evaluate_chatbot(bundle),
        "performance_analytics": _evaluate_performance_analytics(bundle),
        "providers": compare_llm_providers(allow_live_calls=allow_live_calls),
    }

    readiness = evaluate_pilot_readiness(bundle, component_metrics)

    return {
        "milestone": "AI-M5",
        "provenance": bundle.provenance.model_dump(),
        "anonymization_verified": True,
        "dataset_sizes": {
            "rag_corpus_docs": len(bundle.rag_corpus),
            "rag_queries": len(bundle.rag_records),
            "exam_cases": len(bundle.exam_records),
            "code_review_cases": len(bundle.code_review_records),
            "chatbot_cases": len(bundle.chatbot_records),
            "performance_cases": len(bundle.performance_records),
        },
        "metrics": component_metrics,
        "calibration_recommendations": {
            "rag_distance_cutoff": (
                component_metrics["rag"].get("distance_calibration", {}).get("recommended_max_distance")
                or "KEEP_PROVISIONAL_0.40_UNTIL_REAL_DATA"
            ),
            "exam_score_bands": (
                component_metrics["exam_assessment"].get("band_calibration", {}).get("recommended_thresholds")
                or "KEEP_PROVISIONAL_35_85_UNTIL_REAL_DATA"
            ),
            "performance_bands": "KEEP_90_75_60_AND_DELTA_2.0_VERIFY_COHORT_SENSITIVITY",
        },
        "pilot_readiness": readiness,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TechBridge-AI AI-M5 Evaluation Runner")
    parser.add_argument("--dataset", type=str, default=None, help="Path to anonymized real JSON dataset")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible seed for synthetic fallback")
    args = parser.parse_args()
    report = run_m5_calibration_suite(
        dataset_path=args.dataset,
        seed=args.seed,
        allow_live_calls=False,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
