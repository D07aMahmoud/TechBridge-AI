from dataclasses import asdict, dataclass
import math
from typing import Any

from app.core.exceptions import AIResponseError
from app.schemas.exam_schema import (
    CriterionScoreResult,
    ExamAnalysisResult,
    RubricCriterion,
)
from app.services.grounding_utils import (
    ReliabilityStatus,
    extract_content_terms,
    normalize_bilingual_text,
)

# Provisional 0-100 score bands for qualitative ExamAnalysisResult.result consistency.
CORRECT_MIN_SCORE = 85
PARTIAL_MIN_SCORE = 35
CRITERION_RECONCILIATION_TOLERANCE_PCT = 2.0

_FILLER_ANSWERS: frozenset[str] = frozenset({
    "idk",
    "i dont know",
    "i don't know",
    "dont know",
    "no idea",
    "n/a",
    "na",
    "none",
    "pass",
    "لا اعرف",
    "لا ادري",
    "ما اعرف",
    "لا يوجد",
})


@dataclass(frozen=True)
class NormalizedRubricCriterion:
    name: str
    description: str
    max_points: float


@dataclass(frozen=True)
class AnswerQualitySignals:
    is_filler_only: bool
    is_question_echo: bool
    is_very_short: bool
    answer_term_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_to_expected_band(score: int) -> str:
    """Map a 0-100 integer score to the provisional qualitative result label."""
    if score >= CORRECT_MIN_SCORE:
        return "Correct"
    if score >= PARTIAL_MIN_SCORE:
        return "Partially Correct"
    return "Incorrect"


def prepare_rubric(
    rubric: list[dict[str, Any]] | list[RubricCriterion] | None,
    *,
    max_score: float = 100.0,
    normalize_rubric: bool = False,
) -> list[NormalizedRubricCriterion]:
    """Validate max_score and rubric criteria; optionally normalize points/weights."""
    if not isinstance(max_score, (int, float)) or isinstance(max_score, bool):
        raise ValueError("max_score must be a positive finite number.")
    if not math.isfinite(max_score) or max_score <= 0:
        raise ValueError("max_score must be a positive finite number.")

    if rubric is None:
        return []
    if not isinstance(rubric, list) or len(rubric) == 0:
        raise ValueError("rubric, when provided, must be a non-empty list.")

    parsed_criteria: list[RubricCriterion] = []
    seen_names: set[str] = set()
    for item in rubric:
        criterion = (
            item
            if isinstance(item, RubricCriterion)
            else RubricCriterion(**item)
        )
        key = criterion.name.lower()
        if key in seen_names:
            raise ValueError(f"Duplicate rubric criterion name: {criterion.name!r}.")
        seen_names.add(key)

        if criterion.max_points is None and criterion.weight is None:
            raise ValueError(
                f"Rubric criterion {criterion.name!r} must specify max_points or weight."
            )
        parsed_criteria.append(criterion)

    has_points = [c.max_points is not None for c in parsed_criteria]
    has_weights = [c.weight is not None for c in parsed_criteria]

    if all(has_points):
        raw_values = [float(c.max_points) for c in parsed_criteria]  # type: ignore[arg-type]
        raw_sum = sum(raw_values)
        if not normalize_rubric and abs(raw_sum - float(max_score)) > 1e-4:
            raise ValueError(
                f"Rubric max_points total ({raw_sum}) does not match max_score ({max_score}). "
                "Pass normalize_rubric=True to normalize proportionally."
            )
    elif all(has_weights):
        raw_values = [float(c.weight) for c in parsed_criteria]  # type: ignore[arg-type]
        raw_sum = sum(raw_values)
        if not normalize_rubric and abs(raw_sum - 1.0) > 1e-4 and abs(raw_sum - 100.0) > 1e-4:
            raise ValueError(
                f"Rubric weights sum ({raw_sum}) must equal 1.0 or 100.0 unless normalize_rubric=True."
            )
    else:
        raise ValueError(
            "All rubric criteria must consistently use either max_points or weight."
        )

    scale = float(max_score) / raw_sum
    normalized: list[NormalizedRubricCriterion] = []
    allocated = 0.0
    for idx, (criterion, raw_val) in enumerate(zip(parsed_criteria, raw_values)):
        if idx == len(parsed_criteria) - 1:
            pts = round(float(max_score) - allocated, 4)
        else:
            pts = round(raw_val * scale, 4)
            allocated += pts
        normalized.append(
            NormalizedRubricCriterion(
                name=criterion.name,
                description=criterion.description.strip(),
                max_points=pts,
            )
        )

    return normalized


def inspect_student_answer_signals(
    question: str,
    student_answer: str,
) -> AnswerQualitySignals:
    """Identify degenerate answer patterns (filler-only or question echoing)."""
    norm_answer = normalize_bilingual_text(student_answer)
    norm_question = normalize_bilingual_text(question)

    is_filler = norm_answer in _FILLER_ANSWERS
    q_terms = extract_content_terms(question)
    a_terms = extract_content_terms(student_answer)
    novel_terms = a_terms - q_terms

    is_echo = False
    if norm_answer == norm_question:
        is_echo = True
    elif q_terms and a_terms and len(novel_terms) == 0 and len(a_terms & q_terms) >= 2:
        is_echo = True

    is_very_short = len(a_terms) <= 1 and len(norm_answer) < 15
    return AnswerQualitySignals(
        is_filler_only=is_filler,
        is_question_echo=is_echo,
        is_very_short=is_very_short,
        answer_term_count=len(a_terms),
    )


def validate_exam_analysis(
    analysis: ExamAnalysisResult,
    *,
    normalized_rubric: list[NormalizedRubricCriterion],
    max_score: float,
    has_reference_answer: bool,
    course_evidence_status: str,
    answer_signals: AnswerQualitySignals,
) -> dict[str, Any]:
    """
    Enforce deterministic scoring, rubric reconciliation, and reliability signals.

    Raises AIResponseError on contradictory, fabricated, or out-of-bounds outputs.
    """
    expected_band = score_to_expected_band(analysis.answer_score)
    if analysis.result != expected_band:
        raise AIResponseError(
            f"Inconsistent exam analysis: result {analysis.result!r} contradicts "
            f"answer_score={analysis.answer_score} (expected {expected_band!r})."
        )

    if (answer_signals.is_filler_only or answer_signals.is_question_echo) and analysis.result == "Correct":
        raise AIResponseError(
            "Inconsistent exam analysis: filler-only or question-echo student answer "
            "cannot be graded as 'Correct'."
        )

    if analysis.result == "Correct" and not analysis.correct_points and analysis.mistakes:
        raise AIResponseError(
            "Inconsistent exam analysis: 'Correct' result lists mistakes without any correct_points."
        )

    # Validate rubric criteria strictly
    if not normalized_rubric:
        if analysis.criterion_scores:
            raise AIResponseError(
                "AI analysis invented criterion_scores when no rubric was supplied."
            )
    else:
        expected_by_name = {c.name.lower(): c for c in normalized_rubric}
        if not analysis.criterion_scores:
            raise AIResponseError(
                "AI analysis omitted required criterion_scores for the supplied rubric."
            )

        returned_names: set[str] = set()
        raw_awarded_sum = 0.0
        for item in analysis.criterion_scores:
            key = item.criterion.strip().lower()
            if key not in expected_by_name:
                raise AIResponseError(
                    f"AI analysis invented unknown rubric criterion: {item.criterion!r}."
                )
            if key in returned_names:
                raise AIResponseError(
                    f"AI analysis returned duplicate rubric criterion: {item.criterion!r}."
                )
            returned_names.add(key)

            expected_criterion = expected_by_name[key]
            if item.awarded_points > expected_criterion.max_points + 1e-4:
                raise AIResponseError(
                    f"Criterion {item.criterion!r} awarded_points ({item.awarded_points}) "
                    f"exceeds max_points ({expected_criterion.max_points})."
                )
            if abs(item.max_points - expected_criterion.max_points) > 1e-2:
                raise AIResponseError(
                    f"Criterion {item.criterion!r} max_points ({item.max_points}) "
                    f"does not match rubric max_points ({expected_criterion.max_points})."
                )
            raw_awarded_sum += item.awarded_points

        missing = set(expected_by_name) - returned_names
        if missing:
            raise AIResponseError(
                f"AI analysis omitted rubric criteria: {sorted(missing)}."
            )

        reconciled_pct = (raw_awarded_sum / float(max_score)) * 100.0
        if abs(reconciled_pct - float(analysis.answer_score)) > CRITERION_RECONCILIATION_TOLERANCE_PCT:
            raise AIResponseError(
                f"Criterion scores sum ({raw_awarded_sum}/{max_score} = {reconciled_pct:.2f}%) "
                f"contradicts answer_score ({analysis.answer_score})."
            )

    limitations: list[str] = [
        "Model evaluation_confidence is an uncalibrated LLM self-estimate, not a calibrated probability."
    ]
    human_review_recommended = False
    reliability_status: ReliabilityStatus = "reliable"

    no_ground_truth = (
        not has_reference_answer
        and not normalized_rubric
        and course_evidence_status in ("not_requested", "no_context", "irrelevant_context", "retrieval_error")
    )
    if no_ground_truth:
        limitations.append(
            "No reference answer, rubric, or relevant course context was available; grading relies on general LLM knowledge."
        )
        human_review_recommended = True
        reliability_status = "insufficient_evidence"
    elif course_evidence_status == "conflicting_context":
        limitations.append(
            "Retrieved course materials contained conflicting statements."
        )
        human_review_recommended = True
        reliability_status = "human_review_recommended"
    elif course_evidence_status in ("partial_context", "retrieval_error") and not has_reference_answer:
        limitations.append(
            f"Course context evidence status was '{course_evidence_status}' without a reference answer."
        )
        reliability_status = "caution_partial_evidence"

    if answer_signals.is_filler_only or answer_signals.is_question_echo:
        limitations.append(
            "Student answer appears to be filler-only or echoes the question."
        )
        human_review_recommended = True
        if reliability_status == "reliable":
            reliability_status = "human_review_recommended"

    raw_score = round((float(analysis.answer_score) / 100.0) * float(max_score), 2)

    return {
        "status": reliability_status,
        "human_review_recommended": human_review_recommended,
        "confidence_calibrated": False,
        "raw_model_confidence": analysis.evaluation_confidence,
        "evidence_status": (
            "reference_provided" if has_reference_answer else course_evidence_status
        ),
        "course_evidence_status": course_evidence_status,
        "rubric_used": bool(normalized_rubric),
        "raw_score": raw_score,
        "max_score": float(max_score),
        "score_band_policy": f"provisional_incorrect<{PARTIAL_MIN_SCORE}_partial<{CORRECT_MIN_SCORE}_correct",
        "answer_signals": answer_signals.to_dict(),
        "limitations": limitations,
    }
