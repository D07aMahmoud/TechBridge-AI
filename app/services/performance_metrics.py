from collections import Counter
from dataclasses import asdict, dataclass
import math
from typing import Literal

from app.core.exceptions import AIResponseError
from app.schemas.performance_schema import (
    PerformanceAnalysisInput,
    PerformanceAnalysisResult,
)

OverallPerformanceBand = Literal[
    "Excellent",
    "Good",
    "Average",
    "Needs Improvement",
    "Insufficient Data",
]
ProgressDirection = Literal["Improving", "Declining", "Stable", "Unknown"]

# Centralized deterministic thresholds (0-100 normalized percentage scale)
EXCELLENT_MIN_SCORE = 90.0
GOOD_MIN_SCORE = 75.0
AVERAGE_MIN_SCORE = 60.0
PROGRESS_STABLE_TOLERANCE_POINTS = 2.0
SCORE_COMPARISON_TOLERANCE = 0.05

COMPLETED_SUBMISSION_STATUSES: frozenset[str] = frozenset({
    "submitted",
    "graded",
    "completed",
    "done",
    "late",
    "turned_in",
    "passed",
})
INCOMPLETE_SUBMISSION_STATUSES: frozenset[str] = frozenset({
    "missing",
    "pending",
    "not_submitted",
    "incomplete",
    "overdue",
    "unsubmitted",
    "draft",
})


@dataclass(frozen=True)
class SubjectSummary:
    subject: str
    grade_count: int
    average_percentage: float
    min_percentage: float
    max_percentage: float
    performance_band: OverallPerformanceBand


@dataclass(frozen=True)
class SubmissionSummary:
    recorded_count: int
    completed_count: int
    incomplete_count: int
    unrecognized_status_count: int
    completion_rate_pct: float | None
    graded_submission_count: int


@dataclass(frozen=True)
class AssessmentSummary:
    recorded_count: int
    scored_count: int
    insufficient_evidence_count: int
    human_review_flagged_count: int
    average_score: float | None
    extracted_mistakes: tuple[str, ...]


@dataclass(frozen=True)
class DeterministicPerformanceMetrics:
    student_id: str
    grade_count: int
    average_score: float | None
    overall_performance: OverallPerformanceBand
    previous_average_score: float | None
    score_delta: float | None
    progress: ProgressDirection
    subject_summaries: tuple[SubjectSummary, ...]
    submission_summary: SubmissionSummary
    recurring_error_counts: dict[str, int]
    data_quality_notes: tuple[str, ...]
    assessment_summary: AssessmentSummary = AssessmentSummary(
        recorded_count=0,
        scored_count=0,
        insufficient_evidence_count=0,
        human_review_flagged_count=0,
        average_score=None,
        extracted_mistakes=(),
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "student_id": self.student_id,
            "grade_count": self.grade_count,
            "average_score": self.average_score,
            "overall_performance": self.overall_performance,
            "previous_average_score": self.previous_average_score,
            "score_delta": self.score_delta,
            "progress": self.progress,
            "subject_summaries": [asdict(item) for item in self.subject_summaries],
            "submission_summary": asdict(self.submission_summary),
            "assessment_summary": asdict(self.assessment_summary),
            "recurring_error_counts": dict(self.recurring_error_counts),
            "data_quality_notes": list(self.data_quality_notes),
        }


def classify_performance_band(average_score: float | None) -> OverallPerformanceBand:
    """Map normalized 0-100 average score to a centralized performance band."""
    if average_score is None:
        return "Insufficient Data"
    if average_score >= EXCELLENT_MIN_SCORE:
        return "Excellent"
    if average_score >= GOOD_MIN_SCORE:
        return "Good"
    if average_score >= AVERAGE_MIN_SCORE:
        return "Average"
    return "Needs Improvement"


def classify_progress(
    current_average: float | None,
    previous_average: float | None,
) -> tuple[float | None, ProgressDirection]:
    """Compute score delta and trend only when current and previous averages are comparable."""
    if current_average is None or previous_average is None:
        return None, "Unknown"
    if not (math.isfinite(current_average) and math.isfinite(previous_average)):
        return None, "Unknown"
    if not (0.0 <= previous_average <= 100.0):
        return None, "Unknown"

    delta = round(current_average - previous_average, 2)
    if delta > PROGRESS_STABLE_TOLERANCE_POINTS:
        return delta, "Improving"
    if delta < -PROGRESS_STABLE_TOLERANCE_POINTS:
        return delta, "Declining"
    return delta, "Stable"


def compute_deterministic_metrics(
    student_data: PerformanceAnalysisInput,
) -> DeterministicPerformanceMetrics:
    """Compute verified deterministic analytics solely from observed input records."""
    notes: list[str] = []

    # 1. Grades & per-subject summaries
    normalized_percentages: list[float] = []
    by_subject: dict[str, list[float]] = {}
    subject_display_names: dict[str, str] = {}

    for grade in student_data.grades:
        pct = (grade.score / grade.max_score) * 100.0
        normalized_percentages.append(pct)
        subject_key = grade.subject.strip().lower()
        subject_display_names.setdefault(subject_key, grade.subject.strip())
        by_subject.setdefault(subject_key, []).append(pct)

    # 1b. Exam assessments summary (consumes ExamAnalysisService records safely)
    assessment_scores: list[float] = []
    insufficient_evidence_count = 0
    human_review_flagged_count = 0
    extracted_mistakes: list[str] = []
    seen_mistakes: set[str] = set()

    for assessment in student_data.exam_assessments:
        if assessment.human_review_recommended:
            human_review_flagged_count += 1
        if assessment.status == "insufficient_evidence":
            insufficient_evidence_count += 1
        elif assessment.answer_score is not None:
            score_val = float(assessment.answer_score)
            assessment_scores.append(score_val)
            if assessment.subject and not normalized_percentages:
                subj_key = assessment.subject.strip().lower()
                subject_display_names.setdefault(subj_key, assessment.subject.strip())
                by_subject.setdefault(subj_key, []).append(score_val)

        for mistake in assessment.mistakes:
            key = mistake.strip().lower()
            if key and key not in seen_mistakes:
                seen_mistakes.add(key)
                extracted_mistakes.append(mistake.strip())

    assessment_avg = (
        round(sum(assessment_scores) / len(assessment_scores), 2)
        if assessment_scores
        else None
    )
    if insufficient_evidence_count > 0:
        notes.append(
            f"{insufficient_evidence_count} exam assessment(s) had insufficient_evidence and were excluded from numeric scoring."
        )
    if human_review_flagged_count > 0:
        notes.append(
            f"{human_review_flagged_count} exam assessment(s) were flagged for human instructor review."
        )

    assessment_summary = AssessmentSummary(
        recorded_count=len(student_data.exam_assessments),
        scored_count=len(assessment_scores),
        insufficient_evidence_count=insufficient_evidence_count,
        human_review_flagged_count=human_review_flagged_count,
        average_score=assessment_avg,
        extracted_mistakes=tuple(extracted_mistakes),
    )

    if normalized_percentages:
        average_score = round(sum(normalized_percentages) / len(normalized_percentages), 2)
    elif assessment_avg is not None:
        average_score = assessment_avg
        notes.append(
            "Derived average_score and overall_performance from verified exam_assessments because no gradebook items were supplied."
        )
    else:
        average_score = None

    overall_performance = classify_performance_band(average_score)

    if average_score is None:
        notes.append(
            "No graded items or scored exam assessments supplied; overall_performance is Insufficient Data and average_score is null."
        )

    subject_summaries = tuple(
        SubjectSummary(
            subject=subject_display_names[key],
            grade_count=len(pcts),
            average_percentage=round(sum(pcts) / len(pcts), 2),
            min_percentage=round(min(pcts), 2),
            max_percentage=round(max(pcts), 2),
            performance_band=classify_performance_band(round(sum(pcts) / len(pcts), 2)),
        )
        for key, pcts in by_subject.items()
    )

    # 2. Previous performance comparison
    prev_avg = (
        round(student_data.previous_performance.average_score, 2)
        if student_data.previous_performance is not None
        else None
    )
    if prev_avg is not None and not (0.0 <= prev_avg <= 100.0):
        notes.append(
            "previous_performance.average_score is outside 0-100% scale; delta and progress cannot be reliably compared."
        )
    elif prev_avg is not None and average_score is None:
        notes.append(
            "previous_performance is present, but no current grades exist; progress is Unknown."
        )
    elif prev_avg is None:
        notes.append("No previous_performance provided; progress is Unknown.")

    score_delta, progress = classify_progress(average_score, prev_avg)

    # 3. Submission summary (only over supplied submissions; never assume unrecorded expected counts)
    recorded_count = len(student_data.submissions)
    completed_count = 0
    incomplete_count = 0
    unrecognized_count = 0
    graded_submission_count = 0

    for sub in student_data.submissions:
        normalized_status = sub.status.strip().lower()
        if normalized_status in COMPLETED_SUBMISSION_STATUSES:
            completed_count += 1
        elif normalized_status in INCOMPLETE_SUBMISSION_STATUSES:
            incomplete_count += 1
        else:
            unrecognized_count += 1

        if sub.score is not None:
            graded_submission_count += 1

    if recorded_count == 0:
        completion_rate_pct: float | None = None
    elif unrecognized_count > 0:
        completion_rate_pct = None
        notes.append(
            "One or more submissions have unrecognized status values; completion rate cannot be reliably derived."
        )
    else:
        completion_rate_pct = round((completed_count / recorded_count) * 100.0, 2)

    if graded_submission_count > 0:
        notes.append(
            "Submission scores do not include max_score and are excluded from normalized average_score."
        )

    submission_summary = SubmissionSummary(
        recorded_count=recorded_count,
        completed_count=completed_count,
        incomplete_count=incomplete_count,
        unrecognized_status_count=unrecognized_count,
        completion_rate_pct=completion_rate_pct,
        graded_submission_count=graded_submission_count,
    )

    # 4. Recurring error counts (exact frequencies without inventing counts)
    error_counter: Counter[str] = Counter()
    error_display: dict[str, str] = {}
    for err in student_data.recurring_errors:
        cleaned = err.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        error_display.setdefault(key, cleaned)
        error_counter[key] += 1

    recurring_error_counts = {
        error_display[key]: count for key, count in error_counter.items()
    }

    return DeterministicPerformanceMetrics(
        student_id=student_data.student_id.strip(),
        grade_count=len(student_data.grades),
        average_score=average_score,
        overall_performance=overall_performance,
        previous_average_score=prev_avg,
        score_delta=score_delta,
        progress=progress,
        subject_summaries=subject_summaries,
        submission_summary=submission_summary,
        recurring_error_counts=recurring_error_counts,
        data_quality_notes=tuple(notes),
        assessment_summary=assessment_summary,
    )


def validate_analysis_against_metrics(
    analysis: PerformanceAnalysisResult,
    metrics: DeterministicPerformanceMetrics,
) -> None:
    """Reject LLM outputs that contradict verified deterministic metrics."""
    if analysis.student_id.strip() != metrics.student_id:
        raise AIResponseError(
            f"AI analysis student_id mismatch: expected {metrics.student_id!r}, "
            f"got {analysis.student_id!r}."
        )

    if metrics.average_score is None:
        if analysis.average_score is not None:
            raise AIResponseError(
                "AI analysis fabricated an average_score when no graded items exist."
            )
    else:
        if analysis.average_score is None or not math.isfinite(analysis.average_score):
            raise AIResponseError(
                "AI analysis omitted or returned invalid average_score."
            )
        if abs(analysis.average_score - metrics.average_score) > SCORE_COMPARISON_TOLERANCE:
            raise AIResponseError(
                f"AI analysis average_score ({analysis.average_score}) contradicts "
                f"computed average_score ({metrics.average_score})."
            )

    if analysis.overall_performance != metrics.overall_performance:
        raise AIResponseError(
            f"AI analysis overall_performance ({analysis.overall_performance!r}) "
            f"contradicts deterministic band ({metrics.overall_performance!r})."
        )

    if analysis.progress != metrics.progress:
        raise AIResponseError(
            f"AI analysis progress ({analysis.progress!r}) contradicts "
            f"deterministic progress ({metrics.progress!r})."
        )
