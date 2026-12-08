import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def _require_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number.")
    return value


def _require_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty.")
    return cleaned


class GradeInput(BaseModel):
    subject: str
    score: float = Field(ge=0)
    max_score: float = Field(gt=0)

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, value: str) -> str:
        return _require_non_blank(value, "subject")

    @field_validator("score", "max_score")
    @classmethod
    def validate_finite_grade(cls, value: float, info) -> float:
        return _require_finite(value, info.field_name)


class SubmissionInput(BaseModel):
    assignment: str
    status: str
    score: float | None = Field(default=None, ge=0)

    @field_validator("assignment", "status")
    @classmethod
    def validate_non_blank_strings(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("score")
    @classmethod
    def validate_finite_score(cls, value: float | None) -> float | None:
        if value is not None:
            return _require_finite(value, "score")
        return value


class PreviousPerformance(BaseModel):
    average_score: float = Field(ge=0)

    @field_validator("average_score")
    @classmethod
    def validate_finite_average(cls, value: float) -> float:
        return _require_finite(value, "average_score")


class ExamAssessmentInput(BaseModel):
    """Normalized exam assessment record accepted from ExamAnalysisService outputs."""

    subject: str | None = None
    question: str | None = None
    result: Literal["Correct", "Partially Correct", "Incorrect"] | None = None
    answer_score: float | None = Field(default=None, ge=0, le=100)
    evaluation_confidence: float | None = Field(default=None, ge=0, le=100)
    mistakes: list[str] = Field(default_factory=list)
    suggested_improvement: str | None = None
    status: str = "success"
    human_review_recommended: bool = False

    @model_validator(mode="before")
    @classmethod
    def unwrap_exam_service_envelope(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            raise ValueError("Each exam assessment entry must be a JSON object.")

        # Support direct ExamAnalysisService.analyze_answer() return envelopes
        if isinstance(raw.get("analysis"), dict):
            analysis = raw["analysis"]
            reliability = raw.get("assessment_reliability")
            if not isinstance(reliability, dict):
                reliability = {}
            merged = dict(analysis)
            for key in ("subject", "question"):
                if key in raw and key not in merged:
                    merged[key] = raw[key]
            merged.setdefault("status", raw.get("status", "success"))
            if "human_review_recommended" not in merged and "human_review_recommended" in reliability:
                merged["human_review_recommended"] = bool(reliability["human_review_recommended"])
            return merged

        return raw

    @field_validator("subject", "question", "suggested_improvement")
    @classmethod
    def clean_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("status")
    @classmethod
    def clean_status(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned or "success"

    @field_validator("mistakes", mode="before")
    @classmethod
    def validate_mistakes_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("exam assessment mistakes must be a list of strings.")
        cleaned: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                cleaned.append(item.strip())
        return cleaned

    @field_validator("answer_score", "evaluation_confidence")
    @classmethod
    def validate_finite_optional_scores(cls, value: float | None, info) -> float | None:
        if value is not None:
            return _require_finite(value, info.field_name)
        return value


class PerformanceAnalysisInput(BaseModel):
    student_id: str

    grades: list[GradeInput] = Field(
        default_factory=list
    )

    submissions: list[SubmissionInput] = Field(
        default_factory=list
    )

    recurring_errors: list[str] = Field(
        default_factory=list
    )

    exam_assessments: list[ExamAssessmentInput] = Field(
        default_factory=list
    )

    previous_performance: PreviousPerformance | None = None

    @field_validator("student_id")
    @classmethod
    def validate_student_id(cls, value: str) -> str:
        return _require_non_blank(value, "student_id")


class PerformanceAnalysisResult(BaseModel):
    student_id: str

    overall_performance: Literal[
        "Excellent",
        "Good",
        "Average",
        "Needs Improvement",
        "Insufficient Data"
    ]

    average_score: float | None = None

    strengths: list[str]

    weaknesses: list[str]

    recurring_issues: list[str]

    progress: Literal[
        "Improving",
        "Declining",
        "Stable",
        "Unknown"
    ]

    recommendations: list[str]

    summary: str
