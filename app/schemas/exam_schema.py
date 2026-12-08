import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator


def _require_finite_number(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number.")
    return value


class RubricCriterion(BaseModel):
    """Explicit grading rubric criterion with points or relative weight."""

    name: str
    description: str = ""
    max_points: float | None = Field(default=None, gt=0)
    weight: float | None = Field(default=None, gt=0)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Rubric criterion name cannot be empty.")
        return cleaned

    @field_validator("max_points", "weight")
    @classmethod
    def validate_finite_positive(cls, value: float | None, info) -> float | None:
        if value is not None:
            return _require_finite_number(value, info.field_name)
        return value


class CriterionScoreResult(BaseModel):
    """Per-criterion score breakdown returned when an explicit rubric is supplied."""

    criterion: str
    awarded_points: float = Field(ge=0)
    max_points: float = Field(gt=0)
    feedback: str = ""

    @field_validator("criterion")
    @classmethod
    def validate_criterion(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Criterion name cannot be empty.")
        return cleaned

    @field_validator("awarded_points", "max_points")
    @classmethod
    def validate_finite_points(cls, value: float, info) -> float:
        return _require_finite_number(value, info.field_name)


class ExamAnalysisResult(BaseModel):
    """
    Structured result of AI exam answer analysis.
    """

    result: Literal[
        "Correct",
        "Partially Correct",
        "Incorrect"
    ]

    answer_score: int = Field(
        ge=0,
        le=100,
        description="Student answer score out of 100"
    )

    evaluation_confidence: float = Field(
        ge=0,
        le=100,
        description="Uncalibrated AI self-reported confidence score from 0 to 100"
    )

    correct_points: list[str]

    mistakes: list[str]

    correct_answer: str

    explanation: str

    suggested_improvement: str

    criterion_scores: list[CriterionScoreResult] = Field(default_factory=list)
