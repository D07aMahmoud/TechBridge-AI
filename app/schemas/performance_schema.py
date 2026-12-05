
from pydantic import BaseModel, Field
from typing import Literal


class GradeInput(BaseModel):
    subject: str
    score: float = Field(ge=0)
    max_score: float = Field(gt=0)


class SubmissionInput(BaseModel):
    assignment: str
    status: str
    score: float | None = Field(default=None, ge=0)


class PreviousPerformance(BaseModel):
    average_score: float = Field(ge=0)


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

    previous_performance: PreviousPerformance | None = None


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