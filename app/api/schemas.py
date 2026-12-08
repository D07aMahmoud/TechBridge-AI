from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.exam_schema import RubricCriterion


def _strip_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty or whitespace-only.")
    return cleaned


class IngestDocumentRequest(BaseModel):
    file_path: str = Field(min_length=1)
    course_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    instructor_id: str = Field(min_length=1)
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    chunk_strategy: Literal["structure_aware", "fixed"] = "structure_aware"
    replace_existing: bool = True

    @field_validator("file_path", "course_id", "document_id", "instructor_id")
    @classmethod
    def validate_non_blank_ids(cls, value: str, info) -> str:
        return _strip_non_empty(value, info.field_name)


class ChatbotAskRequest(BaseModel):
    question: str = Field(min_length=1)
    course_id: str = Field(min_length=1)

    @field_validator("question", "course_id")
    @classmethod
    def validate_non_blank(cls, value: str, info) -> str:
        return _strip_non_empty(value, info.field_name)


class ExamAnalysisRequest(BaseModel):
    question: str = Field(min_length=1)
    student_answer: str = Field(min_length=1)
    reference_answer: str | None = None
    course_id: str | None = None
    rubric: list[RubricCriterion] | None = None
    max_score: float = Field(default=100.0, gt=0)
    normalize_rubric: bool = False


class CodeReviewRequest(BaseModel):
    code: str = Field(min_length=1)
    language: str | None = None
    question: str | None = None
    fallback_on_ai_error: bool = False


class RecommendationRequest(BaseModel):
    exam_analysis: dict[str, Any] = Field(min_length=1)
