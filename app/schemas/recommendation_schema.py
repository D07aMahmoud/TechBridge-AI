from typing import Any

from pydantic import BaseModel, Field


class RecommendationResult(BaseModel):
    """Structured learning recommendations derived from verified exam/performance analysis."""

    weak_topics: list[str] = Field(default_factory=list)
    suggested_exercises: list[str] = Field(default_factory=list)
    revision_topics: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    summary: str
    limitations: list[str] = Field(default_factory=list)


class RecommendationEvidenceSummary(BaseModel):
    """Summary of actual AI outputs and RAG resources used to build recommendations."""

    has_exam_assessment: bool
    exam_assessment_count: int = 0
    has_performance_analysis: bool
    weak_signals_extracted: list[str] = Field(default_factory=list)
    rag_status: str
    rag_query: str | None = None
    retrieved_reference_count: int = 0
    human_review_recommended: bool = False


class PersonalizedRecommendationResponse(BaseModel):
    """Structured response returned by integrated personalized recommendation flows."""

    status: str
    recommendations: RecommendationResult
    sources: list[dict[str, Any]] = Field(default_factory=list)
    evidence_summary: RecommendationEvidenceSummary
    limitations: list[str] = Field(default_factory=list)
