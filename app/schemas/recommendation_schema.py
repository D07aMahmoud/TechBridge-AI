from pydantic import BaseModel, Field


class RecommendationResult(BaseModel):
    """Structured learning recommendations derived from verified exam/performance analysis."""

    weak_topics: list[str] = Field(default_factory=list)
    suggested_exercises: list[str] = Field(default_factory=list)
    revision_topics: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    summary: str
    limitations: list[str] = Field(default_factory=list)
