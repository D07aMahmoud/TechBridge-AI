from typing import Literal

from pydantic import BaseModel, Field

FindingSeverity = Literal["error", "high", "medium", "low", "info"]


class StaticFindingSchema(BaseModel):
    """Schema for deterministic syntax or heuristic static-analysis findings."""

    rule_id: str
    category: Literal["syntax", "static_analysis"]
    severity: FindingSeverity
    line: int | None = Field(default=None, ge=1)
    column: int | None = Field(default=None, ge=1)
    message: str
    explanation: str
    suggested_remediation: str
    confidence: Literal["confirmed", "heuristic"]


class AIReviewFinding(BaseModel):
    """Schema for an individual AI-generated code review finding."""

    title: str
    category: Literal["bug", "security", "performance", "quality", "syntax"]
    severity: FindingSeverity
    line: int | None = Field(default=None, ge=1)
    column: int | None = Field(default=None, ge=1)
    explanation: str
    suggested_remediation: str
    confirmed: bool = False


class AICodeReviewPayload(BaseModel):
    """Validated JSON payload returned by the LLM for structured code review."""

    detected_language: str
    overall_assessment: Literal[
        "correct",
        "needs_minor_improvements",
        "has_issues",
        "syntax_invalid",
    ]
    summary: str
    findings: list[AIReviewFinding] = Field(default_factory=list)
    suggested_improvements: list[str] = Field(default_factory=list)
    improved_code: str | None = None
    confidence_note: str = (
        "AI review findings are uncalibrated suggestions; deterministic AST checks take precedence."
    )


class CodeReviewResult(BaseModel):
    """Final structured code-review response separating deterministic facts from AI advice."""

    status: Literal[
        "success",
        "syntax_error_detected",
        "ai_unavailable_static_only",
        "input_rejected",
    ]
    language: str
    static_analysis_supported: bool
    syntax_valid: bool | None = None
    syntax_findings: list[StaticFindingSchema] = Field(default_factory=list)
    static_analysis_findings: list[StaticFindingSchema] = Field(default_factory=list)
    ai_findings: list[AIReviewFinding] = Field(default_factory=list)
    overall_severity: FindingSeverity
    summary: str
    suggested_improvements: list[str] = Field(default_factory=list)
    improved_code: str | None = None
    confidence: dict[str, str]
    limitations: list[str] = Field(default_factory=list)
