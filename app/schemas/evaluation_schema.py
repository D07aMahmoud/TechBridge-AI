import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.core.logging import redact_secrets
from app.schemas.code_review_schema import FindingSeverity

ProvenanceType = Literal["human_labeled_real", "synthetic_mock_fixture"]
LanguageTag = Literal["en", "ar", "mixed"]

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)")


class DataProvenance(BaseModel):
    """Explicit origin and calibration-eligibility metadata for an evaluation dataset."""

    source_type: ProvenanceType
    dataset_name: str
    dataset_version: str
    seed: int = 42
    annotator_notes: str = ""
    is_calibrated_ground_truth: bool = False


class RagCorpusDocument(BaseModel):
    course_id: str
    document_id: str
    paragraphs: list[str] = Field(min_length=1)


class RagEvalRecord(BaseModel):
    query_id: str
    course_id: str
    language: LanguageTag
    question: str
    expected_document_ids: list[str] = Field(min_length=1)
    expected_evidence_substrings: list[str] = Field(default_factory=list)
    reference_answer: str | None = None


class ExamEvalRecord(BaseModel):
    case_id: str
    language: LanguageTag
    question: str
    student_answer: str
    reference_answer: str | None = None
    human_score: float = Field(ge=0, le=100)
    human_label: Literal["Correct", "Partially Correct", "Incorrect"]
    rubric: list[dict[str, Any]] | None = None
    human_reviewer_count: int = Field(default=1, ge=1)
    mock_llm_response: dict[str, Any] | None = None


class CodeReviewEvalRecord(BaseModel):
    case_id: str
    language: str | None = "Python"
    code: str
    human_has_syntax_error: bool | None = None
    human_rule_ids: list[str] = Field(default_factory=list)
    human_severity: FindingSeverity = "info"
    human_issues_summary: str = ""
    mock_llm_response: dict[str, Any] | None = None


class ChatbotEvalRecord(BaseModel):
    case_id: str
    language: LanguageTag
    course_id: str
    question: str
    contexts: list[str] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    signals: list[dict[str, Any]] | None = None
    human_answerable: bool
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    mock_llm_answer: str | None = None


class PerformanceEvalRecord(BaseModel):
    case_id: str
    payload: dict[str, Any]
    human_overall_band: Literal[
        "Excellent",
        "Good",
        "Average",
        "Needs Improvement",
        "Insufficient Data",
    ]
    human_progress: Literal["Improving", "Declining", "Stable", "Unknown"]
    expected_average_score: float | None = Field(default=None, ge=0, le=100)
    mock_llm_response: dict[str, Any] | None = None

    @field_validator("payload")
    @classmethod
    def validate_student_id_anonymized(cls, value: dict[str, Any]) -> dict[str, Any]:
        sid = str(value.get("student_id") or "")
        if _EMAIL_RE.search(sid):
            raise ValueError("student_id must be anonymized and must not contain an email address.")
        return value


class CalibrationDatasetBundle(BaseModel):
    """Validated, provenance-tagged evaluation bundle across all AI components."""

    provenance: DataProvenance
    rag_corpus: list[RagCorpusDocument] = Field(default_factory=list)
    rag_records: list[RagEvalRecord] = Field(default_factory=list)
    exam_records: list[ExamEvalRecord] = Field(default_factory=list)
    code_review_records: list[CodeReviewEvalRecord] = Field(default_factory=list)
    chatbot_records: list[ChatbotEvalRecord] = Field(default_factory=list)
    performance_records: list[PerformanceEvalRecord] = Field(default_factory=list)


def find_pii_violations(obj: Any, path: str = "$") -> list[str]:
    """Scan nested structures for unredacted emails, phones, or API secrets."""
    violations: list[str] = []
    if isinstance(obj, str):
        if _EMAIL_RE.search(obj):
            violations.append(f"{path}: contains email pattern")
        if _PHONE_RE.search(obj):
            violations.append(f"{path}: contains phone pattern")
        if redact_secrets(obj) != obj:
            violations.append(f"{path}: contains secret/token pattern")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            violations.extend(find_pii_violations(val, f"{path}.{key}"))
    elif isinstance(obj, (list, tuple)):
        for idx, val in enumerate(obj):
            violations.extend(find_pii_violations(val, f"{path}[{idx}]"))
    return violations


def validate_anonymization(bundle: CalibrationDatasetBundle) -> None:
    """Reject datasets containing unredacted PII or secret tokens."""
    violations = find_pii_violations(bundle.model_dump())
    if violations:
        preview = "; ".join(violations[:5])
        raise ValueError(f"Dataset failed anonymization check: {preview}")


def load_and_validate_dataset(path: str | Path) -> CalibrationDatasetBundle:
    """Load a JSON evaluation dataset, validate schemas, and enforce anonymization."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    raw = json.loads(file_path.read_text(encoding="utf-8"))
    bundle = CalibrationDatasetBundle(**raw)
    validate_anonymization(bundle)
    return bundle
