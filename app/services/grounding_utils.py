from dataclasses import asdict, dataclass
import json
import re
from typing import Any, Literal

from app.core.exceptions import AIResponseError

EvidenceStatus = Literal[
    "sufficient_context",
    "partial_context",
    "irrelevant_context",
    "no_context",
    "conflicting_context",
    "retrieval_error",
]

ReliabilityStatus = Literal[
    "reliable",
    "caution_partial_evidence",
    "insufficient_evidence",
    "human_review_recommended",
    "model_output_repaired",
    "invalid_output",
    "provider_error",
]

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_REF_CITATION_RE = re.compile(r"\bReference\s+(\d+)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

_STOPWORDS: frozenset[str] = frozenset({
    # English
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "i", "if", "in", "into", "is", "it", "its", "may", "might", "must", "not",
    "of", "on", "or", "should", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "used", "use", "using", "was", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
    # Arabic (normalized forms)
    "في", "من", "علي", "على", "الي", "إلى", "عن", "مع", "هل", "ما", "ماذا",
    "كيف", "متي", "متى", "اين", "أين", "لماذا", "هو", "هي", "هم", "هذا", "هذه",
    "ذلك", "تلك", "التي", "الذي", "الذين", "او", "أو", "و", "ثم", "ان", "أن",
    "كان", "كانت", "يكون", "تكون", "قد", "لا", "لم", "لن", "بين", "عند", "كل",
    "بعض", "غير", "فقط", "جدا", "يمكن", "يتم", "استخدام", "يستخدم", "تستخدم",
})

_NEGATION_MARKERS: tuple[str, ...] = (
    "not ", "never ", "no ", "cannot ", "can't ", "doesn't ", "don't ", "isn't ",
    "aren't ", "without ", "prohibited", "forbidden", "disabled",
    "لا ", "ليس ", "ليست ", "غير ", "ممنوع", "بدون ",
)


@dataclass(frozen=True)
class RetrievalPolicyConfig:
    """
    Domain-specific retrieval sufficiency policy.

    PROVISIONAL NOTICE: Thresholds below are conservative engineering heuristics
    for initial safety gating and have NOT been statistically calibrated on a
    large TechBridge labeled corpus with live `gemini-embedding-001` distances.
    """

    name: str
    min_sufficient_term_coverage: float = 0.34
    strong_semantic_only_max_distance: float = 0.40
    max_relevant_cosine_distance: float = 0.85
    allow_partial_context: bool = True


CHATBOT_RETRIEVAL_POLICY = RetrievalPolicyConfig(
    name="chatbot_conservative",
    min_sufficient_term_coverage=0.34,
    strong_semantic_only_max_distance=0.40,
    max_relevant_cosine_distance=0.85,
    allow_partial_context=True,
)

EXAM_RETRIEVAL_POLICY = RetrievalPolicyConfig(
    name="exam_assessment",
    min_sufficient_term_coverage=0.25,
    strong_semantic_only_max_distance=0.45,
    max_relevant_cosine_distance=0.90,
    allow_partial_context=True,
)


@dataclass(frozen=True)
class RetrievalEvidenceAssessment:
    """Result of evaluating retrieved passages against a query under a domain policy."""

    evidence_status: EvidenceStatus
    policy_name: str
    retrieved_count: int
    relevant_passage_indices: tuple[int, ...]
    question_term_coverage: float
    best_cosine_distance: float | None
    best_bm25_score: float | None
    method_agreement_count: int
    conflict_detected: bool
    reason: str
    calibrated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroundingCheckResult:
    """Result of verifying LLM answer grounding and citations against retrieved context."""

    is_grounded: bool
    cited_indices: tuple[int, ...]
    invalid_cited_indices: tuple[int, ...]
    grounded_term_overlap: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_bilingual_text(text: str) -> str:
    """
    Normalize English and Arabic text for auxiliary lexical comparison.

    NOTE: Light Arabic normalization (alef, taa marbuta, alef maqsura, diacritic
    removal) helps lexical matching only; it does NOT establish semantic equivalence.
    """
    if not text:
        return ""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text.strip().lower())
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    return re.sub(r"\s+", " ", cleaned)


def extract_content_terms(text: str) -> set[str]:
    """Extract normalized non-stopword English, Arabic, and identifier terms."""
    normalized = normalize_bilingual_text(text)
    if not normalized:
        return set()

    terms: set[str] = set()
    for raw_token in _WORD_RE.findall(normalized):
        if len(raw_token) <= 1 and not raw_token.isdigit():
            continue
        if raw_token in _STOPWORDS:
            continue
        terms.add(raw_token)
        if "_" in raw_token:
            for part in raw_token.split("_"):
                if len(part) > 1 and part not in _STOPWORDS:
                    terms.add(part)
        # Strip Arabic definite article prefix 'ال' for auxiliary matching on stems
        if raw_token.startswith("ال") and len(raw_token) > 4:
            stem = raw_token[2:]
            if stem not in _STOPWORDS:
                terms.add(stem)
    return terms


def _detect_conflicting_passages(
    question_terms: set[str],
    contexts: list[str],
) -> bool:
    """
    Conservatively detect direct contradictions across retrieved chunks.

    Flags a conflict only when two chunks share >= 2 question/topic terms AND
    either disagree on a numeric value or exhibit direct positive-vs-negated
    polarity on overlapping context terms.
    """
    if len(contexts) < 2:
        return False

    chunk_profiles: list[tuple[set[str], set[str], bool]] = []
    for chunk in contexts:
        norm = f" {normalize_bilingual_text(chunk)} "
        terms = extract_content_terms(chunk)
        shared_with_q = terms & question_terms
        if len(shared_with_q) < 2 and question_terms:
            continue
        numbers = set(_NUMBER_RE.findall(norm))
        has_negation = any(marker in norm for marker in _NEGATION_MARKERS)
        chunk_profiles.append((terms, numbers, has_negation))

    for i in range(len(chunk_profiles)):
        terms_i, nums_i, neg_i = chunk_profiles[i]
        for j in range(i + 1, len(chunk_profiles)):
            terms_j, nums_j, neg_j = chunk_profiles[j]
            overlap = (terms_i & terms_j) - _STOPWORDS
            if len(overlap) < 3:
                continue
            if nums_i and nums_j and nums_i != nums_j:
                return True
            if neg_i != neg_j and len(overlap & question_terms) >= 2:
                return True
    return False


def evaluate_retrieval_evidence(
    question: str,
    contexts: list[str],
    signals: list[dict[str, Any]] | None = None,
    *,
    policy: RetrievalPolicyConfig = CHATBOT_RETRIEVAL_POLICY,
) -> RetrievalEvidenceAssessment:
    """Assess whether retrieved chunks provide sufficient, partial, conflicting, or irrelevant evidence."""
    if not contexts:
        return RetrievalEvidenceAssessment(
            evidence_status="no_context",
            policy_name=policy.name,
            retrieved_count=0,
            relevant_passage_indices=(),
            question_term_coverage=0.0,
            best_cosine_distance=None,
            best_bm25_score=None,
            method_agreement_count=0,
            conflict_detected=False,
            reason="No passages were retrieved for the requested course.",
        )

    question_terms = extract_content_terms(question)
    signal_list = signals or []

    distances = [
        sig.get("dense_distance")
        for sig in signal_list
        if isinstance(sig.get("dense_distance"), (int, float))
    ]
    bm25_scores = [
        sig.get("lexical_bm25_score")
        for sig in signal_list
        if isinstance(sig.get("lexical_bm25_score"), (int, float))
    ]
    agreement_count = sum(
        1 for sig in signal_list if sig.get("method_agreement") is True
    )

    best_distance = min(distances) if distances else None
    best_bm25 = max(bm25_scores) if bm25_scores else None

    relevant_indices: list[int] = []
    covered_question_terms: set[str] = set()

    for idx, chunk in enumerate(contexts):
        chunk_terms = extract_content_terms(chunk)
        matched_terms = question_terms & chunk_terms
        covered_question_terms.update(matched_terms)

        sig = signal_list[idx] if idx < len(signal_list) else {}
        sig_bm25 = sig.get("lexical_bm25_score")
        sig_dist = sig.get("dense_distance")

        has_lexical_match = bool(matched_terms) or (
            isinstance(sig_bm25, (int, float)) and sig_bm25 > 0.0
        )
        has_semantic_paraphrase_signal = (
            isinstance(sig_dist, (int, float))
            and 0.0 < sig_dist <= policy.strong_semantic_only_max_distance
        )
        distance_not_orthogonal = (
            not isinstance(sig_dist, (int, float))
            or sig_dist <= policy.max_relevant_cosine_distance
        )

        if (has_lexical_match and distance_not_orthogonal) or has_semantic_paraphrase_signal:
            relevant_indices.append(idx)

    coverage = (
        round(len(covered_question_terms) / len(question_terms), 4)
        if question_terms
        else (1.0 if relevant_indices else 0.0)
    )

    conflict_detected = _detect_conflicting_passages(question_terms, contexts)
    if conflict_detected:
        return RetrievalEvidenceAssessment(
            evidence_status="conflicting_context",
            policy_name=policy.name,
            retrieved_count=len(contexts),
            relevant_passage_indices=tuple(relevant_indices),
            question_term_coverage=coverage,
            best_cosine_distance=best_distance,
            best_bm25_score=best_bm25,
            method_agreement_count=agreement_count,
            conflict_detected=True,
            reason="Retrieved passages contain conflicting statements or figures.",
        )

    if not relevant_indices:
        return RetrievalEvidenceAssessment(
            evidence_status="irrelevant_context",
            policy_name=policy.name,
            retrieved_count=len(contexts),
            relevant_passage_indices=(),
            question_term_coverage=coverage,
            best_cosine_distance=best_distance,
            best_bm25_score=best_bm25,
            method_agreement_count=agreement_count,
            conflict_detected=False,
            reason="Retrieved passages lack term overlap or supporting semantic similarity with the question.",
        )

    has_strong_semantic_only = (
        best_distance is not None
        and 0.0 < best_distance <= policy.strong_semantic_only_max_distance
    )
    if coverage >= policy.min_sufficient_term_coverage or (
        agreement_count > 0 and coverage > 0.0
    ) or (has_strong_semantic_only and len(relevant_indices) >= 1 and coverage > 0.0):
        return RetrievalEvidenceAssessment(
            evidence_status="sufficient_context",
            policy_name=policy.name,
            retrieved_count=len(contexts),
            relevant_passage_indices=tuple(relevant_indices),
            question_term_coverage=coverage,
            best_cosine_distance=best_distance,
            best_bm25_score=best_bm25,
            method_agreement_count=agreement_count,
            conflict_detected=False,
            reason="Retrieved passages cover core question terms with supporting retrieval signals.",
        )

    return RetrievalEvidenceAssessment(
        evidence_status="partial_context",
        policy_name=policy.name,
        retrieved_count=len(contexts),
        relevant_passage_indices=tuple(relevant_indices),
        question_term_coverage=coverage,
        best_cosine_distance=best_distance,
        best_bm25_score=best_bm25,
        method_agreement_count=agreement_count,
        conflict_detected=False,
        reason="Retrieved passages provide only partial overlap or weak signal for the question.",
    )


def verify_source_references(
    sources_metadata: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build deduplicated source list strictly from retrieved metadata records."""
    verified: list[dict[str, Any]] = []
    for metadata in sources_metadata:
        if not isinstance(metadata, dict):
            continue
        source = {
            "document_id": metadata.get("document_id"),
            "file_name": metadata.get("file_name"),
            "chunk_index": metadata.get("chunk_index"),
        }
        if source["document_id"] is None and source["file_name"] is None:
            continue
        if source not in verified:
            verified.append(source)
    return verified


def check_response_grounding(
    answer: str,
    contexts: list[str],
) -> GroundingCheckResult:
    """
    Verify that cited [Reference N] markers exist and answer content overlaps
    with cited/retrieved passages.
    """
    cited_indices = tuple(
        int(match) for match in _REF_CITATION_RE.findall(answer or "")
    )
    invalid_indices = tuple(
        idx for idx in cited_indices if idx < 1 or idx > len(contexts)
    )
    if invalid_indices:
        return GroundingCheckResult(
            is_grounded=False,
            cited_indices=cited_indices,
            invalid_cited_indices=invalid_indices,
            grounded_term_overlap=0,
            reason=f"Answer cited non-existent reference indices: {invalid_indices}.",
        )

    if not contexts:
        return GroundingCheckResult(
            is_grounded=False,
            cited_indices=cited_indices,
            invalid_cited_indices=(),
            grounded_term_overlap=0,
            reason="Cannot ground response without retrieved passages.",
        )

    if cited_indices:
        target_chunks = [contexts[idx - 1] for idx in dict.fromkeys(cited_indices)]
    else:
        target_chunks = contexts

    context_terms: set[str] = set()
    for chunk in target_chunks:
        context_terms.update(extract_content_terms(chunk))

    answer_terms = extract_content_terms(answer)
    overlap = len(answer_terms & context_terms)

    if len(answer_terms) >= 3 and overlap == 0:
        return GroundingCheckResult(
            is_grounded=False,
            cited_indices=cited_indices,
            invalid_cited_indices=(),
            grounded_term_overlap=0,
            reason="Answer shares no content terms with the cited/retrieved references.",
        )

    return GroundingCheckResult(
        is_grounded=True,
        cited_indices=cited_indices,
        invalid_cited_indices=(),
        grounded_term_overlap=overlap,
        reason="Answer aligns with valid retrieved references.",
    )


def parse_llm_json_object(raw_response: str, *, context_label: str) -> dict[str, Any]:
    """Strip optional markdown code fences and parse a JSON object from LLM output."""
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise AIResponseError(f"AI returned an empty {context_label} response.")

    text = raw_response.strip()
    if text.startswith("```"):
        if "\n" in text:
            text = text.split("\n", 1)[1]
        text = text.rsplit("```", 1)[0].strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise AIResponseError(f"Invalid AI {context_label} response: {error}") from error

    if not isinstance(parsed, dict):
        raise AIResponseError(
            f"Invalid AI {context_label} response: expected JSON object."
        )
    return parsed
