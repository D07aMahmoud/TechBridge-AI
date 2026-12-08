from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
import re

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize multilingual natural text and code identifiers into lexical terms."""
    if not text:
        return []

    tokens: list[str] = []
    for raw_token in _WORD_RE.findall(text.lower()):
        tokens.append(raw_token)
        if "_" in raw_token:
            for part in raw_token.split("_"):
                if part and part != raw_token:
                    tokens.append(part)
    return tokens


@dataclass(frozen=True)
class RankedCandidate:
    """Scored retrieval candidate used during lexical ranking and rank fusion."""

    key: str
    document: str
    metadata: dict
    score: float


class BM25Index:
    """Pure-Python Okapi BM25 index over an isolated candidate set."""

    def __init__(
        self,
        documents: Sequence[str],
        metadatas: Sequence[dict],
        keys: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not (len(documents) == len(metadatas) == len(keys)):
            raise ValueError("documents, metadatas, and keys must have equal length.")

        self.k1 = k1
        self.b = b
        self._documents = list(documents)
        self._metadatas = list(metadatas)
        self._keys = list(keys)

        self._tokenized_docs = [tokenize_for_bm25(doc) for doc in self._documents]
        self._doc_freqs: list[Counter[str]] = [
            Counter(tokens) for tokens in self._tokenized_docs
        ]
        self._doc_lens = [len(tokens) for tokens in self._tokenized_docs]
        self._num_docs = len(self._documents)
        self._avg_doc_len = (
            sum(self._doc_lens) / self._num_docs if self._num_docs > 0 else 0.0
        )

        df_counts: Counter[str] = Counter()
        for freq_map in self._doc_freqs:
            for term in freq_map:
                df_counts[term] += 1

        # Lucene-style non-negative BM25 IDF prevents negative weights on tiny corpora.
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))
            for term, df in df_counts.items()
        }

    def score_query(self, query: str) -> list[RankedCandidate]:
        """Score all indexed documents against query and return positive matches sorted."""
        if self._num_docs == 0:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        unique_query_terms = list(dict.fromkeys(query_tokens))
        avg_dl = self._avg_doc_len if self._avg_doc_len > 0 else 1.0
        scored: list[RankedCandidate] = []

        for idx in range(self._num_docs):
            doc_len = self._doc_lens[idx]
            if doc_len == 0:
                continue

            tf_map = self._doc_freqs[idx]
            total_score = 0.0
            for term in unique_query_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avg_dl))
                total_score += idf * ((tf * (self.k1 + 1.0)) / denom)

            if total_score > 0.0:
                scored.append(
                    RankedCandidate(
                        key=self._keys[idx],
                        document=self._documents[idx],
                        metadata=self._metadatas[idx],
                        score=total_score,
                    )
                )

        scored.sort(key=lambda item: (-item.score, item.key))
        return scored


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RankedCandidate]],
    *,
    k: int = 60,
    top_n: int = 5,
) -> list[RankedCandidate]:
    """Fuse ranked candidate lists deterministically via Reciprocal Rank Fusion."""
    if k <= 0:
        raise ValueError("RRF constant k must be positive.")
    if top_n <= 0:
        raise ValueError("top_n must be positive.")

    rrf_scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    first_seen_order: dict[str, int] = {}
    candidates_by_key: dict[str, RankedCandidate] = {}

    for ranked in ranked_lists:
        for rank_idx, candidate in enumerate(ranked, start=1):
            key = candidate.key
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (k + rank_idx))
            if key not in best_rank or rank_idx < best_rank[key]:
                best_rank[key] = rank_idx
            if key not in candidates_by_key:
                candidates_by_key[key] = candidate
                first_seen_order[key] = len(first_seen_order)

    fused = [
        RankedCandidate(
            key=key,
            document=candidates_by_key[key].document,
            metadata=candidates_by_key[key].metadata,
            score=score,
        )
        for key, score in rrf_scores.items()
    ]

    fused.sort(
        key=lambda item: (
            -item.score,
            best_rank[item.key],
            first_seen_order[item.key],
            item.key,
        )
    )
    return fused[:top_n]
