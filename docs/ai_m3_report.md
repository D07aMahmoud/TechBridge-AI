# TechBridge-AI — AI-M3 Implementation Report
**Grounded Assessment + Reliable Chatbot + Bilingual Offline Evaluation**

---

## 1. Executive Summary & Scope
AI-M3 strengthens two core student-facing AI services—**Automated Short Answer Grading (`ExamAnalysisService`)** and **RAG Chatbot (`ChatbotService`)**—through shared retrieval relevance diagnostics, grounding checks, explicit uncertainty/abstention policies, rubric validation, and a zero-network bilingual (English / Arabic / Mixed) evaluation framework.

All changes remain strictly on the AI layer:
- Zero FastAPI routes, authentication, or backend CRUD edits.
- Zero new external dependencies (`requirements.txt` unchanged).
- Zero live paid API calls in tests; zero modifications to persistent `chroma_db/`.
- Zero execution of student-submitted code.

---

## 2. Architecture & Data Flow

```text
User / Caller
  ├── ChatbotService.ask_question(question, course_id)
  │     └── RAGPipeline.retrieve_context_with_signals(...)
  │           ├── Dense cosine distance (Chroma hnsw:space="cosine", dist = 1 - cos_sim)
  │           └── Course-scoped BM25 + RRF (k=60)
  │     └── grounding_utils.evaluate_retrieval_evidence(policy=CHATBOT_RETRIEVAL_POLICY)
  │           ├── no_context / irrelevant_context / conflicting_context / retrieval_error -> ABSTAIN (LLM not called)
  │           └── sufficient_context / partial_context -> LLMRouter -> check_response_grounding()
  │                 ├── invalid [Reference N] or 0 content overlap -> ungrounded_abstained
  │                 └── grounded -> verified sources + answer
  │
  └── ExamAnalysisService.analyze_answer(question, student_answer, reference_answer, course_id, rubric, max_score)
        ├── exam_assessment_guardrails.prepare_rubric() & inspect_student_answer_signals()
        ├── Optional RAGPipeline.retrieve_context_with_signals() + evaluate_retrieval_evidence(policy=EXAM_RETRIEVAL_POLICY)
        └── LLMRouter -> parse_llm_json_object() -> ExamAnalysisResult
              └── validate_exam_analysis() -> score-band, rubric sum, echo/filler checks
                    └── assessment_reliability (uncalibrated confidence notice + human_review_recommended)
```

---

## 3. Reused Components vs. Newly Introduced Abstractions

### Reused Existing Components
- `RAGPipeline` ([app/rag/rag_pipeline.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/rag/rag_pipeline.py)), `BM25Index` & `reciprocal_rank_fusion` ([app/rag/hybrid_retriever.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/rag/hybrid_retriever.py)), and `VectorStore` ([app/services/vector_store.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/services/vector_store.py)).
- `gemini_service` / `LLMRouter` multi-provider abstraction ([app/services/gemini_service.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/services/gemini_service.py), [app/services/llm_router.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/services/llm_router.py)).
- `AIResponseError` / `AIProviderError` ([app/core/exceptions.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/core/exceptions.py)).

### Newly Introduced Abstractions & Rationale
- **Shared Primitives** ([app/services/grounding_utils.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/services/grounding_utils.py)):
  - *Why shared*: Bilingual normalization/term extraction, retrieval signal evaluation (`evaluate_retrieval_evidence`), source verification (`verify_source_references`), citation checking (`check_response_grounding`), and JSON object parsing (`parse_llm_json_object`) solve identical problems in both services.
  - *Why policies remain separate*: `CHATBOT_RETRIEVAL_POLICY` abstains conservatively on irrelevant/conflicting passages because a student-facing chatbot should not speculate without course evidence. `EXAM_RETRIEVAL_POLICY` informs `ExamAnalysisService` when course retrieval is weak/missing/conflicting and marks `assessment_reliability.human_review_recommended = True` rather than discarding a supplied instructor `reference_answer` or `rubric`.
- **ASAG Guardrails** ([app/services/exam_assessment_guardrails.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/services/exam_assessment_guardrails.py)): Keeps rubric normalization, score-band checks, and filler/question-echo detection isolated to exam grading.
- **Offline Evaluation Package** ([app/evaluation/bilingual_eval_dataset.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/evaluation/bilingual_eval_dataset.py), [app/evaluation/benchmark_runner.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/evaluation/benchmark_runner.py)): Isolated offline benchmarking without polluting production services.

---

## 4. API & Schema Compatibility Decisions
- `ExamAnalysisService.analyze_answer(question, student_answer, reference_answer=None, course_id=None, *, rubric=None, max_score=100.0, normalize_rubric=False)`:
  - Preserves all existing positional/keyword arguments and existing response keys (`status`, `analysis`, `sources`), adding backward-compatible `assessment_reliability`.
  - `ExamAnalysisResult` ([app/schemas/exam_schema.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/schemas/exam_schema.py)) adds `criterion_scores: list[CriterionScoreResult] = Field(default_factory=list)` so payloads without rubrics remain valid.
- `ChatbotService.ask_question(question, course_id, *, policy=CHATBOT_RETRIEVAL_POLICY)`:
  - Preserves `"answer"`, `"sources"`, `"status"` (`"success"` and `"no_references"` unchanged), adding `"abstained"` and `"grounding"` metadata plus new explicit abstention statuses (`"insufficient_context"`, `"conflicting_context"`, `"retrieval_error"`, `"ungrounded_abstained"`).
- `RAGPipeline.retrieve_context` preserves its exact 4-key return dict (`question`, `course_id`, `context`, `sources`), while `retrieve_context_with_signals` exposes raw cosine distances, cosine similarity, BM25 scores, ranks, and method agreement. Both services respect monkeypatched `rag_pipeline.retrieve_context` for test compatibility.

---

## 5. Scoring, Rubric, & Retrieval Abstention Policies

### ASAG Scoring & Rubric Policy
- **Provisional Score Bands** (`0–100` integer scale):
  - `85–100` → `"Correct"`
  - `35–84` → `"Partially Correct"`
  - `0–34` → `"Incorrect"`
- **Rubric Validation**:
  - `max_score` must be positive and finite; criteria must have unique non-empty names and consistently specify either `max_points` or `weight`.
  - Unless `normalize_rubric=True` (proportional scaling with exact sum preservation), `sum(max_points)` must equal `max_score` (or weights must sum to `1.0` / `100.0`).
  - Post-LLM checks reject invented/missing/duplicate criteria, per-criterion over-allocation, sum-to-`answer_score` mismatches `> 2%`, band contradictions, and `"Correct"` grades on filler (`"I don't know"`, `"لا أعرف"`) or question-echo responses.
- **Uncertainty**: `assessment_reliability["confidence_calibrated"]` is hardcoded `False`; `evaluation_confidence` is explicitly documented as an uncalibrated LLM self-estimate. Missing both reference/rubric and relevant course context sets `status="insufficient_evidence"` and `human_review_recommended=True`.

### Retrieval Score Semantics & Abstention Policy (Provisional)
- ChromaDB `techbridge_knowledge` uses `hnsw:space="cosine"`, so `dense_distance = 1 - cosine_similarity ∈ [0, 2]`.
- `BM25Index` scores are unbounded non-negative floats; RRF scores (`1/(k+rank)`) measure rank fusion, **not** calibrated relevance probability. Therefore, scales are inspected separately rather than combined into a synthetic single number.
- **Provisional Heuristics** (NOT statistically calibrated on live `gemini-embedding-001` labeled pairs):
  - `no_context`: 0 retrieved passages → `"no_references"`.
  - `conflicting_context`: opposing numbers or polarity across chunks sharing question terms → abstain (`"conflicting_context"`).
  - `irrelevant_context`: 0 lexical term overlap, 0 BM25 score, and no real paraphrase distance (`0 < dist <= 0.40`). Note: `dist == 0.0` with 0 lexical overlap is treated as irrelevant to guard against constant dummy test vectors.
  - `partial_context` / `sufficient_context`: proceeds with grounding instructions; post-LLM `check_response_grounding` rejects out-of-range `[Reference N]` markers and zero-overlap answers (`"ungrounded_abstained"`).

---

## 6. Bilingual Offline Evaluation Methodology & Results

**Dataset**: `ai_m3_bilingual_v1` ([app/evaluation/bilingual_eval_dataset.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/evaluation/bilingual_eval_dataset.py)) — `14` ASAG cases (`9` EN, `3` AR, `1` mixed scored + `1` empty rejected) and `12` Chatbot cases (`9` EN, `2` AR, `1` mixed).
**Methodological Caveat**: Synthetic engineering fixtures with mocked LLM/retrieval outputs; measures deterministic baselines, guardrail enforcement, and abstention policy behavior—**not** live Gemini/embedding accuracy or statistical calibration.

### Observed Offline Benchmark Output (`python -m app.evaluation.benchmark_runner`)
- **ASAG**:
  - `exact_match_baseline` (13 scored): `MAE = 55.08`, `Weighted F1 = 0.1448`, `QWK = 0.0`, `band_consistency = 1.0`.
  - `concept_coverage_baseline` (13 scored): `MAE = 9.77`, `Weighted F1 = 0.9251`, `QWK = 0.9465`, `band_consistency = 1.0`.
  - `ExamAnalysisService` (mocked aligned + adversarial payloads): `MAE = 0.0`, `Weighted F1 = 1.0`, `QWK = 1.0`, `band_consistency = 1.0`, `empty_input_rejection_rate = 1.0`, `adversarial_invalid_output_rejection_rate = 1.0`, `human_review_rate = 0.1538` (flagging echo + missing-reference cases).
- **Chatbot**:
  - `naive_rag_baseline`: `answer_coverage = 1.0`, `correct_abstention_rate = 0.1429`, `false_abstention_rate = 0.0`, `unsupported_answer_rate = 0.50`.
  - `gated_chatbot`: `answer_coverage = 1.0`, `abstention_rate = 0.5833`, `correct_abstention_rate = 1.0`, `false_abstention_rate = 0.0`, `grounded_answer_rate = 1.0`, `unsupported_answer_rate = 0.0`, `adversarial_invalid_citation_abstention_rate = 1.0` (Arabic, English, and mixed answerable cases all `1.0` coverage; English/Arabic unanswerable cases `1.0` correct abstention).

---

## 7. Research Candidates & Decision Record

| Domain | Current Choice | Candidate Alternatives | Evidence & Cost Caveats | Reconsideration Condition |
|---|---|---|---|---|
| **RAG / Chatbot** | `gemini-embedding-001` + Structure-aware chunking + Hybrid BM25/RRF + Conservative relevance gating | `BGE-M3` (`arXiv:2402.03216`), `Mistral-7B`/Llama local RAG, cross-encoder reranking, semantic chunking | Qu et al. (2025) refutes consistent semantic-chunking gains on natural docs. Local `BGE-M3`/Mistral require GPU/RAM hosting and full `3072-d` Chroma re-indexing; unexecuted in offline suite. | Revisit `BGE-M3` or reranker if live Arabic/English RAG evaluation shows recall failures with `gemini-embedding-001`. |
| **ASAG** | Prompted multi-provider LLM (`LLMRouter`) + Rubric/band guardrails + Reliability signals | `SVR`/`RF`/`GBDT`/`Ridge`, `Dependency-graph+SVR` (Mohler et al., 2011), `BERT+BiLSTM`/`CNN`/`LSTM` | Neural/ML ASAG models require hundreds of human-double-scored TechBridge bilingual `(question, ref, answer, score)` pairs; benchmark scores on English Mohler/SciEntsBank do not transfer zero-shot. | Collect >= 200 human-double-scored TechBridge bilingual responses and compute inter-annotator QWK first. |
| **Code Review** *(Research Context)* | Prompted `CodeReviewService` (no code execution) | `LLaMA-Reviewer`, `Carllm`, `CodeBERT`/`CodeT5`, `Twin-LSTM` | Out of AI-M3 implementation scope; `Carllm` DOI unverified in prior snippet; fine-tuning requires GPU + educational bug corpus. | AI-M4: add non-executing Python `ast.parse` static pre-checks + structured FP/precision eval. |
| **Performance** *(Research Context)* | AI-M2 deterministic metrics + LLM narration | `BKT`, `DKT`, `Explainable ML` | Blocked on longitudinal timestamped skill-attempt logs (current schema is snapshot-only). | Reconsider once backend logs item-level skill histories. |

---

## 8. Security, Privacy, & Known Limitations
- **Security & Privacy**: Student answers and course documents are treated as untrusted text in prompts; zero student code is executed; secret redaction (`app/core/logging.py`) remains active; offline tests use no real learner PII or live API keys.
- **Known Limitations**:
  1. Provisional retrieval thresholds (`strong_semantic_only_max_distance = 0.40`, `min_sufficient_term_coverage = 0.34`) are uncalibrated against live `gemini-embedding-001` distance distributions.
  2. `_detect_conflicting_passages` only detects explicit numeric or negation polarity mismatches on overlapping terms—subtle semantic contradictions require live LLM/NLI judgment.
  3. `check_response_grounding` verifies `[Reference N]` index validity and coarse bilingual term overlap; it is an approximate guardrail, not full factual entailment verification.
  4. `ai_m3_bilingual_v1` sample sizes (`n=14` ASAG, `n=12` Chatbot) are too small for statistically conclusive F1/QWK generalization.

---

## 9. Next Recommendation (AI-M4)
**AI-M4 — Safe Static Pre-Checks & Structured Output for Code Review**: add non-executing Python `ast.parse` syntax/structural diagnostics before LLM code review, define a structured review schema, and build a small offline precision/false-positive benchmark distinguishing synthetic vs. real student bugs.
