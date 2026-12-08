# TechBridge-AI — Final AI Track Technical Report

> **Release Scope & Integrity Notice**: This report covers the **AI Track only** (`AI-M1` through `AI-M5`, Post-Audit Critical Fixes & Application Integration, and final verification). All claims below are grounded directly in the verified repository source files, read-only `chroma_db/chroma.sqlite3` inspection, safe runtime configuration (`get_safe_config_summary()`), and offline verification runs. Passing offline tests verifies software architecture, deterministic guardrails, routing, schemas, and mocked integration paths—**not** live API quality or pilot/production readiness, which remain blocked on anonymized human-labeled TechBridge calibration datasets and approved live benchmarks.

---

## 1. Milestone Summary (AI-M1 through Post-Audit)

| Milestone | Scope & Deliverables | Key Modules / Artifacts | Verification Status |
|---|---|---|---|
| **AI-M1: Retrieval Foundation Hardening** | Structure-aware recursive chunking (`structure_aware_v1`) preserving paragraphs & fenced code blocks, deterministic scoped chunk IDs, metadata versioning (`chunker_version`, `embedding_model`, `content_hash`), pure-Python Okapi BM25 + RRF (`k=60`) hybrid retrieval with dense-only fallback, and non-destructive migration inspection/backup utilities. | `app/rag/text_chunker.py`, `app/rag/rag_pipeline.py`, `app/rag/hybrid_retriever.py`, `app/rag/migration.py`, `tests/test_hybrid_retrieval.py`, `tests/test_text_chunker.py`, `tests/test_retrieval_benchmark.py` | Offline verified (`hybrid` + dense fallback + legacy dedupe). |
| **AI-M2: Deterministic Performance Analytics & Guardrails** | Centralized deterministic metric calculation prior to LLM narrative synthesis (weighted percentage average, band thresholds `90/75/60`, case-insensitive per-subject summaries, `±2.0` progress delta classification, completion rate over recognized submission statuses, recurring-error frequencies), finite-number validation, and post-LLM consistency rejection. | `app/services/performance_metrics.py`, `app/schemas/performance_schema.py`, `app/services/performance_analysis_service.py`, `tests/test_performance_analysis.py` | Offline verified (`PerformanceAnalysisService` + guardrails). |
| **AI-M3: Grounded Assessment, Reliable Chatbot & Bilingual Evaluation** | Shared bilingual normalization, retrieval diagnostics (`retrieve_context_with_signals`), conservative chatbot abstention (`no_context`, `irrelevant_context`, `conflicting_context`, `retrieval_error`) + post-LLM `[Reference N]` verification, rubric validation/normalization, ASAG score-band (`<35`/`35–84`/`>=85`) & echo/filler checks, explicit `confidence_calibrated=False` disclosure, and bilingual EN/AR/mixed offline evaluation harness. | `app/services/grounding_utils.py`, `app/services/chatbot_service.py`, `app/services/exam_assessment_guardrails.py`, `app/services/exam_analysis_service.py`, `app/schemas/exam_schema.py`, `app/evaluation/bilingual_eval_dataset.py`, `app/evaluation/benchmark_runner.py`, `docs/ai_m3_report.md` | Offline verified on `ai_m3_bilingual_v1` synthetic/mocked fixtures. |
| **AI-M4: Safe Static Pre-Checks & Reliable Code Review** | Non-executing Python `ast.parse` syntax and configurable heuristic pre-checks (`StaticAnalyzerConfig`), structured `CodeReviewResult` / `AICodeReviewPayload` contract, AI-vs-AST non-contradiction checks, static-only fallback (`ai_unavailable_static_only`), and false-positive evaluation suite. Zero execution of student code. | `app/services/static_code_analyzer.py`, `app/schemas/code_review_schema.py`, `app/services/code_review_service.py`, `app/evaluation/code_review_eval_dataset.py`, `app/evaluation/code_review_benchmark.py`, `tests/test_code_review_m4.py`, `docs/ai_m4_report.md` | Offline verified with non-execution canary and `ai_m4_static_code_v1`. |
| **AI-M5: Live Calibration & Real-Data Evaluation Framework** | PII/secret anonymization gate (`CalibrationDatasetBundle`), agreement/calibration math (MAE, RMSE, Pearson $r$, QWK, Youden's J distance calibration, `±1pt` threshold stability), offline provider comparison harness (`allow_live_calls=False` default), unified 6-component runner, and strict `NOT_READY_REQUIRES_REAL_CALIBRATION` gate. | `app/schemas/evaluation_schema.py`, `app/evaluation/calibration_metrics.py`, `app/evaluation/provider_comparison.py`, `app/evaluation/m5_calibration_runner.py`, `tests/test_calibration_m5.py`, `docs/ai_m5_report.md` | Offline verified with seeded synthetic bundle (`seed=42`). |
| **Post-Audit Fixes & FastAPI AI Integration** | Blocked oversized code before LLM prompt (`input_rejected` / `ValueError`), unified `review_code` validation/contradiction checks, `<UNTRUSTED_EXAM_ANALYSIS>` isolation & `RecommendationResult` schema in `RecommendationService`, opt-in `fallback_on_response_error` & preserved error chains in `LLMRouter`, FastAPI AI integration boundary (`/health`, `/api/v1/*`), lazy `VectorStore` properties + deleters, in-batch embedding deduplication & batching (`batch_size=16`), DOCX table extraction, whitespace-only ID rejection, removed dead `app/rag/pipeline.py`, and docs updates. | `app/main.py`, `app/api/`, `app/services/code_review_service.py`, `app/services/recommendation_service.py`, `app/schemas/recommendation_schema.py`, `app/services/llm_router.py`, `app/services/vector_store.py`, `app/services/embedding_service.py`, `app/rag/document_loader.py`, `README.md`, `docs/ai_architecture_assessment.md`, `docs/ai_post_audit_fixes_report.md` | Offline verified via `TestClient` + full offline suite. |

---

## 2. AI Component Architecture

1. **Document Ingestion & Hybrid RAG (`app/rag/`, `app/services/embedding_service.py`, `app/services/vector_store.py`)**
   - Extraction: PDF (`pymupdf`) and DOCX (`python-docx` iterating paragraphs and tables in reading order with merged-cell deduplication).
   - Chunking: `structure_aware_v1` deterministic recursive splitter (`fixed_v1` preserved for compatibility) maintaining paragraph/code-block boundaries and generating scoped chunk IDs (`document_id + scope_digest + index + content_digest`).
   - Retrieval: Lazy ChromaDB `PersistentClient` (`techbridge_knowledge`, `hnsw:space: cosine`) + course-scoped pure-Python `BM25Index` fused via Reciprocal Rank Fusion (`k=60`) with automatic dense-only fallback and legacy duplicate collapsing.
2. **Grounded RAG Chatbot (`app/services/chatbot_service.py`, `app/services/grounding_utils.py`)**
   - Pre-LLM gating via `evaluate_retrieval_evidence(policy=CHATBOT_RETRIEVAL_POLICY)`: abstains without calling an LLM on `no_context`, `irrelevant_context`, `conflicting_context`, or `retrieval_error`.
   - Post-LLM check (`check_response_grounding`): verifies `[Reference N]` index bounds and bilingual term overlap before returning `"success"` or `"ungrounded_abstained"`.
3. **Exam Answer Assessment / ASAG (`app/services/exam_analysis_service.py`, `app/services/exam_assessment_guardrails.py`, `app/schemas/exam_schema.py`)**
   - Optional rubric validation & proportional normalization (`RubricCriterion`), empty/echo/filler detection, optional course RAG evidence signals (`EXAM_RETRIEVAL_POLICY`), JSON-mode LLM call, band/criterion reconciliation (`validate_exam_analysis`), and explicit uncalibrated reliability reporting (`confidence_calibrated=False`).
4. **Safe Static Pre-Checks & Code Review (`app/services/static_code_analyzer.py`, `app/services/code_review_service.py`, `app/schemas/code_review_schema.py`)**
   - Rejects oversized input (`>50,000` chars or `>2,000` lines) before LLM invocation.
   - Runs non-executing Python `ast.parse(..., mode="exec")` syntax & heuristic checks (`eval`/`exec`/`__import__`, `os.system`, `subprocess(..., shell=True)`, unsafe `pickle`/`yaml`, bare `except`, mutable defaults, `== None`, `except Exception: pass`).
   - Wraps code in `<UNTRUSTED_STUDENT_CODE>` delimiters and validates both structured (`review_code_structured`) and legacy (`review_code`) outputs against AST facts.
5. **Performance Analytics (`app/services/performance_analysis_service.py`, `app/services/performance_metrics.py`, `app/schemas/performance_schema.py`)**
   - Computes exact metrics deterministically first, supplies them as read-only facts to the LLM narrator, and rejects contradictory averages/bands/trends (`AIResponseError`).
6. **Learning Recommendations (`app/services/recommendation_service.py`, `app/schemas/recommendation_schema.py`)**
   - Isolates `exam_analysis` inside `<UNTRUSTED_EXAM_ANALYSIS>` with tag escaping, validates output via `RecommendationResult` (`generate_recommendations_structured`), and rejects leaked prompt-injection markers or `100%` mastery contradictions on low scores.
7. **Multi-Provider LLM Routing & Approved FastAPI AI Boundary (`app/core/`, `app/services/llm_router.py`, `app/services/provider_registry.py`, `app/main.py`, `app/api/`)**
   - Lazy `ProviderRegistry` routing tasks across `gemini`, `openai`, `groq`, and `ollama` with secret-redacted logging (`SecretRedactingFilter` / `redact_secrets`), opt-in `fallback_on_response_error`, and preserved failure context.
   - FastAPI entrypoint (`app/main.py`) exposing `GET /health` and `/api/v1/{rag/ingest,chatbot/ask,exam/analyze,code-review/analyze,performance/analyze,recommendations/generate}` with standardized HTTP status mapping (`400`, `404`, `502`, `503`).

---

## 3. Models, Technologies, Providers, & Embeddings

### Implemented Technologies & Core Dependencies (`requirements.txt` unchanged)
- **API & Validation**: `fastapi==0.165.0`, `uvicorn==0.55.0`, `pydantic==2.14.4`, `starlette==1.10.0`
- **AI & Vector Store**: `google-genai==3.6.1`, `chromadb==1.5.9`, `requests==2.34.2`
- **Document Processing & Testing**: `pymupdf==2.2`, `python-docx==1.2.0`, `python-dotenv==1.2.4`, `pytest==9.2.0`

### Configured Providers vs. Live Tested Status (`get_safe_config_summary()`)
| Provider | Adapter & Status | Configured / Default Model | Live Tested Status |
|---|---|---|---|
| **Gemini (`gemini`)** | `app/services/gemini_adapter.py` (`google-genai` SDK, lazy client) | Configured in `.env`: `gemini-3.8-flash` (code default `DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"`) | **Not run in release verification** (`5` `@pytest.mark.live` tests deselected; no paid live API calls made). |
| **OpenAI (`openai`)** | `app/services/providers/openai_adapter.py` (optional lazy import of `openai` SDK) | Default `gpt-4o-mini`; `configured=false`, `sdk_installed=false` | **Not installed / Not run live** (covered by unit tests with mocked SDK clients). |
| **Groq (`groq`)** | `app/services/providers/groq_adapter.py` (optional lazy import of `groq` SDK) | Default `llama-3.3-70b-versatile`; `configured=false`, `sdk_installed=false` | **Not installed / Not run live** (covered by unit tests with mocked SDK clients). |
| **Ollama (`ollama`)** | `app/services/providers/ollama_adapter.py` (`requests.post` to `/api/generate`) | Default `llama3.1` at `http://localhost:11434`; `ollama_enabled=false`, `configured=false` | **Not enabled / Not run live** (covered by unit tests with mocked HTTP responses). |

### Embedding Model Verification
- `EmbeddingService` (`app/services/embedding_service.py`) explicitly sets `self.model = "gemini-embedding-001"` and calls `client.models.embed_content(...)` with in-batch deduplication and batching (`batch_size=16`).
- Read-only inspection of persistent `chroma_db/chroma.sqlite3` confirms collection `techbridge_knowledge` (`dimension=3072`) with **`15`** untouched legacy embeddings.

### Research Candidates vs. Actually Deployed/Implemented Models
| Literature / Survey Candidate | Implementation Status | Repository Reality |
|---|---|---|
| `BM25` (Robertson & Zaragoza, 2009) & `RRF` (`k=60`, Cormack et al., 2009) | **Implemented** | Pure-Python `BM25Index` and `reciprocal_rank_fusion` in `app/rag/hybrid_retriever.py`. |
| Deterministic Structure-Aware Chunking (informed by Qu et al., 2025) | **Implemented** | `structure_aware_v1` in `app/rag/text_chunker.py`; semantic embedding-clustering chunking was **rejected**. |
| Prompted Multi-Provider LLMs + Non-Executing Python AST Pre-Checks | **Implemented** | Deployed architecture across `ExamAnalysisService`, `ChatbotService`, `CodeReviewService`, `PerformanceAnalysisService`, and `RecommendationService`. |
| `BGE-M3` (`M3-Embedding`, `arXiv:2402.03216`) | **Not Integrated** | Deferred pending live Arabic/English retrieval failure evidence and approved `3072-d` -> `1024-d` re-indexing migration. |
| `BKT` / `DKT` / Tabular ML (`RF`, `GBDT`, `SVR`) | **Not Integrated** | Blocked on longitudinal timestamped skill-attempt logs and labeled cohort datasets. |
| Supervised ASAG (`Dependency Graph+SVR`, `BERT-ASAG`, `BERT+BiLSTM+Capsule`) | **Not Integrated** | Blocked on `>= 200` double-scored bilingual TechBridge exam items. |
| Fine-Tuned Code Review (`LLaMA-Reviewer`, `Carllm`, `CodeBERT`, `CodeT5`) | **Not Integrated** | Research only; blocked on curated bug/diff corpora and GPU serving justification. |

---

## 4. Recorded Offline Tests & Release Verification

All offline tests use isolated temporary ChromaDB directories (`tests/conftest.py`), deterministic fixtures, and mocked provider SDKs—no live API calls or code execution occur:
- **Complete offline test suite**: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q` → **`213 passed, 5 deselected`** (run after final code and report edits; live tests deselected: `test_rag_pipeline.py`, `test_vector_store.py`, `test_exam_analysis_live.py`, `test_exam_analysis_rag.py`, `test_gemini_live.py`).
- **Offline evaluation runners** (synthetic fixtures / mocked profiles):
  - Bilingual ASAG & Chatbot runner (`python -m app.evaluation.benchmark_runner`, `ai_m3_bilingual_v1`): documented in [ai_m3_report.md](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/docs/ai_m3_report.md).
  - Static code-review benchmark (`python -m app.evaluation.code_review_benchmark`, `ai_m4_static_code_v1`): documented in [ai_m4_report.md](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/docs/ai_m4_report.md).
  - Unified 6-component calibration harness (`python -m app.evaluation.m5_calibration_runner --seed 42`): returns `pilot_readiness = NOT_READY_REQUIRES_REAL_CALIBRATION` (`ready_for_controlled_pilot = False`); documented in [ai_m5_report.md](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/docs/ai_m5_report.md).
- **Hygiene & Safety Checks**:
  - `git diff --check` passed cleanly (`exit 0`).
  - `chroma_db/chroma.sqlite3` untouched at `15` embeddings (`techbridge_knowledge`, `3072-d`).
  - `.env` and `requirements.txt` untouched and `.env`, `.venv/`, `chroma_db/` remain untracked/excluded in `.gitignore`.

---

## 5. Security Boundaries & Remaining Limitations

- **Security Boundaries Enforced**:
  - Zero execution of submitted student code (`ast.parse` only; no `exec`, `eval`, `compile`, or subprocess execution of learner inputs).
  - Strict oversized code cutoff before prompt construction (`>50,000` chars / `>2,000` lines).
  - Untrusted payload delimiters (`<UNTRUSTED_STUDENT_CODE>`, `<UNTRUSTED_EXAM_ANALYSIS>`) with closing-tag escaping.
  - Secret-redacted logging and HTTP error responses via `redact_secrets` (`AIza...`, `sk-...`, `gsk_...`, `?key=`, `Bearer ...`).
  - PII/secret scanner (`validate_anonymization`) blocking unredacted emails, phone numbers, and tokens in evaluation bundles.
- **Remaining Limitations**:
  - No human-labeled anonymized TechBridge evaluation datasets (`human_labeled_real`) exist yet; RAG distances (`0.40`/`0.85`) and ASAG score bands (`35`/`85`) are uncalibrated provisional thresholds, and `evaluation_confidence` is uncalibrated (`confidence_calibrated=False`).
  - Static AST pre-checks support Python only; non-Python code skips AST checks and relies on prompted LLM review.
  - `PerformanceAnalysisInput` is snapshot-only without timestamps, expected submission totals, `SubmissionInput.max_score`, or skill tags.
  - `chroma_db/chroma.sqlite3` in the local workspace still holds `15` pre-existing legacy duplicate test embeddings (preserved untouched per safety constraints).
  - `app/main.py` and `app/api/routes.py` intentionally omit authentication, RBAC, rate limiting, and persistent DB wiring.

---

## 6. Team Ownership Boundaries

- **AI Track Owned & Delivered**: RAG ingestion/chunking/hybrid retrieval (`app/rag/`), embedding & vector store wrappers, LLM routing/adapters/guardrails/services (`app/services/`, `app/schemas/`), secret-safe config/logging/exceptions (`app/core/`), offline evaluation & calibration harness (`app/evaluation/`), FastAPI AI service boundary (`app/main.py`, `app/api/`), AI test suite (`tests/`), and AI technical documentation (`README.md`, `docs/`).
- **Backend Team Owned (Preserved / Deferred to Platform Layer)**: User/instructor/course CRUD, PostgreSQL/relational persistence, JWT/session authentication, RBAC authorization, API gateway rate limiting, LMS assignment lifecycle tracking, and longitudinal interaction event logging.
- **Frontend Team Owned (Not Modified / None Present in Repository)**: Web/mobile UI components, client state, and instructor/student dashboards.
