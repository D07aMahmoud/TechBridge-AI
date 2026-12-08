# TechBridge-AI — Final Integration & Release Readiness Audit

> **Audit Scope & Method**: Read-only codebase, test, persistence, and documentation audit conducted across all modules after completion of AI-M1 through AI-M5. No source code, `.env`, `requirements.txt`, or persistent `chroma_db/` records were modified.
> **Core Architectural Finding**: The AI services layer (`app/rag/`, `app/services/`, `app/schemas/`, `app/evaluation/`) is modular and passes `201` offline tests, **but zero production HTTP/FastAPI routes or application entrypoints exist** (`app/api/__init__.py` is `0` bytes and no `main.py` exists). Consequently, none of the AI components are wired into live production call paths yet.

---

## 1. Component-by-Component Integration Status

| AI Component | Primary Modules | Internal AI Integration | Backend / Production App Integration | Status |
|---|---|---|---|---|
| **RAG Ingestion & Retrieval** | `app/rag/document_loader.py`, `text_chunker.py`, `hybrid_retriever.py`, `rag_pipeline.py`, `migration.py`, `app/services/embedding_service.py`, `vector_store.py` | Called internally by `ChatbotService` and `ExamAnalysisService`. | **Not wired** — no upload/ingestion or query API endpoint exists (`app/api/__init__.py` empty). | **AI Layer Complete / App Integration Missing** |
| **Chatbot** | `app/services/chatbot_service.py`, `app/services/grounding_utils.py` | Integrates `RAGPipeline.retrieve_context_with_signals`, `evaluate_retrieval_evidence`, `gemini_service.generate_for_task(..., task_type="chatbot_rag")`, and `check_response_grounding`. | **Not wired** — called only in `tests/` and `app/evaluation/`. | **AI Layer Complete / App Integration Missing** |
| **Answer Assessment (ASAG)** | `app/services/exam_analysis_service.py`, `exam_assessment_guardrails.py`, `app/schemas/exam_schema.py` | Integrates optional `RAGPipeline`, `prepare_rubric`, `gemini_service.generate_for_task(..., task_type="exam_analysis")`, and `validate_exam_analysis`. | **Not wired** — not connected to any exam submission route, nor automatically chained to `RecommendationService` or `PerformanceAnalysisService`. | **AI Layer Complete / App Integration Missing** |
| **Code Review** | `app/services/code_review_service.py`, `static_code_analyzer.py`, `app/schemas/code_review_schema.py` | Integrates non-executing Python AST `analyze_code_statically` + `gemini_service.generate_for_task(..., task_type="code_review")`. | **Not wired** — additionally, legacy `review_code() -> str` bypasses `CodeReviewResult` schema & `_validate_ai_against_static_report`. | **AI Layer Split (`review_code` vs `review_code_structured`) / App Integration Missing** |
| **Performance Analytics** | `app/services/performance_analysis_service.py`, `performance_metrics.py`, `app/schemas/performance_schema.py` | Integrates deterministic `compute_deterministic_metrics`, `gemini_service.generate_for_task(..., task_type="performance_analysis")`, and `validate_analysis_against_metrics`. | **Not wired** — operates on isolated snapshot dicts; no database/LMS event ingestion exists. | **AI Layer Complete / App Integration Missing** |
| **Recommendation Service** | `app/services/recommendation_service.py` | Calls `gemini_service.generate_for_task(..., task_type="recommendation")` with unstructured string output. | **Not wired** and **unhardened** — lacks Pydantic output schema, grounding/consistency guardrails, RAG/curriculum integration, and AI-M3/M4/M5 evaluation coverage. | **Legacy / Incomplete AI Hardening** |
| **LLM Router & Providers** | `app/services/llm_router.py`, `provider_registry.py`, `gemini_service.py`, `gemini_adapter.py`, `providers/` | Shared across all LLM-backed services via `gemini_service.generate_for_task`. | Active internally; `openai` and `groq` SDKs not installed in `requirements.txt` (optional lazy imports). | **AI Layer Ready (Minor Fallback Gap)** |

---

## 2. Actual Production Call Paths

1. **Application Entrypoint**: **None.** `Get-ChildItem -Path app -Recurse -Filter *.py` confirms `app/api/__init__.py` (`0` bytes) is the only file under `app/api/`, and no `main.py`, FastAPI router, CLI entrypoint, or background worker exists.
2. **Observed Callers**:
   - `rag_pipeline.ingest_document` / `retrieve_context*`: called only by `ChatbotService`, `ExamAnalysisService`, `tests/`, and `app/evaluation/m5_calibration_runner.py`.
   - `chatbot_service.ask_question`: called only by `tests/` and `app/evaluation/` (`benchmark_runner.py`, `m5_calibration_runner.py`).
   - `exam_analysis_service.analyze_answer`: called only by `tests/` and `app/evaluation/`.
   - `code_review_service.review_code` / `review_code_structured`: called only by `tests/` and `app/evaluation/`.
   - `performance_analysis_service.analyze_performance`: called only by `tests/` and `app/evaluation/`.
   - `recommendation_service.generate_recommendations`: called only by `tests/test_recommendation.py`.

---

## 3. Missing / Incomplete Integrations, Dead Code, & Duplication

1. **Missing FastAPI / Backend Integration** (`app/api/__init__.py` empty; `fastapi==0.165.0`, `uvicorn==0.55.0`, `websockets==17.4` listed in `requirements.txt` are unused).
2. **Dead / Redundant RAG Wrapper**: `app/rag/pipeline.py` (`process_document`, lines 5–22) is never imported or called anywhere in `app/` or `tests/`; `RAGPipeline.ingest_document` (`app/rag/rag_pipeline.py`) calls `load_document` and `split_text` directly.
3. **Unintegrated `RecommendationService`** (`app/services/recommendation_service.py:12–60`): Does not accept `PerformanceAnalysisResult` or `assessment_reliability`, returns unvalidated free text, and has no link to course RAG materials.
4. **DOCX Table Extraction Gap** (`app/rag/document_loader.py:22–33`): `load_docx` reads `document.paragraphs` only and silently drops DOCX tables (often containing grading rubrics, SQL schemas, or syllabi).
5. **Import-Time ChromaDB Side Effect** (`app/services/vector_store.py:9–17, 86`): `vector_store = VectorStore()` instantiates `chromadb.PersistentClient(path=CHROMA_DB_PATH)` on module import, forcing `tests/conftest.py` (`pytest_configure`) to monkeypatch `CHROMA_DB_PATH` before imports.
6. **Duplicated Monkeypatch-Bypass Pattern**: Both `ChatbotService._retrieve` (`app/services/chatbot_service.py:39–54`) and `ExamAnalysisService._retrieve_course_context` (`app/services/exam_analysis_service.py:28–50`) duplicate identical logic checking `"retrieve_context" in rag_pipeline.__dict__` instead of sharing one helper on `RAGPipeline` or `grounding_utils`.
7. **Sequential Embedding Bottleneck** (`app/services/embedding_service.py:78–86`): `generate_embeddings` sends one synchronous API request per chunk sequentially, with no batching or retry (`tenacity==9.1.4` is in `requirements.txt` but unused).
8. **Legacy Polluted Workspace `chroma_db/`**: `chroma_db/chroma.sqlite3` still holds `15` unversioned duplicate test embeddings (`4–6` copies of 3 docs) from pre-AI-M1 test runs.

---

## 4. Security & Privacy Findings

- **Verified Controls**:
  - `.env` is excluded in `.gitignore` (`lines 2–4`).
  - `app/core/logging.py` (`SecretRedactingFilter`, `redact_secrets`) scrubs Gemini (`AIza...`), OpenAI (`sk-...`), Groq (`gsk_...`), query `?key=`, and `Bearer` tokens.
  - `app/services/static_code_analyzer.py` uses `ast.parse(..., mode="exec")` only and never invokes `exec`, `eval`, `compile`, `__import__`, or `subprocess`.
  - `app/schemas/evaluation_schema.py` (`find_pii_violations`, `validate_anonymization`) blocks unredacted emails, phone numbers, and secret tokens in evaluation datasets.
- **Open Security / Privacy Gaps**:
  1. **Oversized Code Sent to LLM** (`app/services/code_review_service.py:114–180, 207–270`): When `analyze_code_statically` rejects oversized input (`static_report.truncated_or_rejected == True`, `> 50,000` chars / `> 2,000` lines), `CodeReviewService.review_code` and `review_code_structured` **still interpolate the entire unbounded `{code}` string into the LLM prompt**, creating a token-exhaustion / cost-amplification vector.
  2. **Prompt Injection Boundary Missing in `RecommendationService`** (`app/services/recommendation_service.py:22–47`): Interpolates raw `exam_analysis` dict without untrusted-input isolation rules.
  3. **No Student PII Redaction in Logs** (`app/core/logging.py`): Redacts API keys/tokens only; if future API handlers log raw `PerformanceAnalysisInput` or student answers/emails on exception, PII is not automatically scrubbed.
  4. **Whitespace-Only ID Validation Gap** (`app/rag/rag_pipeline.py:98, 249`): `ingest_document` checks `all([course_id, document_id, instructor_id])` and `retrieve_context_with_signals` checks `if not course_id:`, allowing `"   "` whitespace-only IDs (unlike `ChatbotService` which checks `.strip()`).

---

## 5. Error Handling & Fallback Findings

- **Router Fallback Scope** (`app/services/llm_router.py:125–142`): `LLMRouter.generate()` falls back to the next configured provider **only** on `AIProviderError`. If the primary provider returns empty output or malformed JSON (`AIResponseError`), or fails auth (`AIProviderAuthError`), fallback is bypassed and the request fails immediately.
- **Optional SDK Availability** (`app/services/providers/openai_adapter.py`, `groq_adapter.py`, `requirements.txt`): `openai` and `groq` SDKs are not pinned in `requirements.txt`; configuring `OPENAI_API_KEY` or `GROQ_API_KEY` without manual package installation raises `AIProviderError` at first call.
- **Legacy `CodeReviewService.review_code` Bypass** (`app/services/code_review_service.py:107–187`): Unlike `review_code_structured(..., fallback_on_ai_error=True)`, legacy `review_code` neither parses structured findings nor enforces `_validate_ai_against_static_report` or static-only fallback.
- **ChromaDB Legacy vs. New `retrieve_context` Resilience**: `RAGPipeline.retrieve_context_with_signals` safely falls back to dense-only if lexical retrieval fails (`app/rag/rag_pipeline.py:276–284`), and `_dedupe_candidates` deduplicates legacy `uuid4()` duplicates cleanly.

---

## 6. Test Coverage Gaps

- **Observed Offline Test Baseline**: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q` → **`201 passed, 5 deselected`** (all unit, guardrail, AST safety, and synthetic evaluation tests pass offline).
- **Verified Gaps**:
  1. **Zero HTTP / API Integration Tests**: No `TestClient` or route tests exist because `app/api/` has no endpoints.
  2. **Live Integration Tests (`5` tests deselected)**: `test_rag_pipeline.py`, `test_vector_store.py`, `test_exam_analysis_live.py`, `test_exam_analysis_rag.py`, and `test_gemini_live.py` are untested in offline runs (`gemini-embedding-001` retrieval & live JSON adherence remain unverified in CI).
  3. **No Real-Data Calibration Coverage**: All AI-M1/M3/M4/M5 benchmarks rely on synthetic fixtures and mock providers (`ready_for_controlled_pilot = False`).
  4. **Minimal `RecommendationService` Coverage** (`tests/test_recommendation.py`): Only 3 basic mock tests; no tests for malformed/oversized `exam_analysis`, prompt injection, or integration with `ExamAnalysisService` / `PerformanceAnalysisService`.
  5. **No `app/rag/pipeline.py` Tests** and no DOCX table extraction tests.

---

## 7. Documentation Inconsistencies

1. **`README.md` is empty (`0` bytes)**: No setup, environment, architecture, or test instructions exist at repository root.
2. **Stale Baseline Rows in `docs/ai_architecture_assessment.md` (lines 13–16)**: Rows for `Text Chunking`, `Embedding Generation`, `Chroma Persistence, Metadata & Filtering`, and `Retrieval & Context Assembly` still describe the **pre-AI-M1** code (`split_text` fixed-character window, `uuid4().hex` IDs, dense-only retrieval) and obsolete line numbers instead of the implemented AI-M1 code.
3. **Unresolved Literature Audit Items in `docs/ai_literature_audit.md`**: Abstract count vs. numbered bibliography checks remain `UNRESOLVED` because the original survey document was never committed to `docs/`.
4. **Undocumented `RecommendationService` Gap & `app/rag/pipeline.py`**: Neither `docs/ai_roadmap.md` nor `docs/ai_m5_report.md` tracks `RecommendationService` hardening or removing unused `app/rag/pipeline.py`.

---

## 8. Prioritized Blockers

### Critical
1. **No Backend / API Entrypoints (`app/api/__init__.py` empty)**: AI services cannot be invoked by the TechBridge backend, web app, or users without FastAPI routes, request/response schemas, and auth/rate-limiting wiring.
2. **Zero Real Labeled Data & Live Calibration (`pilot_readiness = NOT_READY_REQUIRES_REAL_CALIBRATION`)**: RAG distance cutoffs (`0.40`/`0.85`), ASAG score bands (`35`/`85`), and live multi-provider quality/latency/cost remain uncalibrated on real human-scored TechBridge datasets.

### High
3. **Oversized Code Reaches LLM Prompt (`app/services/code_review_service.py:114–270`)**: `truncated_or_rejected=True` from `static_code_analyzer.py` does not halt or truncate `{code}` before calling the LLM.
4. **Unhardened `RecommendationService` (`app/services/recommendation_service.py`)**: Unstructured output, no schema/guardrails, no untrusted-input isolation, and disconnected from `PerformanceAnalysisService` / `ExamAnalysisService`.
5. **`LLMRouter` Does Not Fall Back on `AIResponseError` (`app/services/llm_router.py:125–142`)**: Empty or malformed JSON from the primary provider aborts instead of trying configured fallback providers.

### Medium
6. **Import-Time `VectorStore` Client Initialization (`app/services/vector_store.py:9–17, 86`)** and polluted workspace `chroma_db/` (`15` legacy duplicate test chunks).
7. **Sequential Per-Chunk Embedding Calls (`app/services/embedding_service.py:78–86`)** with no retry/backoff despite `tenacity` being installed.
8. **Whitespace-Only ID Validation Gap (`app/rag/rag_pipeline.py:98, 249`)** and missing DOCX table extraction (`app/rag/document_loader.py:22–33`).
9. **Stale `docs/ai_architecture_assessment.md` (lines 13–16)** and empty `README.md` (`0` bytes).

### Low
10. **Dead Code `app/rag/pipeline.py` (`process_document`)** and duplicated `_retrieve` monkeypatch-check helpers across `ChatbotService` and `ExamAnalysisService`.
11. **Optional SDKs (`openai`, `groq`) Not in `requirements.txt`** and unused web dependencies (`fastapi`, `uvicorn`, `websockets`, `tenacity`) currently unexercised in `app/`.

---

## 9. Final Readiness Verdict

| Readiness Gate | Verdict | Rationale |
|---|---|---|
| **Engineering implementation complete (AI modules)?** | **PARTIAL / YES FOR CORE AI-M1–M5, NO FOR `RecommendationService`** | Core RAG, ASAG, Chatbot, Code Review, Performance Analytics, and Evaluation harnesses are implemented and verified; `RecommendationService`, `CodeReviewService` oversized-prompt guard, and `LLMRouter` `AIResponseError` fallback remain open engineering items. |
| **Application integration complete?** | **NO** | `app/api/` has zero routes or FastAPI app (`0`-byte `__init__.py`); no backend caller invokes any AI service. |
| **Ready for internal testing?** | **YES (Offline & Controlled Dev Testing)** | `201` offline tests pass cleanly; internal developers can test service functions, static AST checks, and mocked evaluation harnesses safely. |
| **Ready for controlled pilot?** | **NO** | Blocked by missing FastAPI/backend integration, zero real human-labeled calibration datasets, uncalibrated RAG/ASAG thresholds, and unexecuted live provider benchmarks (`ready_for_controlled_pilot: False`). |
| **Ready for production?** | **NO** | Not wired to backend/auth/rate-limiting, not calibrated on real learner data, and `chroma_db/` contains legacy test duplicates. |
