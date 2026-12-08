# TechBridge-AI — Post-Audit Critical Fixes & Application Integration Report

> **Safety & Status Notice**: All fixes and FastAPI integration changes were implemented incrementally without modifying `.env`, `requirements.txt`, or persistent `chroma_db/` (`15` embeddings verified untouched), and without executing submitted student code or making live paid API calls. Passing offline tests confirms software correctness and mocked pipeline behavior only—**not** pilot or production readiness, which remains blocked on real human-labeled calibration data.

---

## 1. Issues Addressed & Files Changed

### Priority 1 — Critical Service Fixes
1. **Code Review Oversized-Prompt & Legacy Validation** (`app/services/code_review_service.py`, `app/schemas/code_review_schema.py`):
   - Added `"input_rejected"` to `CodeReviewResult.status`.
   - Blocked oversized submissions (`truncated_or_rejected=True`) before any LLM call or prompt construction: `review_code_structured` returns `status="input_rejected"` immediately, and `review_code` raises `ValueError`.
   - Routed `review_code` through deterministic static pre-checks, JSON schema validation (`AICodeReviewPayload` + `_validate_ai_against_static_report`) when JSON is returned, and deterministic plain-text contradiction checks (`_validate_plain_text_against_static_report`) when non-JSON text is returned.
   - Wrapped submitted code in `<UNTRUSTED_STUDENT_CODE>` delimiters.
2. **Recommendation Service Hardening** (`app/services/recommendation_service.py`, `app/schemas/recommendation_schema.py`):
   - Added `RecommendationResult` schema and `generate_recommendations_structured`.
   - Isolated `exam_analysis` inside `<UNTRUSTED_EXAM_ANALYSIS>` delimiters with closing-tag escaping and explicit anti-injection instructions.
   - Added `_validate_recommendation_text_safety` rejecting leaked injection markers and contradictory `100%` mastery claims on low exam scores.
3. **LLM Router `AIResponseError` Fallback & Error Context** (`app/services/llm_provider.py`, `app/services/llm_router.py`, `app/services/gemini_service.py`, and AI service callers):
   - Added `fallback_on_response_error: bool = False` on `LLMRequest`, `LLMRouter.generate_response`, and `GeminiService.generate_for_task` (preserving default `False` compatibility for `tests/test_llm_router.py` and `tests/test_gemini_service.py`).
   - Enabled `fallback_on_response_error=True` in `ExamAnalysisService`, `PerformanceAnalysisService`, `CodeReviewService`, `RecommendationService`, and `ChatbotService`.
   - Preserved per-provider error messages (`from last_exc`) when all candidates fail, raising `AIResponseError` if all failures were `AIResponseError` and `AIProviderError` otherwise.

### Priority 2 — FastAPI Application Integration
- **Files Created/Updated**: `app/main.py`, `app/api/__init__.py`, `app/api/schemas.py`, `app/api/routes.py`.
- **Endpoints Implemented** (verified `FastAPI 0.165.0` already installed in `.venv` & `requirements.txt`):
  - `GET /health` — service status + `get_safe_config_summary()` (secret-redacted).
  - `POST /api/v1/rag/ingest` — `rag_pipeline.ingest_document`
  - `POST /api/v1/chatbot/ask` — `chatbot_service.ask_question`
  - `POST /api/v1/exam/analyze` — `exam_analysis_service.analyze_answer`
  - `POST /api/v1/code-review/analyze` — `code_review_service.review_code_structured`
  - `POST /api/v1/performance/analyze` — `performance_analysis_service.analyze_performance`
  - `POST /api/v1/recommendations/generate` — `recommendation_service.generate_recommendations_structured`
- **Error Mapping**: Centralized exception handlers map `ConfigurationError` (`503`), `AIProviderAuthError`/`AIProviderError`/`AIResponseError` (`502`), `FileNotFoundError` (`404`), and `ValueError` (`400`) using `redact_secrets`.
- **Assumptions**: Authentication, authorization, rate-limiting, and persistent database storage remain owned by the broader backend platform layer and are not duplicated in these AI routes.

### Priority 3 — Medium-Priority Improvements
1. **Lazy `VectorStore` Initialization** (`app/services/vector_store.py`, `app/evaluation/m5_calibration_runner.py`): Deferred `chromadb.PersistentClient` and collection opening to `@property` accessors (`_client`/`_collection`) with setters and deleters preserving test `monkeypatch` and `unittest.mock.patch.object` compatibility (and updated `m5_calibration_runner.py` to patch `_client`/`_collection` directly so offline evaluation never opens the workspace Chroma directory).
2. **Embedding Deduplication & Batching** (`app/services/embedding_service.py`): Deduplicates identical chunks within `generate_embeddings` and batches `> 2` unique texts (`batch_size=16`) with single-item fallback.
3. **Whitespace-Only ID Rejection** (`app/rag/rag_pipeline.py`, `app/api/schemas.py`): Rejects whitespace-only `course_id`, `document_id`, `instructor_id`, and `file_path`.
4. **DOCX Table Extraction** (`app/rag/document_loader.py`): Extracts paragraphs and tables in reading order with horizontal merged-cell deduplication.
5. **Dead Code Removal** (`app/rag/pipeline.py`, `tests/test_config.py`): Deleted unused `app/rag/pipeline.py` after verifying zero production imports/references, and updated `tests/test_config.py::test_import_config_and_unrelated_modules_without_api_key` to import `app.rag.rag_pipeline` instead.
6. **Documentation Updates**: Created `README.md` and updated `docs/ai_architecture_assessment.md`.

---

## 2. Tests Added, Commands Executed, & Actual Results

- **New/Updated Tests**:
  - `tests/test_code_review_m4.py`: oversized code never calls LLM; legacy `review_code` rejects contradictory plain-text and JSON outputs.
  - `tests/test_recommendation.py`: `<UNTRUSTED_EXAM_ANALYSIS>` boundary, prompt-injection rejection, low-score contradiction check, `generate_recommendations_structured` validation.
  - `tests/test_llm_router.py`: `AIResponseError` fallback when enabled, preserved per-provider error context across pure `AIResponseError` and mixed `AIProviderError`/`AIResponseError` failures.
  - `tests/test_api_integration.py`: end-to-end `TestClient` tests for `/health`, all 6 `/api/v1/*` routes, secret redaction, and `400`/`404`/`502`/`503` error mapping.
  - `tests/test_document_loader.py`, `tests/test_embedding_service.py`, `tests/test_hybrid_retrieval.py`, `tests/test_config.py`: DOCX paragraph+table extraction order, embedding deduplication/batching, lazy `VectorStore`, whitespace-only ID rejection, and `app.rag.rag_pipeline` keyless import check.
- **Commands & Observed Outcomes** (executed after final code and test edits):
  - Priority 3 + API integration targeted (`.\.venv\Scripts\python.exe -m pytest tests/test_document_loader.py tests/test_embedding_service.py tests/test_hybrid_retrieval.py tests/test_api_integration.py -v`) → `37 passed in 14.05s`
  - Targeted M5 calibration + config + retrieval fixes (`.\.venv\Scripts\python.exe -m pytest tests/test_calibration_m5.py tests/test_config.py tests/test_hybrid_retrieval.py -v`) → `37 passed in 13.11s`
  - Complete offline suite (`.\.venv\Scripts\python.exe -m pytest -m "not live" -q`) → `213 passed, 5 deselected in 31.39s`
  - Read-only ChromaDB verification (`sqlite3` query on `chroma_db/chroma.sqlite3`) → `(15,)` embeddings intact
  - `git diff --check` → exit code `0` (clean)

---

## 3. Security, ChromaDB, & Remaining Limitations

- **Security Considerations**: Oversized code cannot reach LLM prompts; submitted code is never executed; untrusted payloads in code review and recommendations are delimiter-isolated; error responses pass through `redact_secrets`. FastAPI routes currently lack auth/rate-limiting middleware (to be applied by platform gateway/backend integration).
- **ChromaDB Verification**: `chroma_db/chroma.sqlite3` remained untouched at `15` embeddings (`3072`-d). `.env` and `requirements.txt` were not modified.
- **Not Completed / Deferred**:
  - Live paid API evaluation & threshold calibration (`allow_live_calls=True`) and real human-labeled TechBridge dataset collection.
  - Cleanup/re-ingestion of the `15` pre-existing legacy duplicate chunks in `chroma_db/` (preserved per non-destructive constraint).
  - Non-Python AST parsers and backend authentication/RBAC middleware.
