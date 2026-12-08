# TechBridge AI — Provisional AI Development Roadmap (Phase C)

> **Provisional Status Notice**
> No authoritative prior AI roadmap file was found in the repository (`docs/` was empty, `README.md` is 0 bytes) or in this session's context. This document is therefore a **new provisional AI-only roadmap** grounded in verified codebase findings and primary literature. It excludes FastAPI endpoints, backend CRUD, authentication, and frontend work.

---

## 1. Prioritized Classification Overview

| Classification | Workstream / Candidate |
|---|---|
| **1. Implement Now (Completed)** | **AI-M1: Retrieval Foundation Hardening** (structure-aware recursive chunking, deterministic chunk IDs + duplicate control, metadata versioning, pure-Python BM25 + RRF hybrid retrieval with dense-only fallback, safe non-destructive migration support, and offline retrieval evaluation).<br>**AI-M2: Deterministic Performance Analytics & Guardrails** (centralized formulas/thresholds, per-subject summaries, completion rate over recognized recorded submissions, historical delta/trend classification, recurring-error counts, finite-number validation, and post-LLM consistency guardrails).<br>**AI-M3: Grounded Assessment + Reliable Chatbot + Bilingual Evaluation** (rubric validation/reconciliation, score-band guardrails, uncalibrated confidence disclosure, retrieval relevance diagnostics, conservative chatbot abstention & citation grounding checks, and offline bilingual evaluation runner).<br>**AI-M4: Safe Static Pre-Checks & Structured Code Review** (non-executing Python AST syntax + configurable heuristic analyzer, `CodeReviewResult` structured schema, AI non-contradiction guardrails, optional static-only fallback, and synthetic false-positive benchmark).<br>**AI-M5: Live Calibration & Real-Data Evaluation Framework** (anonymized dataset schemas, statistical agreement & threshold calibration utilities, provider comparison harness, unified 6-component evaluation runner, and strict pilot-readiness gate). |
| **2. Experiment Before Adoption** | **AI-M6 (Next — Requires Real Data & Approval): Real-Dataset Collection & Approved Live Calibration Run** (collect anonymized human-labeled TechBridge datasets, execute `m5_calibration_runner --dataset`, and run approved live provider latency/cost/quality comparison). |
| **3. Integrate Later When Data Exists** | **BKT / DKT** (Corbett & Anderson, 1994; Piech et al., 2015) — requires longitudinal timestamped, skill-tagged learner attempt logs.<br>**Supervised ASAG (`SVR/RF/GBDT`, `BERT-ASAG`, `BERT+BiLSTM+Capsule`, `Dependency Graph`)** — requires human-scored bilingual `(question, reference, student_answer, score)` TechBridge dataset.<br>**M3-Embedding (`BGE-M3`)** — consider only when bilingual Arabic/English retrieval eval proves `gemini-embedding-001` insufficient and a full ChromaDB re-index + GPU/hosting plan is approved. |
| **4. Research Only** | **LLaMA-Reviewer / Carllm / CodeBERT / CodeT5 fine-tuning** — requires large labeled educational bug/diff datasets and GPU inference infrastructure not justified over multi-provider LLM routing + deterministic AST checks. |
| **5. Reject for Current Scope** | **Semantic Chunking via sentence-embedding clustering/breakpoints** (Qu et al., 2025 showed inconsistent gains on natural documents vs. heavy embedding latency/cost).<br>**Executing submitted student code** (strictly prohibited security risk; `CodeReviewService` explicitly forbids execution). |

---

## 2. Detailed Milestone Roadmap

### AI-M1 (Priority 1 — Implement Now): Retrieval Quality, Determinism & Hybrid RRF

- **Impact**: High — directly improves both `ChatbotService` and RAG-backed `ExamAnalysisService`, and fixes confirmed chunk duplication (`uuid4` IDs) in `chroma_db/`.
- **Evidence**:
  - Codebase: `text_chunker.py` slices mid-word/mid-code; `rag_pipeline.py` creates duplicate chunks on re-ingest (`15` rows for `3` docs in `chroma_db/chroma.sqlite3`); `VectorStore` has dense-only lookup.
  - Literature: Robertson & Zaragoza (2009) BM25 + Cormack et al. (2009) RRF (`k=60`); Qu et al. (2025) supports avoiding costly semantic chunking in favor of deterministic structural/fixed chunking.
- **Implementation Cost**: Low–Medium (pure Python + existing `chromadb`, zero new heavy dependencies).
- **Risk**: Low if existing public signatures (`split_text`, `RAGPipeline.ingest_document`, `RAGPipeline.retrieve_context`, `VectorStore`) remain backward-compatible and existing `chroma_db/` data is never mutated destructively.
- **Dependencies**: None (uses existing `pymupdf`, `python-docx`, `chromadb`).
- **Scope**:
  1. Backward-compatible structure-aware recursive splitter preserving paragraph and fenced/indented code boundaries (`app/rag/text_chunker.py`).
  2. Deterministic chunk IDs + `chunker_version`, `chunk_strategy`, `embedding_model`, `content_hash` metadata, with document-level stale-chunk cleanup on explicit re-ingestion (`app/rag/rag_pipeline.py`, `app/services/vector_store.py`).
  3. Pure-Python BM25 lexical scoring over course-filtered documents + RRF fusion (`k=60`) with dense retrieval, automatically falling back to dense-only if lexical corpus is empty or unavailable.
  4. Non-destructive migration inspection/re-ingestion helper (never auto-deletes legacy `chroma_db/` data).
- **Acceptance Criteria**:
  - All existing `129` offline tests continue to pass without signature breakage.
  - New offline tests pass for paragraph/code-block preservation, deterministic IDs/deduplication, lexical/dense/RRF ranking, course isolation, legacy metadata compatibility, and dense-only fallback.
  - Reproducible offline retrieval benchmark comparing baseline fixed-size dense vs. structure-aware + hybrid RRF reports Recall@5, MRR@5, and latency honestly.

---

### AI-M2 (Priority 2 — Completed): Deterministic Analytics & Guardrails

- **Impact**: High — eliminates LLM arithmetic/trend hallucinations in `PerformanceAnalysisService`.
- **Implementation Files**:
  - `app/services/performance_metrics.py` (centralized thresholds, deterministic calculations, post-LLM consistency guardrails)
  - `app/schemas/performance_schema.py` (non-blank string and `math.isfinite` input validation)
  - `app/services/performance_analysis_service.py` (injects verified metrics into prompt, enforces `validate_analysis_against_metrics`, exposes `metrics` in output alongside `status` & `analysis`)
  - `tests/test_performance_analysis.py` (`26` offline unit/guardrail tests)
- **Exact Formulas & Centralized Thresholds**:
  - Normalized grade percentage: `pct = (score / max_score) * 100.0` (`max_score > 0`, `score <= max_score`, finite values enforced).
  - Overall average: `round(mean(pct), 2)` when `grades` is non-empty, else `None`.
  - Performance bands (`0–100` scale): `>= 90.0` → `"Excellent"`, `>= 75.0` → `"Good"`, `>= 60.0` → `"Average"`, `< 60.0` → `"Needs Improvement"`, `None` → `"Insufficient Data"`. Rationale: standard 15/10-point academic grading bands avoiding LLM drift.
  - Per-subject summary: groups grades case-insensitively by `subject`, computing `grade_count`, `average_percentage`, `min_percentage`, `max_percentage`, and subject `performance_band`.
  - Historical delta & progress (`PROGRESS_STABLE_TOLERANCE_POINTS = 2.0`): computed only when both `average_score` and `0.0 <= previous_performance.average_score <= 100.0` exist; `delta = round(current - previous, 2)`. `delta > +2.0` → `"Improving"`, `delta < -2.0` → `"Declining"`, `|delta| <= 2.0` → `"Stable"`, otherwise `"Unknown"`. Rationale: ±2 percentage-point band prevents minor assessment noise from being labeled improvement or decline.
  - Submission completion rate: `round((completed / recorded_count) * 100, 2)` ONLY when `recorded_count > 0` and all statuses fall in recognized completed/incomplete status sets; otherwise `None` (no fabricated expected counts; `SubmissionInput.score` has no `max_score` and is excluded from `average_score`).
  - Recurring-error frequencies: exact case-insensitive counts of non-blank strings in `recurring_errors`.
- **Limitations & Future ML Prerequisites**:
  - Current `PerformanceAnalysisInput` is a single-student snapshot without item timestamps, expected total course assignments, `SubmissionInput.max_score`, or skill/topic tags.
  - Future ML/KT (`BKT`/`DKT`/tabular risk models) requires longitudinal `(student_id, item_id, skill_id, outcome, timestamp)` logs and historical cohort outcome labels.
- **Acceptance Criteria (Verified)**:
  - `26/26` tests pass in `tests/test_performance_analysis.py`; contradictory LLM outputs (`student_id`, `average_score`, `overall_performance`, `progress`) raise `AIResponseError`; backward compatibility preserved (`status`, `analysis`, plus `metrics`).

---

### AI-M3 (Priority 3 — Completed): Grounded Assessment, Abstention & Bilingual Evaluation

- **Impact**: Medium–High — prevents contradictory exam scores/invented rubrics and eliminates ungrounded chatbot answers on irrelevant, empty, or conflicting context.
- **Implementation Files**:
  - `app/services/grounding_utils.py`, `app/rag/rag_pipeline.py` (`retrieve_context_with_signals`)
  - `app/schemas/exam_schema.py`, `app/services/exam_assessment_guardrails.py`, `app/services/exam_analysis_service.py`
  - `app/services/chatbot_service.py`
  - `app/evaluation/bilingual_eval_dataset.py`, `app/evaluation/benchmark_runner.py`
  - `docs/ai_m3_report.md`
- **Acceptance Criteria (Verified)**:
  - Score-band & rubric reconciliation enforced; uncalibrated `evaluation_confidence` disclosed; chatbot abstains on missing/irrelevant/conflicting/ungrounded context; bilingual EN/AR/mixed offline evaluation runner executes with zero network/API keys.
- **Remaining Calibration Prerequisite**: Live `gemini-embedding-001` distance thresholds remain provisional until calibrated on labeled production course queries.

---

### AI-M4 (Priority 4 — Completed): Safe Static Pre-Checks & Structured Code Review

- **Impact**: Medium — catches deterministic Python syntax errors with line/column coordinates, separates heuristic static warnings from confirmed errors, and prevents AI reviews from contradicting parser facts without ever executing student code.
- **Implementation Files**:
  - `app/services/static_code_analyzer.py` (`analyze_code_statically`, `StaticAnalyzerConfig`, non-executing `ast.parse` + bounds/recursion guards)
  - `app/schemas/code_review_schema.py` (`CodeReviewResult`, `AICodeReviewPayload`, `StaticFindingSchema`, `AIReviewFinding`)
  - `app/services/code_review_service.py` (`review_code` backward-compatible prompt enrichment + `review_code_structured` with non-contradiction validation & optional static-only fallback)
  - `app/evaluation/code_review_eval_dataset.py`, `app/evaluation/code_review_benchmark.py`
  - `tests/test_code_review_m4.py`, `docs/ai_m4_report.md`
- **Acceptance Criteria (Verified)**:
  - Zero code execution verified via side-effect canary test; `14/14` focused code-review tests pass; synthetic `ai_m4_static_code_v1` benchmark reports `1.0` syntax accuracy, `0.0` benign false-positive rate, and `1.0` AI contradiction rejection rate.
- **Remaining Limitations**: Static AST pre-checks cover Python only; real-world student bug precision and multi-language AST/tree-sitter support remain future work.

---

### AI-M5 (Priority 5 — Completed): Live Calibration & Real-Data Evaluation Framework

- **Impact**: High — establishes PII-safe dataset validation, statistical agreement & threshold calibration math (MAE, RMSE, Pearson $r$, QWK, Youden's J distance cutoffs, sensitivity stability), offline multi-provider latency/token/cost comparison, and a strict pilot-readiness gate.
- **Implementation Files**:
  - `app/schemas/evaluation_schema.py` (`CalibrationDatasetBundle`, `DataProvenance`, `validate_anonymization`, `load_and_validate_dataset`)
  - `app/evaluation/calibration_metrics.py`, `app/evaluation/provider_comparison.py`, `app/evaluation/m5_calibration_runner.py`
  - `tests/test_calibration_m5.py`, `docs/ai_m5_report.md`
- **Acceptance Criteria (Verified)**:
  - Rejects unredacted emails/phones/secrets; blocks `ready_for_controlled_pilot=True` on synthetic fixtures (`NOT_READY_REQUIRES_REAL_CALIBRATION`); skips live providers when `allow_live_calls=False`.
- **Remaining Blocker**: Real anonymized human-labeled TechBridge datasets and explicit live-API approval are required before running live calibration.

---

### Later Integration (When Data Exists): Custom / ML / Knowledge Tracing Models

- **Candidates**: `BKT`, `DKT`, `BERT-ASAG`, `BERT+BiLSTM+Capsule`, `Dependency Graph Alignment`, `SVR/RF/GBDT`, `M3-Embedding`, `LLaMA-Reviewer`, `Carllm`, `CodeBERT/CodeT5`.
- **Prerequisites Before Any Training or Integration**:
  1. **For BKT/DKT**: Backend must log longitudinal, timestamped, skill-tagged learner attempt sequences (`student_id, skill_id, item_id, correct, timestamp`) — current `PerformanceAnalysisInput` is an aggregate snapshot and cannot train or run sequence models.
  2. **For Supervised ASAG**: Minimum several hundred human-double-scored TechBridge exam responses across Arabic/English & technical courses with inter-annotator agreement (QWK) baseline.
  3. **For Code Review Fine-Tuning**: Curated educational bug/fix dataset + GPU budget + proof that multi-provider LLM + static AST checks fail a clear quality/cost target.
  4. **For M3-Embedding**: Proven retrieval failure on Arabic/English queries with `gemini-embedding-001` plus an approved `chroma_db/` re-indexing migration plan.
