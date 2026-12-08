# TechBridge AI

Modular AI service layer and FastAPI application for the TechBridge educational platform.

## Architecture Overview

- **RAG & Retrieval (`app/rag/`, `app/services/vector_store.py`, `app/services/embedding_service.py`)**:
  - PDF (`pymupdf`) and DOCX (`python-docx`, paragraphs + tables) document extraction.
  - Deterministic structure-aware recursive chunking (`structure_aware_v1`) preserving paragraphs and fenced code blocks.
  - Course-scoped hybrid retrieval combining ChromaDB dense cosine search (`gemini-embedding-001`) and pure-Python Okapi BM25 via Reciprocal Rank Fusion (`k=60`), with automatic dense-only fallback.
- **LLM Routing (`app/services/llm_router.py`, `provider_registry.py`, `providers/`)**:
  - Task-based routing across `gemini`, `openai`, `groq`, and local `ollama` adapters with secret-redacted logging (`app/core/logging.py`).
- **AI Domain Services (`app/services/`)**:
  - **Chatbot (`chatbot_service.py`)**: Relevance-gated RAG chatbot with abstention on empty/irrelevant/conflicting context and post-LLM `[Reference N]` grounding verification.
  - **Exam Answer Assessment (`exam_analysis_service.py`, `exam_assessment_guardrails.py`)**: Rubric-aware short-answer grading with deterministic band/criterion reconciliation and explicit uncalibrated-confidence disclosure.
  - **Code Review (`code_review_service.py`, `static_code_analyzer.py`)**: Non-executing Python `ast.parse` syntax and heuristic pre-checks paired with schema-validated AI review (`CodeReviewResult`) and strict size limits.
  - **Performance Analytics (`performance_analysis_service.py`, `performance_metrics.py`)**: Deterministic metric calculation before LLM narrative generation, with post-LLM consistency guardrails.
  - **Recommendations (`recommendation_service.py`)**: Prompt-injection-hardened learning recommendations (`generate_recommendations` and `generate_recommendations_structured`).
- **FastAPI Application (`app/main.py`, `app/api/`)**:
  - `GET /health`
  - `POST /api/v1/rag/ingest`
  - `POST /api/v1/chatbot/ask`
  - `POST /api/v1/exam/analyze`
  - `POST /api/v1/code-review/analyze`
  - `POST /api/v1/performance/analyze`
  - `POST /api/v1/recommendations/generate`

## Configuration

Copy `.env.example` to `.env` and configure your keys:

```env
GEMINI_API_KEY=your-gemini-api-key-here
GEMINI_MODEL=gemini-2.5-flash
CHROMA_DB_PATH=./chroma_db
```

Optional providers:
- `OPENAI_API_KEY` / `OPENAI_MODEL` (requires `openai` package)
- `GROQ_API_KEY` / `GROQ_MODEL` (requires `groq` package)
- `OLLAMA_ENABLED=true`, `OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=llama3.1`

## Running Locally & Testing

Run the FastAPI server:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Run the offline test suite (no live API calls or paid keys required):

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not live" -q
```

Run offline evaluation benchmarks:

```powershell
.\.venv\Scripts\python.exe -m app.evaluation.benchmark_runner
.\.venv\Scripts\python.exe -m app.evaluation.code_review_benchmark
.\.venv\Scripts\python.exe -m app.evaluation.m5_calibration_runner --seed 42
```

## Calibration & Readiness Status

Offline benchmarks validate deterministic guardrails, routing, and schemas using synthetic fixtures and mocked LLM responses. Real human-labeled TechBridge datasets and live calibration runs are still required before controlled pilot or production deployment (see `docs/ai_m5_report.md` and `docs/ai_final_readiness_audit.md`).
