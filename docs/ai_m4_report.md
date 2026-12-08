# TechBridge-AI — AI-M4 Implementation Report
**Safe Static Code Pre-Checks & Reliable Code Review**

---

## 1. Summary & Architecture Flow

AI-M4 adds deterministic, non-executing Python AST static pre-checks, a structured review contract (`CodeReviewResult`), AI non-contradiction guardrails, graceful static-only fallback support, and a synthetic offline evaluation benchmark to `CodeReviewService`.

```text
CodeReviewService
  ├── review_code(code, language=None, question=None) -> str   [backward-compatible]
  │     └── analyze_code_statically() -> injects deterministic pre-check block into prompt
  └── review_code_structured(..., fallback_on_ai_error=False) -> dict
        ├── 1. analyze_code_statically() [ast.parse only; ZERO execution]
        │      ├── syntax_findings (confidence="confirmed", severity="error")
        │      └── static_analysis_findings (confidence="heuristic", severity="high|medium|low")
        ├── 2. LLMRouter JSON-mode review -> parse_llm_json_object() -> AICodeReviewPayload
        ├── 3. _validate_ai_against_static_report() -> rejects contradictions with AST/language
        └── 4. Optional fallback_on_ai_error=True -> status="ai_unavailable_static_only"
```

---

## 2. Supported Languages & Safety Guarantees

- **Supported Static Pre-Checks**: Python (`"python"`, `"py"`, `"python3"`, or auto-detected via unambiguous Python structural cues when `language=None` and no non-Python cues are present).
- **Non-Python Submissions**: Explicit non-Python languages (e.g., JavaScript, Java, SQL, C++) and ambiguous short snippets (`console.log('Hello')` with `language=None`) skip Python AST parsing cleanly (`static_analysis_supported=False`, `syntax_valid=None`) and pass safely to the multi-language AI review prompt.
- **Safety Guarantees**:
  - Uses `ast.parse(..., mode="exec")` and AST node inspection **only**.
  - **Never** executes, imports, compiles to bytecode (`compile`/`eval`/`exec`), or invokes subprocesses on submitted code.
  - Enforces configurable bounds (`max_code_chars=50_000`, `max_code_lines=2_000`) and catches `SyntaxError`, `RecursionError`, `MemoryError`, `ValueError`, and null bytes (`\x00`) safely.
  - Treats comments, docstrings, and string literals as inert AST constants rather than executable or prompt-authoritative instructions.
- **What Is NOT Guaranteed**: Static AST pre-checks do not guarantee runtime correctness, type safety, absence of logic bugs, or application security.

---

## 3. Severity & Heuristic False-Positive Considerations

| Rule ID | Category | Severity | Confidence | Trigger & False-Positive Control |
|---|---|---|---|---|
| `PY_SYNTAX_ERROR` | `syntax` | `error` | `confirmed` | Python `ast.parse` `SyntaxError` / `IndentationError` / `TabError` with line & column. |
| `PY_MALFORMED_NULL_BYTE` / `PY_MALFORMED_AST` | `syntax` | `error` | `confirmed` | Null bytes (`\x00`) or excessive AST nesting (`RecursionError`). |
| `CODE_SIZE_LIMIT` | `static_analysis` | `medium` | `confirmed` | Exceeds `max_code_chars` / `max_code_lines` safety limits. |
| `PY_DANGEROUS_CALL` | `static_analysis` | `high` | `heuristic` | AST `ast.Call` to `eval`, `exec`, `__import__` (ignores comments/strings). |
| `PY_SUBPROCESS_SHELL_TRUE` / `PY_OS_SYSTEM` | `static_analysis` | `high` | `heuristic` | `os.system(...)` or `subprocess.*(..., shell=True)` constant (ignores `shell=False` / omitted). |
| `PY_PICKLE_LOAD` / `PY_YAML_UNSAFE_LOAD` | `static_analysis` | `medium` | `heuristic` | `pickle.load(s)` or `yaml.load` without `SafeLoader`/`CSafeLoader` (ignores `yaml.safe_load`). |
| `PY_BARE_EXCEPT` | `static_analysis` | `medium` | `heuristic` | `except:` with `handler.type is None`. |
| `PY_MUTABLE_DEFAULT_ARG` | `static_analysis` | `medium` | `heuristic` | Literal `[]`, `{}`, `{...}` in function defaults (ignores `None` defaults). |
| `PY_NONE_EQUALITY` | `static_analysis` | `low` | `heuristic` | `== None` / `!= None` comparisons. |
| `PY_BROAD_EXCEPT_PASS` | `static_analysis` | `low` | `heuristic` | `except Exception: pass` with no other statements. |

All heuristic checks are configurable via `StaticAnalyzerConfig` and labeled `"heuristic"` so they are never conflated with confirmed vulnerabilities.

---

## 4. Synthetic Benchmark Methodology & Results

- **Dataset**: `ai_m4_static_code_v1` ([app/evaluation/code_review_eval_dataset.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/evaluation/code_review_eval_dataset.py)) — `14` synthetic cases covering clean Python, syntax errors, suspicious AST patterns, benign false-positive traps (comments/docstrings/strings quoting dangerous APIs, `items=None`, `yaml.safe_load`), and malformed/non-Python edge cases.
- **Runner**: `python -m app.evaluation.code_review_benchmark` ([app/evaluation/code_review_benchmark.py](file:///c:/Users/GigaByte2/Documents/TechBridge-AI/app/evaluation/code_review_benchmark.py)).
- **Observed Results**:
  - `syntax_detection_accuracy = 1.0`
  - `heuristic_static_metrics`: `true_positives = 7`, `false_positives = 0`, `false_negatives = 0`, `precision = 1.0`, `recall = 1.0`, `f1 = 1.0`, `benign_false_positive_rate = 0.0`
  - `malformed_and_edge_pass_rate = 1.0`
  - `ai_contradiction_guardrail_rejection_rate = 1.0`
- **Methodological Caveat**: Synthetic `n=14` fixtures and mocked LLM payloads measure deterministic AST rule precision and guardrail enforcement—they do **not** represent real-world student code distributions or live LLM review accuracy.
