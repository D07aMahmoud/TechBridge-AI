import ast
from dataclasses import asdict, dataclass
import re
from typing import Any, Literal

FindingSeverity = Literal["error", "high", "medium", "low", "info"]

_PYTHON_LANGUAGE_ALIASES: frozenset[str] = frozenset({"python", "py", "python3"})

_PYTHON_HINT_RE = re.compile(
    r"(?:^\s*(?:def|async\s+def|class|import|from\s+\w+\s+import)\b|\b(?:elif|except)\b|print\s*\()",
    re.MULTILINE,
)
_NON_PYTHON_HINT_RE = re.compile(
    r"(?:\bconsole\.log\s*\(|\bfunction\s+\w+\s*\(|\bpublic\s+(?:static\s+)?(?:class|void)\b|=>|#include\s*<|<\?php|\bSELECT\b.+\bFROM\b)",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class StaticAnalyzerConfig:
    """Configurable bounds and heuristic toggles for safe static code analysis."""

    max_code_chars: int = 50_000
    max_code_lines: int = 2_000
    check_dangerous_calls: bool = True
    check_subprocess_shell: bool = True
    check_unsafe_deserialization: bool = True
    check_bare_except: bool = True
    check_mutable_defaults: bool = True
    check_none_equality: bool = True
    check_broad_except_pass: bool = True


@dataclass(frozen=True)
class StaticFindingRecord:
    """Deterministic syntax or heuristic static-analysis finding."""

    rule_id: str
    category: Literal["syntax", "static_analysis"]
    severity: FindingSeverity
    line: int | None
    column: int | None
    message: str
    explanation: str
    suggested_remediation: str
    confidence: Literal["confirmed", "heuristic"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StaticAnalysisReport:
    """Complete non-executing static pre-check report for submitted code."""

    language_requested: str | None
    language_analyzed: str
    static_analysis_supported: bool
    syntax_valid: bool | None
    syntax_findings: tuple[StaticFindingRecord, ...]
    static_analysis_findings: tuple[StaticFindingRecord, ...]
    skipped_reason: str | None = None
    truncated_or_rejected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "language_requested": self.language_requested,
            "language_analyzed": self.language_analyzed,
            "static_analysis_supported": self.static_analysis_supported,
            "syntax_valid": self.syntax_valid,
            "syntax_findings": [item.to_dict() for item in self.syntax_findings],
            "static_analysis_findings": [
                item.to_dict() for item in self.static_analysis_findings
            ],
            "skipped_reason": self.skipped_reason,
            "truncated_or_rejected": self.truncated_or_rejected,
        }


def _should_analyze_as_python(code: str, language: str | None) -> tuple[bool, str, str | None]:
    """Determine whether Python AST static pre-checks apply safely."""
    if language is not None and language.strip():
        normalized = language.strip().lower()
        if normalized in _PYTHON_LANGUAGE_ALIASES:
            return True, "Python", None
        return (
            False,
            language.strip(),
            f"Static AST pre-checks currently support Python only (received {language.strip()!r}).",
        )

    if _NON_PYTHON_HINT_RE.search(code):
        return (
            False,
            "auto",
            "Detected non-Python syntax cues; skipped Python AST pre-checks.",
        )
    if _PYTHON_HINT_RE.search(code):
        return True, "Python", None

    return (
        False,
        "auto",
        "Language not specified and no definitive Python cues found; skipped Python AST pre-checks.",
    )


def _get_call_name(node: ast.Call) -> str | None:
    """Resolve simple function or module.attr call names from an AST Call node."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return f"{func.value.id}.{func.attr}"
    return None


def _is_true_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _collect_python_ast_heuristics(
    tree: ast.AST,
    config: StaticAnalyzerConfig,
) -> list[StaticFindingRecord]:
    """Collect configurable heuristic warnings from a parsed Python AST (no execution)."""
    findings: list[StaticFindingRecord] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            call_name = _get_call_name(node)
            line = getattr(node, "lineno", None)
            col = getattr(node, "col_offset", None)
            col_1 = col + 1 if isinstance(col, int) else None

            if config.check_dangerous_calls and call_name in {"eval", "exec", "__import__"}:
                findings.append(
                    StaticFindingRecord(
                        rule_id="PY_DANGEROUS_CALL",
                        category="static_analysis",
                        severity="high",
                        line=line,
                        column=col_1,
                        message=f"Heuristic warning: dynamic execution call '{call_name}()' detected.",
                        explanation=(
                            f"Calling '{call_name}()' on untrusted input can allow arbitrary code execution; "
                            "confirm whether input is strictly trusted or replaceable."
                        ),
                        suggested_remediation=(
                            "Prefer safe parsing alternatives such as ast.literal_eval(), explicit dispatch maps, or static imports."
                        ),
                        confidence="heuristic",
                    )
                )

            if config.check_subprocess_shell:
                if call_name == "os.system":
                    findings.append(
                        StaticFindingRecord(
                            rule_id="PY_OS_SYSTEM",
                            category="static_analysis",
                            severity="high",
                            line=line,
                            column=col_1,
                            message="Heuristic warning: 'os.system()' invokes a system shell.",
                            explanation="os.system() delegates command strings to a shell, increasing command-injection risk if arguments include user input.",
                            suggested_remediation="Use subprocess.run([...], shell=False) with an argument list.",
                            confidence="heuristic",
                        )
                    )
                elif call_name in {
                    "subprocess.run",
                    "subprocess.Popen",
                    "subprocess.call",
                    "subprocess.check_call",
                    "subprocess.check_output",
                }:
                    if any(
                        kw.arg == "shell" and _is_true_constant(kw.value)
                        for kw in node.keywords
                    ):
                        findings.append(
                            StaticFindingRecord(
                                rule_id="PY_SUBPROCESS_SHELL_TRUE",
                                category="static_analysis",
                                severity="high",
                                line=line,
                                column=col_1,
                                message=f"Heuristic warning: '{call_name}()' called with shell=True.",
                                explanation="Setting shell=True passes the command through a shell interpreter, risking shell injection if inputs are dynamic.",
                                suggested_remediation="Pass an argument list and omit shell=True (or set shell=False).",
                                confidence="heuristic",
                            )
                        )

            if config.check_unsafe_deserialization:
                if call_name in {"pickle.load", "pickle.loads"}:
                    findings.append(
                        StaticFindingRecord(
                            rule_id="PY_PICKLE_LOAD",
                            category="static_analysis",
                            severity="medium",
                            line=line,
                            column=col_1,
                            message=f"Heuristic warning: '{call_name}()' deserialization detected.",
                            explanation="Python pickle can execute arbitrary code when deserializing untrusted payloads.",
                            suggested_remediation="Use JSON or another data-only format for untrusted inputs.",
                            confidence="heuristic",
                        )
                    )
                elif call_name == "yaml.load":
                    loader_kw = next(
                        (kw for kw in node.keywords if kw.arg == "Loader"), None
                    )
                    loader_name = (
                        getattr(loader_kw.value, "id", None)
                        or getattr(loader_kw.value, "attr", None)
                        if loader_kw is not None
                        else None
                    )
                    if loader_name not in {"SafeLoader", "CSafeLoader"}:
                        findings.append(
                            StaticFindingRecord(
                                rule_id="PY_YAML_UNSAFE_LOAD",
                                category="static_analysis",
                                severity="medium",
                                line=line,
                                column=col_1,
                                message="Heuristic warning: 'yaml.load()' called without SafeLoader.",
                                explanation="yaml.load() without SafeLoader may construct arbitrary Python objects from untrusted YAML.",
                                suggested_remediation="Use yaml.safe_load() or pass Loader=yaml.SafeLoader.",
                                confidence="heuristic",
                            )
                        )

        elif isinstance(node, ast.ExceptHandler):
            line = getattr(node, "lineno", None)
            col = getattr(node, "col_offset", None)
            col_1 = col + 1 if isinstance(col, int) else None

            if config.check_bare_except and node.type is None:
                findings.append(
                    StaticFindingRecord(
                        rule_id="PY_BARE_EXCEPT",
                        category="static_analysis",
                        severity="medium",
                        line=line,
                        column=col_1,
                        message="Heuristic warning: bare 'except:' catches all exceptions including SystemExit and KeyboardInterrupt.",
                        explanation="Catching all BaseException subclasses can mask cancellation signals and unexpected bugs.",
                        suggested_remediation="Catch a specific exception class (e.g., 'except ValueError:') or 'except Exception:'.",
                        confidence="heuristic",
                    )
                )
            elif (
                config.check_broad_except_pass
                and isinstance(node.type, ast.Name)
                and node.type.id == "Exception"
                and len(node.body) == 1
                and isinstance(node.body[0], ast.Pass)
            ):
                findings.append(
                    StaticFindingRecord(
                        rule_id="PY_BROAD_EXCEPT_PASS",
                        category="static_analysis",
                        severity="low",
                        line=line,
                        column=col_1,
                        message="Heuristic warning: 'except Exception: pass' silently swallows errors.",
                        explanation="Silently ignoring broad exceptions makes runtime failures hard to diagnose.",
                        suggested_remediation="Handle specific exceptions, log the error, or re-raise.",
                        confidence="heuristic",
                    )
                )

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and config.check_mutable_defaults:
            all_defaults = [*node.args.defaults, *[d for d in node.args.kw_defaults if d is not None]]
            for default_node in all_defaults:
                if isinstance(default_node, (ast.List, ast.Dict, ast.Set)):
                    line = getattr(default_node, "lineno", getattr(node, "lineno", None))
                    col = getattr(default_node, "col_offset", getattr(node, "col_offset", None))
                    col_1 = col + 1 if isinstance(col, int) else None
                    findings.append(
                        StaticFindingRecord(
                            rule_id="PY_MUTABLE_DEFAULT_ARG",
                            category="static_analysis",
                            severity="medium",
                            line=line,
                            column=col_1,
                            message=f"Heuristic warning: mutable default argument in function '{node.name}'.",
                            explanation="Default lists, dicts, or sets are evaluated once at function definition and shared across calls.",
                            suggested_remediation="Use 'None' as the default and initialize a new container inside the function body.",
                            confidence="heuristic",
                        )
                    )

        elif isinstance(node, ast.Compare) and config.check_none_equality:
            has_eq_neq = any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops)
            compares_none = any(
                isinstance(comp, ast.Constant) and comp.value is None
                for comp in [node.left, *node.comparators]
            )
            if has_eq_neq and compares_none:
                line = getattr(node, "lineno", None)
                col = getattr(node, "col_offset", None)
                col_1 = col + 1 if isinstance(col, int) else None
                findings.append(
                    StaticFindingRecord(
                        rule_id="PY_NONE_EQUALITY",
                        category="static_analysis",
                        severity="low",
                        line=line,
                        column=col_1,
                        message="Heuristic warning: comparison to None using '==' or '!='.",
                        explanation="PEP 8 recommends identity checks ('is None' / 'is not None') because custom __eq__ methods can behave unexpectedly.",
                        suggested_remediation="Replace '== None' with 'is None' (or '!= None' with 'is not None').",
                        confidence="heuristic",
                    )
                )

    findings.sort(key=lambda item: (item.line or 0, item.column or 0, item.rule_id))
    return findings


def analyze_code_statically(
    code: str,
    *,
    language: str | None = None,
    config: StaticAnalyzerConfig | None = None,
) -> StaticAnalysisReport:
    """
    Safely perform non-executing static pre-checks on submitted code.

    Never calls exec(), eval(), compile(), importlib, or subprocess.
    """
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Code cannot be empty.")

    cfg = config if config is not None else StaticAnalyzerConfig()

    if len(code) > cfg.max_code_chars or code.count("\n") + 1 > cfg.max_code_lines:
        return StaticAnalysisReport(
            language_requested=language,
            language_analyzed=language.strip() if language and language.strip() else "unknown",
            static_analysis_supported=False,
            syntax_valid=None,
            syntax_findings=(),
            static_analysis_findings=(
                StaticFindingRecord(
                    rule_id="CODE_SIZE_LIMIT",
                    category="static_analysis",
                    severity="medium",
                    line=None,
                    column=None,
                    message=(
                        f"Submitted code exceeds static-analysis limits "
                        f"({cfg.max_code_chars} chars / {cfg.max_code_lines} lines)."
                    ),
                    explanation="Oversized inputs are blocked from AST parsing to prevent excessive memory or recursion depth.",
                    suggested_remediation="Submit a smaller focused code snippet.",
                    confidence="confirmed",
                ),
            ),
            skipped_reason="Code exceeds static-analysis size limits.",
            truncated_or_rejected=True,
        )

    if "\x00" in code:
        return StaticAnalysisReport(
            language_requested=language,
            language_analyzed=language.strip() if language and language.strip() else "unknown",
            static_analysis_supported=True,
            syntax_valid=False,
            syntax_findings=(
                StaticFindingRecord(
                    rule_id="PY_MALFORMED_NULL_BYTE",
                    category="syntax",
                    severity="error",
                    line=1,
                    column=1,
                    message="Malformed input: source code contains null bytes (\\x00).",
                    explanation="Null bytes are invalid in Python source text.",
                    suggested_remediation="Remove binary/null characters from the submitted source.",
                    confidence="confirmed",
                ),
            ),
            static_analysis_findings=(),
        )

    run_python, lang_label, skip_reason = _should_analyze_as_python(code, language)
    if not run_python:
        return StaticAnalysisReport(
            language_requested=language,
            language_analyzed=lang_label,
            static_analysis_supported=False,
            syntax_valid=None,
            syntax_findings=(),
            static_analysis_findings=(),
            skipped_reason=skip_reason,
        )

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return StaticAnalysisReport(
            language_requested=language,
            language_analyzed="Python",
            static_analysis_supported=True,
            syntax_valid=False,
            syntax_findings=(
                StaticFindingRecord(
                    rule_id="PY_SYNTAX_ERROR",
                    category="syntax",
                    severity="error",
                    line=exc.lineno,
                    column=exc.offset,
                    message=f"{type(exc).__name__}: {exc.msg}",
                    explanation=f"Python AST parser rejected the code at line {exc.lineno}, column {exc.offset}: {exc.msg}.",
                    suggested_remediation="Fix the syntax or indentation error at the reported line and column.",
                    confidence="confirmed",
                ),
            ),
            static_analysis_findings=(),
        )
    except (RecursionError, MemoryError, ValueError) as exc:
        return StaticAnalysisReport(
            language_requested=language,
            language_analyzed="Python",
            static_analysis_supported=True,
            syntax_valid=False,
            syntax_findings=(
                StaticFindingRecord(
                    rule_id="PY_MALFORMED_AST",
                    category="syntax",
                    severity="error",
                    line=None,
                    column=None,
                    message=f"Malformed Python source could not be parsed safely ({type(exc).__name__}).",
                    explanation="Excessive nesting or malformed characters prevented safe AST parsing.",
                    suggested_remediation="Simplify nesting or remove malformed characters.",
                    confidence="confirmed",
                ),
            ),
            static_analysis_findings=(),
        )

    try:
        heuristics = _collect_python_ast_heuristics(tree, cfg)
    except RecursionError:
        heuristics = []

    return StaticAnalysisReport(
        language_requested=language,
        language_analyzed="Python",
        static_analysis_supported=True,
        syntax_valid=True,
        syntax_findings=(),
        static_analysis_findings=tuple(heuristics),
    )
