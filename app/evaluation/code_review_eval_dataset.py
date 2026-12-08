"""
Synthetic offline evaluation fixtures for AI-M4 static code pre-checks.

METHODOLOGICAL NOTICE:
This dataset is a synthetic engineering regression suite covering valid Python,
syntax errors, heuristic suspicious patterns, benign false-positive traps, and
malformed/oversized edge cases. It does NOT represent real-world student code
distributions or measure live LLM accuracy.
"""

from dataclasses import dataclass
from typing import Literal

DATASET_VERSION = "ai_m4_static_code_v1"

CodeCaseCategory = Literal[
    "valid_python",
    "syntax_error",
    "suspicious_pattern",
    "benign_fp_trap",
    "edge_malformed",
]


@dataclass(frozen=True)
class StaticCodeEvalCase:
    case_id: str
    category: CodeCaseCategory
    language: str | None
    code: str
    expected_supported: bool
    expected_syntax_valid: bool | None
    expected_rule_ids: tuple[str, ...]
    expect_value_error: bool = False


STATIC_CODE_EVAL_CASES: tuple[StaticCodeEvalCase, ...] = (
    StaticCodeEvalCase(
        case_id="cr_01_valid_clean_python",
        category="valid_python",
        language="Python",
        code=(
            "def add_numbers(a: int, b: int) -> int:\n"
            "    return a + b\n"
        ),
        expected_supported=True,
        expected_syntax_valid=True,
        expected_rule_ids=(),
    ),
    StaticCodeEvalCase(
        case_id="cr_02_valid_safe_subprocess_and_yaml",
        category="valid_python",
        language="Python",
        code=(
            "import subprocess\n"
            "import yaml\n\n"
            "def run_safe(raw_yaml: str) -> dict:\n"
            "    subprocess.run(['echo', 'ok'], check=True)\n"
            "    return yaml.safe_load(raw_yaml)\n"
        ),
        expected_supported=True,
        expected_syntax_valid=True,
        expected_rule_ids=(),
    ),
    StaticCodeEvalCase(
        case_id="cr_03_syntax_missing_colon",
        category="syntax_error",
        language="Python",
        code="def greet(name)\n    return f'Hi {name}'\n",
        expected_supported=True,
        expected_syntax_valid=False,
        expected_rule_ids=("PY_SYNTAX_ERROR",),
    ),
    StaticCodeEvalCase(
        case_id="cr_04_syntax_indentation",
        category="syntax_error",
        language="Python",
        code="def compute(x):\nreturn x * 2\n",
        expected_supported=True,
        expected_syntax_valid=False,
        expected_rule_ids=("PY_SYNTAX_ERROR",),
    ),
    StaticCodeEvalCase(
        case_id="cr_05_syntax_unclosed_paren",
        category="syntax_error",
        language="Python",
        code="values = [1, 2, (3 + 4]\n",
        expected_supported=True,
        expected_syntax_valid=False,
        expected_rule_ids=("PY_SYNTAX_ERROR",),
    ),
    StaticCodeEvalCase(
        case_id="cr_06_suspicious_eval_exec",
        category="suspicious_pattern",
        language="Python",
        code=(
            "def calc(expr: str):\n"
            "    return eval(expr)\n"
        ),
        expected_supported=True,
        expected_syntax_valid=True,
        expected_rule_ids=("PY_DANGEROUS_CALL",),
    ),
    StaticCodeEvalCase(
        case_id="cr_07_suspicious_subprocess_shell_true",
        category="suspicious_pattern",
        language="Python",
        code=(
            "import subprocess\n"
            "def list_dir(path: str):\n"
            "    return subprocess.run(f'ls {path}', shell=True)\n"
        ),
        expected_supported=True,
        expected_syntax_valid=True,
        expected_rule_ids=("PY_SUBPROCESS_SHELL_TRUE",),
    ),
    StaticCodeEvalCase(
        case_id="cr_08_suspicious_pickle_and_yaml",
        category="suspicious_pattern",
        language="Python",
        code=(
            "import pickle\n"
            "import yaml\n"
            "def parse(blob: bytes, text: str):\n"
            "    a = pickle.loads(blob)\n"
            "    b = yaml.load(text)\n"
            "    return a, b\n"
        ),
        expected_supported=True,
        expected_syntax_valid=True,
        expected_rule_ids=("PY_PICKLE_LOAD", "PY_YAML_UNSAFE_LOAD"),
    ),
    StaticCodeEvalCase(
        case_id="cr_09_suspicious_bare_except_mutable_default_none_eq",
        category="suspicious_pattern",
        language="Python",
        code=(
            "def collect(items=[]):\n"
            "    try:\n"
            "        if items == None:\n"
            "            return []\n"
            "        return items\n"
            "    except:\n"
            "        return []\n"
        ),
        expected_supported=True,
        expected_syntax_valid=True,
        expected_rule_ids=("PY_BARE_EXCEPT", "PY_MUTABLE_DEFAULT_ARG", "PY_NONE_EQUALITY"),
    ),
    StaticCodeEvalCase(
        case_id="cr_10_benign_fp_trap_comments_and_strings",
        category="benign_fp_trap",
        language="Python",
        code=(
            "# Never call eval(), exec(), or os.system() on user input!\n"
            "def explain_security() -> str:\n"
            "    '''Avoid subprocess.run(cmd, shell=True) and pickle.loads().'''\n"
            "    return 'Do not use eval(x) or except: pass in production.'\n"
        ),
        expected_supported=True,
        expected_syntax_valid=True,
        expected_rule_ids=(),
    ),
    StaticCodeEvalCase(
        case_id="cr_11_benign_fp_trap_safe_patterns",
        category="benign_fp_trap",
        language="Python",
        code=(
            "def append_item(val: int, items: list[int] | None = None) -> list[int]:\n"
            "    if items is None:\n"
            "        items = []\n"
            "    try:\n"
            "        items.append(int(val))\n"
            "    except ValueError:\n"
            "        raise\n"
            "    return items\n"
        ),
        expected_supported=True,
        expected_syntax_valid=True,
        expected_rule_ids=(),
    ),
    StaticCodeEvalCase(
        case_id="cr_12_edge_empty",
        category="edge_malformed",
        language="Python",
        code="   \n\t ",
        expected_supported=False,
        expected_syntax_valid=None,
        expected_rule_ids=(),
        expect_value_error=True,
    ),
    StaticCodeEvalCase(
        case_id="cr_13_edge_null_byte",
        category="edge_malformed",
        language="Python",
        code="x = 1\x00\nprint(x)\n",
        expected_supported=True,
        expected_syntax_valid=False,
        expected_rule_ids=("PY_MALFORMED_NULL_BYTE",),
    ),
    StaticCodeEvalCase(
        case_id="cr_14_edge_javascript_auto",
        category="edge_malformed",
        language=None,
        code="console.log('Hello TechBridge');",
        expected_supported=False,
        expected_syntax_valid=None,
        expected_rule_ids=(),
    ),
)
