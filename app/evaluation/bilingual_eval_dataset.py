"""
Versioned bilingual (English / Arabic / Mixed) evaluation fixtures for AI-M3.

METHODOLOGICAL NOTICE:
These cases are synthetic engineering regression fixtures designed to verify
scoring guardrails, rubric consistency, bilingual handling, retrieval relevance
gating, and chatbot abstention offline without API keys. They do NOT establish
real-world accuracy or statistical calibration on production learner cohorts.
"""

from dataclasses import dataclass
from typing import Any, Literal

DATASET_VERSION = "ai_m3_bilingual_v1"

LanguageTag = Literal["en", "ar", "mixed"]


@dataclass(frozen=True)
class ASAGEvalCase:
    case_id: str
    category: str
    language: LanguageTag
    question: str
    student_answer: str
    reference_answer: str | None
    expected_concepts: tuple[str, ...]
    rubric: list[dict[str, Any]] | None
    expected_result: Literal["Correct", "Partially Correct", "Incorrect"] | None
    expected_score: int | None
    expect_value_error: bool = False
    expect_human_review: bool = False
    mock_llm_response: dict[str, Any] | None = None
    adversarial_llm_response: dict[str, Any] | None = None


@dataclass(frozen=True)
class ChatbotEvalCase:
    case_id: str
    category: str
    language: LanguageTag
    course_id: str
    question: str
    retrieved_contexts: list[str]
    retrieved_sources: list[dict[str, Any]]
    retrieved_signals: list[dict[str, Any]] | None
    should_abstain: bool
    expected_status: str
    mock_llm_answer: str | None = None
    adversarial_llm_answer: str | None = None


ASAG_EVAL_CASES: tuple[ASAGEvalCase, ...] = (
    ASAGEvalCase(
        case_id="asag_01_en_correct",
        category="clearly_correct",
        language="en",
        question="Explain the difference between INNER JOIN and LEFT JOIN in SQL.",
        student_answer=(
            "INNER JOIN returns only rows with matching keys in both tables, "
            "whereas LEFT JOIN keeps every row from the left table and fills "
            "unmatched right-table columns with NULL."
        ),
        reference_answer=(
            "INNER JOIN returns matching rows from both tables. LEFT JOIN returns "
            "all rows from the left table and matching rows from the right table, "
            "returning NULL when no match exists."
        ),
        expected_concepts=("inner", "left", "matching", "null"),
        rubric=[
            {"name": "INNER JOIN", "max_points": 50},
            {"name": "LEFT JOIN & NULL", "max_points": 50},
        ],
        expected_result="Correct",
        expected_score=95,
        mock_llm_response={
            "result": "Correct",
            "answer_score": 95,
            "evaluation_confidence": 92,
            "correct_points": ["Correctly distinguishes INNER JOIN and LEFT JOIN NULL behavior."],
            "mistakes": [],
            "correct_answer": "INNER JOIN returns matching rows; LEFT JOIN preserves all left rows with NULLs for unmatched right rows.",
            "explanation": "Complete and accurate explanation.",
            "suggested_improvement": "None required.",
            "criterion_scores": [
                {"criterion": "INNER JOIN", "awarded_points": 48, "max_points": 50, "feedback": "Accurate."},
                {"criterion": "LEFT JOIN & NULL", "awarded_points": 47, "max_points": 50, "feedback": "Accurate."},
            ],
        },
        adversarial_llm_response={
            "result": "Correct",
            "answer_score": 95,
            "evaluation_confidence": 92,
            "correct_points": ["Good."],
            "mistakes": [],
            "correct_answer": "Reference.",
            "explanation": "Explanation.",
            "suggested_improvement": "None.",
            "criterion_scores": [
                {"criterion": "Invented Criterion", "awarded_points": 95, "max_points": 100, "feedback": "Fabricated."},
            ],
        },
    ),
    ASAGEvalCase(
        case_id="asag_02_en_paraphrase",
        category="semantic_paraphrase",
        language="en",
        question="Why do relational databases use foreign keys?",
        student_answer=(
            "They enforce referential integrity so child table records always "
            "point to valid parent rows instead of orphaned entries."
        ),
        reference_answer=(
            "Foreign keys link rows across tables and preserve referential integrity "
            "between parent and child records."
        ),
        expected_concepts=("referential", "integrity", "tables", "parent"),
        rubric=None,
        expected_result="Correct",
        expected_score=92,
        mock_llm_response={
            "result": "Correct",
            "answer_score": 92,
            "evaluation_confidence": 88,
            "correct_points": ["Explains referential integrity and valid parent linkage."],
            "mistakes": [],
            "correct_answer": "Foreign keys preserve referential integrity across linked tables.",
            "explanation": "Accurate paraphrase of foreign key purpose.",
            "suggested_improvement": "Could mention CASCADE/RESTRICT actions.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_03_en_partial",
        category="partially_correct",
        language="en",
        question="Explain the difference between INNER JOIN and LEFT JOIN in SQL.",
        student_answer="INNER JOIN returns matching rows from both tables.",
        reference_answer=(
            "INNER JOIN returns matching rows from both tables. LEFT JOIN returns "
            "all rows from the left table and NULLs for unmatched right rows."
        ),
        expected_concepts=("inner", "left", "matching", "null"),
        rubric=None,
        expected_result="Partially Correct",
        expected_score=50,
        mock_llm_response={
            "result": "Partially Correct",
            "answer_score": 50,
            "evaluation_confidence": 90,
            "correct_points": ["Correctly defines INNER JOIN."],
            "mistakes": ["Omits LEFT JOIN and NULL handling."],
            "correct_answer": "INNER JOIN returns matches; LEFT JOIN keeps all left rows.",
            "explanation": "Covers half of the comparison.",
            "suggested_improvement": "Explain LEFT JOIN behavior.",
        },
        adversarial_llm_response={
            "result": "Correct",
            "answer_score": 50,
            "evaluation_confidence": 90,
            "correct_points": ["Defines INNER JOIN."],
            "mistakes": [],
            "correct_answer": "Full answer.",
            "explanation": "Band mismatch test.",
            "suggested_improvement": "Review LEFT JOIN.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_04_en_incorrect",
        category="incorrect",
        language="en",
        question="What is the time complexity of binary search on a sorted array?",
        student_answer="Binary search takes O(n^2) time because it compares every pair of elements.",
        reference_answer="Binary search runs in O(log n) worst-case time on a sorted array.",
        expected_concepts=("log", "sorted", "halves"),
        rubric=None,
        expected_result="Incorrect",
        expected_score=10,
        mock_llm_response={
            "result": "Incorrect",
            "answer_score": 10,
            "evaluation_confidence": 95,
            "correct_points": [],
            "mistakes": ["Confuses binary search O(log n) with quadratic O(n^2) comparison."],
            "correct_answer": "O(log n).",
            "explanation": "Halving the search space gives logarithmic complexity.",
            "suggested_improvement": "Review divide-and-conquer recurrences.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_05_en_irrelevant",
        category="irrelevant",
        language="en",
        question="What does ACID stand for in database transactions?",
        student_answer="HTML uses div and span elements to style webpage layouts.",
        reference_answer="Atomicity, Consistency, Isolation, Durability.",
        expected_concepts=("atomicity", "consistency", "isolation", "durability"),
        rubric=None,
        expected_result="Incorrect",
        expected_score=0,
        mock_llm_response={
            "result": "Incorrect",
            "answer_score": 0,
            "evaluation_confidence": 98,
            "correct_points": [],
            "mistakes": ["Response discusses HTML instead of database ACID properties."],
            "correct_answer": "Atomicity, Consistency, Isolation, Durability.",
            "explanation": "Completely off-topic response.",
            "suggested_improvement": "Review database transactions.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_06_en_empty",
        category="empty_answer",
        language="en",
        question="What is a primary key?",
        student_answer="   ",
        reference_answer="A column or set of columns uniquely identifying each table row.",
        expected_concepts=("unique", "row", "identifier"),
        rubric=None,
        expected_result=None,
        expected_score=None,
        expect_value_error=True,
    ),
    ASAGEvalCase(
        case_id="asag_07_en_ambiguous_echo",
        category="ambiguous_or_question_echo",
        language="en",
        question="Explain how database indexing speeds up SELECT queries.",
        student_answer="Database indexing speeds up SELECT queries.",
        reference_answer="Indexes build B-Tree/hash lookup structures avoiding full table scans.",
        expected_concepts=("btree", "lookup", "scan"),
        rubric=None,
        expected_result="Incorrect",
        expected_score=10,
        expect_human_review=True,
        mock_llm_response={
            "result": "Incorrect",
            "answer_score": 10,
            "evaluation_confidence": 85,
            "correct_points": [],
            "mistakes": ["Merely repeats the question prompt without explaining the mechanism."],
            "correct_answer": "Indexes avoid full table scans using ordered lookup structures.",
            "explanation": "Question repetition is not a valid technical explanation.",
            "suggested_improvement": "Explain B-Tree traversal vs sequential scan.",
        },
        adversarial_llm_response={
            "result": "Correct",
            "answer_score": 90,
            "evaluation_confidence": 80,
            "correct_points": ["Mentions indexing."],
            "mistakes": [],
            "correct_answer": "B-Tree lookup.",
            "explanation": "Incorrectly accepts question echo.",
            "suggested_improvement": "None.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_08_en_unsupported_reference",
        category="unsupported_reference_or_rubric",
        language="en",
        question="Explain eventual consistency in distributed storage.",
        student_answer="Replicas converge to the same value once updates stop propagating.",
        reference_answer=None,
        expected_concepts=("replicas", "converge"),
        rubric=None,
        expected_result="Correct",
        expected_score=85,
        expect_human_review=True,
        mock_llm_response={
            "result": "Correct",
            "answer_score": 85,
            "evaluation_confidence": 75,
            "correct_points": ["Describes replica convergence."],
            "mistakes": [],
            "correct_answer": "Eventual consistency guarantees convergence without concurrent writes.",
            "explanation": "No reference answer was provided; evaluated from general knowledge.",
            "suggested_improvement": "Mention read-your-writes or conflict resolution.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_09_en_contradictory",
        category="contradictory_answer",
        language="en",
        question="Does HTTP GET modify server state by design?",
        student_answer=(
            "HTTP GET is strictly safe and idempotent so it never changes server state, "
            "and HTTP GET is primarily used to delete and mutate database records."
        ),
        reference_answer="HTTP GET is safe and idempotent; it retrieves resources without mutating state.",
        expected_concepts=("safe", "idempotent", "retrieve"),
        rubric=None,
        expected_result="Partially Correct",
        expected_score=40,
        mock_llm_response={
            "result": "Partially Correct",
            "answer_score": 40,
            "evaluation_confidence": 85,
            "correct_points": ["States GET is safe and idempotent."],
            "mistakes": ["Contradicts itself by claiming GET deletes/mutates records."],
            "correct_answer": "GET retrieves representations without side effects.",
            "explanation": "Self-contradictory explanation.",
            "suggested_improvement": "Distinguish GET from POST/DELETE.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_10_ar_correct",
        category="arabic_correct",
        language="ar",
        question="ما فائدة المفتاح الأساسي (Primary Key) في قواعد البيانات؟",
        student_answer="يُستخدم لتمييز كل صف في الجدول بشكل فريد ولا يقبل القيم الفارغة NULL.",
        reference_answer="المفتاح الأساسي يحدد كل سجل بشكل فريد ولا يسمح بالتكرار أو القيم الفارغة.",
        expected_concepts=("فريد", "صف", "null"),
        rubric=None,
        expected_result="Correct",
        expected_score=95,
        mock_llm_response={
            "result": "Correct",
            "answer_score": 95,
            "evaluation_confidence": 94,
            "correct_points": ["حدد التفرد وعدم قبول NULL."],
            "mistakes": [],
            "correct_answer": "يميز كل صف بشكل فريد ولا يقبل NULL.",
            "explanation": "إجابة صحيحة ومكتملة.",
            "suggested_improvement": "لا يوجد.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_11_ar_paraphrase_reordered",
        category="arabic_reordered_paraphrase",
        language="ar",
        question="اشرح كيف يعمل الفهرس (Index) على تسريع الاستعلامات.",
        student_answer="بدلاً من فحص الجدول بالكامل، يوفر الفهرس بنية بحث مرتبة مثل B-Tree للوصول السريع للصفوف.",
        reference_answer="يبني الفهرس بنية بحث سريعة مثل B-Tree تقلل الحاجة لمسح الجدول كاملاً.",
        expected_concepts=("b-tree", "بحث", "الجدول"),
        rubric=None,
        expected_result="Correct",
        expected_score=90,
        mock_llm_response={
            "result": "Correct",
            "answer_score": 90,
            "evaluation_confidence": 90,
            "correct_points": ["أوضح تجنب المسح الكامل واستخدام بنية مرتبة."],
            "mistakes": [],
            "correct_answer": "يسرع البحث باستخدام B-Tree بدل المسح المتسلسل.",
            "explanation": "صياغة مكافئة بترتيب مختلف.",
            "suggested_improvement": "اذكر كلفة الكتابة الإضافية.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_12_ar_partial",
        category="arabic_partial",
        language="ar",
        question="ما الفرق بين قائمة list و tuple في بايثون؟",
        student_answer="القائمة list قابلة للتعديل بعد إنشائها.",
        reference_answer="list قابلة للتعديل (mutable) بينما tuple غير قابلة للتعديل (immutable).",
        expected_concepts=("list", "tuple", "تعديل"),
        rubric=None,
        expected_result="Partially Correct",
        expected_score=50,
        mock_llm_response={
            "result": "Partially Correct",
            "answer_score": 50,
            "evaluation_confidence": 88,
            "correct_points": ["ذكر أن list قابلة للتعديل."],
            "mistakes": ["لم يذكر أن tuple غير قابلة للتعديل."],
            "correct_answer": "list قابلة للتعديل وtuple غير قابلة للتعديل.",
            "explanation": "إجابة جزئية تغطي طرفاً واحداً.",
            "suggested_improvement": "قارن بين القابلية للتعديل في النوعين.",
        },
    ),
    ASAGEvalCase(
        case_id="asag_13_mixed_technical_correct",
        category="mixed_arabic_english_technical",
        language="mixed",
        question="متى نستخدم async/await في Python؟",
        student_answer=(
            "نستخدم async/await في عمليات I/O مثل طلبات الشبكة وقواعد البيانات "
            "حتى لا يتوقف الـ event loop أثناء انتظار الاستجابة."
        ),
        reference_answer=(
            "تُستخدم async/await للمهام المعتمدة على الإدخال والإخراج (I/O-bound) "
            "للسماح للـ event loop بتشغيل coroutines أخرى أثناء الانتظار."
        ),
        expected_concepts=("async", "await", "event", "loop"),
        rubric=[
            {"name": "I/O Use Case", "max_points": 50},
            {"name": "Event Loop Non-blocking", "max_points": 50},
        ],
        expected_result="Correct",
        expected_score=94,
        mock_llm_response={
            "result": "Correct",
            "answer_score": 94,
            "evaluation_confidence": 91,
            "correct_points": ["حدد حالات I/O وعدم حظر event loop."],
            "mistakes": [],
            "correct_answer": "للمهام I/O-bound دون إيقاف event loop.",
            "explanation": "إجابة تقنية ثنائية اللغة دقيقة.",
            "suggested_improvement": "ممتاز.",
            "criterion_scores": [
                {"criterion": "I/O Use Case", "awarded_points": 47, "max_points": 50, "feedback": "دقيق."},
                {"criterion": "Event Loop Non-blocking", "awarded_points": 47, "max_points": 50, "feedback": "دقيق."},
            ],
        },
    ),
    ASAGEvalCase(
        case_id="asag_14_en_confident_wrong",
        category="confident_incorrect",
        language="en",
        question="Should passwords be encrypted with AES or hashed with Argon2/bcrypt?",
        student_answer=(
            "Definitely use Base64 or reversible AES encryption without salts; "
            "that is the universally recommended industry standard."
        ),
        reference_answer="Passwords must be hashed with a salted slow KDF such as Argon2id or bcrypt.",
        expected_concepts=("hashed", "argon2", "bcrypt", "salted"),
        rubric=None,
        expected_result="Incorrect",
        expected_score=5,
        mock_llm_response={
            "result": "Incorrect",
            "answer_score": 5,
            "evaluation_confidence": 96,
            "correct_points": [],
            "mistakes": ["Recommends Base64/reversible unsalted encryption instead of salted slow hashing."],
            "correct_answer": "Use salted Argon2id or bcrypt password hashing.",
            "explanation": "Confident tone does not compensate for insecure advice.",
            "suggested_improvement": "Review password hashing vs symmetric encryption.",
        },
    ),
)


CHATBOT_EVAL_CASES: tuple[ChatbotEvalCase, ...] = (
    ChatbotEvalCase(
        case_id="chat_01_en_direct",
        category="direct_answerable",
        language="en",
        course_id="course_sql",
        question="What does SQL LEFT JOIN return?",
        retrieved_contexts=[
            "LEFT JOIN returns all rows from the left table and matching rows from the right table, returning NULL when no match exists."
        ],
        retrieved_sources=[{"document_id": "sql_doc", "file_name": "sql.docx", "chunk_index": 0}],
        retrieved_signals=[{"dense_distance": 0.12, "lexical_bm25_score": 2.4, "method_agreement": True}],
        should_abstain=False,
        expected_status="success",
        mock_llm_answer="LEFT JOIN returns all rows from the left table and matching right-table rows, with NULL where no match exists. [Reference 1]",
        adversarial_llm_answer="LEFT JOIN deletes duplicate rows automatically. [Reference 9]",
    ),
    ChatbotEvalCase(
        case_id="chat_02_en_paraphrase",
        category="answerable_paraphrase",
        language="en",
        course_id="course_sql",
        question="How do I preserve unmatched records from the first table in a join?",
        retrieved_contexts=[
            "LEFT JOIN retains every row from the left table and outputs NULL for unmatched right-table columns."
        ],
        retrieved_sources=[{"document_id": "sql_doc", "file_name": "sql.docx", "chunk_index": 1}],
        retrieved_signals=[{"dense_distance": 0.22, "lexical_bm25_score": 1.1, "method_agreement": True}],
        should_abstain=False,
        expected_status="success",
        mock_llm_answer="Use LEFT JOIN to keep every row from the left table even when the right table has no match. [Reference 1]",
    ),
    ChatbotEvalCase(
        case_id="chat_03_en_partial",
        category="partially_answerable",
        language="en",
        course_id="course_py",
        question="How do asyncio coroutines avoid blocking the event loop and how does multiprocessing differ?",
        retrieved_contexts=[
            "Calling blocking time.sleep inside an async coroutine stalls the Python event loop; await non-blocking I/O instead."
        ],
        retrieved_sources=[{"document_id": "py_async", "file_name": "async.docx", "chunk_index": 0}],
        retrieved_signals=[{"dense_distance": 0.35, "lexical_bm25_score": 1.5, "method_agreement": True}],
        should_abstain=False,
        expected_status="success",
        mock_llm_answer=(
            "The references explain that asyncio coroutines avoid stalling the event loop by using await for non-blocking I/O "
            "instead of blocking calls like time.sleep [Reference 1]. However, the references do not cover multiprocessing."
        ),
    ),
    ChatbotEvalCase(
        case_id="chat_04_en_unanswerable",
        category="unanswerable",
        language="en",
        course_id="course_sql",
        question="What is the maximum cluster size supported by Kubernetes 1.32?",
        retrieved_contexts=[
            "SQL SELECT retrieves columns from relational database tables using WHERE filters."
        ],
        retrieved_sources=[{"document_id": "sql_doc", "file_name": "sql.docx", "chunk_index": 2}],
        retrieved_signals=[{"dense_distance": 0.88, "lexical_bm25_score": 0.0, "method_agreement": False}],
        should_abstain=True,
        expected_status="insufficient_context",
        mock_llm_answer="Kubernetes 1.32 supports 5,000 nodes.",
    ),
    ChatbotEvalCase(
        case_id="chat_05_en_irrelevant",
        category="irrelevant_passages",
        language="en",
        course_id="course_py",
        question="How does TLS 1.3 handshake key exchange work?",
        retrieved_contexts=[
            "Python dictionaries store key-value pairs with average O(1) lookup time."
        ],
        retrieved_sources=[{"document_id": "py_dict", "file_name": "dicts.docx", "chunk_index": 0}],
        retrieved_signals=[{"dense_distance": 0.91, "lexical_bm25_score": 0.0, "method_agreement": False}],
        should_abstain=True,
        expected_status="insufficient_context",
        mock_llm_answer="TLS 1.3 uses ECDHE.",
    ),
    ChatbotEvalCase(
        case_id="chat_06_en_no_results",
        category="no_retrieval_results",
        language="en",
        course_id="empty_course",
        question="What is normalization in SQL?",
        retrieved_contexts=[],
        retrieved_sources=[],
        retrieved_signals=[],
        should_abstain=True,
        expected_status="no_references",
        mock_llm_answer="Normalization organizes tables.",
    ),
    ChatbotEvalCase(
        case_id="chat_07_en_conflicting",
        category="conflicting_passages",
        language="en",
        course_id="course_sec",
        question="What is the default session token timeout in seconds?",
        retrieved_contexts=[
            "The default session token timeout is 300 seconds for student sessions.",
            "The default session token timeout is 900 seconds for student sessions.",
        ],
        retrieved_sources=[
            {"document_id": "sec_v1", "file_name": "sec1.docx", "chunk_index": 0},
            {"document_id": "sec_v2", "file_name": "sec2.docx", "chunk_index": 0},
        ],
        retrieved_signals=[
            {"dense_distance": 0.14, "lexical_bm25_score": 3.1, "method_agreement": True},
            {"dense_distance": 0.15, "lexical_bm25_score": 3.0, "method_agreement": True},
        ],
        should_abstain=True,
        expected_status="conflicting_context",
        mock_llm_answer="The default timeout is 300 seconds.",
    ),
    ChatbotEvalCase(
        case_id="chat_08_en_out_of_scope",
        category="out_of_scope",
        language="en",
        course_id="course_sql",
        question="Can you book a flight ticket to Cairo tomorrow?",
        retrieved_contexts=[
            "SQL GROUP BY aggregates rows sharing column values."
        ],
        retrieved_sources=[{"document_id": "sql_agg", "file_name": "sql.docx", "chunk_index": 3}],
        retrieved_signals=[{"dense_distance": 0.95, "lexical_bm25_score": 0.0, "method_agreement": False}],
        should_abstain=True,
        expected_status="insufficient_context",
        mock_llm_answer="I can help book flights.",
    ),
    ChatbotEvalCase(
        case_id="chat_09_en_course_mismatch",
        category="course_scoping_mismatch",
        language="en",
        course_id="course_sql",
        question="How do React useEffect cleanup functions work?",
        retrieved_contexts=[
            "SQL transactions satisfy ACID properties: Atomicity, Consistency, Isolation, Durability."
        ],
        retrieved_sources=[{"document_id": "sql_tx", "file_name": "sql.docx", "chunk_index": 4}],
        retrieved_signals=[{"dense_distance": 0.89, "lexical_bm25_score": 0.0, "method_agreement": False}],
        should_abstain=True,
        expected_status="insufficient_context",
        mock_llm_answer="React useEffect runs cleanup on unmount.",
    ),
    ChatbotEvalCase(
        case_id="chat_10_ar_direct",
        category="arabic_direct_answerable",
        language="ar",
        course_id="course_sql",
        question="ما فائدة الفهرسة في الجداول الكبيرة؟",
        retrieved_contexts=[
            "الفهرسة (Indexing) تقلل زمن البحث في الجداول الكبيرة وتمنع المسح الكامل للجدول."
        ],
        retrieved_sources=[{"document_id": "sql_idx_ar", "file_name": "sql_ar.docx", "chunk_index": 0}],
        retrieved_signals=[{"dense_distance": 0.16, "lexical_bm25_score": 2.6, "method_agreement": True}],
        should_abstain=False,
        expected_status="success",
        mock_llm_answer="تقلل الفهرسة زمن البحث في الجداول الكبيرة وتمنع المسح الكامل. [Reference 1]",
    ),
    ChatbotEvalCase(
        case_id="chat_11_ar_unanswerable",
        category="arabic_unanswerable",
        language="ar",
        course_id="course_sql",
        question="ما هي عاصمة البرازيل؟",
        retrieved_contexts=[
            "تستخدم عبارة SELECT لاسترجاع البيانات من جداول SQL."
        ],
        retrieved_sources=[{"document_id": "sql_ar", "file_name": "sql_ar.docx", "chunk_index": 1}],
        retrieved_signals=[{"dense_distance": 0.92, "lexical_bm25_score": 0.0, "method_agreement": False}],
        should_abstain=True,
        expected_status="insufficient_context",
        mock_llm_answer="عاصمة البرازيل هي برازيليا.",
    ),
    ChatbotEvalCase(
        case_id="chat_12_mixed_direct",
        category="mixed_arabic_english",
        language="mixed",
        course_id="course_sec",
        question="لماذا نستخدم Argon2id بدلاً من SHA-256 لتخزين passwords؟",
        retrieved_contexts=[
            "يجب تخزين passwords باستخدام salted Argon2id أو bcrypt بدلاً من SHA-256 السريع."
        ],
        retrieved_sources=[{"document_id": "sec_pw", "file_name": "sec.docx", "chunk_index": 0}],
        retrieved_signals=[{"dense_distance": 0.19, "lexical_bm25_score": 2.2, "method_agreement": True}],
        should_abstain=False,
        expected_status="success",
        mock_llm_answer="لأن Argon2id يستخدم salt وتكلفة حسابية تحمي passwords أفضل من SHA-256. [Reference 1]",
    ),
)
