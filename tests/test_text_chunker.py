
from app.rag.text_chunker import split_text


def test_empty_text():
    assert split_text("") == []


def test_short_text():
    text = "Hello TechBridge"
    chunks = split_text(text)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_size():
    text = "A" * 2500

    chunks = split_text(
        text,
        chunk_size=1000,
        chunk_overlap=200
    )

    assert len(chunks) == 3
    assert all(len(chunk) <= 1000 for chunk in chunks)


def test_chunk_overlap():
    text = "A" * 1500

    chunks = split_text(
        text,
        chunk_size=1000,
        chunk_overlap=200
    )

    assert chunks[0][-200:] == chunks[1][:200]


def test_invalid_chunk_size():
    try:
        split_text("Hello", chunk_size=0)
    except ValueError:
        return

    raise AssertionError("Expected ValueError")


def test_invalid_overlap():
    try:
        split_text("Hello", chunk_size=100, chunk_overlap=100)
    except ValueError:
        return

    raise AssertionError("Expected ValueError")


def test_preserves_fenced_code_block_when_within_chunk_size():
    text = (
        "Introduction to SQL joins.\n\n"
        "```sql\n"
        "SELECT u.id, o.total\n"
        "FROM users u\n"
        "INNER JOIN orders o ON u.id = o.user_id;\n"
        "```\n\n"
        "This query returns only matching rows across both tables."
    )

    chunks = split_text(text, chunk_size=160, chunk_overlap=30)

    assert any(
        "```sql\nSELECT u.id, o.total\nFROM users u\nINNER JOIN orders o ON u.id = o.user_id;\n```"
        in chunk
        for chunk in chunks
    )
    assert all(len(chunk) <= 160 for chunk in chunks)


def test_respects_paragraph_and_arabic_sentence_boundaries():
    text = (
        "الفقرة الأولى تشرح قواعد البيانات العلائقية. هل تعرف استخدام JOIN؟ نعم يستخدم لربط الجداول.\n\n"
        "Second paragraph explains primary keys and foreign keys cleanly."
    )

    chunks = split_text(text, chunk_size=110, chunk_overlap=20)

    assert len(chunks) >= 2
    assert all(len(chunk) <= 110 for chunk in chunks)
    assert any("Second paragraph explains" in chunk for chunk in chunks)


def test_fixed_strategy_remains_available_and_deterministic():
    text = "Paragraph one.\n\nParagraph two with extra details."
    chunks_a = split_text(text, chunk_size=25, chunk_overlap=5, strategy="fixed")
    chunks_b = split_text(text, chunk_size=25, chunk_overlap=5, strategy="fixed")

    assert chunks_a == chunks_b
    assert all(len(c) <= 25 for c in chunks_a)


def test_invalid_strategy_raises():
    try:
        split_text("Hello world", strategy="semantic")  # type: ignore[arg-type]
    except ValueError:
        return

    raise AssertionError("Expected ValueError for unsupported strategy")
