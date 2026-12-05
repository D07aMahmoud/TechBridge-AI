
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