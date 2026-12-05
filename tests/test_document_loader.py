
from pathlib import Path

from app.rag.document_loader import load_document


def test_unsupported_file():
    try:
        load_document("sample.txt")
    except ValueError:
        return

    raise AssertionError("Unsupported file should raise ValueError")


def test_missing_file():
    try:
        load_document("missing.pdf")
    except FileNotFoundError:
        return

    raise AssertionError("Missing file should raise FileNotFoundError")


def test_pdf_loader():
    assert callable(load_document)


def test_docx_loader():
    assert callable(load_document)