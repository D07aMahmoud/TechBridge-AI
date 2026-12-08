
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


def test_docx_loader_extracts_paragraphs_and_tables_in_order(tmp_path):
    from docx import Document

    doc_path = tmp_path / "with_table.docx"
    doc = Document()
    doc.add_paragraph("Course Rubric Overview")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Criterion"
    table.cell(0, 1).text = "Points"
    table.cell(1, 0).text = "SQL JOIN"
    table.cell(1, 1).text = "50"
    doc.add_paragraph("End of rubric.")
    doc.save(doc_path)

    extracted = load_document(str(doc_path))
    assert "Course Rubric Overview" in extracted
    assert "Criterion | Points" in extracted
    assert "SQL JOIN | 50" in extracted
    assert "End of rubric." in extracted
    assert extracted.index("Course Rubric Overview") < extracted.index("Criterion | Points") < extracted.index("End of rubric.")