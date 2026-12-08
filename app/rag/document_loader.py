from pathlib import Path

import pymupdf
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph


def load_pdf(path: str) -> str:
    """Extract text from a PDF file."""
    text = []

    with pymupdf.open(path) as pdf:
        for page in pdf:
            page_text = page.get_text()
            if page_text.strip():
                text.append(page_text)

    return "\n".join(text)


def _format_docx_table(table: Table) -> str:
    """Render a DOCX table row-by-row while deduplicating merged horizontal spans."""
    rows_text: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        last_tc = None
        for cell in row.cells:
            if cell._tc is last_tc:
                continue
            last_tc = cell._tc
            cleaned = " ".join(cell.text.split())
            if cleaned:
                cells.append(cleaned)
        if cells:
            rows_text.append(" | ".join(cells))
    return "\n".join(rows_text)


def load_docx(path: str) -> str:
    """Extract paragraphs and tables from a DOCX file in document order."""
    document = Document(path)
    blocks: list[str] = []

    body = getattr(document.element, "body", None)
    if body is not None:
        for child in body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, document)
                if para.text.strip():
                    blocks.append(para.text.strip())
            elif isinstance(child, CT_Tbl):
                table_text = _format_docx_table(Table(child, document))
                if table_text:
                    blocks.append(table_text)
    else:
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                blocks.append(paragraph.text.strip())
        for table in document.tables:
            table_text = _format_docx_table(table)
            if table_text:
                blocks.append(table_text)

    return "\n\n".join(blocks)


def load_document(path: str) -> str:
    """Load PDF or DOCX documents."""
    file_path = Path(path)

    suffix = file_path.suffix.lower()

    if suffix not in [".pdf", ".docx"]:
        raise ValueError(
            "Unsupported file format. Only PDF and DOCX are supported."
        )

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if suffix == ".pdf":
        return load_pdf(str(file_path))

    return load_docx(str(file_path))
