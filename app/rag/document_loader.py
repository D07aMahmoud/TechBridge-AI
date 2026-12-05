
from pathlib import Path

import pymupdf
from docx import Document


def load_pdf(path: str) -> str:
    """Extract text from a PDF file."""

    text = []

    with pymupdf.open(path) as pdf:
        for page in pdf:
            page_text = page.get_text()
            if page_text.strip():
                text.append(page_text)

    return "\n".join(text)


def load_docx(path: str) -> str:
    """Extract text from a DOCX file."""

    document = Document(path)

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)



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