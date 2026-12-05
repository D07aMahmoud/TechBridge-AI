
from app.rag.document_loader import load_document
from app.rag.text_chunker import split_text


def process_document(
    path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[str]:
    """
    Load a PDF or DOCX document and split it into chunks.
    """

    text = load_document(path)

    chunks = split_text(
        text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return chunks