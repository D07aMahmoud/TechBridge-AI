import re
from typing import Literal

ChunkStrategy = Literal["structure_aware", "fixed"]

CHUNKER_VERSIONS: dict[str, str] = {
    "structure_aware": "structure_aware_v1",
    "fixed": "fixed_v1",
}

_FENCED_CODE_RE = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+")


def _split_fixed(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text using a deterministic character sliding window."""
    chunks: list[str] = []
    start = 0
    step = chunk_size - chunk_overlap

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step

    return chunks


def _split_large_block(
    block: str,
    chunk_size: int,
    chunk_overlap: int,
    *,
    is_code: bool,
) -> list[str]:
    """Recursively break down an oversized block while respecting natural boundaries."""
    if len(block) <= chunk_size:
        return [block]

    if is_code:
        # Preserve fenced code wrapper lines if possible; otherwise split by line.
        lines = block.splitlines()
        units = [line for line in lines if line.strip() != ""]
        if len(units) > 1:
            return _pack_units(
                units,
                separator="\n",
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                allow_code_split=True,
            )
        return _split_fixed(block, chunk_size, chunk_overlap)

    # 1. Try single newlines
    lines = [line.strip() for line in block.split("\n") if line.strip()]
    if len(lines) > 1:
        return _pack_units(
            lines,
            separator="\n",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    # 2. Try sentence boundaries (supports Latin and Arabic punctuation)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
    if len(sentences) > 1:
        return _pack_units(
            sentences,
            separator=" ",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    # 3. Try word boundaries
    words = [w for w in block.split() if w]
    if len(words) > 1:
        return _pack_units(
            words,
            separator=" ",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    # 4. Fallback for indivisible tokens (e.g., long unbroken strings)
    return _split_fixed(block, chunk_size, chunk_overlap)


def _trailing_overlap_units(
    units: list[str],
    separator: str,
    chunk_overlap: int,
) -> list[str]:
    """Select trailing units whose joined length fits within chunk_overlap."""
    if chunk_overlap <= 0 or not units:
        return []

    selected: list[str] = []
    running_len = 0
    for unit in reversed(units):
        added_len = len(unit) if not selected else len(unit) + len(separator)
        if running_len + added_len > chunk_overlap:
            break
        selected.append(unit)
        running_len += added_len

    selected.reverse()
    return selected


def _pack_units(
    units: list[str],
    *,
    separator: str,
    chunk_size: int,
    chunk_overlap: int,
    allow_code_split: bool = False,
) -> list[str]:
    """Greedily pack structural units into chunks <= chunk_size with bounded overlap."""
    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        if len(unit) > chunk_size:
            if current_units:
                chunks.append(separator.join(current_units).strip())
                current_units = []
                current_len = 0
            sub_chunks = _split_large_block(
                unit,
                chunk_size,
                chunk_overlap,
                is_code=allow_code_split,
            )
            chunks.extend(sub_chunks)
            continue

        added_len = len(unit) if not current_units else len(separator) + len(unit)
        if current_len + added_len <= chunk_size:
            current_units.append(unit)
            current_len += added_len
        else:
            chunks.append(separator.join(current_units).strip())
            overlap_units = _trailing_overlap_units(
                current_units, separator, chunk_overlap
            )
            # Ensure forward progress even if overlap + unit exceeds chunk_size.
            while overlap_units:
                overlap_text = separator.join(overlap_units)
                if len(overlap_text) + len(separator) + len(unit) <= chunk_size:
                    break
                overlap_units.pop(0)

            current_units = [*overlap_units, unit]
            current_len = len(separator.join(current_units))

    if current_units:
        final_chunk = separator.join(current_units).strip()
        if final_chunk:
            chunks.append(final_chunk)

    return [c for c in chunks if c]


def _extract_structural_blocks(text: str) -> list[tuple[str, bool]]:
    """Split normalized text into ordered (block_text, is_code) structural blocks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    blocks: list[tuple[str, bool]] = []
    parts = _FENCED_CODE_RE.split(normalized)

    for part in parts:
        if not part or not part.strip():
            continue
        stripped = part.strip()
        if stripped.startswith("```") and stripped.endswith("```") and len(stripped) >= 6:
            blocks.append((stripped, True))
        else:
            paragraphs = re.split(r"\n\s*\n+", stripped)
            for paragraph in paragraphs:
                para_clean = paragraph.strip()
                if para_clean:
                    blocks.append((para_clean, False))

    return blocks


def _split_structure_aware(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split text respecting fenced code blocks, paragraphs, lines, and sentences."""
    blocks = _extract_structural_blocks(text)
    if not blocks:
        return []

    # If the entire input has only one block and no structural boundaries,
    # fall back cleanly to recursive splitting.
    chunks: list[str] = []
    current_blocks: list[tuple[str, bool]] = []
    current_len = 0
    separator = "\n\n"

    def flush_current() -> None:
        if current_blocks:
            joined = separator.join(b for b, _ in current_blocks).strip()
            if joined:
                chunks.append(joined)

    for block_text, is_code in blocks:
        if len(block_text) > chunk_size:
            flush_current()
            current_blocks = []
            current_len = 0
            chunks.extend(
                _split_large_block(
                    block_text,
                    chunk_size,
                    chunk_overlap,
                    is_code=is_code,
                )
            )
            continue

        added_len = (
            len(block_text)
            if not current_blocks
            else len(separator) + len(block_text)
        )
        if current_len + added_len <= chunk_size:
            current_blocks.append((block_text, is_code))
            current_len += added_len
        else:
            flush_current()
            # Carry trailing non-code blocks within chunk_overlap for continuity
            overlap_texts = _trailing_overlap_units(
                [b for b, _ in current_blocks],
                separator,
                chunk_overlap,
            )
            overlap_pairs: list[tuple[str, bool]] = [
                (txt, txt.startswith("```")) for txt in overlap_texts
            ]
            while overlap_pairs:
                candidate = separator.join(b for b, _ in overlap_pairs)
                if len(candidate) + len(separator) + len(block_text) <= chunk_size:
                    break
                overlap_pairs.pop(0)

            current_blocks = [*overlap_pairs, (block_text, is_code)]
            current_len = len(separator.join(b for b, _ in current_blocks))

    flush_current()
    return chunks


def get_chunker_version(strategy: ChunkStrategy = "structure_aware") -> str:
    """Return the version identifier for a chunking strategy."""
    if strategy not in CHUNKER_VERSIONS:
        raise ValueError(
            f"Unsupported chunking strategy: {strategy!r}. "
            f"Expected one of {tuple(CHUNKER_VERSIONS)}."
        )
    return CHUNKER_VERSIONS[strategy]


def split_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    *,
    strategy: ChunkStrategy = "structure_aware",
) -> list[str]:
    """Split text into bounded deterministic chunks using the requested strategy."""
    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative "
            "and smaller than chunk_size"
        )

    if strategy == "fixed":
        return _split_fixed(text.strip(), chunk_size, chunk_overlap)
    if strategy == "structure_aware":
        return _split_structure_aware(text, chunk_size, chunk_overlap)

    raise ValueError(
        f"Unsupported chunking strategy: {strategy!r}. "
        f"Expected one of {tuple(CHUNKER_VERSIONS)}."
    )
