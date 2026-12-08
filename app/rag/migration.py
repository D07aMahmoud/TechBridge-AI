from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
from typing import Any


def inspect_collection_status(collection: Any) -> dict[str, Any]:
    """Read-only inspection of chunker/embedding metadata versions and duplicates."""
    stored = collection.get(include=["documents", "metadatas"])
    ids = stored.get("ids") or []
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []

    chunker_versions: Counter[str] = Counter()
    embedding_models: Counter[str] = Counter()
    seen_signatures: set[tuple[str, str, str]] = set()
    duplicate_count = 0

    for doc, meta in zip(documents, metadatas):
        safe_meta = meta or {}
        chunker_ver = str(safe_meta.get("chunker_version") or "legacy_unversioned")
        emb_model = str(safe_meta.get("embedding_model") or "legacy_unknown")
        chunker_versions[chunker_ver] += 1
        embedding_models[emb_model] += 1

        course_id = str(safe_meta.get("course_id") or "")
        document_id = str(safe_meta.get("document_id") or "")
        text_hash = hashlib.sha256((doc or "").encode("utf-8")).hexdigest()[:16]
        sig = (course_id, document_id, text_hash)
        if sig in seen_signatures:
            duplicate_count += 1
        else:
            seen_signatures.add(sig)

    return {
        "total_chunks": len(ids),
        "unique_content_chunks": len(seen_signatures),
        "duplicate_chunks": duplicate_count,
        "chunker_versions": dict(chunker_versions),
        "embedding_models": dict(embedding_models),
        "needs_migration": (
            chunker_versions.get("legacy_unversioned", 0) > 0 or duplicate_count > 0
        ),
    }


def backup_chroma_directory(
    source_dir: str | Path,
    backup_root: str | Path | None = None,
) -> Path:
    """Create a timestamped non-destructive copy of a ChromaDB persistence directory."""
    src = Path(source_dir)
    if not src.exists():
        raise FileNotFoundError(f"Chroma directory not found: {src}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parent = Path(backup_root) if backup_root is not None else src.parent
    destination = parent / f"{src.name}_backup_{timestamp}"
    shutil.copytree(src, destination)
    return destination
