"""Document loading and overlapping text chunking utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass(frozen=True)
class Chunk:
    """A single indexed passage extracted from a source note."""

    chunk_id: str
    source: str
    index: int
    text: str


def load_notes(notes_dir: Path, extensions: Iterable[str] = SUPPORTED_EXTENSIONS) -> list[tuple[str, str]]:
    """Read supported note files recursively and return (relative_path, content) pairs."""
    if not notes_dir.exists():
        raise FileNotFoundError(f"Notes directory not found: {notes_dir}")

    allowed = {ext.lower() for ext in extensions}
    documents: list[tuple[str, str]] = []

    for path in sorted(notes_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        content = path.read_text(encoding="utf-8").strip()
        if content:
            documents.append((str(path.relative_to(notes_dir)), content))

    return documents


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 25) -> list[str]:
    """Split text into overlapping word-based chunks for retrieval."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break

    return chunks


def build_chunks(
    notes_dir: Path,
    chunk_size: int = 120,
    overlap: int = 25,
) -> list[Chunk]:
    """Load all notes from notes_dir and split them into Chunk objects."""
    documents = load_notes(notes_dir)
    all_chunks: list[Chunk] = []

    for source, content in documents:
        pieces = chunk_text(content, chunk_size=chunk_size, overlap=overlap)
        for idx, piece in enumerate(pieces):
            all_chunks.append(
                Chunk(
                    chunk_id=f"{source}::chunk_{idx}",
                    source=source,
                    index=idx,
                    text=piece,
                )
            )

    return all_chunks
