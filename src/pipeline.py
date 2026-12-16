"""High-level NotesRAG pipeline orchestrating indexing, retrieval, and answering."""

from dataclasses import dataclass
from pathlib import Path

from src.chunker import build_chunks
from src.llm import build_rag_prompt, generate_answer
from src.vector_store import SearchResult, VectorStore


@dataclass(frozen=True)
class RAGResponse:
    """Structured output returned for each user query."""

    question: str
    answer: str
    provider: str
    sources: list[SearchResult]
    prompt: str


class NotesRAG:
    """Beginner-friendly Retrieval-Augmented Generation pipeline for markdown/text notes."""

    def __init__(
        self,
        notes_dir: Path,
        index_path: Path | None = None,
        chunk_size: int = 120,
        overlap: int = 25,
    ) -> None:
        self.notes_dir = notes_dir
        self.index_path = index_path
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.store = VectorStore()

    def build_index(self, save: bool = True) -> int:
        """Load notes, split into chunks, compute TF-IDF vectors, and optionally save."""
        chunks = build_chunks(
            self.notes_dir,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
        self.store.index(chunks)
        if save and self.index_path is not None:
            self.store.save(self.index_path)
        return len(chunks)

    def ensure_index(self, force_rebuild: bool = False) -> int:
        """Load an existing saved index or build a fresh one from notes_dir."""
        if not force_rebuild and self.index_path and self.index_path.exists():
            self.store = VectorStore.load(self.index_path)
            return len(self.store.chunks)
        return self.build_index(save=self.index_path is not None)

    def ask(
        self,
        question: str,
        top_k: int = 3,
        min_score: float = 0.05,
        provider: str = "auto",
    ) -> RAGResponse:
        """Retrieve relevant note chunks and generate a grounded response."""
        results = self.store.search(question, top_k=top_k, min_score=min_score)
        prompt = build_rag_prompt(question, results) if results else ""
        answer, used_provider = generate_answer(question, results, provider=provider)
        return RAGResponse(
            question=question,
            answer=answer,
            provider=used_provider,
            sources=results,
            prompt=prompt,
        )
