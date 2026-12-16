"""Lightweight pure-Python TF-IDF vector store with JSON persistence."""

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re

from src.chunker import Chunk


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "how", "i", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who", "why",
    "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with basic English stopword filtering."""
    tokens = TOKEN_PATTERN.findall(text.lower())
    return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk paired with its cosine similarity score."""

    chunk: Chunk
    score: float


class VectorStore:
    """In-memory TF-IDF vector index supporting cosine similarity search."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.idf: dict[str, float] = {}
        self.vectors: list[dict[str, float]] = []

    def index(self, chunks: list[Chunk]) -> None:
        """Compute TF-IDF vectors for all chunks."""
        self.chunks = list(chunks)
        self.idf = {}
        self.vectors = []

        if not self.chunks:
            return

        tokenized_docs = [tokenize(chunk.text) for chunk in self.chunks]
        doc_count = len(tokenized_docs)

        doc_freq: Counter[str] = Counter()
        for tokens in tokenized_docs:
            doc_freq.update(set(tokens))

        # Smooth IDF avoids division by zero and keeps single-doc terms weighted cleanly.
        self.idf = {
            term: math.log((1 + doc_count) / (1 + freq)) + 1.0
            for term, freq in doc_freq.items()
        }

        self.vectors = [self._embed_tokens(tokens) for tokens in tokenized_docs]

    def _embed_tokens(self, tokens: list[str]) -> dict[str, float]:
        """Convert tokens into an L2-normalized TF-IDF sparse vector."""
        if not tokens:
            return {}

        counts = Counter(tokens)
        total = len(tokens)
        weights: dict[str, float] = {}

        for term, count in counts.items():
            if term not in self.idf:
                continue
            tf = count / total
            weights[term] = tf * self.idf[term]

        norm = math.sqrt(sum(val * val for val in weights.values()))
        if norm == 0.0:
            return {}

        return {term: val / norm for term, val in weights.items()}

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.05,
    ) -> list[SearchResult]:
        """Return the top_k most similar chunks whose cosine similarity >= min_score."""
        if top_k <= 0 or not self.chunks:
            return []

        query_vec = self._embed_tokens(tokenize(query))
        if not query_vec:
            return []

        scored: list[SearchResult] = []
        for chunk, doc_vec in zip(self.chunks, self.vectors):
            score = sum(
                weight * doc_vec[term]
                for term, weight in query_vec.items()
                if term in doc_vec
            )
            if score >= min_score:
                scored.append(SearchResult(chunk=chunk, score=round(score, 4)))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def save(self, index_path: Path) -> None:
        """Persist chunks, IDF table, and normalized vectors to a JSON file."""
        payload = {
            "chunks": [asdict(chunk) for chunk in self.chunks],
            "idf": self.idf,
            "vectors": self.vectors,
        }
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_path: Path) -> "VectorStore":
        """Restore a persisted VectorStore from a JSON file."""
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        store = cls()
        store.chunks = [Chunk(**item) for item in raw.get("chunks", [])]
        store.idf = {str(k): float(v) for k, v in raw.get("idf", {}).items()}
        store.vectors = [
            {str(k): float(v) for k, v in vec.items()}
            for vec in raw.get("vectors", [])
        ]
        return store
