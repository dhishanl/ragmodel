"""Unit tests for the beginner personal notes RAG pipeline."""

from pathlib import Path
import tempfile
import unittest

from src.chunker import build_chunks, chunk_text
from src.pipeline import NotesRAG
from src.vector_store import VectorStore


class TestNotesRAG(unittest.TestCase):
    """Verify chunking, TF-IDF indexing, persistence, retrieval, and abstention."""

    def test_chunk_text_overlap_and_validation(self) -> None:
        words = " ".join(f"w{i}" for i in range(10))
        chunks = chunk_text(words, chunk_size=4, overlap=1)
        self.assertEqual(chunks, ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"])

        with self.assertRaises(ValueError):
            chunk_text(words, chunk_size=4, overlap=4)

    def test_vector_store_save_load_and_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            notes_dir = root / "notes"
            notes_dir.mkdir()
            (notes_dir / "plants.md").write_text(
                "Monstera prefers bright indirect light and watering when top soil is dry.",
                encoding="utf-8",
            )
            (notes_dir / "coffee.md").write_text(
                "Pour over coffee tastes crisp at 93C water temperature with medium fine grind.",
                encoding="utf-8",
            )

            chunks = build_chunks(notes_dir, chunk_size=50, overlap=10)
            store = VectorStore()
            store.index(chunks)

            index_file = root / "index.json"
            store.save(index_file)
            loaded = VectorStore.load(index_file)

            results = loaded.search("What water temperature for pour over coffee?", top_k=2)
            self.assertGreaterEqual(len(results), 1)
            self.assertEqual(results[0].chunk.source, "coffee.md")

    def test_pipeline_answers_and_abstains_on_unrelated_query(self) -> None:
        notes_dir = Path(__file__).resolve().parent.parent / "notes"
        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / ".rag_index.json"
            rag = NotesRAG(notes_dir=notes_dir, index_path=index_path)
            count = rag.ensure_index()
            self.assertGreater(count, 0)

            hit = rag.ask("What are the four core steps of RAG?", provider="local")
            self.assertEqual(hit.provider, "local")
            self.assertTrue(any(src.chunk.source == "rag_basics.md" for src in hit.sources))
            self.assertIn("rag_basics.md", hit.answer)

            miss = rag.ask("quantum entanglement orbital mechanics banana", provider="local")
            self.assertEqual(miss.sources, [])
            self.assertIn("couldn't find", miss.answer.lower())


if __name__ == "__main__":
    unittest.main()
