"""CLI entrypoint for the beginner personal notes RAG assistant."""

import argparse
from pathlib import Path

from src.pipeline import NotesRAG, RAGResponse


DEFAULT_NOTES_DIR = Path(__file__).parent / "notes"
DEFAULT_INDEX_PATH = Path(__file__).parent / ".rag_index.json"


def print_response(response: RAGResponse, show_prompt: bool = False) -> None:
    """Pretty-print the generated answer and retrieved chunk citations."""
    print(f"\n[{response.provider.upper()}] Answer:\n{response.answer}")

    if response.sources:
        print("\nRetrieved Sources:")
        for res in response.sources:
            preview = res.chunk.text[:110].rstrip()
            ellipsis = "..." if len(res.chunk.text) > 110 else ""
            print(f"  - {res.chunk.chunk_id} (score={res.score:.3f}): {preview}{ellipsis}")

    if show_prompt and response.prompt:
        print("\n--- Grounded Prompt Sent to LLM ---")
        print(response.prompt)
        print("-----------------------------------")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Beginner Personal Notes RAG Assistant")
    parser.add_argument("--notes-dir", type=Path, default=DEFAULT_NOTES_DIR, help="Folder containing .md/.txt notes")
    parser.add_argument("--index-path", type=Path, default=DEFAULT_INDEX_PATH, help="Where to cache the vector index")
    parser.add_argument("--ask", type=str, default=None, help="Ask a single question and exit")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--min-score", type=float, default=0.05, help="Minimum cosine similarity threshold")
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "local", "gemini", "openai", "ollama"],
        help="Answer generation backend",
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the vector index from notes")
    parser.add_argument("--show-prompt", action="store_true", help="Print the full RAG prompt constructed for the LLM")
    return parser.parse_args()


def main() -> None:
    """Run the NotesRAG CLI in single-question or interactive chat mode."""
    args = parse_args()
    rag = NotesRAG(notes_dir=args.notes_dir, index_path=args.index_path)
    chunk_count = rag.ensure_index(force_rebuild=args.rebuild)
    print(f"Indexed {chunk_count} chunk(s) from '{args.notes_dir}'.")

    if args.ask:
        response = rag.ask(args.ask, top_k=args.top_k, min_score=args.min_score, provider=args.provider)
        print_response(response, show_prompt=args.show_prompt)
        return

    print("Ask a question about your notes (type 'exit' or 'quit' to stop):")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        response = rag.ask(question, top_k=args.top_k, min_score=args.min_score, provider=args.provider)
        print_response(response, show_prompt=args.show_prompt)


if __name__ == "__main__":
    main()
