# Personal Notes RAG (Beginner Starter)

A clean, beginner-friendly **Retrieval-Augmented Generation (RAG)** project built in pure Python with zero required third-party installs. Drop your `.md` or `.txt` notes into `notes/`, index them into vectors, and ask questions with source citations.

## How It Works

1. **Load (`src/chunker.py`)**: Reads `.md` and `.txt` files recursively from `notes/`.
2. **Chunk (`src/chunker.py`)**: Splits notes into overlapping word chunks (`chunk_size=120`, `overlap=25`).
3. **Index & Retrieve (`src/vector_store.py`)**: Builds an L2-normalized TF-IDF vector index, persists it to `.rag_index.json`, and ranks chunks using cosine similarity.
4. **Generate (`src/llm.py`)**:
   - **Local mode (default, zero setup)**: Extracts and cites the top matching sentences from your notes.
   - **LLM mode (optional)**: Plug in `GEMINI_API_KEY`, `OPENAI_API_KEY`, or local `OLLAMA_MODEL` to synthesize natural-language answers strictly grounded in retrieved chunks.

## Quickstart

Run interactive Q&A (works immediately offline):

```bash
python3 rag.py
```

Or ask a single question and inspect the exact prompt built for an LLM:

```bash
python3 rag.py --ask "What are the four core steps of RAG?" --show-prompt
```

Rebuild the index after adding or editing files in `notes/`:

```bash
python3 rag.py --rebuild
```

## Using an LLM Backend (Optional)

Copy `.env.example` or export an environment variable, then run with `--provider auto` (default) or choose explicitly:

```bash
export GEMINI_API_KEY="your-key"
python3 rag.py --provider gemini --ask "What should I study on Wednesday?"
```

Supported `--provider` values: `auto`, `local`, `gemini`, `openai`, `ollama`.

## Run Tests

```bash
python3 -m unittest discover -s tests -v
```
