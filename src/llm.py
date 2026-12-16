"""Grounded prompt construction and pluggable LLM backends (stdlib only)."""

import json
import os
import re
from typing import Callable
from urllib import error, request

from src.vector_store import SearchResult, tokenize


SENTENCE_SPLIT = re.compile(r"(?<!\d\.)(?<=[.!?])\s+")


def build_rag_prompt(question: str, results: list[SearchResult]) -> str:
    """Format retrieved chunks and citations into a grounded RAG prompt."""
    context_blocks = [
        f"[{idx + 1}] Source: {res.chunk.source} (score: {res.score:.3f})\n{res.chunk.text}"
        for idx, res in enumerate(results)
    ]
    context = "\n\n".join(context_blocks)
    return (
        "You are a helpful personal notes assistant.\n"
        "Answer the question using ONLY the note excerpts below. "
        "Cite the source filename(s) in brackets like [filename.md]. "
        "If the excerpts do not contain the answer, reply: "
        "\"I couldn't find that in your notes.\"\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def _post_json(url: str, payload: dict, headers: dict[str, str] | None = None, timeout: int = 30) -> dict:
    """Send an HTTP POST JSON request and return the parsed JSON response."""
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)

    data = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=data, headers=req_headers, method="POST")

    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {exc.code} error: {detail}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Could not reach LLM endpoint ({url}): {exc.reason}") from exc


def _generate_local(question: str, results: list[SearchResult]) -> str:
    """Offline extractive answerer that ranks sentences by query overlap."""
    query_terms = set(tokenize(question))
    scored_sentences: list[tuple[int, float, str, str]] = []

    for res in results:
        for sentence in SENTENCE_SPLIT.split(res.chunk.text):
            cleaned = sentence.strip()
            if not cleaned:
                continue
            overlap = len(query_terms & set(tokenize(cleaned)))
            scored_sentences.append((overlap, res.score, res.chunk.source, cleaned))

    scored_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
    top_sentences = scored_sentences[:3] if scored_sentences else []

    if not top_sentences:
        top = results[0]
        return f"From [{top.chunk.source}]: {top.chunk.text}"

    lines = [f"- {text} [{source}]" for _, _, source, text in top_sentences]
    return "Relevant excerpts from your notes (local mode):\n" + "\n".join(lines)


def _generate_gemini(prompt: str) -> str:
    """Call the Gemini generateContent REST API using GEMINI_API_KEY."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    data = _post_json(url, body)
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _generate_openai(prompt: str) -> str:
    """Call an OpenAI-compatible chat completions endpoint using OPENAI_API_KEY."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    data = _post_json(
        f"{base_url}/chat/completions",
        body,
        headers={"Authorization": f"Bearer {api_key}"},
    )
    return data["choices"][0]["message"]["content"].strip()


def _generate_ollama(prompt: str) -> str:
    """Call a local Ollama server at OLLAMA_HOST (default http://localhost:11434)."""
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "llama3.2")
    body = {"model": model, "prompt": prompt, "stream": False}
    data = _post_json(f"{host}/api/generate", body, timeout=60)
    return data["response"].strip()


REMOTE_BACKENDS: dict[str, Callable[[str], str]] = {
    "gemini": _generate_gemini,
    "openai": _generate_openai,
    "ollama": _generate_ollama,
}


def resolve_provider(provider: str) -> str:
    """Resolve 'auto' to an available backend based on configured env vars."""
    normalized = provider.lower().strip()
    if normalized != "auto":
        return normalized
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("OLLAMA_MODEL"):
        return "ollama"
    return "local"


def generate_answer(
    question: str,
    results: list[SearchResult],
    provider: str = "auto",
) -> tuple[str, str]:
    """Generate a grounded answer and return (answer_text, resolved_provider)."""
    if not results:
        return "I couldn't find any matching notes for that question.", resolve_provider(provider)

    chosen = resolve_provider(provider)
    if chosen == "local":
        return _generate_local(question, results), chosen

    backend = REMOTE_BACKENDS.get(chosen)
    if backend is None:
        valid = ", ".join(["auto", "local", *REMOTE_BACKENDS.keys()])
        raise ValueError(f"Unknown provider '{provider}'. Choose one of: {valid}")

    prompt = build_rag_prompt(question, results)
    return backend(prompt), chosen
