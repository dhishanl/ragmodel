# RAG Basics Notes

Retrieval-Augmented Generation (RAG) combines information retrieval with text generation.
Instead of relying only on what an LLM memorized during training, RAG fetches relevant passages from your own documents first.

## The Four Core Steps
1. **Load:** Read markdown, text, or PDF files from disk.
2. **Chunk:** Split long notes into smaller overlapping pieces (for example, 120 words with a 25-word overlap) so context is not cut in half.
3. **Index & Retrieve:** Convert chunks into vectors and rank them against the user's question using cosine similarity.
4. **Generate:** Inject the top-k retrieved chunks into the prompt and instruct the model to cite sources and avoid guessing.

## Common Beginner Mistakes
- Making chunks too large (dilutes similarity) or too small (loses meaning).
- Forgetting a minimum similarity threshold, which forces the bot to answer unrelated questions.
- Skipping source citations, making it hard to verify whether the answer is grounded.
