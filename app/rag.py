"""Embedding, chunking, and Claude-backed answer generation."""
import os

from anthropic import Anthropic
from sentence_transformers import SentenceTransformer

from . import db

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_embedder: SentenceTransformer | None = None


def _get_embedder() -> SentenceTransformer:
    """Lazy-load the embedding model (downloaded once, then cached)."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(_MODEL_NAME)
    return _embedder


def embed(texts: list[str]) -> list:
    """Return a list of embedding vectors for the given texts."""
    return _get_embedder().encode(texts, normalize_embeddings=True).tolist()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping word windows so context isn't lost at boundaries."""
    words = text.split()
    if not words:
        return []
    chunks, start = [], 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


def ingest(source: str, text: str) -> int:
    """Chunk, embed, and store a document. Returns the number of chunks stored."""
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed(chunks)
    return db.insert_chunks(source, chunks, embeddings)


def answer(question: str, top_k: int = 4) -> dict:
    """Retrieve relevant chunks and ask Claude to answer, grounded in them."""
    query_vec = embed([question])[0]
    hits = db.search(query_vec, top_k=top_k)

    if not hits:
        return {"answer": "No documents have been indexed yet. Upload one first.", "sources": []}

    context = "\n\n---\n\n".join(
        f"[Source: {h['source']}]\n{h['content']}" for h in hits
    )
    prompt = (
        "You are a helpful assistant. Answer the question using ONLY the context below. "
        "If the answer isn't in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )

    client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    model = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
    resp = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return {
        "answer": resp.content[0].text,
        "sources": [{"source": h["source"], "score": round(h["score"], 3)} for h in hits],
    }
