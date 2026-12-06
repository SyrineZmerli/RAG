"""Step 6 — Retrieval: Vectorize user questions and fetch Top-k relevant chunks."""

from __future__ import annotations

from dataclasses import dataclass

from .embedder import EmbeddingManager
from .vector_store import ChromaVectorStore


@dataclass
class RetrievedChunk:
    """Ranked chunk returned by semantic similarity search."""

    rank: int
    chunk_id: str
    text: str
    metadata: dict
    similarity: float
    distance: float


def retrieve_top_k(
    query: str,
    embedder: EmbeddingManager,
    vector_store: ChromaVectorStore,
    top_k: int = 4,
) -> list[RetrievedChunk]:
    """Encode query and retrieve the Top-k most similar chunks from the vector store."""
    if not query or not query.strip():
        raise ValueError("La question ne peut pas être vide.")

    query_embedding = embedder.embed_query(query)
    hits = vector_store.query_vectors(query_embedding=query_embedding, top_k=top_k)

    return [
        RetrievedChunk(
            rank=hit["rank"],
            chunk_id=hit["chunk_id"],
            text=hit["text"],
            metadata=hit["metadata"],
            similarity=hit["similarity"],
            distance=hit["distance"],
        )
        for hit in hits
    ]
