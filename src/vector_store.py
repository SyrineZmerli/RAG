"""Step 5 — Indexing & Storage: Persist and query chunk vectors using ChromaDB."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import sys

if sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        import pysqlite3

        sys.modules["sqlite3"] = pysqlite3
    except ImportError:
        pass

import chromadb

from .chunker import DocumentChunk


class ChromaVectorStore:
    """Persistent ChromaDB wrapper configured with an HNSW cosine similarity index."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset_collection(self) -> None:
        """Delete and recreate the ChromaDB collection cleanly."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()

    def index_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        reset: bool = True,
        batch_size: int = 100,
    ) -> dict:
        """Store chunk texts, embeddings, and metadata in ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})"
            )

        if reset:
            self.reset_collection()

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vecs = embeddings[start : start + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                documents=[c.text for c in batch_chunks],
                embeddings=batch_vecs,
                metadatas=[c.metadata for c in batch_chunks],
            )

        return self.get_index_stats(
            embedding_dimension=len(embeddings[0]) if embeddings else None
        )

    def query_vectors(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        """Retrieve Top-k nearest chunks by cosine similarity."""
        total = self._collection.count()
        if total == 0:
            return []

        n_results = max(1, min(top_k, total))
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[dict] = []
        for idx, (chunk_id, doc, meta, dist) in enumerate(
            zip(ids, docs, metas, distances), start=1
        ):
            cosine_dist = float(dist)
            similarity = round(max(-1.0, min(1.0, 1.0 - cosine_dist)), 4)
            results.append(
                {
                    "rank": idx,
                    "chunk_id": chunk_id,
                    "text": doc,
                    "metadata": meta or {},
                    "distance": round(cosine_dist, 4),
                    "similarity": similarity,
                }
            )
        return results

    def get_sample_chunks(self, limit: int = 10) -> list[dict]:
        """Return stored chunks and metadata for diagnostic inspection."""
        total = self._collection.count()
        if total == 0:
            return []
        raw = self._collection.get(
            limit=min(limit, total),
            include=["documents", "metadatas"],
        )
        samples: list[dict] = []
        for chunk_id, doc, meta in zip(
            raw.get("ids", []), raw.get("documents", []), raw.get("metadatas", [])
        ):
            samples.append({"chunk_id": chunk_id, "text": doc, "metadata": meta or {}})
        return samples

    def get_index_stats(self, embedding_dimension: int | None = None) -> dict:
        """Return vector count, index configuration, and storage location."""
        count = self._collection.count()
        dim = embedding_dimension
        if dim is None and count > 0:
            peek = self._collection.peek(limit=1)
            embs = peek.get("embeddings")
            if embs is not None and len(embs) > 0:
                dim = len(embs[0])

        return {
            "vector_store": "ChromaDB",
            "collection_name": self.collection_name,
            "index_type": "HNSW (cosine)",
            "vector_count": count,
            "embedding_dimension": dim,
            "persist_directory": str(self.persist_dir),
        }
