"""Step 4 — Embeddings: Compute dense semantic vectors with Sentence-Transformers."""

from __future__ import annotations

from sentence_transformers import SentenceTransformer


class EmbeddingManager:
    """Manages local Sentence-Transformers model loading and batch vectorization."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the SentenceTransformer model on first use."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def get_embedding_dimension(self) -> int:
        """Return the output vector dimensionality of the active embedding model."""
        if hasattr(self.model, "get_embedding_dimension"):
            dim = self.model.get_embedding_dimension()
        else:
            dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            sample = self.compute_embeddings(["dimension probe"])
            return len(sample[0])
        return int(dim)

    def compute_embeddings(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> list[list[float]]:
        """Encode a list of texts into L2-normalized embedding vectors."""
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Compute the normalized embedding vector for a single user question."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query")
        return self.compute_embeddings([cleaned], batch_size=1, normalize=True)[0]
