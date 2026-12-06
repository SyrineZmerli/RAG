"""Centralized configuration for the RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def sanitize_api_key(raw_key: str | None) -> str:
    """Clean accidental whitespace, surrounding quotes, or env prefixes from a pasted API key."""
    if not raw_key:
        return ""
    cleaned = raw_key.strip()
    for prefix in ("GEMINI_API_KEY=", "GOOGLE_API_KEY=", "Bearer ", "bearer "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "'" and cleaned[-1] == "'")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


@dataclass
class RAGConfig:
    """Configuration values for corpus loading, chunking, indexing, retrieval, and generation."""

    corpus_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "corpus")
    chroma_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "chroma_db")
    collection_name: str = "rag_prompt_engineering"

    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    )

    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 150))
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 4))
    similarity_threshold: float = field(
        default_factory=lambda: _env_float("SIMILARITY_THRESHOLD", 0.35)
    )

    def get_active_model(self) -> str:
        """Return the active Gemini model identifier."""
        return self.gemini_model

    def resolve_api_key(self, explicit_key: str | None = None) -> str:
        """Resolve the Gemini API key from explicit input or environment variables."""
        cleaned_explicit = sanitize_api_key(explicit_key)
        if cleaned_explicit:
            return cleaned_explicit
        return sanitize_api_key(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
