"""High-level orchestrator combining all 8 mandatory RAG pipeline steps."""

from __future__ import annotations

from dataclasses import dataclass
import gc

from .chunker import DocumentChunk, chunk_documents, get_chunking_stats
from .config import RAGConfig
from .embedder import EmbeddingManager
from .generator import GenerationResult, generate_answer
from .loader import RawDocument, list_corpus_files, load_corpus_documents
from .parser import ParsedSegment, parse_corpus
from .retriever import RetrievedChunk, retrieve_top_k
from .vector_store import ChromaVectorStore


@dataclass
class BuildArtifacts:
    """Intermediate diagnostics produced during corpus ingestion and indexing."""

    corpus_files: list[dict]
    raw_documents: list[RawDocument]
    parsed_segments: list[ParsedSegment]
    parsing_summaries: list[dict]
    chunks: list[DocumentChunk]
    chunking_stats: dict
    index_stats: dict


class RAGPipeline:
    """End-to-end 8-step RAG pipeline (Loading -> Parsing -> Chunking -> Embeddings -> Storage -> Retrieval -> Prompt -> Generation)."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.embedder = EmbeddingManager(self.config.embedding_model)
        self.vector_store = ChromaVectorStore(
            persist_dir=self.config.chroma_dir,
            collection_name=self.config.collection_name,
        )

    def inspect_corpus_and_chunks(self) -> tuple[list[dict], list[ParsedSegment], list[dict], list[DocumentChunk], dict]:
        """Run Steps 1-3 without mutating the vector store (useful for diagnostic inspection)."""
        corpus_files = list_corpus_files(self.config.corpus_dir)
        raw_docs = load_corpus_documents(self.config.corpus_dir)
        segments, parsing_summaries = parse_corpus(raw_docs)
        chunks = chunk_documents(
            segments=segments,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        chunk_stats = get_chunking_stats(
            chunks=chunks,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        return corpus_files, segments, parsing_summaries, chunks, chunk_stats

    def build_index(self, reset: bool = True) -> BuildArtifacts:
        """Execute Steps 1-5: load, parse/preprocess, chunk, embed, and store in ChromaDB."""
        corpus_files = list_corpus_files(self.config.corpus_dir)
        raw_docs = load_corpus_documents(self.config.corpus_dir)
        segments, parsing_summaries = parse_corpus(raw_docs)
        chunks = chunk_documents(
            segments=segments,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        chunk_stats = get_chunking_stats(
            chunks=chunks,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        embeddings = self.embedder.compute_embeddings([chunk.text for chunk in chunks])
        index_stats = self.vector_store.index_chunks(
            chunks=chunks,
            embeddings=embeddings,
            reset=reset,
        )
        gc.collect()
        return BuildArtifacts(
            corpus_files=corpus_files,
            raw_documents=raw_docs,
            parsed_segments=segments,
            parsing_summaries=parsing_summaries,
            chunks=chunks,
            chunking_stats=chunk_stats,
            index_stats=index_stats,
        )

    def ensure_index_ready(self) -> dict:
        """Build the ChromaDB index if it is empty; otherwise return existing stats."""
        stats = self.vector_store.get_index_stats()
        if stats["vector_count"] == 0:
            artifacts = self.build_index(reset=True)
            return artifacts.index_stats
        if stats["embedding_dimension"] is None:
            stats["embedding_dimension"] = self.embedder.get_embedding_dimension()
        return stats

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Execute Step 6: vectorize query and return Top-k relevant chunks."""
        k = top_k if top_k is not None else self.config.top_k
        return retrieve_top_k(
            query=query,
            embedder=self.embedder,
            vector_store=self.vector_store,
            top_k=k,
        )

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        model: str | None = None,
        api_key: str | None = None,
        chat_history: list[dict] | None = None,
    ) -> GenerationResult:
        """Execute Steps 6-8: retrieve Top-k context, build prompt, and generate grounded answer."""
        self.ensure_index_ready()
        retrieved = self.retrieve(query=query, top_k=top_k)

        active_model = model or self.config.gemini_model
        resolved_key = self.config.resolve_api_key(api_key)

        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.config.similarity_threshold
        )

        return generate_answer(
            query=query,
            retrieved_chunks=retrieved,
            model=active_model,
            api_key=resolved_key,
            similarity_threshold=threshold,
            chat_history=chat_history,
        )
