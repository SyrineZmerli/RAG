"""Automated unit and integration tests for the 8-step RAG pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunker import chunk_documents, get_chunking_stats
from src.config import RAGConfig, sanitize_api_key
from src.embedder import EmbeddingManager
from src.generator import check_retrieval_sufficiency, format_citations, generate_answer
from src.loader import RawDocument, list_corpus_files, load_corpus_documents
from src.parser import ParsedSegment, clean_text, inspect_text_quality, parse_corpus
from src.prompt_builder import build_rag_prompt
from src.retriever import RetrievedChunk, retrieve_top_k
from src.vector_store import ChromaVectorStore


def test_clean_text_fixes_hyphenation_and_whitespace() -> None:
    raw = "Retriev-\ning\x00  genera-\ntion   with\t\tﬁne-grained\n\n\n\nchunks."
    cleaned = clean_text(raw, is_markdown=False)
    assert "Retrieving" in cleaned
    assert "generation" in cleaned
    assert "fine-grained" in cleaned
    assert "\x00" not in cleaned
    assert "\n\n\n" not in cleaned
    quality = inspect_text_quality(raw, cleaned)
    assert quality["control_chars_found"] >= 1
    assert quality["hyphen_breaks_fixed"] >= 2
    assert quality["is_extractable"] is True


def test_clean_text_strips_markdown_navigation_and_comments() -> None:
    raw = "<!-- hidden -->\n# Title\n\n![img](../img/x.png)\n\nUseful content.\n\n[Next Section](./next.md)\n---"
    cleaned = clean_text(raw, is_markdown=True)
    assert "hidden" not in cleaned
    assert "img" not in cleaned
    assert "Next Section" not in cleaned
    assert "Useful content." in cleaned


def test_corpus_loads_and_parses_within_project_constraints() -> None:
    config = RAGConfig()
    files = list_corpus_files(config.corpus_dir)
    assert 3 <= len(files) <= 5
    assert any(f["format"] == "PDF" for f in files)

    raw_docs = load_corpus_documents(config.corpus_dir)
    segments, summaries = parse_corpus(raw_docs)
    assert len(segments) >= 15
    assert all(item["extractable_ok"] for item in summaries)


def test_chunking_preserves_metadata() -> None:
    seg = ParsedSegment(
        filename="sample.pdf",
        title="Sample Document",
        source_url="https://example.org/sample.pdf",
        format="PDF",
        page=3,
        section="Page 3",
        raw_text="Sentence one. " * 120,
        cleaned_text="Sentence one. " * 120,
        quality={"is_extractable": True},
    )
    chunks = chunk_documents([seg], chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    for ch in chunks:
        assert ch.metadata["source"] == "sample.pdf"
        assert ch.metadata["page"] == 3
        assert ch.metadata["source_url"] == "https://example.org/sample.pdf"
        assert len(ch.text) <= 300

    stats = get_chunking_stats(chunks, chunk_size=300, chunk_overlap=50)
    assert stats["total_chunks"] == len(chunks)
    assert stats["unit"] == "caractères"


def test_vector_store_indexing_retrieval_and_refusal(tmp_path: Path) -> None:
    seg1 = ParsedSegment(
        filename="doc_a.md",
        title="Prompt Engineering Guide",
        source_url="https://example.org/a",
        format="Markdown",
        page="N/A",
        section="Chain of Thought",
        raw_text="Chain-of-Thought prompting improves arithmetic reasoning by generating intermediate steps.",
        cleaned_text="Chain-of-Thought prompting improves arithmetic reasoning by generating intermediate steps.",
        quality={"is_extractable": True},
    )
    seg2 = ParsedSegment(
        filename="doc_b.pdf",
        title="RAG Survey",
        source_url="https://example.org/b",
        format="PDF",
        page=5,
        section="Page 5",
        raw_text="Retrieval-Augmented Generation retrieves relevant documents from an external vector database before generation.",
        cleaned_text="Retrieval-Augmented Generation retrieves relevant documents from an external vector database before generation.",
        quality={"is_extractable": True},
    )
    chunks = chunk_documents([seg1, seg2], chunk_size=500, chunk_overlap=50)
    embedder = EmbeddingManager("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vectors = embedder.compute_embeddings([c.text for c in chunks])

    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_col")
    stats = store.index_chunks(chunks, vectors, reset=True)
    assert stats["vector_count"] == len(chunks)
    assert stats["embedding_dimension"] == 384

    hits = retrieve_top_k("What does Chain-of-Thought prompting improve?", embedder, store, top_k=2)
    assert len(hits) == 2
    assert hits[0].metadata["source"] == "doc_a.md"

    sys_prompt, user_prompt = build_rag_prompt("What is CoT?", hits)
    assert "[CONTEXTE DOCUMENTAIRE]" in user_prompt
    assert "doc_a.md" in user_prompt
    assert "UNIQUEMENT" in sys_prompt

    # Out-of-corpus refusal when similarity threshold is not met (no LLM call, no invented sources)
    low_hits = [
        RetrievedChunk(
            rank=1,
            chunk_id="c1",
            text="irrelevant",
            metadata={"source": "doc_a.md", "page": "N/A"},
            similarity=0.10,
            distance=0.90,
        )
    ]
    sufficient, best = check_retrieval_sufficiency(low_hits, threshold=0.35)
    assert sufficient is False
    assert best == 0.10
    assert format_citations(low_hits, insufficient_info=True) == []

    refusal_result = generate_answer(
        query="What is the recipe for chocolate cake?",
        retrieved_chunks=low_hits,
        model="gemini-3.5-flash-lite",
        api_key="",
        similarity_threshold=0.35,
    )
    assert refusal_result.insufficient_info is True
    assert refusal_result.citations == []
    assert "Information insuffisante" in refusal_result.answer


def test_sanitize_api_key_strips_quotes_and_prefixes() -> None:
    assert sanitize_api_key('  "AIzaSyTestKey123"  ') == "AIzaSyTestKey123"
    assert sanitize_api_key("GEMINI_API_KEY='AQ.AbCdEf123'") == "AQ.AbCdEf123"
    assert sanitize_api_key("Bearer AQ.TokenXYZ") == "AQ.TokenXYZ"
