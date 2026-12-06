"""Step 3 — Chunking & Metadata: Split cleaned segments into overlapping chunks with provenance."""

from __future__ import annotations

from dataclasses import dataclass
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .parser import ParsedSegment


_HEADING_PATTERN = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)


@dataclass
class DocumentChunk:
    """Single text chunk ready for embedding and vector indexing."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int | float | bool]


def _detect_section_heading(chunk_text: str, fallback: str) -> str:
    """Extract the most prominent Markdown heading inside a chunk if available."""
    match = _HEADING_PATTERN.search(chunk_text)
    if match:
        return match.group(1).strip()[:120]
    return fallback


def chunk_documents(
    segments: list[ParsedSegment],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split parsed document segments into fixed-size character chunks with overlap and metadata."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[DocumentChunk] = []
    global_idx = 0

    for seg in segments:
        if not seg.cleaned_text.strip():
            continue

        pieces = splitter.split_text(seg.cleaned_text)
        page_label = f"p{seg.page}" if isinstance(seg.page, int) else "doc"

        for local_idx, piece in enumerate(pieces, start=1):
            piece_clean = piece.strip()
            if not piece_clean:
                continue

            chunk_id = f"{seg.filename}::{page_label}::c{global_idx:04d}"
            section = _detect_section_heading(piece_clean, seg.section)
            metadata: dict[str, str | int | float | bool] = {
                "chunk_id": chunk_id,
                "source": seg.filename,
                "title": seg.title,
                "source_url": seg.source_url,
                "format": seg.format,
                "page": seg.page if isinstance(seg.page, int) else "N/A",
                "section": section,
                "chunk_index": global_idx,
                "local_chunk_index": local_idx,
                "char_count": len(piece_clean),
            }
            chunks.append(DocumentChunk(chunk_id=chunk_id, text=piece_clean, metadata=metadata))
            global_idx += 1

    return chunks


def get_chunking_stats(
    chunks: list[DocumentChunk],
    chunk_size: int,
    chunk_overlap: int,
) -> dict:
    """Compute summary metrics for the generated chunk collection."""
    if not chunks:
        return {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "unit": "caractères",
            "total_chunks": 0,
            "avg_chars": 0,
            "min_chars": 0,
            "max_chars": 0,
            "chunks_per_document": {},
        }

    lengths = [len(c.text) for c in chunks]
    per_doc: dict[str, int] = {}
    for chunk in chunks:
        src = str(chunk.metadata["source"])
        per_doc[src] = per_doc.get(src, 0) + 1

    return {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "unit": "caractères",
        "total_chunks": len(chunks),
        "avg_chars": round(sum(lengths) / len(lengths), 1),
        "min_chars": min(lengths),
        "max_chars": max(lengths),
        "chunks_per_document": per_doc,
    }
