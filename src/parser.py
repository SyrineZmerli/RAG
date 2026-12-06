"""Step 2 — Parsing & Preprocessing: Extract text from PDF/Markdown and normalize formatting."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

import pymupdf  # PyMuPDF

from .loader import RawDocument


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-zÀ-ÿ])-\n([a-zà-ÿ])")
_MDX_IMPORT_RE = re.compile(r"^import\s+.*?from\s+['\"].*?['\"];?\s*$", re.MULTILINE)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_NAV_LINK_RE = re.compile(r"^\[(?:Previous|Next)\s+Section[^\]]*\]\([^)]+\)\s*$", re.MULTILINE)
_HRULE_RE = re.compile(r"^\s*---+\s*$", re.MULTILINE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MD_SECTION_SPLIT_RE = re.compile(r"(?=^##\s+)", re.MULTILINE)


@dataclass
class ParsedSegment:
    """Extracted and preprocessed text unit (one PDF page or one Markdown section)."""

    filename: str
    title: str
    source_url: str
    format: str
    page: int | str
    section: str
    raw_text: str
    cleaned_text: str
    quality: dict


def extract_pdf_pages(raw_doc: RawDocument) -> list[dict]:
    """Extract raw text page-by-page from a PDF using PyMuPDF."""
    pages: list[dict] = []
    with pymupdf.open(raw_doc.path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text") or ""
            pages.append(
                {
                    "page": page_num,
                    "section": f"Page {page_num}",
                    "raw_text": text,
                }
            )
    return pages


def extract_text_document(raw_doc: RawDocument) -> list[dict]:
    """Split a Markdown or plain-text document into logical sections while keeping provenance."""
    content = raw_doc.raw_text
    if content is None:
        content = raw_doc.path.read_text(encoding="utf-8", errors="replace")

    if raw_doc.format == "Markdown":
        parts = [p for p in _MD_SECTION_SPLIT_RE.split(content) if p.strip()]
        if len(parts) > 1:
            sections: list[dict] = []
            for idx, part in enumerate(parts, start=1):
                first_line = part.lstrip().splitlines()[0].strip()
                heading = first_line.lstrip("#").strip() if first_line.startswith("#") else f"Section {idx}"
                sections.append(
                    {
                        "page": "N/A",
                        "section": heading[:120],
                        "raw_text": part,
                    }
                )
            return sections

    return [{"page": "N/A", "section": raw_doc.title, "raw_text": content}]


def clean_text(text: str, is_markdown: bool = False) -> str:
    """Normalize Unicode, fix PDF hyphenation, remove control characters, and clean whitespace."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = _HYPHEN_BREAK_RE.sub(r"\1\2", normalized)

    if is_markdown:
        normalized = _MDX_IMPORT_RE.sub("", normalized)
        normalized = _HTML_COMMENT_RE.sub("", normalized)
        normalized = _MD_IMAGE_RE.sub("", normalized)
        normalized = _NAV_LINK_RE.sub("", normalized)
        normalized = _HRULE_RE.sub("", normalized)

    normalized = _TRAILING_SPACE_RE.sub("\n", normalized)
    normalized = _MULTI_SPACE_RE.sub(" ", normalized)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def inspect_text_quality(raw_text: str, cleaned_text: str) -> dict:
    """Measure extraction cleanliness (alphabetic ratio, control chars, hyphen breaks fixed)."""
    raw_len = len(raw_text)
    clean_len = len(cleaned_text)
    control_chars = len(_CONTROL_CHARS_RE.findall(raw_text))
    hyphen_breaks = len(_HYPHEN_BREAK_RE.findall(raw_text))

    non_ws = [ch for ch in cleaned_text if not ch.isspace()]
    alpha_count = sum(1 for ch in non_ws if ch.isalpha())
    alpha_ratio = round(alpha_count / len(non_ws), 3) if non_ws else 0.0

    return {
        "raw_chars": raw_len,
        "cleaned_chars": clean_len,
        "chars_removed": max(0, raw_len - clean_len),
        "control_chars_found": control_chars,
        "hyphen_breaks_fixed": hyphen_breaks,
        "alpha_ratio": alpha_ratio,
        "is_extractable": clean_len > 20 and alpha_ratio >= 0.40,
    }


def parse_document(raw_doc: RawDocument) -> list[ParsedSegment]:
    """Extract and clean all pages or sections from a loaded RawDocument."""
    is_markdown = raw_doc.format == "Markdown"
    raw_segments = (
        extract_pdf_pages(raw_doc)
        if raw_doc.format == "PDF"
        else extract_text_document(raw_doc)
    )

    parsed: list[ParsedSegment] = []
    for seg in raw_segments:
        raw_txt = seg["raw_text"]
        cleaned = clean_text(raw_txt, is_markdown=is_markdown)
        if not cleaned:
            continue
        quality = inspect_text_quality(raw_txt, cleaned)
        parsed.append(
            ParsedSegment(
                filename=raw_doc.filename,
                title=raw_doc.title,
                source_url=raw_doc.source_url,
                format=raw_doc.format,
                page=seg["page"],
                section=seg["section"],
                raw_text=raw_txt,
                cleaned_text=cleaned,
                quality=quality,
            )
        )
    return parsed


def parse_corpus(raw_docs: list[RawDocument]) -> tuple[list[ParsedSegment], list[dict]]:
    """Parse an entire list of RawDocuments and aggregate per-document extraction diagnostics."""
    all_segments: list[ParsedSegment] = []
    doc_summaries: list[dict] = []

    for doc in raw_docs:
        segments = parse_document(doc)
        all_segments.extend(segments)

        raw_total = sum(s.quality["raw_chars"] for s in segments)
        clean_total = sum(s.quality["cleaned_chars"] for s in segments)
        hyphens_total = sum(s.quality["hyphen_breaks_fixed"] for s in segments)
        controls_total = sum(s.quality["control_chars_found"] for s in segments)
        avg_alpha = (
            round(sum(s.quality["alpha_ratio"] for s in segments) / len(segments), 3)
            if segments
            else 0.0
        )

        doc_summaries.append(
            {
                "filename": doc.filename,
                "format": doc.format,
                "segments_extracted": len(segments),
                "raw_chars": raw_total,
                "cleaned_chars": clean_total,
                "chars_removed": max(0, raw_total - clean_total),
                "hyphen_breaks_fixed": hyphens_total,
                "control_chars_found": controls_total,
                "avg_alpha_ratio": avg_alpha,
                "extractable_ok": all(s.quality["is_extractable"] for s in segments) and bool(segments),
            }
        )

    return all_segments, doc_summaries
