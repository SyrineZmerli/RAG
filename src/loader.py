"""Step 1 — Loading: Discover and load documents from the documentary corpus."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "PDF",
    ".md": "Markdown",
    ".txt": "Text",
}


@dataclass
class RawDocument:
    """Represents a loaded raw corpus file prior to text extraction and preprocessing."""

    filename: str
    path: Path
    format: str
    size_bytes: int
    title: str
    source_url: str
    author: str
    declared_pages: int | str | None = None
    raw_text: str | None = None


def load_corpus_manifest(corpus_dir: Path) -> dict[str, dict]:
    """Load optional sources.json metadata mapping filenames to source URLs and titles."""
    manifest_path = corpus_dir / "sources.json"
    if not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "documents" in data:
        return {item["filename"]: item for item in data["documents"] if "filename" in item}
    if isinstance(data, list):
        return {item["filename"]: item for item in data if "filename" in item}
    return data if isinstance(data, dict) else {}


def list_corpus_files(corpus_dir: Path) -> list[dict]:
    """Return structured metadata for all supported corpus files in corpus_dir."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    manifest = load_corpus_manifest(corpus_dir)
    entries: list[dict] = []

    for path in sorted(corpus_dir.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        meta = manifest.get(path.name, {})
        entries.append(
            {
                "filename": path.name,
                "format": SUPPORTED_EXTENSIONS[ext],
                "size_kb": round(path.stat().st_size / 1024, 1),
                "size_bytes": path.stat().st_size,
                "title": meta.get("title", path.stem.replace("_", " ").title()),
                "author": meta.get("author", "N/A"),
                "declared_pages": meta.get("pages", "N/A"),
                "source_url": meta.get("source_url", "Local file"),
                "path": str(path),
            }
        )

    return entries


def load_corpus_documents(corpus_dir: Path) -> list[RawDocument]:
    """Load all supported corpus documents from disk while preserving source provenance."""
    files = list_corpus_files(corpus_dir)
    if not files:
        raise ValueError(f"No supported documents (.pdf, .md, .txt) found in {corpus_dir}")

    documents: list[RawDocument] = []
    for info in files:
        file_path = Path(info["path"])
        raw_text: str | None = None
        if info["format"] in {"Markdown", "Text"}:
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")

        documents.append(
            RawDocument(
                filename=info["filename"],
                path=file_path,
                format=info["format"],
                size_bytes=info["size_bytes"],
                title=info["title"],
                source_url=info["source_url"],
                author=info["author"],
                declared_pages=info["declared_pages"],
                raw_text=raw_text,
            )
        )

    return documents
