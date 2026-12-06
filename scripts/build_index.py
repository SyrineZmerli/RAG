"""CLI script executing Steps 1-5 of the RAG pipeline and printing diagnostic artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import RAGPipeline


def main() -> None:
    pipeline = RAGPipeline()
    print("=== ÉTAPE 1-5 : INDEXATION DU CORPUS RAG ===")
    artifacts = pipeline.build_index(reset=True)

    print("\n--- [1] DOCUMENTS CHARGÉS ---")
    for doc in artifacts.corpus_files:
        print(
            f"- {doc['filename']} | Format: {doc['format']} | Taille: {doc['size_kb']} KB "
            f"| Pages: {doc['declared_pages']} | URL: {doc['source_url']}"
        )

    print("\n--- [2] DIAGNOSTIC EXTRACTION & PRÉTRAITEMENT ---")
    for summary in artifacts.parsing_summaries:
        print(
            f"- {summary['filename']} | Segments: {summary['segments_extracted']} "
            f"| Caractères bruts -> nettoyés: {summary['raw_chars']} -> {summary['cleaned_chars']} "
            f"| Coupures réparées: {summary['hyphen_breaks_fixed']} "
            f"| Ratio alphabétique: {summary['avg_alpha_ratio']} "
            f"| Extractible OK: {summary['extractable_ok']}"
        )

    if artifacts.parsed_segments:
        sample_seg = artifacts.parsed_segments[0]
        print(
            f"\nExtrait nettoyé ({sample_seg.filename}, {sample_seg.section}):\n"
            f"{sample_seg.cleaned_text[:500]}..."
        )

    print("\n--- [3] CHUNKING & MÉTADONNÉES ---")
    print(json.dumps(artifacts.chunking_stats, indent=2, ensure_ascii=False))
    print("\nExemples de chunks réels (2 premiers) :")
    for chunk in artifacts.chunks[:2]:
        print(f"\nMetadata: {json.dumps(chunk.metadata, ensure_ascii=False)}")
        print(f"Contenu: {chunk.text[:350]}...")

    print("\n--- [4 & 5] EMBEDDINGS & INDEXATION CHROMADB ---")
    print(f"Modèle d'embedding : {pipeline.config.embedding_model}")
    print(json.dumps(artifacts.index_stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
