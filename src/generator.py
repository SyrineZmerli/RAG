"""Step 8 — Answer Generation: Generate grounded LLM responses, detect insufficient context, and format citations."""

from __future__ import annotations

from dataclasses import dataclass, field

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from .config import sanitize_api_key
from .prompt_builder import build_rag_prompt
from .retriever import RetrievedChunk


_INSUFFICIENT_MARKERS = (
    "information insuffisante",
    "informations insuffisantes",
    "ne permet pas de répondre",
    "ne contient pas",
    "absent du corpus",
    "insufficient information",
    "not enough information",
    "does not contain enough information",
    "cannot answer based on",
)


@dataclass
class GenerationResult:
    """Final answer payload returned by the RAG pipeline."""

    question: str
    answer: str
    insufficient_info: bool
    citations: list[dict] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    system_prompt: str = ""
    user_prompt: str = ""
    model: str = ""
    top_similarity: float = 0.0


def check_retrieval_sufficiency(
    retrieved_chunks: list[RetrievedChunk],
    threshold: float = 0.35,
) -> tuple[bool, float]:
    """Verify whether the highest retrieval similarity satisfies the grounding threshold."""
    if not retrieved_chunks:
        return False, 0.0
    best_sim = max(chunk.similarity for chunk in retrieved_chunks)
    return best_sim >= threshold, round(best_sim, 4)


def _response_indicates_insufficiency(answer_text: str) -> bool:
    lowered = answer_text.lower()
    return any(marker in lowered for marker in _INSUFFICIENT_MARKERS)


def call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_key: str,
    temperature: float = 0.1,
) -> str:
    """Invoke Google Gemini (Interactions API with generate_content fallback) at low temperature."""
    clean_key = sanitize_api_key(api_key)
    if not clean_key:
        raise RuntimeError(
            "Clé API Gemini manquante. Configurez GEMINI_API_KEY dans .env ou saisissez-la dans l'interface."
        )

    client = genai.Client(api_key=clean_key, vertexai=False)

    try:
        interaction = client.interactions.create(
            model=model,
            input=user_prompt,
            system_instruction=system_prompt,
            generation_config={"temperature": temperature},
            store=False,
        )
        text = getattr(interaction, "output_text", None) or ""
        if text.strip():
            return text.strip()
    except (AttributeError, TypeError):
        pass
    except genai_errors.APIError as exc:
        # On authentication failures, avoid masking the auth error unless generate_content handles it
        if getattr(exc, "code", None) in (401, 403):
            pass
        elif getattr(exc, "code", None) not in (400, 404):
            raise

    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        ),
    )
    return (response.text or "").strip()


def format_citations(
    retrieved_chunks: list[RetrievedChunk],
    insufficient_info: bool,
) -> list[dict]:
    """Deduplicate and order cited sources; return empty list when information is insufficient."""
    if insufficient_info or not retrieved_chunks:
        return []

    by_key: dict[tuple[str, str], dict] = {}
    for chunk in retrieved_chunks:
        source = str(chunk.metadata.get("source", "inconnu"))
        page = str(chunk.metadata.get("page", "N/A"))
        key = (source, page)
        if key not in by_key:
            by_key[key] = {
                "source": source,
                "title": str(chunk.metadata.get("title", source)),
                "page": page,
                "source_url": str(chunk.metadata.get("source_url", "")),
                "best_similarity": chunk.similarity,
                "chunk_ids": [chunk.chunk_id],
            }
        else:
            by_key[key]["best_similarity"] = max(
                by_key[key]["best_similarity"], chunk.similarity
            )
            by_key[key]["chunk_ids"].append(chunk.chunk_id)

    return sorted(by_key.values(), key=lambda item: item["best_similarity"], reverse=True)


def generate_answer(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    model: str,
    api_key: str,
    similarity_threshold: float = 0.35,
    chat_history: list[dict] | None = None,
) -> GenerationResult:
    """Build augmented prompt, verify retrieval sufficiency, call Gemini, and attach verified sources."""
    system_prompt, user_prompt = build_rag_prompt(
        query=query,
        retrieved_chunks=retrieved_chunks,
        chat_history=chat_history,
    )
    is_sufficient, best_sim = check_retrieval_sufficiency(
        retrieved_chunks=retrieved_chunks,
        threshold=similarity_threshold,
    )

    if not is_sufficient:
        refusal_msg = (
            "Information insuffisante dans le corpus documentaire pour répondre à cette question "
            f"(similarité maximale observée : {best_sim:.4f} < seuil {similarity_threshold:.2f}). "
            "Aucune source n'a été retenue."
        )
        return GenerationResult(
            question=query,
            answer=refusal_msg,
            insufficient_info=True,
            citations=[],
            retrieved_chunks=retrieved_chunks,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            top_similarity=best_sim,
        )

    answer_text = call_llm(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=model,
        api_key=api_key,
    )
    llm_refused = _response_indicates_insufficiency(answer_text)
    citations = format_citations(retrieved_chunks=retrieved_chunks, insufficient_info=llm_refused)

    return GenerationResult(
        question=query,
        answer=answer_text,
        insufficient_info=llm_refused,
        citations=citations,
        retrieved_chunks=retrieved_chunks,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=model,
        top_similarity=best_sim,
    )
