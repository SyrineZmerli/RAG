"""Step 7 — Context Augmentation: Assemble grounded prompts from retrieved chunks."""

from __future__ import annotations

from .retriever import RetrievedChunk


RAG_SYSTEM_PROMPT = """Tu es un assistant documentaire intelligent spécialisé en Prompt Engineering et Retrieval-Augmented Generation (RAG).
Règles impératives :
1. Réponds UNIQUEMENT à partir des extraits fournis dans la section [CONTEXTE DOCUMENTAIRE].
2. N'utilise jamais de connaissances externes non présentes dans le contexte pour combler un manque.
3. Si le contexte ne contient pas les informations nécessaires pour répondre de façon fiable, réponds explicitement :
   "Information insuffisante dans le corpus documentaire pour répondre à cette question."
   et n'invente aucune source ni citation.
4. Cite systématiquement tes sources entre crochets après les affirmations importantes, sous la forme [Source: nom_du_fichier, p.X] (ou [Source: nom_du_fichier] si la page est N/A).
5. Réponds dans la langue de la question de l'utilisateur (français ou anglais), de manière claire, précise et structurée."""


RAG_PROMPT_TEMPLATE = """{history_block}[CONTEXTE DOCUMENTAIRE]
{context_block}

[QUESTION UTILISATEUR]
{question}

[CONSIGNE DE RÉPONSE]
Appuie-toi exclusivement sur les passages ci-dessus et cite précisément tes sources. Si le corpus ne permet pas de répondre, signale l'insuffisance d'information sans inventer de source."""


def format_context_blocks(retrieved_chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source, page, and similarity metadata."""
    if not retrieved_chunks:
        return "(Aucun passage pertinent récupéré.)"

    blocks: list[str] = []
    for chunk in retrieved_chunks:
        source = chunk.metadata.get("source", "inconnu")
        page = chunk.metadata.get("page", "N/A")
        section = chunk.metadata.get("section", "N/A")
        page_str = f"p.{page}" if page != "N/A" else "N/A"
        blocks.append(
            f"[{chunk.rank}] Source: {source} | Page: {page_str} | Section: {section} | Similarité: {chunk.similarity:.4f}\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def format_history_block(chat_history: list[dict] | None, max_turns: int = 3) -> str:
    """Format recent session Q&A turns for conversational continuity without overriding sources."""
    if not chat_history:
        return ""

    recent = chat_history[-(max_turns * 2) :]
    lines: list[str] = ["[HISTORIQUE RÉCENT DE LA SESSION]"]
    for msg in recent:
        role = "Utilisateur" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"- {role} : {content[:400]}")

    if len(lines) == 1:
        return ""
    return "\n".join(lines) + "\n\n"


def build_rag_prompt(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    chat_history: list[dict] | None = None,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) combining question, history, and Top-k context."""
    context_block = format_context_blocks(retrieved_chunks)
    history_block = format_history_block(chat_history)
    user_prompt = RAG_PROMPT_TEMPLATE.format(
        history_block=history_block,
        context_block=context_block,
        question=query.strip(),
    )
    return RAG_SYSTEM_PROMPT, user_prompt
