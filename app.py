"""Streamlit interface for the Prompt Engineering & RAG Intelligent Document Assistant."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import RAGConfig
from src.pipeline import BuildArtifacts, RAGPipeline


st.set_page_config(
    page_title="Assistant Documentaire RAG",
    layout="wide",
)


@st.cache_resource(show_spinner="Initialisation du pipeline RAG et chargement du modèle d'embedding...")
def get_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline(RAGConfig())
    pipeline.ensure_index_ready()
    return pipeline


def _init_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""


def _render_sources(citations: list[dict]) -> None:
    if not citations:
        return
    st.markdown("**Sources utilisées :**")
    for cit in citations:
        page_label = f"Page {cit['page']}" if cit["page"] != "N/A" else "Document Markdown"
        url_part = f" — [Lien source]({cit['source_url']})" if cit.get("source_url") else ""
        st.markdown(
            f"- `{cit['source']}` ({page_label}) | Similarité max : `{cit['best_similarity']:.4f}`{url_part}"
        )


def _render_diagnostic_chunks(retrieved_chunks: list, user_prompt: str = "") -> None:
    if not retrieved_chunks:
        st.info("Aucun chunk récupéré.")
        return

    rows = []
    for ch in retrieved_chunks:
        rows.append(
            {
                "Rang": ch.rank,
                "Chunk ID": ch.chunk_id,
                "Source": ch.metadata.get("source", ""),
                "Page": ch.metadata.get("page", "N/A"),
                "Section": ch.metadata.get("section", ""),
                "Similarité": round(ch.similarity, 4),
                "Distance cosinus": round(ch.distance, 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    for ch in retrieved_chunks:
        page_str = f"p.{ch.metadata.get('page')}" if ch.metadata.get("page") != "N/A" else "N/A"
        st.markdown(
            f"**[#{ch.rank}] `{ch.chunk_id}`** — `{ch.metadata.get('source')}` ({page_str}) "
            f"| Similarité : `{ch.similarity:.4f}`"
        )
        st.code(ch.text, language="text")

    if user_prompt:
        st.markdown("**Prompt augmenté envoyé au LLM (Étape 7) :**")
        st.code(user_prompt, language="text")


def _process_question(
    question: str,
    pipeline: RAGPipeline,
    model_name: str,
    api_key: str,
    top_k: int,
    threshold: float,
) -> dict:
    history_payload = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.chat_history
    ]

    try:
        result = pipeline.answer(
            query=question,
            top_k=top_k,
            similarity_threshold=threshold,
            model=model_name,
            api_key=api_key,
            chat_history=history_payload,
        )
        return {
            "role": "assistant",
            "content": result.answer,
            "insufficient_info": result.insufficient_info,
            "citations": result.citations,
            "retrieved_chunks": result.retrieved_chunks,
            "user_prompt": result.user_prompt,
            "top_similarity": result.top_similarity,
            "retrieval_only": False,
        }
    except Exception as exc:
        # Clé API absente ou erreur API Gemini : on exécute tout de même les étapes 6 et 7 (Retrieval + Prompt)
        retrieved = pipeline.retrieve(query=question, top_k=top_k)
        from src.prompt_builder import build_rag_prompt

        _, user_prompt = build_rag_prompt(
            query=question,
            retrieved_chunks=retrieved,
            chat_history=history_payload,
        )
        err_text = str(exc)
        extra_hint = ""
        if "401" in err_text or "UNAUTHENTICATED" in err_text or "API key not valid" in err_text:
            extra_hint = (
                "\n\n**Pistes pour l'erreur 401 :**\n"
                "- Vérifiez que la clé provient bien de Google AI Studio (`https://aistudio.google.com/apikey`), sans espaces ni guillemets.\n"
                "- Dans Google Cloud Console (*Credentials*), si la clé est restreinte, sélectionnez **Generative Language API** (et non *Gemini API*) ou laissez sans restriction."
            )
        return {
            "role": "assistant",
            "content": (
                f"Erreur lors de l'appel Gemini : {err_text}{extra_hint}\n\n"
                f"Le retrieval (Top-{top_k}) a tout de même été exécuté ci-dessous."
            ),
            "insufficient_info": False,
            "citations": [],
            "retrieved_chunks": retrieved,
            "user_prompt": user_prompt,
            "top_similarity": max((c.similarity for c in retrieved), default=0.0),
            "retrieval_only": True,
        }


def main() -> None:
    _init_session_state()
    pipeline = get_pipeline()
    config = pipeline.config
    idx_stats = pipeline.vector_store.get_index_stats(
        embedding_dimension=pipeline.embedder.get_embedding_dimension()
    )

    st.title("Assistant Documentaire RAG")
    st.caption(
        "Corpus : Prompt Engineering & RAG | "
        "Pipeline en 8 étapes (PyMuPDF | LangChain Text Splitters | Sentence-Transformers | ChromaDB | Google Gemini)"
    )

    with st.sidebar:
        st.header("Configuration")
        st.write("**Fournisseur LLM :** Google Gemini")
        model_name = st.text_input("Modèle Gemini", value=config.gemini_model)

        env_key_present = bool(config.resolve_api_key())
        api_key = st.text_input(
            "Clé API Gemini",
            type="password",
            help="Renseignez votre clé ou configurez GEMINI_API_KEY dans .env. Elle n'est jamais enregistrée dans le code.",
        )
        if env_key_present:
            st.success("Clé GEMINI détectée dans l'environnement (.env).")
        elif not api_key:
            st.warning(
                "Aucune clé Gemini détectée. Saisissez-la ci-dessus ou dans `.env` pour activer la génération."
            )

        st.divider()
        st.subheader("Paramètres Retrieval")
        top_k = st.slider("Top-k chunks", min_value=1, max_value=8, value=config.top_k)
        threshold = st.slider(
            "Seuil minimal de similarité",
            min_value=0.0,
            max_value=0.6,
            value=float(config.similarity_threshold),
            step=0.05,
        )
        show_diagnostic = st.checkbox(
            "Afficher les chunks récupérés (mode diagnostic)",
            value=True,
        )

        st.divider()
        st.subheader("État du Vector Store")
        st.write(f"**Base :** `{idx_stats['vector_store']}` ({idx_stats['index_type']})")
        st.write(f"**Vecteurs indexés :** `{idx_stats['vector_count']}`")
        st.write(f"**Dimension :** `{idx_stats['embedding_dimension']}`")
        st.write(f"**Modèle :** `{config.embedding_model}`")

        if st.button("Réindexer le corpus", use_container_width=True):
            with st.spinner("Réindexation complète en cours..."):
                artifacts: BuildArtifacts = pipeline.build_index(reset=True)
            st.success(f"Index reconstruit : {artifacts.index_stats['vector_count']} vecteurs.")
            st.rerun()

        if st.button("Effacer l'historique", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("**Questions rapides de démonstration (tests T1–T5) :**")
    sample_questions = {
        "T1 (Explicite)": "Quels sont les trois paradigmes principaux du RAG présentés dans le survey de Gao et al. ?",
        "T2 (Explicite)": "Quels sont les quatre éléments constitutifs d'un prompt selon le Prompt Engineering Guide ?",
        "T3 (Multi-passages)": "Comment le Chain-of-Thought (CoT) et la Self-Consistency améliorent-ils les tâches de raisonnement par rapport au few-shot standard ?",
        "T4 (Reformulation)": "Comment simuler la recherche documentaire dans un long contexte en un seul appel LLM grâce à l'ingénierie de prompt ?",
        "T5 (Hors corpus)": "Quelle est la recette traditionnelle de la bouillabaisse marseillaise et son temps de cuisson ?",
    }
    cols = st.columns(len(sample_questions))
    for col, (label, q_text) in zip(cols, sample_questions.items()):
        if col.button(label, use_container_width=True, help=q_text):
            st.session_state.pending_question = q_text

    total_msgs = len(st.session_state.chat_history)
    for idx, message in enumerate(st.session_state.chat_history):
        is_latest_assistant = idx == total_msgs - 1 and message["role"] == "assistant"
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and message.get("insufficient_info"):
                st.warning("Information insuffisante détectée dans le corpus.")
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(message.get("citations", []))
                if show_diagnostic:
                    with st.expander(
                        f"Mode Diagnostic — Top-{len(message.get('retrieved_chunks', []))} chunks récupérés "
                        f"(similarité max : {message.get('top_similarity', 0.0):.4f})",
                        expanded=is_latest_assistant,
                    ):
                        _render_diagnostic_chunks(
                            message.get("retrieved_chunks", []),
                            message.get("user_prompt", ""),
                        )

    typed_question = st.chat_input("Posez votre question sur le corpus Prompt Engineering & RAG...")
    active_question = typed_question or st.session_state.pending_question
    if st.session_state.pending_question:
        st.session_state.pending_question = ""

    if active_question:
        st.session_state.chat_history.append({"role": "user", "content": active_question})
        with st.spinner("Recherche vectorielle (Top-k) et génération de la réponse..."):
            assistant_msg = _process_question(
                question=active_question,
                pipeline=pipeline,
                model_name=model_name,
                api_key=api_key,
                top_k=top_k,
                threshold=threshold,
            )
        st.session_state.chat_history.append(assistant_msg)
        st.rerun()


if __name__ == "__main__":
    main()
