# Assistant Documentaire RAG

Mini-projet réalisé en monôme dans le cadre du module **Prompt Engineering & Agentic IA** (5ème Année Génie Informatique DS — Groupe 1, AU 2026/2027).

Application Python de question-réponse basée sur le **Retrieval-Augmented Generation (RAG)** permettant d'interroger un corpus documentaire sur le Prompt Engineering et le RAG, avec citations des sources, mode diagnostic par question (Top-k chunks) et détection de l'insuffisance d'information.

---

## Architecture du pipeline RAG (8 étapes)

| Étape | Rôle | Fichier source | Fonction / Classe |
|---|---|---|---|
| **1. Loading** | Chargement des documents du corpus et des URLs sources | `src/loader.py` | `load_corpus_manifest()`, `list_corpus_files()`, `load_corpus_documents()` |
| **2. Parsing & Preprocessing** | Extraction du texte (`PyMuPDF` pour PDF, UTF-8 pour Markdown) et nettoyage | `src/parser.py` | `extract_pdf_pages()`, `extract_text_document()`, `clean_text()`, `inspect_text_quality()`, `parse_corpus()` |
| **3. Chunking & Metadata** | Découpage en chunks avec chevauchement et métadonnées | `src/chunker.py` | `chunk_documents()`, `get_chunking_stats()` |
| **4. Embeddings** | Calcul local des embeddings (384 dimensions) | `src/embedder.py` | `EmbeddingManager.compute_embeddings()`, `EmbeddingManager.embed_query()` |
| **5. Indexing & Storage** | Stockage des vecteurs dans ChromaDB (index HNSW cosinus) | `src/vector_store.py` | `ChromaVectorStore.index_chunks()`, `ChromaVectorStore.get_index_stats()` |
| **6. Retrieval** | Vectorisation de la question et récupération des Top-k chunks | `src/retriever.py` | `retrieve_top_k()` |
| **7. Context Augmentation** | Construction du prompt avec le contexte récupéré | `src/prompt_builder.py` | `build_rag_prompt()`, `format_context_blocks()`, `RAG_PROMPT_TEMPLATE` |
| **8. Answer Generation** | Vérification de suffisance, appel à Google Gemini et citations | `src/generator.py` | `generate_answer()`, `check_retrieval_sufficiency()`, `call_llm()`, `format_citations()` |
| **Orchestration** | Coordination complète du pipeline | `src/pipeline.py` | `RAGPipeline.build_index()`, `RAGPipeline.answer()` |
| **Interface** | Application Streamlit (chat, historique, sources, mode diagnostic) | `app.py` | `main()`, `_process_question()` |

---

## Corpus documentaire

Le corpus (`data/corpus/`, décrit dans `data/corpus/sources.json`) regroupe **4 documents publics** (~40 pages au total) :
- `rag_survey_gao_2023.pdf` (21 pages, PDF extractible) — Survey RAG de Gao et al. (`arXiv:2312.10997`)
- `emulating_rag_prompting_2025.pdf` (11 pages, PDF extractible) — Park et al. (`arXiv:2502.12462`)
- `prompt_engineering_intro_dair.md` (~3 pages eq., Markdown) — DAIR.AI Prompt Engineering Guide (Introduction)
- `prompt_engineering_advanced_dair.md` (~5 pages eq., Markdown) — DAIR.AI Prompt Engineering Guide (Advanced Prompting)

---

## Choix techniques

- **Interface (`Streamlit`)** : chat interactif avec historique de session (`st.session_state`), affichage des citations et mode diagnostic par question.
- **Extraction PDF (`PyMuPDF`)** : extraction page par page en conservant le numéro de page pour les citations.
- **Chunking (`langchain-text-splitters`)** : `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=150`, en caractères).
- **Embeddings (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)** : modèle local (384 dimensions) gérant les questions en français sur des documents en anglais.
- **Vector Store (`ChromaDB`)** : stockage local persistant dans `data/chroma_db/` avec index **HNSW** et distance cosinus (`hnsw:space: cosine`).
- **LLM (`Google Gemini API`)** : modèle `gemini-3.5-flash-lite` via le SDK `google-genai` (température `0.1`).

---

## Installation et lancement en local

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Configurer la clé Gemini (ne jamais commiter .env)
copy .env.example .env
# Renseigner GEMINI_API_KEY dans .env

# 4. Construire l'index ChromaDB (étapes 1 à 5)
python scripts/build_index.py

# 5. Lancer l'application Streamlit
streamlit run app.py
```

---

## Déploiement Streamlit Cloud

- Dépôt : `SyrineZmerli/RAG` | Branche : `main` | Fichier principal : `app.py`
- Dans **Manage app -> Settings -> Secrets**, ajoutez :
  ```toml
  GEMINI_API_KEY = "votre_cle_api_gemini"
  ```

---

## Tests et évaluation

```bash
pytest -v
python scripts/evaluate_rag.py
```
