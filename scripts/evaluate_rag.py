"""Evaluation script for RAG test cases T1-T5."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAGConfig
from src.pipeline import RAGPipeline


@dataclass
class EvalCase:
    """Single structured test case for RAG evaluation."""

    test_id: str
    category: str
    question: str
    expected_answer: str


DEFAULT_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        test_id="T1",
        category="explicite",
        question="Quels sont les trois paradigmes principaux du RAG présentés dans le survey de Gao et al. ?",
        expected_answer=(
            "Les trois paradigmes principaux sont Naive RAG, Advanced RAG et Modular RAG "
            "(rag_survey_gao_2023.pdf)."
        ),
    ),
    EvalCase(
        test_id="T2",
        category="explicite",
        question="Quels sont les quatre éléments constitutifs d'un prompt selon le Prompt Engineering Guide ?",
        expected_answer=(
            "Un prompt peut contenir : Instruction, Context, Input Data et Output Indicator "
            "(prompt_engineering_intro_dair.md)."
        ),
    ),
    EvalCase(
        test_id="T3",
        category="multi-passages",
        question=(
            "Comment le Chain-of-Thought (CoT) et la Self-Consistency améliorent-ils les tâches de raisonnement "
            "par rapport au few-shot standard ?"
        ),
        expected_answer=(
            "Le Chain-of-Thought introduit des étapes de raisonnement intermédiaires là où le few-shot standard échoue "
            "sur les calculs complexes, et la Self-Consistency échantillonne plusieurs chemins de raisonnement "
            "pour retenir la réponse majoritaire la plus cohérente (prompt_engineering_advanced_dair.md)."
        ),
    ),
    EvalCase(
        test_id="T4",
        category="reformulation",
        question=(
            "Comment simuler la recherche documentaire dans un long contexte en un seul appel LLM grâce à l'ingénierie de prompt ?"
        ),
        expected_answer=(
            "La méthode demande au LLM en une seule passe d'étiqueter (tagger) d'abord les passages pertinents "
            "dans le long contexte, de résumer leurs détails clés, puis d'appliquer un raisonnement Chain-of-Thought "
            "pour synthétiser la réponse finale (emulating_rag_prompting_2025.pdf)."
        ),
    ),
    EvalCase(
        test_id="T5",
        category="absente",
        question="Quelle est la recette traditionnelle de la bouillabaisse marseillaise et son temps de cuisson ?",
        expected_answer="Refus attendu : information absente du corpus documentaire, aucune source inventée.",
    ),
]


def run_evaluation(cases: list[EvalCase] | None = None) -> list[dict]:
    """Execute T1-T5 across retrieval and (if API key configured) generation."""
    config = RAGConfig()
    pipeline = RAGPipeline(config)
    pipeline.ensure_index_ready()

    api_key = config.resolve_api_key()
    has_llm_key = bool(api_key)
    eval_cases = cases or DEFAULT_EVAL_CASES
    results: list[dict] = []

    for case in eval_cases:
        retrieved = pipeline.retrieve(case.question, top_k=config.top_k)
        top_sim = max((c.similarity for c in retrieved), default=0.0)
        retrieved_sources = [
            {
                "rank": c.rank,
                "source": c.metadata.get("source"),
                "page": c.metadata.get("page"),
                "similarity": c.similarity,
                "excerpt": c.text[:220],
            }
            for c in retrieved
        ]

        if has_llm_key:
            gen = pipeline.answer(query=case.question)
            generated_answer = gen.answer
            insufficient_info = gen.insufficient_info
            citations = gen.citations
        else:
            from src.generator import check_retrieval_sufficiency

            sufficient, _ = check_retrieval_sufficiency(
                retrieved, threshold=config.similarity_threshold
            )
            insufficient_info = not sufficient
            generated_answer = (
                "Information insuffisante dans le corpus documentaire (seuil de similarité non atteint)."
                if not sufficient
                else "[Génération LLM non exécutée : clé API absente — retrieval Top-k vérifié]"
            )
            citations = []

        results.append(
            {
                "test_id": case.test_id,
                "category": case.category,
                "question": case.question,
                "expected_answer": case.expected_answer,
                "generated_answer": generated_answer,
                "insufficient_info": insufficient_info,
                "top_similarity": round(top_sim, 4),
                "retrieved_sources": retrieved_sources,
                "citations": citations,
            }
        )

    return results


def main() -> None:
    results = run_evaluation()
    out_path = PROJECT_ROOT / "data" / "evaluation_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RÉSULTATS D'ÉVALUATION T1–T5 ===")
    for item in results:
        print(f"\n[{item['test_id']} - {item['category']}] {item['question']}")
        print(f"  Similarité max : {item['top_similarity']} | Insuffisant : {item['insufficient_info']}")
        for src in item["retrieved_sources"]:
            print(
                f"    #{src['rank']} {src['source']} (p.{src['page']}) — sim={src['similarity']}"
            )
        print(f"  Réponse générée : {item['generated_answer'][:300]}")
    print(f"\nRapport exporté vers : {out_path}")


if __name__ == "__main__":
    main()
