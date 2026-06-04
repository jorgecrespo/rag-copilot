"""Offline-style evaluation helpers for RAG quality."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import fmean

from portfolio_research_copilot.config import Settings
from portfolio_research_copilot.rag import RagAnswer, answer_question
from portfolio_research_copilot.reranker import rerank_documents, reranked_to_retrieved_chunks
from portfolio_research_copilot.vectorstore import retrieve_documents
from langsmith import traceable


@dataclass(frozen=True)
class EvaluationCase:
    """A single question used to compare pipeline variants."""

    label: str
    question: str
    expected_keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class VariantScore:
    """Scorecard for one pipeline variant."""

    label: str
    answer: RagAnswer
    keyword_hits: int
    keyword_total: int
    keyword_coverage: float
    citation_count: int
    has_citations: bool
    uses_fallback: bool
    total_score: float


@dataclass(frozen=True)
class EvaluationResult:
    """Comparison for a single evaluation case."""

    case: EvaluationCase
    baseline: VariantScore
    reranked: VariantScore
    winner: str
    score_delta: float


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate metrics for an evaluation run."""

    cases: int
    baseline_wins: int
    reranked_wins: int
    ties: int
    avg_baseline_score: float
    avg_reranked_score: float
    avg_delta: float


DEFAULT_EVALUATION_CASES = "\n".join(
    [
        "Resumen general del documento | resumen, tema, objetivo",
        "Puntos clave del contenido | puntos, clave, importante",
        "Conclusión o cierre | conclusión, final, resumen",
    ]
)


def parse_evaluation_cases(raw_text: str) -> list[EvaluationCase]:
    """Parse a simple line-based evaluation spec.

    Format per line:
    label | expected keyword 1, expected keyword 2
    """

    cases: list[EvaluationCase] = []
    for index, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if "|" in stripped:
            question_part, keywords_part = stripped.split("|", 1)
            question = question_part.strip()
            expected_keywords = tuple(
                keyword.strip()
                for keyword in keywords_part.split(",")
                if keyword.strip()
            )
        else:
            question = stripped
            expected_keywords = ()

        if not question:
            raise ValueError(f"La línea {index} no tiene pregunta.")

        cases.append(
            EvaluationCase(
                label=f"Caso {len(cases) + 1}",
                question=question,
                expected_keywords=expected_keywords,
            )
        )

    return cases


def _looks_like_fallback(answer_text: str) -> bool:
    lowered = answer_text.lower()
    return "no tengo suficiente evidencia" in lowered or "no pude generar" in lowered


def _score_answer(answer: RagAnswer, expected_keywords: tuple[str, ...], label: str) -> VariantScore:
    answer_text = answer.answer.lower()
    keywords = tuple(keyword.strip().lower() for keyword in expected_keywords if keyword.strip())
    keyword_hits = sum(1 for keyword in keywords if keyword in answer_text)
    keyword_total = len(keywords)
    keyword_coverage = (keyword_hits / keyword_total) if keyword_total else 0.0
    citation_count = len(answer.sources)
    has_citations = citation_count > 0
    uses_fallback = _looks_like_fallback(answer.answer)

    total_score = round(
        (0.60 * keyword_coverage)
        + (0.20 if has_citations else 0.0)
        + (0.15 if not uses_fallback else 0.0)
        + (0.05 * min(citation_count, 5) / 5),
        4,
    )

    return VariantScore(
        label=label,
        answer=answer,
        keyword_hits=keyword_hits,
        keyword_total=keyword_total,
        keyword_coverage=keyword_coverage,
        citation_count=citation_count,
        has_citations=has_citations,
        uses_fallback=uses_fallback,
        total_score=total_score,
    )


@traceable(
    name="evaluation.baseline_answer",
    run_type="chain",
    process_outputs=lambda answer: {
        "question": answer.question,
        "model": answer.model,
        "answer_excerpt": answer.answer[:250],
        "source_count": len(answer.sources),
    },
)
def _baseline_answer(
    question: str,
    *,
    settings: Settings,
    top_k: int,
) -> RagAnswer:
    retrieved_chunks, _ = retrieve_documents(
        question,
        pinecone_api_key=settings.pinecone_api_key,
        openai_api_key=settings.openai_api_key,
        index_name=settings.pinecone_index,
        namespace=settings.pinecone_namespace,
        embedding_model=settings.openai_embedding_model,
        top_k=top_k,
    )
    return answer_question(
        question,
        retrieved_chunks,
        openai_api_key=settings.openai_api_key,
        chat_model=settings.openai_chat_model,
    )


@traceable(
    name="evaluation.reranked_answer",
    run_type="chain",
    process_outputs=lambda answer: {
        "question": answer.question,
        "model": answer.model,
        "answer_excerpt": answer.answer[:250],
        "source_count": len(answer.sources),
    },
)
def _reranked_answer(
    question: str,
    *,
    settings: Settings,
    retrieval_top_k: int,
    rerank_top_n: int,
) -> RagAnswer:
    retrieved_chunks, _ = retrieve_documents(
        question,
        pinecone_api_key=settings.pinecone_api_key,
        openai_api_key=settings.openai_api_key,
        index_name=settings.pinecone_index,
        namespace=settings.pinecone_namespace,
        embedding_model=settings.openai_embedding_model,
        top_k=retrieval_top_k,
    )
    reranked_chunks, _ = rerank_documents(
        question,
        retrieved_chunks,
        model_name=settings.reranker_model,
        top_n=rerank_top_n,
    )
    final_chunks = reranked_to_retrieved_chunks(reranked_chunks)
    return answer_question(
        question,
        final_chunks,
        openai_api_key=settings.openai_api_key,
        chat_model=settings.openai_chat_model,
    )


@traceable(
    name="evaluation.run",
    run_type="chain",
    process_outputs=lambda result: {
        "summary": asdict(result[1]),
        "cases": len(result[0]),
    },
)
def run_evaluation(
    cases: list[EvaluationCase],
    *,
    settings: Settings,
    baseline_top_k: int = 5,
    retrieval_top_k: int = 10,
    rerank_top_n: int = 5,
) -> tuple[list[EvaluationResult], EvaluationSummary]:
    """Compare the baseline pipeline against the reranked pipeline."""

    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is required to run evaluation.")
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required to run evaluation.")
    if not cases:
        raise ValueError("No evaluation cases were provided.")

    results: list[EvaluationResult] = []
    baseline_scores: list[float] = []
    reranked_scores: list[float] = []
    baseline_wins = 0
    reranked_wins = 0
    ties = 0

    for case in cases:
        baseline_answer = _baseline_answer(case.question, settings=settings, top_k=baseline_top_k)
        reranked_answer = _reranked_answer(
            case.question,
            settings=settings,
            retrieval_top_k=retrieval_top_k,
            rerank_top_n=rerank_top_n,
        )

        baseline = _score_answer(baseline_answer, case.expected_keywords, label="baseline")
        reranked = _score_answer(reranked_answer, case.expected_keywords, label="reranked")
        delta = round(reranked.total_score - baseline.total_score, 4)

        if reranked.total_score > baseline.total_score:
            winner = "reranked"
            reranked_wins += 1
        elif baseline.total_score > reranked.total_score:
            winner = "baseline"
            baseline_wins += 1
        else:
            winner = "tie"
            ties += 1

        baseline_scores.append(baseline.total_score)
        reranked_scores.append(reranked.total_score)
        results.append(
            EvaluationResult(
                case=case,
                baseline=baseline,
                reranked=reranked,
                winner=winner,
                score_delta=delta,
            )
        )

    summary = EvaluationSummary(
        cases=len(results),
        baseline_wins=baseline_wins,
        reranked_wins=reranked_wins,
        ties=ties,
        avg_baseline_score=round(fmean(baseline_scores), 4),
        avg_reranked_score=round(fmean(reranked_scores), 4),
        avg_delta=round(fmean([result.score_delta for result in results]), 4),
    )
    return results, summary
