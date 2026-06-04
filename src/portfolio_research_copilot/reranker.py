"""Reranking helpers for improving retrieved context."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from sentence_transformers import CrossEncoder
from langsmith import traceable

from portfolio_research_copilot.vectorstore import RetrievedChunk


@dataclass(frozen=True)
class RerankedChunk:
    """A retrieved chunk with an additional rerank score."""

    chunk_id: str
    retrieval_score: float
    rerank_score: float
    text: str
    metadata: dict[str, object]


@dataclass(frozen=True)
class RerankSummary:
    """Summary for a reranking run."""

    query: str
    candidates_seen: int
    top_n: int
    model_name: str
    selected: int


@lru_cache(maxsize=2)
def _load_reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name, device="cpu")


def _as_float_list(values: object) -> list[float]:
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (int, float)):
        return [float(values)]
    return [float(value) for value in values]


@traceable(
    name="reranker.rerank_documents",
    run_type="tool",
    process_outputs=lambda result: {
        "reranked_chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "retrieval_score": chunk.retrieval_score,
                "rerank_score": chunk.rerank_score,
                "source_name": chunk.metadata.get("source_name", "documento"),
                "page_number": chunk.metadata.get("page_number", chunk.metadata.get("page", "-")),
            }
            for chunk in result[0][:5]
        ],
        "summary": {
            "query": result[1].query,
            "candidates_seen": result[1].candidates_seen,
            "top_n": result[1].top_n,
            "model_name": result[1].model_name,
            "selected": result[1].selected,
        },
    },
)
def rerank_documents(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    model_name: str,
    top_n: int = 5,
) -> tuple[list[RerankedChunk], RerankSummary]:
    """Rerank retrieved chunks using a cross-encoder model."""

    if not query.strip():
        raise ValueError("Query cannot be empty.")
    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")
    if not retrieved_chunks:
        return [], RerankSummary(
            query=query,
            candidates_seen=0,
            top_n=top_n,
            model_name=model_name,
            selected=0,
        )

    reranker = _load_reranker(model_name)
    pairs = [(query, chunk.text) for chunk in retrieved_chunks]
    raw_scores = reranker.predict(pairs)
    scores = _as_float_list(raw_scores)

    ranked = sorted(
        zip(retrieved_chunks, scores, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )

    selected = ranked[:top_n]
    reranked_chunks = [
        RerankedChunk(
            chunk_id=chunk.chunk_id,
            retrieval_score=chunk.score,
            rerank_score=score,
            text=chunk.text,
            metadata=dict(chunk.metadata),
        )
        for chunk, score in selected
    ]

    summary = RerankSummary(
        query=query,
        candidates_seen=len(retrieved_chunks),
        top_n=top_n,
        model_name=model_name,
        selected=len(reranked_chunks),
    )
    return reranked_chunks, summary


def reranked_to_retrieved_chunks(reranked_chunks: list[RerankedChunk]) -> list[RetrievedChunk]:
    """Convert reranked chunks into the retrieval shape used by generation."""

    return [
        RetrievedChunk(
            chunk_id=chunk.chunk_id,
            score=chunk.rerank_score,
            text=chunk.text,
            metadata={
                **chunk.metadata,
                "retrieval_score": chunk.retrieval_score,
                "rerank_score": chunk.rerank_score,
            },
        )
        for chunk in reranked_chunks
    ]
