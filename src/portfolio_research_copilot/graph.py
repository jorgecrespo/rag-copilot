"""LangGraph orchestration for the RAG flow."""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import traceable

from portfolio_research_copilot.config import Settings
from portfolio_research_copilot.rag import RagAnswer, answer_question
from portfolio_research_copilot.reranker import (
    RerankSummary,
    RerankedChunk,
    rerank_documents,
    reranked_to_retrieved_chunks,
)
from portfolio_research_copilot.vectorstore import (
    RetrievedChunk,
    RetrievalSummary,
    retrieve_documents,
)


class RagGraphState(TypedDict, total=False):
    question: str
    retrieved_chunks: list[RetrievedChunk]
    retrieval_summary: RetrievalSummary | None
    reranked_chunks: list[RerankedChunk]
    rerank_summary: RerankSummary | None
    answer: RagAnswer | None
    error: str | None
    should_fallback: bool


@traceable(name="rag_graph.retrieve", run_type="tool")
def _retrieve_node(state: RagGraphState, settings: Settings, top_k: int) -> RagGraphState:
    question = state.get("question", "").strip()
    if not question:
        return {
            **state,
            "retrieved_chunks": [],
            "retrieval_summary": None,
            "reranked_chunks": [],
            "rerank_summary": None,
            "answer": None,
            "error": "La pregunta no puede estar vacía.",
            "should_fallback": True,
        }

    try:
        retrieved_chunks, retrieval_summary = retrieve_documents(
            question,
            pinecone_api_key=settings.pinecone_api_key,
            openai_api_key=settings.openai_api_key,
            index_name=settings.pinecone_index,
            namespace=settings.pinecone_namespace,
            embedding_model=settings.openai_embedding_model,
            top_k=top_k,
        )
    except Exception as exc:
        return {
            **state,
            "retrieved_chunks": [],
            "retrieval_summary": None,
            "reranked_chunks": [],
            "rerank_summary": None,
            "answer": None,
            "error": str(exc),
            "should_fallback": True,
        }

    return {
        **state,
        "retrieved_chunks": retrieved_chunks,
        "retrieval_summary": retrieval_summary,
        "reranked_chunks": [],
        "rerank_summary": None,
        "answer": None,
        "error": None,
        "should_fallback": len(retrieved_chunks) == 0,
    }


@traceable(name="rag_graph.rerank", run_type="tool")
def _rerank_node(state: RagGraphState, settings: Settings, top_n: int) -> RagGraphState:
    question = state.get("question", "")
    retrieved_chunks = state.get("retrieved_chunks", [])

    if not retrieved_chunks:
        return {
            **state,
            "reranked_chunks": [],
            "rerank_summary": None,
            "answer": None,
            "should_fallback": True,
        }

    try:
        reranked_chunks, rerank_summary = rerank_documents(
            question,
            retrieved_chunks,
            model_name=settings.reranker_model,
            top_n=top_n,
        )
    except Exception as exc:
        return {
            **state,
            "reranked_chunks": [],
            "rerank_summary": None,
            "answer": None,
            "error": str(exc),
            "should_fallback": True,
        }

    return {
        **state,
        "reranked_chunks": reranked_chunks,
        "rerank_summary": rerank_summary,
        "answer": None,
        "error": None,
        "should_fallback": len(reranked_chunks) == 0,
    }


@traceable(name="rag_graph.generate", run_type="chain")
def _generate_node(state: RagGraphState, settings: Settings) -> RagGraphState:
    question = state.get("question", "")
    reranked_chunks = state.get("reranked_chunks", [])
    retrieved_chunks = reranked_to_retrieved_chunks(reranked_chunks) if reranked_chunks else state.get("retrieved_chunks", [])
    try:
        answer = answer_question(
            question,
            retrieved_chunks,
            openai_api_key=settings.openai_api_key,
            chat_model=settings.openai_chat_model,
        )
    except Exception as exc:
        return {
            **state,
            "answer": None,
            "error": str(exc),
            "should_fallback": True,
        }

    return {
        **state,
        "answer": answer,
        "error": None,
        "should_fallback": False,
    }


@traceable(name="rag_graph.fallback", run_type="chain")
def _fallback_node(state: RagGraphState, settings: Settings) -> RagGraphState:
    question = state.get("question", "")
    answer = answer_question(
        question,
        [],
        openai_api_key=settings.openai_api_key,
        chat_model=settings.openai_chat_model,
    )
    return {
        **state,
        "answer": answer,
        "error": state.get("error"),
        "should_fallback": True,
    }


def build_rag_graph(settings: Settings, top_k: int = 10, top_n: int = 5):
    """Build a compiled LangGraph for retrieval and answer generation."""

    graph = StateGraph(RagGraphState)

    graph.add_node("retrieve", lambda state: _retrieve_node(state, settings, top_k))
    graph.add_node("rerank", lambda state: _rerank_node(state, settings, top_n))
    graph.add_node("generate", lambda state: _generate_node(state, settings))
    graph.add_node("fallback", lambda state: _fallback_node(state, settings))

    graph.add_edge(START, "retrieve")

    def _route_after_retrieve(state: RagGraphState) -> str:
        if state.get("should_fallback"):
            return "fallback"
        return "rerank"

    def _route_after_rerank(state: RagGraphState) -> str:
        if state.get("should_fallback"):
            return "fallback"
        return "generate"

    graph.add_conditional_edges("retrieve", _route_after_retrieve, {"rerank": "rerank", "fallback": "fallback"})
    graph.add_conditional_edges("rerank", _route_after_rerank, {"generate": "generate", "fallback": "fallback"})
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)

    return graph.compile()


@traceable(name="rag_graph.run", run_type="chain")
def run_rag_graph(settings: Settings, question: str, top_k: int = 10, top_n: int = 5) -> RagGraphState:
    """Execute the compiled LangGraph for a single question."""

    graph = build_rag_graph(settings, top_k=top_k, top_n=top_n)
    initial_state: RagGraphState = {
        "question": question,
        "retrieved_chunks": [],
        "retrieval_summary": None,
        "reranked_chunks": [],
        "rerank_summary": None,
        "answer": None,
        "error": None,
        "should_fallback": False,
    }
    return graph.invoke(initial_state)
