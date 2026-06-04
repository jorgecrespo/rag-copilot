"""Streamlit UI for the Research Copilot MVP."""

from __future__ import annotations

from typing import Iterable

import streamlit as st

from portfolio_research_copilot.config import get_settings
from portfolio_research_copilot.evaluation import (
    DEFAULT_EVALUATION_CASES,
    parse_evaluation_cases,
    run_evaluation,
)
from portfolio_research_copilot.graph import run_rag_graph
from portfolio_research_copilot.ingestion import ingest_documents
from portfolio_research_copilot.tracing import configure_langsmith
from portfolio_research_copilot.vectorstore import (
    build_pinecone_status,
    index_documents,
    retrieve_documents,
)


def _file_names(files: Iterable[object]) -> list[str]:
    return [getattr(file, "name", "archivo") for file in files]


def run_app() -> None:
    settings = get_settings()
    langsmith_tracing_enabled = configure_langsmith(settings)
    pinecone_status = build_pinecone_status(
        index_name=settings.pinecone_index,
        namespace=settings.pinecone_namespace,
        api_key=settings.pinecone_api_key,
        metric=settings.pinecone_metric,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
    )

    st.set_page_config(
        page_title="Research Copilot",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Sube un documento para empezar. Después vas a poder preguntar sobre su contenido.",
            }
        ]
    if "ingested_documents" not in st.session_state:
        st.session_state.ingested_documents = []
    if "ingestion_summary" not in st.session_state:
        st.session_state.ingestion_summary = None
    if "ingestion_error" not in st.session_state:
        st.session_state.ingestion_error = None
    if "indexing_summary" not in st.session_state:
        st.session_state.indexing_summary = None
    if "indexing_error" not in st.session_state:
        st.session_state.indexing_error = None
    if "retrieval_query" not in st.session_state:
        st.session_state.retrieval_query = ""
    if "retrieval_results" not in st.session_state:
        st.session_state.retrieval_results = []
    if "retrieval_summary" not in st.session_state:
        st.session_state.retrieval_summary = None
    if "retrieval_error" not in st.session_state:
        st.session_state.retrieval_error = None
    if "rag_answer" not in st.session_state:
        st.session_state.rag_answer = None
    if "rag_error" not in st.session_state:
        st.session_state.rag_error = None
    if "graph_state" not in st.session_state:
        st.session_state.graph_state = None
    if "evaluation_input" not in st.session_state:
        st.session_state.evaluation_input = DEFAULT_EVALUATION_CASES
    if "evaluation_results" not in st.session_state:
        st.session_state.evaluation_results = []
    if "evaluation_summary" not in st.session_state:
        st.session_state.evaluation_summary = None
    if "evaluation_error" not in st.session_state:
        st.session_state.evaluation_error = None

    st.title("Research Copilot")
    st.caption("MVP de asistencia para documentos con base lista para RAG, Pinecone y LangGraph.")

    with st.sidebar:
        st.header("Proyecto")
        st.write("Estado inicial del MVP")
        st.divider()
        st.subheader("Configuración")
        st.write(f"Index: `{settings.pinecone_index}`")
        st.write(f"Namespace: `{settings.pinecone_namespace}`")
        st.write(f"Embeddings: `{settings.openai_embedding_model}`")
        st.write(f"Reranker: `{settings.reranker_model}`")
        st.write(f"Pinecone configurado: `{pinecone_status.configured}`")
        st.write(f"LangSmith project: `{settings.langsmith_project}`")
        st.write(f"LangSmith tracing: `{langsmith_tracing_enabled}`")
        st.divider()
        uploaded = st.file_uploader(
            "Subir documentos",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if uploaded:
            st.session_state.uploaded_files = _file_names(uploaded)

        process_clicked = st.button("Procesar e indexar documentos", type="primary", use_container_width=True)
        if process_clicked:
            if not uploaded:
                st.session_state.ingestion_error = "Primero subí al menos un documento."
                st.session_state.ingestion_summary = None
                st.session_state.ingested_documents = []
                st.session_state.indexing_summary = None
            else:
                st.session_state.ingestion_error = None
                st.session_state.indexing_error = None
                documents, summary = ingest_documents(uploaded)
                st.session_state.ingested_documents = documents
                st.session_state.ingestion_summary = summary

                if documents:
                    try:
                        indexing_summary = index_documents(
                            documents,
                            pinecone_api_key=settings.pinecone_api_key,
                            openai_api_key=settings.openai_api_key,
                            index_name=settings.pinecone_index,
                            namespace=settings.pinecone_namespace,
                            embedding_model=settings.openai_embedding_model,
                            metric=settings.pinecone_metric,
                            cloud=settings.pinecone_cloud,
                            region=settings.pinecone_region,
                        )
                        st.session_state.indexing_summary = indexing_summary
                    except Exception as exc:
                        st.session_state.indexing_summary = None
                        st.session_state.indexing_error = str(exc)
                else:
                    st.session_state.indexing_summary = None
                    st.session_state.indexing_error = "No se generaron chunks para indexar."

        st.subheader("Documentos cargados")
        if st.session_state.uploaded_files:
            for name in st.session_state.uploaded_files:
                st.write(f"- {name}")
        else:
            st.info("Todavía no hay documentos cargados.")

    left, right = st.columns([2, 1], gap="large")

    with left:
        st.subheader("Chat")
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        prompt = st.chat_input("Preguntá algo sobre tus documentos")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.rag_error = None
            st.session_state.rag_answer = None
            if not pinecone_status.configured:
                st.session_state.rag_error = "Falta configurar PINECONE_API_KEY para responder con contexto."
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": st.session_state.rag_error,
                    }
                )
            else:
                try:
                    graph_state = run_rag_graph(settings, prompt, top_k=10, top_n=5)
                    st.session_state.graph_state = graph_state
                    retrieved_chunks = graph_state.get("retrieved_chunks", [])
                    retrieval_summary = graph_state.get("retrieval_summary")
                    reranked_chunks = graph_state.get("reranked_chunks", [])
                    rerank_summary = graph_state.get("rerank_summary")
                    answer = graph_state.get("answer")
                    error = graph_state.get("error")
                    st.session_state.retrieval_results = retrieved_chunks
                    st.session_state.retrieval_summary = retrieval_summary
                    st.session_state.rag_answer = answer
                    st.session_state.rag_error = error

                    if answer is None:
                        assistant_message = error or "No pude generar una respuesta."
                    else:
                        assistant_message = answer.answer
                        if answer.sources:
                            source_lines = ["", "Fuentes:"]
                            for source in answer.sources:
                                source_lines.append(
                                    f"[{source.number}] {source.source_name} | página {source.page_number} | score {source.score:.4f}"
                                )
                            assistant_message = f"{answer.answer}\n\n" + "\n".join(source_lines)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": assistant_message,
                        }
                    )
                except Exception as exc:
                    st.session_state.rag_error = str(exc)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": f"No pude generar la respuesta: {exc}",
                        }
                    )
            st.rerun()

    with right:
        st.subheader("Panel de trabajo")
        st.write("Este espacio va a mostrar el estado de indexado, citas y métricas.")

        if st.session_state.ingestion_error:
            st.error(st.session_state.ingestion_error)

        if st.session_state.indexing_error:
            st.error(st.session_state.indexing_error)

        summary = st.session_state.ingestion_summary
        if summary is not None:
            st.metric("Archivos procesados", summary.files_processed)
            st.metric("Chunks creados", summary.chunks_created)
            st.metric("Caracteres totales", summary.total_characters)

            if summary.file_names:
                st.write("**Fuentes procesadas**")
                for name in summary.file_names:
                    st.write(f"- {name}")

            if summary.warnings:
                st.warning("Algunos archivos tuvieron problemas al procesarse.")
                for warning in summary.warnings:
                    st.write(f"- {warning}")

            if st.session_state.ingested_documents:
                st.write("**Primeros chunks**")
                for document in st.session_state.ingested_documents[:3]:
                    source = document.metadata.get("source_name", "documento")
                    chunk_index = document.metadata.get("chunk_index", "?")
                    st.markdown(
                        f"- `{source}` / chunk `{chunk_index}` | {document.page_content[:180]}"
                    )
        else:
            st.info("Procesá documentos para ver métricas e iniciar la preparación del índice.")

        indexing_summary = st.session_state.indexing_summary
        if indexing_summary is not None:
            st.divider()
            st.subheader("Indexado Pinecone")
            st.metric("Vectores subidos", indexing_summary.vectors_upserted)
            st.metric("Batches", indexing_summary.batches)
            st.write(f"Índice: `{indexing_summary.index_name}`")
            st.write(f"Namespace: `{indexing_summary.namespace}`")
            st.write(f"Embeddings: `{indexing_summary.embedding_model}`")
            st.write(f"Dimensión: `{indexing_summary.dimension}`")
            st.write(f"Índice creado ahora: `{indexing_summary.created_index}`")

        st.divider()
        st.subheader("Búsqueda semántica")
        st.text_input(
            "Consulta de prueba",
            key="retrieval_query",
            placeholder="Ej: ¿de qué trata el documento?",
        )
        search_clicked = st.button("Buscar chunks", use_container_width=True)
        if search_clicked:
            if not st.session_state.retrieval_query.strip():
                st.session_state.retrieval_error = "Escribí una consulta antes de buscar."
                st.session_state.retrieval_results = []
                st.session_state.retrieval_summary = None
            elif not pinecone_status.configured:
                st.session_state.retrieval_error = "Falta configurar PINECONE_API_KEY para buscar."
                st.session_state.retrieval_results = []
                st.session_state.retrieval_summary = None
            else:
                try:
                    results, retrieval_summary = retrieve_documents(
                        st.session_state.retrieval_query,
                        pinecone_api_key=settings.pinecone_api_key,
                        openai_api_key=settings.openai_api_key,
                        index_name=settings.pinecone_index,
                        namespace=settings.pinecone_namespace,
                        embedding_model=settings.openai_embedding_model,
                        top_k=5,
                    )
                    st.session_state.retrieval_results = results
                    st.session_state.retrieval_summary = retrieval_summary
                    st.session_state.retrieval_error = None
                except Exception as exc:
                    st.session_state.retrieval_results = []
                    st.session_state.retrieval_summary = None
                    st.session_state.retrieval_error = str(exc)

        if st.session_state.retrieval_error:
            st.error(st.session_state.retrieval_error)

        if st.session_state.rag_error:
            st.error(st.session_state.rag_error)

        retrieval_summary = st.session_state.retrieval_summary
        if retrieval_summary is not None:
            st.metric("Resultados encontrados", retrieval_summary.matches_found)
            st.write(f"Consulta: `{retrieval_summary.query}`")
            st.write(f"Top-k: `{retrieval_summary.top_k}`")

            if st.session_state.retrieval_results:
                st.write("**Chunks recuperados**")
                for result in st.session_state.retrieval_results:
                    source_name = result.metadata.get("source_name", "documento")
                    page_number = result.metadata.get("page_number", result.metadata.get("page", "-"))
                    st.markdown(
                        f"- **Score:** `{result.score:.4f}` | **Fuente:** `{source_name}` | **Página:** `{page_number}`"
                    )
                    st.caption(result.text[:300] if result.text else "Sin texto recuperado.")

        rerank_summary = st.session_state.graph_state.get("rerank_summary") if st.session_state.graph_state else None
        reranked_chunks = st.session_state.graph_state.get("reranked_chunks", []) if st.session_state.graph_state else []
        if rerank_summary is not None:
            st.divider()
            st.subheader("Reranking")
            st.metric("Candidatos vistos", rerank_summary.candidates_seen)
            st.metric("Chunks finales", rerank_summary.selected)
            st.write(f"Modelo: `{rerank_summary.model_name}`")
            if reranked_chunks:
                st.write("**Chunks rerankeados**")
                for chunk in reranked_chunks:
                    source_name = chunk.metadata.get("source_name", "documento")
                    page_number = chunk.metadata.get("page_number", chunk.metadata.get("page", "-"))
                    st.markdown(
                        f"- **Retrieval:** `{chunk.retrieval_score:.4f}` | **Rerank:** `{chunk.rerank_score:.4f}` | **Fuente:** `{source_name}` | **Página:** `{page_number}`"
                    )
                    st.caption(chunk.text[:300] if chunk.text else "Sin texto recuperado.")

        rag_answer = st.session_state.rag_answer
        if rag_answer is not None:
            st.divider()
            st.subheader("Respuesta RAG")
            st.write(rag_answer.answer)
            if rag_answer.sources:
                st.write("**Citas usadas**")
                for source in rag_answer.sources:
                    st.write(
                        f"[{source.number}] {source.source_name} | página {source.page_number} | score {source.score:.4f}"
                    )
            st.caption(f"Modelo: {rag_answer.model}")

        if st.session_state.graph_state is not None:
            st.divider()
            st.subheader("LangGraph")
            st.write(f"Fallback activado: `{st.session_state.graph_state.get('should_fallback', False)}`")
            if st.session_state.graph_state.get("error"):
                st.write(f"Error del grafo: `{st.session_state.graph_state.get('error')}`")

        st.divider()
        st.subheader("Evaluación")
        st.caption("Formato: `pregunta | palabra_clave_1, palabra_clave_2` por línea.")
        st.text_area(
            "Casos de evaluación",
            key="evaluation_input",
            height=180,
            placeholder="Pregunta | keyword1, keyword2",
        )
        eval_clicked = st.button("Ejecutar evaluación", use_container_width=True)
        if eval_clicked:
            try:
                cases = parse_evaluation_cases(st.session_state.evaluation_input)
                results, summary = run_evaluation(
                    cases,
                    settings=settings,
                    baseline_top_k=5,
                    retrieval_top_k=10,
                    rerank_top_n=5,
                )
                st.session_state.evaluation_results = results
                st.session_state.evaluation_summary = summary
                st.session_state.evaluation_error = None
            except Exception as exc:
                st.session_state.evaluation_results = []
                st.session_state.evaluation_summary = None
                st.session_state.evaluation_error = str(exc)

        if st.session_state.evaluation_error:
            st.error(st.session_state.evaluation_error)

        evaluation_summary = st.session_state.evaluation_summary
        evaluation_results = st.session_state.evaluation_results
        if evaluation_summary is not None:
            st.metric("Casos evaluados", evaluation_summary.cases)
            st.metric("Ganó reranker", evaluation_summary.reranked_wins)
            st.metric("Promedio delta", f"{evaluation_summary.avg_delta:+.4f}")
            st.write(f"Baseline wins: `{evaluation_summary.baseline_wins}`")
            st.write(f"Empates: `{evaluation_summary.ties}`")
            st.write(f"Score baseline: `{evaluation_summary.avg_baseline_score:.4f}`")
            st.write(f"Score reranked: `{evaluation_summary.avg_reranked_score:.4f}`")

        if evaluation_results:
            rows = []
            for result in evaluation_results:
                rows.append(
                    {
                        "case": result.case.label,
                        "question": result.case.question,
                        "winner": result.winner,
                        "delta": result.score_delta,
                        "baseline_score": result.baseline.total_score,
                        "reranked_score": result.reranked.total_score,
                        "baseline_citations": result.baseline.citation_count,
                        "reranked_citations": result.reranked.citation_count,
                        "baseline_keyword_coverage": round(result.baseline.keyword_coverage, 4),
                        "reranked_keyword_coverage": round(result.reranked.keyword_coverage, 4),
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)

            with st.expander("Ver respuestas de la última evaluación", expanded=False):
                for result in evaluation_results:
                    st.markdown(f"**{result.case.label}** - {result.case.question}")
                    st.write(f"Ganó: `{result.winner}` | Delta: `{result.score_delta:+.4f}`")
                    st.write("Baseline:")
                    st.write(result.baseline.answer.answer)
                    st.write("Reranked:")
                    st.write(result.reranked.answer.answer)
                    st.divider()

        if pinecone_status.configured:
            st.success(
                f"Pinecone listo para conectarse a `{pinecone_status.index_name}` en el namespace `{pinecone_status.namespace}`."
            )
        else:
            st.warning("Falta configurar `PINECONE_API_KEY` para conectar Pinecone.")
