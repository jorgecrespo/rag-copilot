"""Streamlit UI for the Research Copilot MVP."""

from __future__ import annotations

from typing import Iterable

import streamlit as st

from portfolio_research_copilot.config import get_settings
from portfolio_research_copilot.ingestion import ingest_documents
from portfolio_research_copilot.vectorstore import build_pinecone_status


def _file_names(files: Iterable[object]) -> list[str]:
    return [getattr(file, "name", "archivo") for file in files]


def run_app() -> None:
    settings = get_settings()
    pinecone_status = build_pinecone_status(
        index_name=settings.pinecone_index,
        namespace=settings.pinecone_namespace,
        api_key=settings.pinecone_api_key,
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

    st.title("Research Copilot")
    st.caption("MVP de asistencia para documentos con base lista para RAG, Pinecone y LangGraph.")

    with st.sidebar:
        st.header("Proyecto")
        st.write("Estado inicial del MVP")
        st.divider()
        st.subheader("Configuración")
        st.write(f"Index: `{settings.pinecone_index}`")
        st.write(f"Namespace: `{settings.pinecone_namespace}`")
        st.write(f"Pinecone configurado: `{pinecone_status.configured}`")
        st.write(f"LangSmith tracing: `{settings.langsmith_tracing}`")
        st.divider()
        uploaded = st.file_uploader(
            "Subir documentos",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if uploaded:
            st.session_state.uploaded_files = _file_names(uploaded)

        process_clicked = st.button("Procesar documentos", type="primary", use_container_width=True)
        if process_clicked:
            if not uploaded:
                st.session_state.ingestion_error = "Primero subí al menos un documento."
                st.session_state.ingestion_summary = None
                st.session_state.ingested_documents = []
            else:
                documents, summary = ingest_documents(uploaded)
                st.session_state.ingested_documents = documents
                st.session_state.ingestion_summary = summary
                st.session_state.ingestion_error = None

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
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "Todavía no hay motor de respuestas conectado. En la próxima etapa vamos a sumar retrieval y contexto.",
                }
            )
            st.rerun()

    with right:
        st.subheader("Panel de trabajo")
        st.write("Este espacio va a mostrar el estado de indexado, citas y métricas.")

        if st.session_state.ingestion_error:
            st.error(st.session_state.ingestion_error)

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

        if pinecone_status.configured:
            st.success(
                f"Pinecone listo para conectarse a `{pinecone_status.index_name}` en el namespace `{pinecone_status.namespace}`."
            )
        else:
            st.warning("Falta configurar `PINECONE_API_KEY` para conectar Pinecone.")
