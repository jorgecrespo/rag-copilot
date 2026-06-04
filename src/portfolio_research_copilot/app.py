"""Streamlit UI for the Research Copilot MVP."""

from __future__ import annotations

from typing import Iterable

import streamlit as st

from portfolio_research_copilot.config import get_settings


def _file_names(files: Iterable[object]) -> list[str]:
    return [getattr(file, "name", "archivo") for file in files]


def run_app() -> None:
    settings = get_settings()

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

    st.title("Research Copilot")
    st.caption("MVP de asistencia para documentos con base lista para RAG, Pinecone y LangGraph.")

    with st.sidebar:
        st.header("Proyecto")
        st.write("Estado inicial del MVP")
        st.divider()
        st.subheader("Configuración")
        st.write(f"Index: `{settings.pinecone_index}`")
        st.write(f"Namespace: `{settings.pinecone_namespace}`")
        st.write(f"LangSmith tracing: `{settings.langsmith_tracing}`")
        st.divider()
        uploaded = st.file_uploader(
            "Subir documentos",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if uploaded:
            st.session_state.uploaded_files = _file_names(uploaded)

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
        st.success("Base visual lista para avanzar con la semana 2.")
