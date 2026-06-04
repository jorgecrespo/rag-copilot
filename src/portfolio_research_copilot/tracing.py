"""LangSmith tracing helpers."""

from __future__ import annotations

import os

from portfolio_research_copilot.config import Settings


def configure_langsmith(settings: Settings) -> bool:
    """Configure LangSmith environment flags for the current process."""

    tracing_enabled = settings.langsmith_tracing and bool(settings.langsmith_api_key)

    if settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project

    tracing_value = "true" if tracing_enabled else "false"
    os.environ["LANGSMITH_TRACING_V2"] = tracing_value
    os.environ["LANGCHAIN_TRACING_V2"] = tracing_value
    os.environ["LANGSMITH_TRACING"] = tracing_value

    return tracing_enabled
