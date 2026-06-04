"""Application configuration helpers."""

from dataclasses import dataclass
import os

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    pinecone_api_key: str | None
    pinecone_index: str
    pinecone_namespace: str
    langsmith_api_key: str | None
    langsmith_project: str
    langsmith_tracing: bool


def get_settings() -> Settings:
    """Read runtime settings from environment."""

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        pinecone_api_key=os.getenv("PINECONE_API_KEY"),
        pinecone_index=os.getenv("PINECONE_INDEX", "research-copilot"),
        pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "default"),
        langsmith_api_key=os.getenv("LANGSMITH_API_KEY"),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "research-copilot"),
        langsmith_tracing=os.getenv("LANGSMITH_TRACING", "false").lower() == "true",
    )
