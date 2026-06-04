"""Application configuration helpers."""

from dataclasses import dataclass
import os

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    openai_embedding_model: str
    openai_chat_model: str
    reranker_model: str
    pinecone_api_key: str | None
    pinecone_index: str
    pinecone_namespace: str
    pinecone_metric: str
    pinecone_cloud: str
    pinecone_region: str
    langsmith_api_key: str | None
    langsmith_project: str
    langsmith_tracing: bool


def get_settings() -> Settings:
    """Read runtime settings from environment."""

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
        pinecone_api_key=os.getenv("PINECONE_API_KEY"),
        pinecone_index=os.getenv("PINECONE_INDEX", "research-copilot"),
        pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "default"),
        pinecone_metric=os.getenv("PINECONE_METRIC", "cosine"),
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
        langsmith_api_key=os.getenv("LANGSMITH_API_KEY"),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "research-copilot"),
        langsmith_tracing=(
            os.getenv("LANGSMITH_TRACING_V2", os.getenv("LANGSMITH_TRACING", "false")).lower()
            == "true"
        ),
    )
