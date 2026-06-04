"""Pinecone helpers for future indexing steps."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PineconeStatus:
    """Small summary of the vector store configuration."""

    configured: bool
    index_name: str
    namespace: str


def build_pinecone_status(index_name: str, namespace: str, api_key: str | None) -> PineconeStatus:
    return PineconeStatus(
        configured=bool(api_key),
        index_name=index_name,
        namespace=namespace,
    )
