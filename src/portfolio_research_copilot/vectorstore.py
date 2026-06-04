"""Pinecone helpers for indexing LangChain documents."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1
from time import sleep
from typing import Iterable

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec


@dataclass(frozen=True)
class PineconeStatus:
    """Small summary of the vector store configuration."""

    configured: bool
    index_name: str
    namespace: str
    metric: str
    cloud: str
    region: str


@dataclass(frozen=True)
class IndexingSummary:
    """Summary for an indexing run."""

    index_name: str
    namespace: str
    embedding_model: str
    dimension: int
    metric: str
    cloud: str
    region: str
    batches: int
    vectors_upserted: int
    created_index: bool


def build_pinecone_status(index_name: str, namespace: str, api_key: str | None, metric: str, cloud: str, region: str) -> PineconeStatus:
    return PineconeStatus(
        configured=bool(api_key),
        index_name=index_name,
        namespace=namespace,
        metric=metric,
        cloud=cloud,
        region=region,
    )


def _document_text(document: Document) -> str:
    return document.page_content.strip()


def _document_id(document: Document, fallback_index: int) -> str:
    source_name = str(document.metadata.get("source_name", "documento"))
    chunk_index = str(document.metadata.get("chunk_index", fallback_index))
    start_index = str(document.metadata.get("start_index", "na"))
    page_number = str(document.metadata.get("page_number", document.metadata.get("page", "na")))
    digest = sha1(document.page_content.encode("utf-8")).hexdigest()[:12]
    raw = "|".join([source_name, page_number, chunk_index, start_index, digest])
    return f"doc-{sha1(raw.encode('utf-8')).hexdigest()}"


def _metadata_for_pinecone(document: Document) -> dict[str, object]:
    metadata = dict(document.metadata)
    metadata["text"] = _document_text(document)
    if "page" in metadata and "page_number" not in metadata:
        metadata["page_number"] = metadata["page"]
    return metadata


def _batched(items: list[Document], batch_size: int) -> Iterable[list[Document]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _existing_index_names(pinecone_client: Pinecone) -> set[str]:
    indexes = pinecone_client.list_indexes()
    if hasattr(indexes, "names"):
        return set(indexes.names())
    return {
        getattr(index, "name", str(index))
        for index in indexes
    }


def _wait_for_index_ready(pinecone_client: Pinecone, index_name: str, timeout_seconds: int = 60) -> None:
    deadline = timeout_seconds
    while deadline > 0:
        description = pinecone_client.describe_index(index_name)
        status = getattr(description, "status", {})
        if isinstance(status, dict):
            if status.get("ready"):
                return
        else:
            if getattr(status, "ready", False):
                return
        sleep(1)
        deadline -= 1
    raise TimeoutError(f"Pinecone index {index_name!r} did not become ready in time")


def index_documents(
    documents: list[Document],
    *,
    pinecone_api_key: str | None,
    openai_api_key: str | None,
    index_name: str,
    namespace: str,
    embedding_model: str,
    metric: str = "cosine",
    cloud: str = "aws",
    region: str = "us-east-1",
    batch_size: int = 64,
) -> IndexingSummary:
    """Generate embeddings with OpenAI and upsert chunks into Pinecone."""

    if not pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is required to index documents.")
    if not openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required to generate embeddings.")
    if not documents:
        raise ValueError("No documents were provided for indexing.")

    embeddings = OpenAIEmbeddings(model=embedding_model)
    dimension = len(embeddings.embed_query("dimension probe"))

    pinecone_client = Pinecone(api_key=pinecone_api_key)
    existing_indexes = _existing_index_names(pinecone_client)
    created_index = False

    if index_name not in existing_indexes:
        pinecone_client.create_index(
            name=index_name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        created_index = True
        _wait_for_index_ready(pinecone_client, index_name)

    index = pinecone_client.Index(index_name)

    vectors_upserted = 0
    batches = 0

    for batch in _batched(documents, batch_size):
        batches += 1
        texts = [_document_text(document) for document in batch]
        vectors = embeddings.embed_documents(texts)
        payload = []

        for fallback_index, (document, vector) in enumerate(zip(batch, vectors), start=1):
            payload.append(
                (
                    _document_id(document, fallback_index),
                    vector,
                    _metadata_for_pinecone(document),
                )
            )

        index.upsert(vectors=payload, namespace=namespace)
        vectors_upserted += len(payload)

    return IndexingSummary(
        index_name=index_name,
        namespace=namespace,
        embedding_model=embedding_model,
        dimension=dimension,
        metric=metric,
        cloud=cloud,
        region=region,
        batches=batches,
        vectors_upserted=vectors_upserted,
        created_index=created_index,
    )
