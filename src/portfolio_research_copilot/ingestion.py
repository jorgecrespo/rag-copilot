"""Document ingestion helpers built with LangChain."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


@dataclass(frozen=True)
class IngestionSummary:
    """High-level ingestion statistics for the UI."""

    files_processed: int
    chunks_created: int
    total_characters: int
    file_names: tuple[str, ...]
    warnings: tuple[str, ...] = ()


def normalize_text(text: str) -> str:
    """Collapse whitespace and trim text."""

    return " ".join(text.split()).strip()


def _uploaded_file_name(uploaded_file: object) -> str:
    return getattr(uploaded_file, "name", "documento")


def _uploaded_file_bytes(uploaded_file: object) -> bytes:
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()
    if hasattr(uploaded_file, "read"):
        data = uploaded_file.read()
        return data if isinstance(data, bytes) else bytes(data)
    raise TypeError("Unsupported uploaded file object")


def _trace_uploaded_file_inputs(inputs: object) -> dict[str, object]:
    uploaded_file = inputs
    temp_dir = None
    if isinstance(inputs, dict):
        uploaded_file = inputs.get("uploaded_file", uploaded_file)
        temp_dir = inputs.get("temp_dir")
    elif isinstance(inputs, (list, tuple)):
        if inputs:
            uploaded_file = inputs[0]
        if len(inputs) > 1:
            temp_dir = inputs[1]

    return {
        "file_name": _uploaded_file_name(uploaded_file),
        "temp_dir": str(temp_dir) if temp_dir is not None else None,
    }


def _trace_ingest_inputs(inputs: object) -> dict[str, object]:
    uploaded_files = inputs
    if isinstance(inputs, dict):
        uploaded_files = inputs.get("uploaded_files", uploaded_files)

    try:
        file_names = [_uploaded_file_name(uploaded_file) for uploaded_file in uploaded_files]
    except TypeError:
        file_names = [_uploaded_file_name(uploaded_files)]

    return {"files": file_names}


def _file_suffix(name: str) -> str:
    return Path(name).suffix.lower().lstrip(".")


def _write_uploaded_file(temp_dir: Path, uploaded_file: object) -> Path:
    file_name = _uploaded_file_name(uploaded_file)
    file_path = temp_dir / f"{uuid4().hex}_{file_name}"
    file_path.write_bytes(_uploaded_file_bytes(uploaded_file))
    return file_path


@traceable(
    name="ingestion.load_file",
    run_type="tool",
    process_inputs=_trace_uploaded_file_inputs,
    process_outputs=lambda documents: {"chunks_created": len(documents)},
)
def _load_documents_for_file(uploaded_file: object, temp_dir: Path) -> list[Document]:
    file_name = _uploaded_file_name(uploaded_file)
    file_type = _file_suffix(file_name)
    file_path = _write_uploaded_file(temp_dir, uploaded_file)

    if file_type == "pdf":
        loader = PyPDFLoader(str(file_path))
    elif file_type in {"txt", "md", "markdown"}:
        loader = TextLoader(str(file_path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {file_type or 'unknown'}")

    documents = loader.load()
    for document in documents:
        document.metadata.update(
            {
                "source_name": file_name,
                "file_type": file_type,
            }
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        add_start_index=True,
    )
    split_documents = splitter.split_documents(documents)

    for chunk_index, document in enumerate(split_documents, start=1):
        document.metadata["chunk_index"] = chunk_index
        document.metadata.setdefault("source_name", file_name)
        document.metadata.setdefault("file_type", file_type)
        document.metadata.setdefault("chunk_size", DEFAULT_CHUNK_SIZE)
        document.metadata.setdefault("chunk_overlap", DEFAULT_CHUNK_OVERLAP)
        if "page" in document.metadata:
            document.metadata["page_number"] = document.metadata["page"]

    return split_documents


@traceable(
    name="ingestion.run",
    run_type="chain",
    process_inputs=_trace_ingest_inputs,
    process_outputs=lambda result: {"documents": len(result[0]), "summary": asdict(result[1])},
)
def ingest_documents(uploaded_files: Iterable[object]) -> tuple[list[Document], IngestionSummary]:
    """Load all uploaded files and return LangChain documents plus a summary."""

    all_documents: list[Document] = []
    warnings: list[str] = []
    file_names: list[str] = []
    total_characters = 0

    with TemporaryDirectory() as temp_dir_name:
        temp_dir = Path(temp_dir_name)

        for uploaded_file in uploaded_files:
            file_name = _uploaded_file_name(uploaded_file)
            try:
                documents = _load_documents_for_file(uploaded_file, temp_dir)
            except Exception as exc:
                warnings.append(f"{file_name}: {exc}")
                continue

            file_names.append(file_name)
            all_documents.extend(documents)
            total_characters += sum(len(normalize_text(doc.page_content)) for doc in documents)

    summary = IngestionSummary(
        files_processed=len(file_names),
        chunks_created=len(all_documents),
        total_characters=total_characters,
        file_names=tuple(file_names),
        warnings=tuple(warnings),
    )
    return all_documents, summary
