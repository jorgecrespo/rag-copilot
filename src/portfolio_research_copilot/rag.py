"""RAG helpers for answer generation with citations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import traceable

from portfolio_research_copilot.vectorstore import RetrievedChunk


@dataclass(frozen=True)
class AnswerSource:
    """A source used to justify an answer."""

    number: int
    chunk_id: str
    source_name: str
    page_number: object
    score: float
    text: str


@dataclass(frozen=True)
class RagAnswer:
    """Final answer plus the sources that were given to the model."""

    question: str
    answer: str
    sources: tuple[AnswerSource, ...]
    model: str


def _source_name(metadata: dict[str, object]) -> str:
    return str(metadata.get("source_name", metadata.get("source", "documento")))


def _page_number(metadata: dict[str, object]) -> object:
    return metadata.get("page_number", metadata.get("page", "-"))


def _format_source_block(source: AnswerSource) -> str:
    return (
        f"[{source.number}] Fuente: {source.source_name} | Página: {source.page_number} | "
        f"Score: {source.score:.4f}\n"
        f"Texto: {source.text}"
    )


@traceable(
    name="rag.answer_question",
    run_type="chain",
    process_outputs=lambda answer: {
        "question": answer.question,
        "answer": answer.answer,
        "model": answer.model,
        "source_count": len(answer.sources),
        "sources": [asdict(source) for source in answer.sources[:5]],
    },
)
def answer_question(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    openai_api_key: str | None,
    chat_model: str,
) -> RagAnswer:
    """Generate a cited answer from retrieved chunks."""

    if not openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required to generate answers.")
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if not retrieved_chunks:
        return RagAnswer(
            question=question,
            answer=(
                "No tengo suficiente evidencia en los documentos para responder con confianza. "
                "Probá reformular la pregunta o subí más documentos."
            ),
            sources=(),
            model=chat_model,
        )

    os.environ["OPENAI_API_KEY"] = openai_api_key

    sources: list[AnswerSource] = []
    context_blocks: list[str] = []

    for number, chunk in enumerate(retrieved_chunks, start=1):
        metadata = dict(chunk.metadata)
        text = chunk.text.strip()
        source = AnswerSource(
            number=number,
            chunk_id=chunk.chunk_id,
            source_name=_source_name(metadata),
            page_number=_page_number(metadata),
            score=chunk.score,
            text=text,
        )
        sources.append(source)
        context_blocks.append(_format_source_block(source))

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Eres Research Copilot. Responde en español usando solo el contexto provisto. "
                "Si el contexto no alcanza, di claramente que no tienes suficiente evidencia. "
                "Incluye citas inline como [1], [2] junto a las afirmaciones que correspondan. "
                "No inventes datos ni fuentes.",
            ),
            (
                "human",
                "Pregunta: {question}\n\nContexto:\n{context}\n\n"
                "Redacta una respuesta breve, clara y precisa. Usa citas inline con los números de fuente.",
            ),
        ]
    )

    model = ChatOpenAI(model=chat_model, temperature=0)
    chain = prompt | model | StrOutputParser()
    answer = chain.invoke(
        {
            "question": question,
            "context": "\n\n".join(context_blocks),
        }
    ).strip()

    return RagAnswer(
        question=question,
        answer=answer,
        sources=tuple(sources),
        model=chat_model,
    )
