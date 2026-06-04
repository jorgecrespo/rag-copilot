# Research Copilot

Asistente para documentos con RAG, Pinecone, LangGraph, reranking y evaluación.

## Stack

- Streamlit
- LangChain
- LangGraph
- Pinecone
- OpenAI
- SentenceTransformers
- LangSmith

## Setup local

1. Crear entorno virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Instalar dependencias:

```bash
pip install -r requirements.txt
pip install -e .
```

3. Configurar variables de entorno:

```bash
cp .env.example .env
```

4. Ejecutar la app:

```bash
streamlit run streamlit_app.py
```

## Roadmap

Ver `ROADMAP.md`.
