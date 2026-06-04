# Roadmap: Research Copilot

Proyecto portfolio + útil + moderno para subir documentos, hacer preguntas con citas, mejorar recuperación con reranking y medir calidad con evaluación.

## Stack

- LangChain
- LangGraph
- Pinecone
- OpenAI
- SentenceTransformers
- LangSmith
- Streamlit
- Reranker + evaluación

## Objetivo

Construir un asistente para documentos que permita:

- cargar PDFs, txt o markdown
- indexar contenido en Pinecone
- responder preguntas con citas
- mejorar la recuperación con reranking
- evaluar calidad de respuestas
- trazar todo con LangSmith

## Roadmap semanal

### Semana 1: Base del proyecto y UX mínima

Objetivo: dejar una app funcional y una base limpia para iterar.

- Crear estructura del proyecto
- Configurar Streamlit
- Definir variables de entorno y secretos
- Crear pantalla inicial con carga de archivos
- Agregar layout básico: sidebar, zona de chat, panel de documentos

Commit sugerido:

- `chore: bootstrap streamlit app and project structure`

Aprendizaje:

- organización del proyecto
- manejo de configuración
- primer entregable visible

### Semana 2: Ingesta e indexado en Pinecone

Objetivo: procesar documentos y guardarlos en el vector store.

- Implementar loaders para PDF, txt y md
- Dividir texto en chunks
- Generar embeddings con SentenceTransformers o OpenAI
- Crear índice en Pinecone
- Guardar metadatos de fuente, página y chunk

Commit sugerido:

- `feat: add document ingestion and pinecone indexing`

Aprendizaje:

- chunking
- embeddings
- persistencia vectorial
- diseño de metadatos útiles

### Semana 3: Recuperación semántica básica

Objetivo: permitir búsquedas por pregunta sobre documentos cargados.

- Consultar Pinecone con top-k
- Mostrar fragmentos recuperados
- Agregar filtros por documento
- Mostrar score de similitud

Commit sugerido:

- `feat: implement semantic retrieval over documents`

Aprendizaje:

- retrieval
- relevancia
- tuning de top-k y chunk size

### Semana 4: RAG con respuestas citadas

Objetivo: responder preguntas usando contexto recuperado.

- Construir prompt de respuesta con contexto
- Obligar a citar fuentes
- Manejar casos sin evidencia suficiente
- Mostrar respuesta final y referencias

Commit sugerido:

- `feat: add rag answer generation with citations`

Aprendizaje:

- prompt engineering
- grounding
- prevención de alucinaciones

### Semana 5: Orquestación con LangGraph

Objetivo: convertir el flujo en una máquina de estados clara.

- Crear grafo con nodos de consulta, retrieval, reranking y respuesta
- Separar pasos de decisión
- Manejar preguntas sin contexto suficiente
- Preparar el flujo para futuras mejoras

Commit sugerido:

- `feat: orchestrate rag flow with langgraph`

Aprendizaje:

- flujos multi-etapa
- control de estado
- diseño de pipelines más robustos

### Semana 6: Reranker

Objetivo: mejorar la calidad del contexto recuperado.

- Agregar reranker sobre los candidatos recuperados
- Comparar resultados antes y después
- Elegir top-n final para el prompt
- Mostrar el impacto del reranking en la UI

Commit sugerido:

- `feat: add reranking to improve context selection`

Aprendizaje:

- por qué el retrieval inicial no siempre alcanza
- ranking por relevancia real
- mejora incremental medible

### Semana 7: Evaluación

Objetivo: medir si el sistema realmente mejora.

- Crear dataset pequeño de preguntas de prueba
- Medir exactitud, relevancia y cobertura
- Comparar versión con y sin reranker
- Guardar resultados por corrida

Commit sugerido:

- `feat: add evaluation pipeline for answer quality`

Aprendizaje:

- evaluación de RAG
- métricas de calidad
- comparación entre variantes

### Semana 8: LangSmith y observabilidad

Objetivo: tener trazabilidad completa del sistema.

- Conectar LangSmith
- Registrar trazas de retrieval y generación
- Marcar experimentos y versiones
- Revisar prompts, latencia y costos

Commit sugerido:

- `feat: add langsmith tracing and experiment tracking`

Aprendizaje:

- debugging de flujos LLM
- observabilidad
- experimentación reproducible

### Semana 9: Pulido de producto

Objetivo: convertirlo en algo presentable para portfolio.

- Mejorar UI en Streamlit
- Agregar historial de preguntas
- Mejorar manejo de errores y estados vacíos
- Mostrar métricas y fuentes de forma clara

Commit sugerido:

- `feat: improve ui and polish product experience`

Aprendizaje:

- diseño de producto
- claridad visual
- experiencia de usuario

### Semana 10: Demo y documentación

Objetivo: dejarlo listo para mostrar.

- Escribir README completo
- Documentar arquitectura
- Agregar capturas o GIF demo
- Explicar decisiones técnicas y resultados

Commit sugerido:

- `docs: add project story architecture and demo guide`

Aprendizaje:

- storytelling técnico
- comunicación de impacto
- presentación de portfolio

## Entregables finales

- app en Streamlit lista para demo
- pipeline RAG con Pinecone
- flujos orquestados con LangGraph
- reranking + evaluación
- trazas en LangSmith
- documentación para portfolio

## Orden recomendado de trabajo

1. Base de app
2. Ingesta e indexado
3. Retrieval
4. Respuesta con citas
5. LangGraph
6. Reranker
7. Evaluación
8. LangSmith
9. Pulido final
10. Documentación

## Resultado esperado

Un proyecto que no solo se vea bien en portfolio, sino que también demuestre:

- arquitectura real de RAG
- uso serio de herramientas modernas
- experimentación y evaluación
- criterio de producto
