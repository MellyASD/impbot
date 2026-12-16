# ImpBot — Asistente RAG de Normativa Aduanera Colombiana

ImpBot es un agente conversacional especializado en normativa aduanera colombiana (Decreto 1165 de 2019, conceptos DIAN, modalidades de importación), construido íntegramente sobre Databricks con una arquitectura medallion, Unity Catalog, Vector Search y Model Serving.

El agente responde consultas jurídicas fundamentándose únicamente en los artículos recuperados de la base normativa (RAG), valida que las preguntas pertenezcan al dominio aduanero y rechaza consultas fuera de alcance.

## Arquitectura

```
PDFs DIAN (Decreto 1165/2019 y afines)
        │
        ▼
┌─────────────────────── 1-RAG ───────────────────────┐
│ Bronze (ingesta cruda de PDFs)                      │
│   → Silver (artículos normativos fragmentados)       │
│   → Gold (artículos con embeddings 1024-dim)         │
│   → Vector Search (índice delta-sync)               │
└─────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────── 2- AI Agents ──────────────────┐
│ agent.py (ToolCallingAgent, mlflow.pyfunc)          │
│   LLM: databricks-gpt-oss-120b                     │
│   Herramientas: UC Functions + Vector Search       │
│   Validación de dominio + límites de contexto       │
└─────────────────────────────────────────────────────┘
        │
        ▼
  3- Evaluación (mlflow.genai.evaluate)
        │
        ▼
  4- Despliegue (Model Serving: impbot_endpoint)
     y Monitoreo en línea
```

## Estructura del repositorio

| Carpeta | Contenido |
| --- | --- |
| `1-RAG/` | Pipeline de datos: ingesta Bronze, preparación Silver, embeddings Gold y creación del índice Vector Search. |
| `2- AI Agents/` | Desarrollo del agente: `Driver` (autoría, pruebas, logging MLflow y registro en UC) y `2.3- Agents with UC Functions`. El módulo `agent.py` se genera desde el `%%writefile` del Driver. |
| `3- Gen AI Evaluation/` | Evaluación de calidad del agente con `mlflow.genai.evaluate` (groundedness, relevancia, seguridad). |
| `4- Gen AI Deployment/` | Despliegue en `impbot_endpoint` y monitoreo en línea. |
| `Includes/` | Configuración compartida: `00_Global_Config` (variables globales), `01_Environment_Setup`, `02_Utilities`, `03_Schemas`, `04_Prompts`. |

## Recursos de Databricks

* **Tablas (Unity Catalog, `workspace.default`)**
  * Bronze: ingesta cruda de los PDFs de normativa.
  * `silver_articulos_normativos`: artículos normativos fragmentados.
  * `gold_embeddings_juridicos`: artículos con embeddings (1024 dimensiones).
* **Índice de Vector Search**: `workspace.default.idx_modalidades_importacion` (delta-sync, endpoint `vs_endpoint`).
* **Funciones UC**: `workspace.default.get_articulo`, `get_articulos_por_tema`, `get_documento`.
* **Endpoints de foundation models**
  * Chat: `databricks-gpt-oss-120b`.
  * Embeddings: `databricks-qwen3-embedding-0-6b`.
* **Modelo registrado**: `workspace.default.impbot_agent` (MLflow pyfunc, con recursos para autenticación de paso en serving).
* **Endpoint de serving**: `impbot_endpoint` (CPU Small, scale-to-zero).

## El agente (`agent.py`)

`ToolCallingAgent` hereda de `mlflow.pyfunc.ResponsesAgent` y expone `predict` / `predict_stream`:

1. **Validación de dominio** — normaliza la pregunta y comprueba palabras clave aduaneras; fuera de dominio responde con un mensaje de alcance limitado.
2. **System prompt en español** — reglas obligatorias (sin invenciones, citar artículos, máximo de palabras), sección COMPARACIONES para contrastar modalidades y reglas de uso de herramientas.
3. **Bucle de herramientas** — llama al LLM, ejecuta las herramientas solicitadas (UC Functions y búsqueda vectorial `buscar_normativa_aduanera`) y repite hasta obtener la respuesta final.
4. **Control de contexto** — trunca los resultados de herramientas para no saturar el contexto del modelo.

## Orden de ejecución

1. `Includes/00_Global_Config` — configuración compartida (variables de tablas, endpoints e índice).
2. `1-RAG/1.1A → 1.1B → 1.1C → Creating Vector` — pipeline de datos y creación del índice.
3. `2- AI Agents/2.3- Agents with UC Functions` — definición de las funciones UC.
4. `2- AI Agents/Driver` — genera `agent.py`, prueba el agente, registra el modelo en MLflow y lo registra en Unity Catalog.
5. `3- Gen AI Evaluation/3.1- Evaluation Techniques` — evaluación con jueces de MLflow.
6. `4- Gen AI Deployment/4.1- AI Model Deployment` — despliega la última versión del modelo en `impbot_endpoint`.
7. `4- Gen AI Deployment/4.2- Online Monitoring` — monitoreo de la conversaciones en línea.

## Notas

* `agent.py` es el artefacto desplegable y se regenera desde la celda `%%writefile` del Driver: toda edición debe hacerse en esa celda para que no se pierda al re-ejecutarla.
* El modelo se registra con dependencias de recursos (funciones UC, índice Vector Search y endpoint del LLM) para que Databricks inyecte credenciales de corta duración en el contenedor de serving.
* Endpoint en producción: respuestas no deterministas — el bucle de herramientas puede variar entre ejecuciones.
