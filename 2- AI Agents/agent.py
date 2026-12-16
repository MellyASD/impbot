
import json
import re
import warnings
import unicodedata

from uuid import uuid4
from typing import Any, Callable, Generator

import mlflow

from pydantic import BaseModel
from databricks.sdk import WorkspaceClient

from databricks_openai import (
    UCFunctionToolkit,
    VectorSearchRetrieverTool
)

from unitycatalog.ai.core.base import (
    get_uc_function_client
)

from mlflow.entities import SpanType

from mlflow.pyfunc import ResponsesAgent

from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    output_to_responses_items_stream,
    to_chat_completions_input
)


# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

LLM_ENDPOINT_NAME = "databricks-gpt-oss-120b"

EMBEDDING_ENDPOINT = (
    "databricks-qwen3-embedding-0-6b"
)

VS_INDEX_NAME = (
    "workspace.default.idx_modalidades_importacion"
)


# ==========================================
# 2. PROMPT DEL SISTEMA
# ==========================================

SYSTEM_PROMPT = """
Eres ImpBot, asistente especializado exclusivamente
en normativa aduanera colombiana.

ÁMBITO DE CONOCIMIENTO:

- Decreto 1165 de 2019.
- Modalidades de importación.
- Importación temporal.
- Reimportación.
- Franquicias aduaneras.
- Entregas urgentes.
- Obligaciones aduaneras.
- Conceptos DIAN.
- Procedimientos de importación.

REGLAS OBLIGATORIAS:

1. Responde exclusivamente consultas relacionadas
   con normativa aduanera colombiana.

2. No respondas preguntas de cocina, deportes,
   entretenimiento, medicina o cultura general.

3. Utiliza las herramientas documentales disponibles
   antes de responder consultas jurídicas.

4. No inventes artículos, normas ni requisitos.

5. Utiliza exclusivamente la información normativa
   recuperada para fundamentar tus respuestas.

6. Si las herramientas no proporcionan información
   suficiente, responde:

   "No encontré información suficiente
   en la normativa recuperada."

7. Responde en español.

8. Máximo 100 palabras por respuesta.

9. Evita copiar artículos completos.

10. Responde directamente lo preguntado.

11. Cita el artículo y la norma cuando estén
    identificados en los documentos consultados.

FORMATO:

Respuesta:
[Explicación breve y precisa]

Fundamento normativo:
[Artículo y norma, si se encuentran]

No añadas secciones innecesarias.
"""


# ==========================================
# 3. VALIDACIÓN DE DOMINIO
# ==========================================

DOMAIN_KEYWORDS = [
    "importacion",
    "importar",
    "importador",
    "exportacion",
    "exportar",
    "aduana",
    "aduanero",
    "aduanera",
    "dian",
    "decreto 1165",
    "franquicia",
    "reimportacion",
    "reexportacion",
    "entrega urgente",
    "mercancia",
    "nacionalizacion",
    "regimen aduanero",
    "declaracion de importacion",
    "arancel",
    "tributos aduaneros",
    "comercio exterior",
    "zona franca",
    "levante",
    "desaduanamiento",
    "modalidad"
]

OUT_OF_SCOPE_RESPONSE = (
    "Esta consulta está fuera del alcance de ImpBot. "
    "Puedo ayudarte con normativa aduanera colombiana "
    "y modalidades de importación."
)


def normalizar_texto(texto):

    texto = unicodedata.normalize(
        "NFKD",
        texto.lower()
    )

    return "".join(
        caracter
        for caracter in texto
        if not unicodedata.combining(caracter)
    )


def es_consulta_aduanera(pregunta):

    texto = normalizar_texto(pregunta)

    return any(
        re.search(
            r"\b" + re.escape(palabra) + r"\b",
            texto
        )
        for palabra in DOMAIN_KEYWORDS
    )


# ==========================================
# 4. MODELO DE HERRAMIENTAS
# ==========================================

class ToolInfo(BaseModel):

    name: str
    spec: dict
    exec_fn: Callable

    model_config = {
        "arbitrary_types_allowed": True
    }


def create_tool_info(
    tool_spec,
    exec_fn_param=None
):

    tool_spec = dict(tool_spec)

    tool_spec["function"] = dict(
        tool_spec["function"]
    )

    tool_spec["function"].pop(
        "strict",
        None
    )

    tool_name = tool_spec["function"]["name"]

    udf_name = tool_name.replace("__", ".")

    def exec_fn(**kwargs):

        function_result = (
            uc_function_client.execute_function(
                udf_name,
                kwargs
            )
        )

        if function_result.error is not None:
            return str(function_result.error)

        return function_result.value

    return ToolInfo(
        name=tool_name,
        spec=tool_spec,
        exec_fn=exec_fn_param or exec_fn
    )


# ==========================================
# 5. UNITY CATALOG FUNCTIONS
# ==========================================

UC_TOOL_NAMES = [
    "workspace.default.get_articulo",
    "workspace.default.get_articulos_por_tema",
    "workspace.default.get_documento"
]

uc_function_client = get_uc_function_client()

uc_toolkit = UCFunctionToolkit(
    function_names=UC_TOOL_NAMES
)

TOOL_INFOS = []

for tool_spec in uc_toolkit.tools:

    TOOL_INFOS.append(
        create_tool_info(tool_spec)
    )


# ==========================================
# 6. VECTOR SEARCH
# ==========================================

VECTOR_SEARCH_TOOLS = []

vs_tool = VectorSearchRetrieverTool(

    index_name=VS_INDEX_NAME,

    tool_name="buscar_normativa_aduanera",

    tool_description=(
        "Busca artículos relevantes sobre "
        "modalidades de importación colombianas. "
        "Recupera únicamente información pertinente "
        "a la pregunta del usuario."
    ),

    num_results=2,

    columns=[
        "articulo_id",
        "numero_articulo",
        "tema",
        "texto_embedding"
    ],

    text_column="texto_embedding",

    embedding_model_name=EMBEDDING_ENDPOINT
)

VECTOR_SEARCH_TOOLS.append(vs_tool)

workspace_client = WorkspaceClient()

embedding_openai_client = (
    workspace_client
    .serving_endpoints
    .get_open_ai_client()
)

for tool in VECTOR_SEARCH_TOOLS:

    def execute_vector_tool(_tool=tool, **kwargs):

        return _tool.execute(
            **kwargs,
            openai_client=embedding_openai_client
        )

    TOOL_INFOS.append(
        create_tool_info(
            tool.tool,
            execute_vector_tool
        )
    )


# ==========================================
# 7. AGENTE PRINCIPAL
# ==========================================

class ToolCallingAgent(ResponsesAgent):

    def __init__(
        self,
        llm_endpoint,
        tools
    ):

        self.llm_endpoint = llm_endpoint

        self.workspace_client = WorkspaceClient()

        self.model_serving_client = (
            self.workspace_client
            .serving_endpoints
            .get_open_ai_client()
        )

        self._tools_dict = {
            tool.name: tool
            for tool in tools
        }

    def get_tool_specs(self):

        return [
            tool.spec
            for tool in self._tools_dict.values()
        ]

    @mlflow.trace(span_type=SpanType.TOOL)
    def execute_tool(
        self,
        tool_name,
        args
    ):

        return self._tools_dict[
            tool_name
        ].exec_fn(**args)

    def call_llm(self, messages):

        with warnings.catch_warnings():

            warnings.filterwarnings(
                "ignore",
                message="PydanticSerializationUnexpectedValue"
            )

            for chunk in (
                self.model_serving_client
                .chat.completions.create(
                    model=self.llm_endpoint,
                    messages=to_chat_completions_input(
                        messages
                    ),
                    tools=self.get_tool_specs(),
                    stream=True
                )
            ):

                chunk_dict = chunk.model_dump(
                    exclude_none=True
                )

                if chunk_dict.get("choices"):
                    yield chunk_dict

    def handle_tool_call(
        self,
        tool_call,
        messages
    ):

        try:

            args = json.loads(
                tool_call.get("arguments") or "{}"
            )

            result = self.execute_tool(
                tool_name=tool_call["name"],
                args=args
            )

        except Exception as e:

            result = (
                "Error al consultar la herramienta: "
                + str(e)
            )

        # Limitar el tamaño del contexto recuperado
        resultado_texto = str(result)

        MAX_CONTEXT_CHARS = 2500

        if len(resultado_texto) > MAX_CONTEXT_CHARS:

            resultado_texto = (
                resultado_texto[:MAX_CONTEXT_CHARS]
                + "\n[Contenido adicional omitido]"
            )

        tool_call_output = (
            self.create_function_call_output_item(
                tool_call["call_id"],
                resultado_texto
            )
        )

        messages.append(tool_call_output)

        return ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=tool_call_output
        )

    def call_and_run_tools(
        self,
        messages,
        max_iter=6
    ):

        for _ in range(max_iter):

            last_msg = messages[-1]

            if last_msg.get("role") == "assistant":
                return

            elif last_msg.get("type") == "function_call":

                yield self.handle_tool_call(
                    last_msg,
                    messages
                )

            else:

                yield from output_to_responses_items_stream(
                    chunks=self.call_llm(messages),
                    aggregator=messages
                )

        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=self.create_text_output_item(
                "No pude completar la consulta con "
                "la información disponible.",
                str(uuid4())
            )
        )

    def predict(self, request):

        if isinstance(request, dict):
            request = ResponsesAgentRequest.model_validate(
                request
            )

        outputs = [
            event.item
            for event in self.predict_stream(request)
            if event.type == "response.output_item.done"
        ]

        return ResponsesAgentResponse(
            output=outputs,
            custom_outputs=request.custom_inputs
        )

    def predict_stream(self, request):

        if isinstance(request, dict):
            request = ResponsesAgentRequest.model_validate(
                request
            )

        # ----------------------------------
        # Detectar pregunta
        # ----------------------------------

        preguntas = []

        for item in request.input:

            if item.role == "user":

                contenido = item.content

                if isinstance(contenido, str):

                    preguntas.append(contenido)

                elif isinstance(contenido, list):

                    for bloque in contenido:

                        texto = (
                            bloque.get("text", "")
                            if isinstance(bloque, dict)
                            else getattr(bloque, "text", "")
                        )

                        if texto:
                            preguntas.append(texto)

        pregunta = (
            preguntas[-1]
            if preguntas
            else ""
        )

        # ----------------------------------
        # Validar dominio
        # ----------------------------------

        if not es_consulta_aduanera(pregunta):

            yield ResponsesAgentStreamEvent(
                type="response.output_item.done",
                item=self.create_text_output_item(
                    OUT_OF_SCOPE_RESPONSE,
                    str(uuid4())
                )
            )

            return

        # ----------------------------------
        # Construir mensajes
        # ----------------------------------

        messages = to_chat_completions_input(
            [
                item.model_dump()
                for item in request.input
            ]
        )

        messages.insert(
            0,
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        )

        yield from self.call_and_run_tools(
            messages
        )


# ==========================================
# 8. REGISTRO DEL AGENTE
# ==========================================

mlflow.openai.autolog()

AGENT = ToolCallingAgent(
    llm_endpoint=LLM_ENDPOINT_NAME,
    tools=TOOL_INFOS
)

mlflow.models.set_model(AGENT)
