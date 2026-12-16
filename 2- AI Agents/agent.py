
import json
import warnings
from uuid import uuid4
from typing import Any, Callable, Generator, Optional

import mlflow
import openai
import backoff

from pydantic import BaseModel
from openai import OpenAI

from databricks.sdk import WorkspaceClient
from databricks_openai import (

    DatabricksOpenAI,

    UCFunctionToolkit,

    VectorSearchRetrieverTool

)

from unitycatalog.ai.core.base import (
    get_uc_function_client
)

from mlflow.entities import SpanType

from mlflow.pyfunc import (
    ResponsesAgent
)

from mlflow.types.responses import (

    ResponsesAgentRequest,

    ResponsesAgentResponse,

    ResponsesAgentStreamEvent,

    output_to_responses_items_stream,

    to_chat_completions_input

)

# ==================================================
# CONFIGURACION
# ==================================================

LLM_ENDPOINT_NAME = (
    "databricks-gpt-oss-120b"
)

# ==================================================
# PROMPT DEL SISTEMA
# ==================================================

SYSTEM_PROMPT = """

Eres ImpBot.

Especialista en:

- Decreto 1165 de 2019
- Régimen Aduanero Colombiano
- Modalidades de Importación
- Conceptos DIAN
- Franquicias
- Reimportación
- Entregas Urgentes

Reglas:

1. Nunca inventes normativa.
2. Usa únicamente la información recuperada.
3. Siempre cita artículos.
4. Si no encuentras soporte normativo,
   dilo explícitamente.

Formato:

1. Modalidad identificada

2. Fundamento normativo

3. Explicación jurídica

4. Requisitos

5. Riesgos

6. Recomendación final

"""

# ==================================================
# TOOL MODEL
# ==================================================

class ToolInfo(BaseModel):

    name: str

    spec: dict

    exec_fn: Callable


def create_tool_info(
    tool_spec,
    exec_fn_param=None
):

    tool_spec["function"].pop(
        "strict",
        None
    )

    tool_name = (
        tool_spec["function"]["name"]
    )

    udf_name = (
        tool_name.replace(
            "__",
            "."
        )
    )

    def exec_fn(**kwargs):

        try:

            function_result = (
                uc_function_client.execute_function(
                    function_name=udf_name,
                    parameters=kwargs
                )
            )

        except Exception as e:

            return str(e)

        if function_result.error:

            return (
                function_result.error
            )

        return (
            function_result.value
        )

    return ToolInfo(

        name=tool_name,

        spec=tool_spec,

        exec_fn=(
            exec_fn_param
            or
            exec_fn
        )
    )

# =====================**===========================
# UC FUNCTIONS
# =======================**=========================

TOOL_INFOS = []

UC_TOOL_NAMES = [

    "workspace.default.get_articulo",

    "workspace.default.get_articulos_por_tema",

    "workspace.default.get_documento",

    "workspace.default.recuperar_contexto_juridico"

]

uc_function_client = (
    get_uc_function_client()
)

uc_toolkit = UCFunctionToolkit(
    function_names=UC_TOOL_NAMES,
    client=uc_function_client
)

for tool_spec in uc_toolkit.tools:

    TOOL_INFOS.append(

        create_tool_info(
            tool_spec
        )
    )

# =======================**=========================
# VECTOR SEARCH
# ========================**========================

VECTOR_SEARCH_TOOLS = []

VECTOR_SEARCH_TOOLS.append(

    VectorSearchRetrieverTool(

        index_name=
            "workspace.default.idx_modalidades_importacion",

        text_column="texto_embedding",

        embedding_model_name="databricks-qwen3-embedding-0-6b",

        tool_description="""

Recupera artículos jurídicos relacionados con:

- Importación temporal
- Reimportación
- Franquicias
- Entregas urgentes
- Declaración especial
- Régimen aduanero colombiano

"""

    )

)

vs_openai_client = DatabricksOpenAI()

for vs_tool in VECTOR_SEARCH_TOOLS:

    TOOL_INFOS.append(

        create_tool_info(

            vs_tool.tool,

            lambda **kwargs: vs_tool.execute(
                openai_client=vs_openai_client,
                **kwargs
            )

        )

    )

# ==================**==============================
# AGENTE
# ==========================**======================

class ToolCallingAgent(
    ResponsesAgent
):
    def __init__(

        self,

        llm_endpoint,

        tools

    ):

        self.llm_endpoint = (
            llm_endpoint
        )

        self.workspace_client = (
            WorkspaceClient()
        )

        self.model_serving_client = (
            DatabricksOpenAI()
        )

        self._tools_dict = {

            t.name: t

            for t in tools

        }

    def get_tool_specs(
        self
    ):

        return [

            t.spec

            for t in self._tools_dict.values()

        ]

    @mlflow.trace(
         span_type=SpanType.TOOL
    )
    def execute_tool(

        self,

        tool_name,

        args

    ):

        if (

            tool_name
            not in
            self._tools_dict

        ):

            tool_name = (

                next(
                    k
                    for k in self._tools_dict
                    if k.replace("__", "_")
                    == tool_name.replace("__", "_")
                )

            )

        return (

            self._tools_dict[
                tool_name
            ]

            .exec_fn(
                **args
            )

        )

    def call_llm(
        self,
        messages
    ):

        with warnings.catch_warnings():

            warnings.filterwarnings(
                "ignore"
            )

            for chunk in (

                self.model_serving_client

                    .chat.completions.create(

                    model=self.llm_endpoint,

                    messages=
                    to_chat_completions_input(
                        messages
                        ),

                    tools=
                    self.get_tool_specs(),

                    stream=True

                )

                ):

                chunk_dict = (
                    chunk.to_dict()
                )

                if len(

                    chunk_dict.get(
                        "choices",
                        []
                    )

                    ) > 0:

                    yield chunk_dict

    def handle_tool_call(

        self,

        tool_call,

        messages

    ):

        try:

            args = json.loads(

                tool_call.get(
                    "arguments"
                )

                )

        except:

            args = {}

        result = str(
            self.execute_tool(

                tool_name=
                    tool_call["name"],

                    args=args

            )

        )

        tool_call_output = (

            self.create_function_call_output_item(

                tool_call["call_id"],

                result

            )

        )

        messages.append(
            tool_call_output
        )

        return ResponsesAgentStreamEvent(

            type=
            "response.output_item.done",

            item=
            tool_call_output

        )

    def call_and_run_tools(

        self,

        messages,

        max_iter=10

    ):

        for _ in range(max_iter):

            last_msg = messages[-1]

            if (

                last_msg.get("role")

                ==

                "assistant"

            ):

                return

            elif (

                last_msg.get("type")

                ==

                "function_call"

            ):

                yield self.handle_tool_call(

                    last_msg,

                    messages

                )

            else:

                yield from (

                    output_to_responses_items_stream(

                        chunks=
                        self.call_llm(
                            messages
                        ),

                        aggregator=
                        messages

                    )

                )

    def predict(
        self,
        request
    ):

        outputs = [

            event.item

            for event in

            self.predict_stream(
                request
            )

            if

            event.type

            ==

            "response.output_item.done"

        ]

        return ResponsesAgentResponse(
            output=outputs
        )

    def predict_stream(
        self,
        request
    ):

        messages = (

            to_chat_completions_input(

                [

                    i.model_dump()

                    for i

                    in request.input

                ]

            )

        )

        messages.insert(

            0,

            {

                "role":"system",

                "content":
                SYSTEM_PROMPT

            }

        )

        yield from (

            self.call_and_run_tools(
                messages
            )

        )

# ==================================================
# REGISTRAR AGENTE
# ==================================================

mlflow.openai.autolog()

AGENT = ToolCallingAgent(

    llm_endpoint=
    LLM_ENDPOINT_NAME,

    tools=
    TOOL_INFOS

)

mlflow.models.set_model(
    AGENT
)
