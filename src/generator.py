"""Build one function call by constrained decoding."""

from .logits import OPEN_QUOTE, fill_gap
from .models import FunctionCall, FunctionDef
from llm_sdk import Small_LLM_Model

import json
from typing import Any


def generate_call(
        model: Small_LLM_Model,
        prompt_ids: list[int],
        token_bytes: dict[int, bytes],
        functions: list[FunctionDef],
        prompt: str
        ) -> FunctionCall:
    """Generate the function call for one prompt.

    This function writes the JSON skeleton itself
    (``{"name": "...", "parameters": {...}}``). The model only fills the
    gaps: first the function name, restricted to the defined names, then
    each parameter value in definition order, restricted to the grammar
    of its declared type.

    Args:
        model: Loaded model that provides the next-token logits.
        prompt_ids: Token ids of the chat prompt for this request.
        token_bytes: Mapping from token id to the raw bytes of the token.
        functions: Available function definitions.
        prompt: Original request, stored unchanged in the result.

    Returns:
        The chosen function name and its parsed arguments.

    Raises:
        ValueError: If no allowed token is left while filling a value.
    """

    def ask(kind: str, end: bytes, options: list[bytes]) -> str:
        """Fill one gap that follows the answer written so far.

        Args:
            kind: Gap type: ``choice``, ``quoted``, ``number`` or
                ``integer``.
            end: Bytes that terminate the value.
            options: Allowed values of a ``choice`` gap, else empty.

        Returns:
            The generated text of the gap.
        """
        ids = prompt_ids + model.encode(answer)[0].tolist()
        return fill_gap(model, ids, token_bytes, kind, end, options)

    answer = '{"name": "'
    name = ask("choice", b'"', [f.name.encode() for f in functions])
    function = functions[0]
    for f in functions:
        if f.name == name:
            function = f
            break
    answer += name + '", "parameters": {'
    params: dict[str, Any] = {}
    for key, spec in function.parameters.items():
        answer += json.dumps(key) + ":"
        if spec.type == "string":
            raw = ask("quoted", b'"', [])[len(OPEN_QUOTE):]
            params[key] = json.loads('"' + raw + '"')
            answer += ' "' + raw + '"'
        else:
            if spec.type == "boolean":
                raw = ask("choice", b",} \n", [b" true", b" false"])
            else:
                raw = ask(spec.type, b",} \n", [])
            params[key] = json.loads(raw)
            if spec.type == "number":
                params[key] = float(params[key])
            answer += raw
        answer += ", "
    return FunctionCall(prompt=prompt, name=name, parameters=params)
