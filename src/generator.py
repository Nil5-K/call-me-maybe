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

    def ask(kind: str, end: bytes, options: list[bytes]) -> str:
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
