from .json_handler import get_functions, get_prompts
from .prompt_builder import encode_to_list
from .vocab import build_token_bytes
from .generator import generate_call
from .models import FunctionCall, FunctionDef

from llm_sdk import Small_LLM_Model

import sys
import os
import json


def write_calls_json(path: str, calls: list[FunctionCall]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in calls], f,
                  indent=2, ensure_ascii=False)


def main() -> int:
    functions = get_functions("data/input/functions_definition.json")
    prompts = get_prompts("data/input/function_calling_tests.json")
    model = Small_LLM_Model()
    ids = encode_to_list(model, functions, prompts)
    token_bytes = build_token_bytes(model)
    out_path = "data/output/function_calls.json"

    calls: list[FunctionCall] = []
    for i in range(len(prompts)):
        prompt = prompts[i].prompt
        call = generate_call(model, ids[i], token_bytes, functions, prompt)
        calls.append(call)
    write_calls_json(out_path, calls)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Interrupted")
    except Exception as e:
        sys.exit(f"Error: {e}")
