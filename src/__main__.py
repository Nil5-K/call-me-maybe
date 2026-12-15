from .json_handler import get_functions, get_prompts
from .prompt_builder import encode_to_list
from .vocab import build_token_bytes
from .logits import constrained_decoding

from llm_sdk import Small_LLM_Model

import sys


def main() -> int:
    raw_functions = get_functions("data/input/functions_definition.json")
    raw_prompts = get_prompts("data/input/function_calling_tests.json")
    model = Small_LLM_Model()
    ids = encode_to_list(model, raw_functions, raw_prompts)
    tb = build_token_bytes(model)
    constrained_decoding(model, ids[0], tb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
