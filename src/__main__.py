from .utils.json_handler import get_functions, get_prompts
from .tokenizer import encode_to_list
from .logits import build_token_bytes

from llm_sdk import Small_LLM_Model

import sys


def main() -> int:
    model = Small_LLM_Model()
    raw_functions = get_functions("data/input/functions_definition.json")
    raw_prompts = get_prompts("data/input/function_calling_tests.json")
    ids = encode_to_list(model, raw_functions, raw_prompts)
    tb = build_token_bytes(model)
    print(ids)
    print("\n\n", tb[279])
    return 0


if __name__ == "__main__":
    sys.exit(main())
