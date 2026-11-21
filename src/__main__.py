from .utils.json_handler import get_functions, get_prompts
from .prompt import encode_to_list
from llm_sdk import Small_LLM_Model

import sys


def main() -> int:
    model = Small_LLM_Model()
    raw_functions = get_functions("data/input/functions_definition.json")
    raw_prompts = get_prompts("data/input/function_calling_tests.json")

    print(encode_to_list(model, raw_functions, raw_prompts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
