from .utils.json_handler import JSON_Handler

import sys


def main() -> int:
    jh = JSON_Handler()
    prompts = jh.get_prompts("data/input/function_calling_tests.json")
    functions = jh.get_functions("data/input/functions_definition.json")
    print(prompts, "\n")
    print(functions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
