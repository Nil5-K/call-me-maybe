"""Command-line entry point: translate prompts into function calls."""

from .json_handler import get_functions, get_prompts
from .prompt_builder import encode_to_list
from .vocab import build_token_bytes
from .generator import generate_call
from .models import FunctionCall

from llm_sdk import Small_LLM_Model

import sys
import os
import json
import argparse


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Returns:
        The parsed arguments with the paths ``functions_definition``,
        ``input`` and ``output``.
    """
    parser = argparse.ArgumentParser(prog="src")

    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_calls.json")
    return parser.parse_args()


def write_calls_json(path: str, calls: list[FunctionCall]) -> None:
    """Write the generated function calls to a JSON file.

    The parent directory is created if it does not exist.

    Args:
        path: Destination file.
        calls: Function calls to write, in prompt order.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in calls], f,
                  indent=2, ensure_ascii=False)


def main() -> int:
    """Run the pipeline: load inputs, generate the calls, write the output.

    A prompt for which no call can be generated is reported on stderr and
    skipped, so one failure does not discard the other results.

    Returns:
        The exit code, 0 on success.

    Raises:
        SystemExit: If an input file cannot be loaded or if no functions
            or no prompts are defined.
    """
    args = parse_args()
    functions = get_functions(args.functions_definition)
    if not functions:
        raise SystemExit("Error: no functions defined")
    prompts = get_prompts(args.input)
    if not prompts:
        raise SystemExit("Error: no prompts defined")
    model = Small_LLM_Model()
    ids = encode_to_list(model, functions, prompts)
    token_bytes = build_token_bytes(model)

    calls: list[FunctionCall] = []
    for i in range(len(prompts)):
        prompt = prompts[i].prompt
        try:
            call = generate_call(model, ids[i], token_bytes, functions, prompt)
        except (ValueError, RuntimeError) as e:
            print(f"Error: {e} on prompt {prompt!r}", file=sys.stderr)
            continue
        calls.append(call)
    write_calls_json(args.output, calls)
    print(f"Wrote {len(calls)} calls to {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Interrupted")
    except Exception as e:
        sys.exit(f"Error: {e}")
