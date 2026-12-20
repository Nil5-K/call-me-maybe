"""Build the chat prompt and turn it into token ids."""

from .models import FunctionDef, PromptItem
from llm_sdk import Small_LLM_Model


def build_prompt(functions: list[FunctionDef], prompt: str) -> str:
    """Render the chat prompt for one request.

    The prompt follows the Qwen3 chat template. The system message lists
    every function as ``- name(param: type, ...): description``. An empty
    think block is added so that the model answers directly.

    Args:
        functions: Available function definitions.
        prompt: The user's request.

    Returns:
        The complete prompt text, ready to be tokenized.
    """
    lines: list[str] = []

    for f in functions:
        params = ", ".join(
            f"{name}: {ps.type}" for name, ps in f.parameters.items()
        )
        lines.append(f"- {f.name}({params}): {f.description}")
    functions_list = "\n".join(lines)
    return (
        "<|im_start|>system\n"
        "You are a function calling assistant. "
        "Pick the best function for the request and extract its arguments.\n"
        f"Available functions:\n{functions_list}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )


def encode_to_list(
        model: Small_LLM_Model,
        functions: list[FunctionDef],
        prompts: list[PromptItem]
        ) -> list[list[int]]:
    """Build and tokenize the chat prompt of every request.

    Args:
        model: Model whose tokenizer is used.
        functions: Available function definitions.
        prompts: The requests to tokenize.

    Returns:
        One list of token ids per request, in the same order.
    """
    results = []

    for i in range(len(prompts)):
        prompt = build_prompt(functions, prompts[i].prompt)
        tensor = model.encode(prompt)
        ids = tensor.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        results.append(ids)
    return results
