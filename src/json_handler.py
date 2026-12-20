"""Load and validate the input files."""

from pydantic import TypeAdapter, ValidationError
from src.models import FunctionDef, PromptItem

import json


def get_functions(path: str) -> list[FunctionDef]:
    """Load and validate the function definitions.

    Args:
        path: Path to the JSON file with the function definitions.

    Returns:
        The validated function definitions.

    Raises:
        SystemExit: If the file cannot be read, is not valid JSON, or
            does not have the expected structure.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
            return TypeAdapter(list[FunctionDef]).validate_python(data)
    except (FileNotFoundError, OSError):
        raise SystemExit(f"Error: file not found {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(
            f"""Error: invalid JSON in {path}
             (line {e.lineno}, col {e.colno}): {e.msg}"""
            )
    except ValidationError as e:
        raise SystemExit(f"Error: wrong structure in {path}:\n{e}")


def get_prompts(path: str) -> list[PromptItem]:
    """Load and validate the prompts.

    Args:
        path: Path to the JSON file with the prompts.

    Returns:
        The validated prompts.

    Raises:
        SystemExit: If the file cannot be read, is not valid JSON, or
            does not have the expected structure.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
            return TypeAdapter(list[PromptItem]).validate_python(data)
    except (FileNotFoundError, OSError):
        raise SystemExit(f"Error: file not found {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(
            f"Error: invalid JSON in {path} "
            f"(line {e.lineno}, col {e.colno}): {e.msg}"
        )
    except ValidationError as e:
        raise SystemExit(f"Error: wrong structure in {path}:\n{e}")


def get_vocab_file(path: str) -> dict[str, int]:
    """Load the vocabulary file of the tokenizer.

    Args:
        path: Path to the ``vocab.json`` of the model.

    Returns:
        Mapping from the token string to its token id.

    Raises:
        SystemExit: If the file cannot be read or is not valid JSON.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data: dict[str, int] = json.load(f)
            return data
    except (FileNotFoundError, OSError):
        raise SystemExit(f"Error: file not found {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(
            f"Error: invalid JSON in {path} "
            f"(line {e.lineno}, col {e.colno}): {e.msg}"
        )
