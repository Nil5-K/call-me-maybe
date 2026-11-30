from pydantic import TypeAdapter, ValidationError
from src.models import FunctionDef, PromptItem

import json


def get_functions(path: str) -> list[FunctionDef]:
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
