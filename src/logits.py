from llm_sdk import Small_LLM_Model

import numpy as np

MAX_TOKENS = 200
OPEN_QUOTE = b' "'


def check_number(text: bytes, allow_dot: bool) -> tuple[bool, bool]:
    n = len(text)
    i = 0

    if i < n and text[i] == ord(" "):
        i += 1
    if i < n and text[i] == ord("-"):
        i += 1
    start = i
    while i < n and text[i] in b"0123456789":
        i += 1
    if i == start:
        return i == n, False
    if text[start] == ord("0") and i - start > 1:
        return False, False
    if i == n:
        return True, True
    if not allow_dot or text[i] != ord("."):
        return False, False
    i += 1
    start = i
    while i < n and text[i] in b"0123456789":
        i += 1
    return i == n, i == n and i > start


def check_string(text: bytes) -> tuple[bool, bool]:
    n = len(text)
    i = 0

    while i < n:
        if text[i] == ord('"') or text[i] < 32:
            return False, False
        if text[i] == ord("\\"):
            if i + 1 == n:
                return True, False
            if text[i + 1] not in b'"\\/bfnrt':
                return False, False
            i += 1
        i += 1
    return True, True


def check_quoted(text: bytes) -> tuple[bool, bool]:
    n = len(OPEN_QUOTE)
    if len(text) < n:
        return OPEN_QUOTE.startswith(text), False
    if not text.startswith(OPEN_QUOTE):
        return False, False
    return check_string(text[n:])


def can_continue(kind: str, text: bytes, options: list[bytes]) -> bool:
    if kind == "choice":
        return any(o.startswith(text) for o in options)
    if kind == "number":
        return check_number(text, True)[0]
    if kind == "integer":
        return check_number(text, False)[0]
    if kind == "quoted":
        return check_quoted(text)[0]
    return check_string(text)[0]


def is_complete(kind: str, text: bytes, options: list[bytes]) -> bool:
    if kind == "choice":
        return text in options
    if kind == "number":
        return check_number(text, True)[1]
    if kind == "integer":
        return check_number(text, False)[1]
    if kind == "quoted":
        return check_quoted(text)[1]
    return check_string(text)[1]


def try_token(
        kind: str, text: bytes, token: bytes, options: list[bytes], end: bytes
        ) -> tuple[bool, bool, bytes]:
    for i in range(len(token)):
        if token[i] in end and is_complete(kind, text + token[:i], options):
            return True, True, text + token[:i]
    new = text + token
    return token != b"" and can_continue(kind, new, options), False, new


def fill_gap(
        model: Small_LLM_Model,
        ids: list[int],
        token_bytes: dict[int, bytes],
        kind: str,
        end: bytes,
        options: list[bytes]
        ) -> str:
    ids = list(ids)
    text = b""

    for _ in range(MAX_TOKENS):
        logits = np.array(model.get_logits_from_input_ids(ids))
        while True:
            best = int(np.argmax(logits))
            if logits[best] == -np.inf:
                raise ValueError("no valid token left")
            ok, done, new = try_token(
                kind, text, token_bytes.get(best, b""), options, end)
            if ok:
                break
            logits[best] = -np.inf
        text = new
        if done:
            return text.decode("utf-8", errors="replace")
        ids.append(best)
    while text and not is_complete(kind, text, options):
        text = text[:-1]
    return text.decode("utf-8", errors="replace")
