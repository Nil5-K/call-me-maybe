"""Grammar checks and token-by-token constrained decoding of one value."""

from llm_sdk import Small_LLM_Model

import numpy as np

MAX_TOKENS = 200
OPEN_QUOTE = b' "'


def check_number(text: bytes, allow_dot: bool) -> tuple[bool, bool]:
    """Check text against the number grammar.

    The grammar is: an optional leading space, an optional minus sign,
    digits without leading zeros and, if allowed, a fractional part.

    Args:
        text: Bytes generated so far for the value.
        allow_dot: Whether a fractional part is allowed (``number``) or
            not (``integer``).

    Returns:
        A pair ``(can_continue, is_complete)``: whether ``text`` is a
        valid prefix of a number, and whether it already is a complete
        number.
    """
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
    """Check text against the contents of a JSON string.

    ``text`` is the part between the quotes. An unescaped double quote,
    a control character (below 32) and an invalid escape sequence are
    rejected.

    Args:
        text: Bytes generated so far, without the quotes.

    Returns:
        A pair ``(can_continue, is_complete)``: whether ``text`` is a
        valid prefix, and whether it is complete, which is the case
        unless it ends in a lone backslash.
    """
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
    """Check a string value that starts with its opening quote.

    The text must begin with ``OPEN_QUOTE`` (a space and a double quote),
    followed by valid string contents. The closing quote is not part of
    the text, it is the terminator of the value.

    Args:
        text: Bytes generated so far, including the opening quote.

    Returns:
        A pair ``(can_continue, is_complete)``, see ``check_string``.
    """
    n = len(OPEN_QUOTE)
    if len(text) < n:
        return OPEN_QUOTE.startswith(text), False
    if not text.startswith(OPEN_QUOTE):
        return False, False
    return check_string(text[n:])


def can_continue(kind: str, text: bytes, options: list[bytes]) -> bool:
    """Tell whether text is a valid prefix of a value of the given kind.

    Args:
        kind: Gap type: ``choice``, ``number``, ``integer`` or ``quoted``.
            Any other kind is checked as the contents of a JSON string.
        text: Bytes generated so far for the value.
        options: Allowed values of a ``choice`` gap, else unused.

    Returns:
        True if ``text`` can still grow into a valid value.
    """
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
    """Tell whether text is already a complete value of the given kind.

    Args:
        kind: Gap type, see ``can_continue``.
        text: Bytes generated so far for the value.
        options: Allowed values of a ``choice`` gap, else unused.

    Returns:
        True if ``text`` is a finished, valid value.
    """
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
    """Test whether a candidate token is allowed after the text so far.

    If the token contains a terminator byte and the text before it
    already completes the value, the token is accepted and the value ends
    there. The rest of the token is dropped. Otherwise the token is
    accepted if the extended text is still a valid prefix.

    Args:
        kind: Gap type, see ``can_continue``.
        text: Bytes generated so far for the value.
        token: Raw bytes of the candidate token.
        options: Allowed values of a ``choice`` gap, else unused.
        end: Bytes that terminate the value.

    Returns:
        A tuple ``(accepted, done, new_text)``. ``done`` is True if the
        value ended inside the token. ``new_text`` is the text of the
        value including the token, and is only meaningful if ``accepted``
        is True.
    """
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
    """Generate one value token by token under a grammar constraint.

    At each step the tokens are tried in order of decreasing logit. A
    token that would make the value invalid is masked with ``-inf`` and
    the next best one is tried. Generation stops when a token terminates
    a complete value. After ``MAX_TOKENS`` tokens the text is cut back to
    the longest complete value.

    Args:
        model: Model that provides the next-token logits.
        ids: Context token ids: the prompt plus the answer so far.
        token_bytes: Mapping from token id to the raw bytes of the token.
        kind: Gap type, see ``can_continue``.
        end: Bytes that terminate the value.
        options: Allowed values of a ``choice`` gap, else empty.

    Returns:
        The generated value as text. For ``quoted`` gaps it includes the
        opening quote.

    Raises:
        ValueError: If every token is masked, so no valid token is left.
    """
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
