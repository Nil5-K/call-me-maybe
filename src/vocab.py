"""Map token ids to the raw bytes they stand for."""

from llm_sdk import Small_LLM_Model
from .json_handler import get_vocab_file


def unicode_to_byte() -> dict[str, int]:
    """Build the inverse of the GPT-2 byte-to-unicode table.

    Byte-level BPE vocabularies write every byte as one printable unicode
    character. Printable bytes stand for themselves. The others (0 to 32,
    127 to 160 and 173) are shifted to the characters from ``chr(256)`` on.

    Returns:
        Mapping from the unicode character used in the vocabulary to the
        byte value it stands for.
    """
    i = 0
    bad = 256
    table: dict[str, int] = {}

    while i < 256:
        if i <= 32 or i >= 127 and i <= 160 or i == 173:
            table[chr(bad)] = i
            bad += 1
        else:
            table[chr(i)] = i
        i += 1
    return table


def build_token_bytes(model: Small_LLM_Model) -> dict[int, bytes]:
    """Build the table from token id to the raw bytes of the token.

    Reads the vocabulary file of the model and converts every token
    string back to bytes with ``unicode_to_byte``.

    Args:
        model: Model that provides the path to its vocabulary file.

    Returns:
        Mapping from token id to the bytes of that token.
    """
    path = model.get_path_to_vocab_file()
    vocab = get_vocab_file(path)
    table = unicode_to_byte()
    res: dict[int, bytes] = {}

    for token, token_id in vocab.items():
        b = bytes(0)
        for t in token:
            b += bytes([table[t]])
        res[token_id] = b
    return res
