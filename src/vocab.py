from llm_sdk import Small_LLM_Model
from .json_handler import get_vocab_file


def unicode_to_byte() -> dict[str, int]:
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
