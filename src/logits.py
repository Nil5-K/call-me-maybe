from llm_sdk import Small_LLM_Model

import numpy as np


def constrained_decoding(
        model: Small_LLM_Model,
        e_prompt: list[int],
        token_bytes: dict[int, bytes]
        ):
    pass