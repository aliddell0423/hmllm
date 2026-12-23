from collections.abc import Iterable
from pathlib import Path

import numpy as np

from data_tools.fast_tokenizer import FastBPETokenizer


def tokenize_corpus(
    texts: Iterable[str],
    tokenizer: FastBPETokenizer,
    output_path: str | Path,
) -> int:
    total_tokens = 0
    with open(output_path, "wb") as f:
        for text in texts:
            encoded = tokenizer.encode(text)
            encoded.append(tokenizer.eos_token_id)
            array = np.asarray(encoded, dtype=np.uint16)
            array.tofile(f)
            total_tokens += array.size
    return total_tokens
