from collections.abc import Iterable
from pathlib import Path

import numpy as np

from data_tools.fast_tokenizer import FastBPETokenizer


def tokenize_corpus(
    texts: Iterable[str],
    tokenizer: FastBPETokenizer,
    output_path: str | Path,
) -> int:
    encoded = [tokenizer.encode(text) for text in texts]
    encoded.append([tokenizer.eos_token_id])
    array = np.asarray(encoded, dtype=np.int16)
    np.ndarray.tofile(array, output_path)
    return len(encoded)