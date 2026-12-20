import numpy as np
from core.tensor import Tensor


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
) -> tuple[Tensor, Tensor]:

    key_dim = query.shape[-1]

    key_transposed = key.permute(0, 2, 1)

    scores = query @ key_transposed

    scores = scores / np.sqrt(key_dim)

    attention_weights = scores.softmax(axis=-1)

    output = attention_weights @ value

    return output, attention_weights