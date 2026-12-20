import numpy as np
from core.tensor import Tensor
from numpy.typing import NDArray
from nn.initializers import normal
from nn.tensor_nn import Module


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: NDArray[np.bool_] | None = None,
) -> tuple[Tensor, Tensor]:

    key_dim = query.shape[-1]

    key_transposed = key.swapaxes(-2, -1)

    scores = query @ key_transposed

    scores = scores / np.sqrt(key_dim)

    if mask is not None:
        scores = scores.masked_fill(mask, -np.inf)

    attention_weights = scores.softmax(axis=-1)

    output = attention_weights @ value

    return output, attention_weights

def causal_mask(
    sequence_length: int,
) -> NDArray[np.bool_]:
    return np.triu(np.ones((sequence_length, sequence_length)), k=1).astype(np.bool_)

class SelfAttention(Module):
    def __init__(
        self,
        embedding_dim: int,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.query_weight = Tensor(normal((embedding_dim, embedding_dim)))
        self.key_weight = Tensor(normal((embedding_dim, embedding_dim)))
        self.value_weight = Tensor(normal((embedding_dim, embedding_dim)))
        self.output_weight = Tensor(normal((embedding_dim, embedding_dim)))

    def __call__(
        self,
        x: Tensor,
    ) -> Tensor:
        query = x @ self.query_weight
        key = x @ self.key_weight
        value = x @ self.value_weight
        mask = causal_mask(x.shape[-2])
        output, attention_weights = scaled_dot_product_attention(query, key, value, mask)
        return output @ self.output_weight

    def parameters(self) -> list[Tensor]:
        return [self.query_weight, self.key_weight, self.value_weight, self.output_weight]

class MultiHeadAttention(Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        if embedding_dim <= 0 or num_heads <= 0:
            raise ValueError("Dimensions must be positive")

        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.head_dim = embedding_dim // num_heads
        self.query_weight = Tensor(normal((embedding_dim, embedding_dim)))
        self.key_weight = Tensor(normal((embedding_dim, embedding_dim)))
        self.value_weight = Tensor(normal((embedding_dim, embedding_dim)))
        self.output_weight = Tensor(normal((embedding_dim, embedding_dim)))
        
    def __call__(
        self,
        x: Tensor,
    ) -> Tensor:
        query = x @ self.query_weight
        key = x @ self.key_weight
        value = x @ self.value_weight
        query = query.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim).swapaxes(1, 2)
        key = key.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim).swapaxes(1, 2)
        value = value.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim).swapaxes(1, 2)
        mask = causal_mask(x.shape[-2])
        output, attention_weights = scaled_dot_product_attention(query, key, value, mask)
        output = output.swapaxes(1, 2).reshape(
            x.shape[0], x.shape[1], self.embedding_dim
        )
        return output @ self.output_weight

    def parameters(self) -> list[Tensor]:
        return [self.query_weight, self.key_weight, self.value_weight, self.output_weight]