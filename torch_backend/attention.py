import math
import torch
from torch import nn, Tensor
from torch_backend.layers import Linear


def causal_mask(
    sequence_length: int,
    device: torch.device | None = None,
) -> Tensor:
    mask = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=device), diagonal=1)
    return mask

def optimized_scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    is_causal: bool = True,
) -> Tensor:
    return nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        is_causal=is_causal,
    )


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    d_k = query.shape[-1]
    scores = query @ key.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask, -float("inf"))
    weights = nn.functional.softmax(scores, dim=-1)
    return weights @ value, weights

class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        optimized_attention: bool = False,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")

        self.query = Linear(embedding_dim, embedding_dim, bias=False)
        self.key = Linear(embedding_dim, embedding_dim, bias=False)
        self.value = Linear(embedding_dim, embedding_dim, bias=False)
        self.out = Linear(embedding_dim, embedding_dim, bias=False)
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.optimized_attention = optimized_attention

    def split_heads(self, x: Tensor) -> Tensor:
        B, T, D = x.shape

        return x.reshape(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

    def merge_heads(self, x: Tensor) -> Tensor:
        B, H, T, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * Dh)

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)
        query = self.split_heads(query)
        key = self.split_heads(key)
        value = self.split_heads(value)
        if self.optimized_attention:
            output = optimized_scaled_dot_product_attention(
                query, key, value, is_causal=True
            )
        else:
            output, _ = scaled_dot_product_attention(
                query, key, value, mask=causal_mask(T, device=x.device)
            )
        return self.out(self.merge_heads(output))

class FusedMultiHeadAttention(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        optimized_attention: bool = False,
    ) -> None:
        super().__init__()

        if embedding_dim <= 0 or num_heads <= 0:
            raise ValueError("Dimensions must be positive")

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.qkv = Linear(
            embedding_dim, 3 * embedding_dim, bias=False
        )
        self.out = Linear(
            embedding_dim, embedding_dim, bias=False
        )
        self.optimized_attention = optimized_attention

    def split_heads(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        return x.reshape(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

    def merge_heads(self, x: Tensor) -> Tensor:
        B, H, T, Dh = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * Dh)

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape

        query, key, value = self.qkv(x).chunk(3, dim=-1)

        query = self.split_heads(query)
        key = self.split_heads(key)
        value = self.split_heads(value)

        if self.optimized_attention:
            output = optimized_scaled_dot_product_attention(
                query, key, value, is_causal=True
            )
        else:
            output, _ = scaled_dot_product_attention(
                query,
                key,
                value,
                mask=causal_mask(T, device=x.device),
            )

        return self.out(self.merge_heads(output))
        