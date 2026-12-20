from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from nn.tensor_nn import Module, Embedding, PositionalEmbedding, TransformerBlock, LayerNorm, Linear
from core.tensor import Tensor

IntArray = NDArray[np.int64]


@dataclass
class GPTConfig:
    vocab_size: int
    context_length: int = 64
    embedding_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    expansion_factor: int = 4

class GPT(Module):
    def __init__(
        self,
        config: GPTConfig,
    ) -> None:
        self.config = config
        self.embedding = Embedding(config.vocab_size, config.embedding_dim)
        self.positional_embedding = PositionalEmbedding(config.context_length, config.embedding_dim)
        self.transformer_blocks = [TransformerBlock(config.embedding_dim, config.num_heads, config.expansion_factor) for _ in range(config.num_layers)]
        self.ln_final = LayerNorm(config.embedding_dim)
        self.linear = Linear(config.embedding_dim, config.vocab_size)

    def __call__(
        self,
        token_ids: IntArray,
    ) -> Tensor:
        x = self.embedding(token_ids)
        x = x + self.positional_embedding(x.shape[-2])
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x)
        x = self.ln_final(x)
        x = self.linear(x)
        return x
    
    def parameters(self) -> list[Tensor]:
        return (
            self.embedding.parameters()
            + self.positional_embedding.parameters()
            + [
                param
                for block in self.transformer_blocks
                for param in block.parameters()
            ]
            + self.ln_final.parameters()
            + self.linear.parameters()
        )
    
    def num_parameters(self) -> int:
        return sum(p.size for p in self.parameters())