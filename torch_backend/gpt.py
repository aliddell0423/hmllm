import torch
from torch import nn, Tensor

from nn.gpt import GPTConfig
from torch_backend.layers import (
    Linear,
    Embedding,
    PositionalEmbedding,
    LayerNorm,
)
from torch_backend.transformer import TransformerBlock


class GPT(nn.Module):
    def __init__(
        self,
        config: GPTConfig,
        fused_qkv: bool = False,
        optimized_attention: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.embedding = Embedding(config.vocab_size, config.embedding_dim)
        self.positional_embedding = PositionalEmbedding(config.context_length, config.embedding_dim)
        self.transformer = nn.ModuleList([
            TransformerBlock(
                config.embedding_dim,
                config.num_heads,
                config.expansion_factor,
                fused_qkv=fused_qkv,
                optimized_attention=optimized_attention,
            )
            for _ in range(config.num_layers)
        ])
        self.ln_f = LayerNorm(config.embedding_dim)
        self.lm_head = Linear(config.embedding_dim, config.vocab_size)

    def forward(self, token_ids: Tensor) -> Tensor:
        x = self.embedding(token_ids) + self.positional_embedding(token_ids.shape[1])
        for transformer in self.transformer:
            x = transformer(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())