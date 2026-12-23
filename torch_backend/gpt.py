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

    @torch.no_grad()
    def generate(
        self,
        token_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        generator: torch.Generator | None = None,
        eos_token_id: int | None = None,
    ) -> Tensor:
        for _ in range(max_new_tokens):
            context = token_ids[:, -self.config.context_length:]
            logits = self(context)[:, -1, :].float()
            if temperature == 0.0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    # Drop tokens once the mass before them already exceeds top_p.
                    remove = cumulative - torch.softmax(sorted_logits, dim=-1) > top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(
                        -1, sorted_indices, sorted_logits
                    )
                probabilities = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, 1, generator=generator)
            token_ids = torch.cat([token_ids, next_token], dim=-1)
            if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                break
        return token_ids

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())