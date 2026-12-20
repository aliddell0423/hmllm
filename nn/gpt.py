from dataclasses import asdict, dataclass
from pickle import dump, load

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
    
    def generate(
        self,
        token_ids: IntArray,
        max_new_tokens: int,
        temperature: float = 1.0,
    ) -> IntArray:
        token_ids = np.array(token_ids, dtype=np.int64)

        for _ in range(max_new_tokens):
            # Keep only the most recent tokens that fit in the context window.
            context = token_ids[:, -self.config.context_length:]
            logits = self(context).data[:, -1, :]

            if temperature == 0.0:
                next_token = np.argmax(logits, axis=-1)
            else:
                logits = logits / temperature
                logits = logits - np.max(logits, axis=-1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities = probabilities / np.sum(
                    probabilities, axis=-1, keepdims=True
                )
                next_token = np.array(
                    [
                        np.random.choice(self.config.vocab_size, p=row)
                        for row in probabilities
                    ],
                    dtype=np.int64,
                )

            token_ids = np.concatenate(
                [token_ids, next_token[:, None]],
                axis=-1,
            )

        return token_ids
    
    def save(self, path: str) -> None:
        checkpoint = {
            "config": asdict(self.config),
            "parameters": [param.data.copy() for param in self.parameters()],
        }
        with open(path, "wb") as f:
            dump(checkpoint, f)

    @classmethod
    def load(cls, path: str) -> "GPT":
        with open(path, "rb") as f:
            checkpoint = load(f)

        config = GPTConfig(**checkpoint["config"])
        model = cls(config)

        parameters = model.parameters()
        saved_parameters = checkpoint["parameters"]
        if len(parameters) != len(saved_parameters):
            raise ValueError(
                "Checkpoint parameter count does not match the model"
            )

        for param, saved in zip(parameters, saved_parameters):
            if param.data.shape != saved.shape:
                raise ValueError(
                    "Checkpoint parameter shape does not match the model: "
                    f"{saved.shape} != {param.data.shape}"
                )
            param.data[...] = saved

        return model