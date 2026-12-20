import math

import torch
from torch import nn, Tensor


class Linear(nn.Module):
    def __init__(
            self,
            input_features: int,
            output_features: int,
            bias: bool = True,
        ) -> None:

        super().__init__()
        weight_tensor = torch.empty(output_features, input_features)
        self.weight = nn.Parameter(weight_tensor)
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        if bias:
            self.bias = nn.Parameter(torch.zeros(output_features))
        else:
            self.register_parameter("bias", None)
        

    def forward(self, x: Tensor) -> Tensor:
        if self.bias is not None:
            return x @ self.weight.t() + self.bias
        return x @ self.weight.t()

class Embedding(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, embedding_dim))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.weight[token_ids]


class PositionalEmbedding(nn.Module):
    def __init__(
        self,
        context_length: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(context_length, embedding_dim))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, sequence_length: int) -> Tensor:
        if not 0 < sequence_length <= self.weight.shape[0]:
            raise ValueError("Invalid sequence length")
        return self.weight[:sequence_length]

class LayerNorm(nn.Module):
    def __init__(
        self,
        normalized_shape: int,
        epsilon: float = 1e-5,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.epsilon = epsilon

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, correction=0)

        normalized = (x - mean) / torch.sqrt(var + self.epsilon)

        return normalized * self.weight + self.bias

class GELU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        expansion_factor: int = 4,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if expansion_factor <= 1:
            raise ValueError("expansion_factor must be greater than 1")
        self.embedding_dim = embedding_dim
        self.expansion_factor = expansion_factor
        self.fc1 = Linear(embedding_dim, expansion_factor * embedding_dim)
        self.fc2 = Linear(expansion_factor * embedding_dim, embedding_dim)
        self.gelu = GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.gelu(self.fc1(x)))