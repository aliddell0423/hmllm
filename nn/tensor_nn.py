from core.tensor import Tensor
import numpy as np
from numpy.typing import NDArray

from collections.abc import Callable
from nn.initializers import xavier_normal

IntArray = NDArray[np.int64]


Initializer = Callable[[tuple[int, int]], np.ndarray]


class Module:
    def parameters(self) -> list[Tensor]:
        return []
    def zero_grad(self) -> None:
        for param in self.parameters():
            param.grad = np.zeros_like(param.data)

class Linear(Module):
    def __init__(
        self,
        input_features: int,
        output_features: int,
        initializer: Initializer = xavier_normal,
    ):
        self.weights = Tensor(
            initializer((output_features, input_features))
        )
        self.bias = Tensor(np.zeros(output_features))

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.weights.transpose() + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weights, self.bias]
    
class MLP(Module):
    def __init__(
        self,
        input_features: int,
        layer_sizes: list[int],
    ):
        self.layers = []
        prev_size = input_features
        for idx, size in enumerate(layer_sizes):
            if idx < len(layer_sizes) - 1:
                self.layers.append(Linear(prev_size, size))
                self.layers.append(GELU())
            else:
                self.layers.append(Linear(prev_size, size))
            prev_size = size

    def __call__(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Tensor]:
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

class GELU(Module):
    def __init__(self):
        pass
    
    def __call__(self, x: Tensor) -> Tensor:
        return x.gelu()
    
    def parameters(self) -> list[Tensor]:
        return []

class LayerNorm(Module):
    def __init__(
        self,
        normalized_shape: int,
        epsilon: float = 1e-5,
    ):
        self.gamma = Tensor(np.ones(normalized_shape))
        self.beta = Tensor(np.zeros(normalized_shape))
        self.epsilon = epsilon

    def __call__(self, x: Tensor) -> Tensor:
        return x.layer_norm(self.gamma, self.beta, self.epsilon)

    def parameters(self) -> list[Tensor]:
        return [self.gamma, self.beta]

class Embedding(Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
    ) -> None:
        self.weights = Tensor(np.random.normal(0, 1, (vocab_size, embedding_dim)))

    def __call__(self, x: IntArray) -> Tensor:
        return self.weights[x]

    def parameters(self) -> list[Tensor]:
        return [self.weights]

class PositionalEmbedding(Module):
    def __init__(
        self,
        context_length: int,
        embedding_dim: int,
    ) -> None:
        self.weights = Tensor(np.random.normal(0, 1, (context_length, embedding_dim)))

    def __call__(self, sequence_length: int) -> Tensor:
        return self.weights[:sequence_length]

    def parameters(self) -> list[Tensor]:
        return [self.weights]

class FeedForward(Module):
    def __init__(
        self,
        embedding_dim: int,
        expansion_factor: int = 4,
    ) -> None:
        self.fc1 = Linear(embedding_dim, embedding_dim * expansion_factor)
        self.fc2 = Linear(embedding_dim * expansion_factor, embedding_dim)

    def __call__(
        self,
        x: Tensor,
    ) -> Tensor:
        x = self.fc1(x)
        x = x.gelu()
        x = self.fc2(x)  
        return x

    def parameters(self) -> list[Tensor]:
        return self.fc1.parameters() + self.fc2.parameters()

class TransformerBlock(Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        expansion_factor: int = 4,
    ) -> None:
        from nn.attention import MultiHeadAttention

        self.ln1 = LayerNorm(embedding_dim)
        self.ln2 = LayerNorm(embedding_dim)
        self.attention = MultiHeadAttention(embedding_dim, num_heads)
        self.feed_forward = FeedForward(embedding_dim, expansion_factor)

    def __call__(self, x: Tensor) -> Tensor:
        y = self.ln1(x)
        z = self.attention(y)
        x = x + z
        y = self.ln2(x)
        z = self.feed_forward(y)
        x = x + z
        return x

    def parameters(self) -> list[Tensor]:
        return self.ln1.parameters() + self.ln2.parameters() + self.attention.parameters() + self.feed_forward.parameters()