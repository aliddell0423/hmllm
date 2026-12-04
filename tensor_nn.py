from tensor import Tensor
import numpy as np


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
    ):
        self.weights = Tensor(
            np.random.randn(output_features, input_features) 
            * np.sqrt(2.0 / input_features)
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
