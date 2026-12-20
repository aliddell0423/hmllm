import random
from autograd.autograd import Value


class Neuron:
    def __init__(self, input_features: int, nonlinear: bool = True):
        self.weights = [Value(random.uniform(-1, 1)) for _ in range(input_features)]
        self.bias = Value(random.uniform(-1, 1))
        self.nonlinear = nonlinear

    def __call__(self, x: list[Value]) -> Value:
        activation = sum(w * xi for w, xi in zip(self.weights, x)) + self.bias
        return activation.leaky_relu(0.1) if self.nonlinear else activation

    def parameters(self) -> list[Value]:
        return self.weights + [self.bias]


class Layer:
    def __init__(
        self,
        input_features: int,
        output_features: int,
        nonlinear: bool = True,
    ):
        self.input_features = input_features
        self.output_features = output_features
        self.neurons = [Neuron(input_features, nonlinear) for _ in range(output_features)]

    def __call__(self, x: list[Value]) -> list[Value]:
        return [neuron(x) for neuron in self.neurons]

    def parameters(self) -> list[Value]:
        return [param for neuron in self.neurons for param in neuron.parameters()]


class MLP:
    def __init__(self, input_features: int, layer_features: list[int]):
        sizes = [input_features] + layer_features
        self.layers = [
            Layer(sizes[i], sizes[i + 1], nonlinear=i != len(layer_features) - 1)
            for i in range(len(layer_features))
        ]

    def __call__(self, x: list[Value]) -> Value | list[Value]:
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self) -> list[Value]:
        return [param for layer in self.layers for param in layer.parameters()]
