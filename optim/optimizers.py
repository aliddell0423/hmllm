import numpy as np
from core.primitives import FloatArray
from core.tensor import Tensor


def gradient_descent(
    parameter: FloatArray,
    gradient: FloatArray,
    learning_rate: float,
) -> FloatArray:
    return parameter - learning_rate * gradient

def global_grad_norm(
    parameters: list[Tensor],
) -> float:
    return np.sqrt(sum(np.sum(p.grad ** 2) for p in parameters))


def clip_grad_norm(
    parameters: list[Tensor],
    max_norm: float = 1.0,
    epsilon: float = 1e-6,
) -> float:
    norm = global_grad_norm(parameters)
    if norm > max_norm:
        for param in parameters:
            param.grad *= max_norm / (norm + epsilon)
    return norm


def clip_grad_value(
    parameters: list[Tensor],
    clip_value: float,
) -> None:
    for param in parameters:
        np.clip(param.grad, -clip_value, clip_value, out=param.grad)


class Adam:
    def __init__(
        self,
        parameters: list[Tensor],
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        self.t = 0
        self.parameters = parameters
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = [np.zeros_like(p.data) for p in self.parameters]
        self.v = [np.zeros_like(p.data) for p in self.parameters]

    def zero_grad(self) -> None:
        for param in self.parameters:
            param.grad = np.zeros_like(param.data)

    def clip_grad_norm(self, max_norm: float = 1.0) -> float:
        return clip_grad_norm(self.parameters, max_norm)

    def step(self) -> None:
        self.t += 1
        for i, param in enumerate(self.parameters):
            grad = param.grad
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grad * grad
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            param.data -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

class AdamW(Adam):
    def __init__(
        self,
        parameters: list[Tensor],
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        super().__init__(parameters, learning_rate, beta1, beta2, epsilon)
        self.weight_decay = weight_decay

    def step(self) -> None:
        for param in self.parameters:
            param.data -= self.learning_rate * self.weight_decay * param.data
        super().step()

