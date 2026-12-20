import numpy as np
from core import primitives as pm
from core import backward as bw
from optim import optimizers as optim
from core.primitives import FloatArray

class MLP:
    def __init__(
        self,
        input_features: int,
        hidden_features: int,
        output_features: int,
    ):
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features

        self.w1 = np.random.randn(self.hidden_features, self.input_features)
        self.b1 = np.zeros(self.hidden_features)

        self.w2 = np.random.randn(self.output_features, self.hidden_features)
        self.b2 = np.zeros(self.output_features)

    def forward(self, x: FloatArray) -> FloatArray:
        self.x = x
        self.z1 = pm.linear(self.x, self.w1, self.b1)
        self.a1 = pm.relu(self.z1)
        self.z2 = pm.linear(self.a1, self.w2, self.b2)
        self.a2 = pm.sigmoid(self.z2)
        return self.a2

    def backward(self, grad_output: FloatArray) -> None:
        self.grad_z2 = bw.sigmoid_backward(self.z2, grad_output)
        self.grad_a1, self.grad_w2, self.grad_b2 = bw.linear_backward(self.a1, self.w2, self.grad_z2)
        self.grad_z1 = bw.relu_backward(self.z1, self.grad_a1)
        self.grad_x, self.grad_w1, self.grad_b1 = bw.linear_backward(self.x, self.w1, self.grad_z1)

    def step(self, learning_rate: float) -> None:
        self.w1 = optim.gradient_descent(self.w1, self.grad_w1, learning_rate)
        self.b1 = optim.gradient_descent(self.b1, self.grad_b1, learning_rate)
        self.w2 = optim.gradient_descent(self.w2, self.grad_w2, learning_rate)
        self.b2 = optim.gradient_descent(self.b2, self.grad_b2, learning_rate)