import numpy as np
from core import primitives as pm
from core.primitives import FloatArray


def relu_backward(
    x: FloatArray,
    grad_output: FloatArray,
) -> FloatArray:
    return grad_output * (x > 0)


def sigmoid_backward(
    x: FloatArray,
    grad_output: FloatArray,
) -> FloatArray:
    return grad_output * pm.sigmoid(x) * (1 - pm.sigmoid(x))


def gelu_backward(
    x: FloatArray,
    grad_output: FloatArray,
) -> FloatArray:
    c = np.sqrt(2 / np.pi)
    k = 0.044715
    u = c * (x + k * x**3)
    du_dx = c * (1 + 3 * k * x**2)
    v = np.tanh(u)
    dv_dx = du_dx * (1 - v**2)
    return grad_output * (0.5 * (1 + v + x * dv_dx))

def linear_backward(
    x: FloatArray,
    weight: FloatArray,
    grad_output: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:

    flattened_x = x.reshape(-1, x.shape[-1])
    flattened_grad_output = grad_output.reshape(-1, grad_output.shape[-1])
    original_shape = x.shape
    grad_x = pm.batched_matrix_multiply(flattened_grad_output, weight).reshape(original_shape)
    grad_weight = pm.batched_matrix_multiply(pm.transpose(flattened_grad_output), flattened_x)
    grad_bias = np.sum(flattened_grad_output, axis=0)

    return grad_x, grad_weight, grad_bias

def unbroadcast(
    grad: FloatArray,
    target_shape: tuple[int, ...],
) -> FloatArray:
    if grad.shape == target_shape:
        return grad
    # Sum out extra dimensions
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    for i, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape)):
        if g_dim != t_dim and t_dim == 1:
            grad = grad.sum(axis=i, keepdims=True)
    if grad.shape != target_shape:
        raise ValueError(
            f"Cannot reduce gradient to target shape {target_shape}"
        )
    return grad

def softmax_backward(
    output: FloatArray,
    grad_output: FloatArray,
    axis: int = -1,
) -> FloatArray:
    return output * (grad_output - np.sum(grad_output * output, axis=axis, keepdims=True))