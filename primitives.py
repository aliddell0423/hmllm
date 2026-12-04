import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def dot_product(a: FloatArray, b: FloatArray) -> np.float64:
    if a.ndim < 1 or b.ndim < 1 or a.shape[-1] != b.shape[-1]:
        raise ValueError("a and b must have matching last dimensions")
    return np.sum(a * b, axis=-1)


def matrix_multiply(a: FloatArray, b: FloatArray) -> FloatArray:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("a and b must be 2D with compatible inner dimensions")
    return np.sum(np.expand_dims(a, axis=-1) * np.expand_dims(b, axis=0), axis=1)

def batched_matrix_multiply(
    a: FloatArray,
    b: FloatArray,
) -> FloatArray:
    if a.ndim < 2 or b.ndim < 2 or a.shape[-1] != b.shape[-2]:
        raise ValueError("a and b must be rank >= 2 with compatible inner dimensions")
    return np.sum(np.expand_dims(a, axis=-1) * np.expand_dims(b, axis=-3), axis=-2)

def transpose(a: FloatArray) -> FloatArray:
    if a.ndim != 2:
        raise ValueError("transpose requires a 2D array")
    rows, cols = a.shape
    array = np.zeros((cols, rows))
    for i in range(rows):
        for j in range(cols):
            array[j][i] = a[i][j]
    return array


def softmax(x: FloatArray, axis: int = -1) -> FloatArray:
    found_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - found_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def sigmoid(x: FloatArray) -> FloatArray:
    output = np.empty_like(x)
    positive_mask = x >= 0
    negative_mask = ~positive_mask
    output[positive_mask] = 1.0 / (1.0 + np.exp(-x[positive_mask]))
    output[negative_mask] = np.exp(x[negative_mask]) / (1.0 + np.exp(x[negative_mask]))
    return output


def relu(x: FloatArray) -> FloatArray:
    output = x.copy()
    output[output < 0] = 0
    return output


def gelu(x: FloatArray) -> FloatArray:
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def linear(
    x: FloatArray,
    weight: FloatArray,
    bias: FloatArray | None = None,
) -> FloatArray:
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[-1]:
        raise ValueError("x and weight must have compatible dimensions")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise ValueError("Invalid bias dimensions")
    if bias is None:
        bias = np.zeros(weight.shape[0])
    if x.ndim == 1:
        return dot_product(x, weight) + bias
    else:
        return batched_matrix_multiply(x, transpose(weight)) + bias

def cross_entropy(
    logits: FloatArray,
    targets: NDArray[np.int64],
) -> FloatArray:
    return np.mean(-np.log(np.take_along_axis(softmax(logits), targets[..., None], axis=-1)))