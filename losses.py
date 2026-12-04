import numpy as np
from primitives import FloatArray


def mse_loss(
    prediction: FloatArray,
    target: FloatArray,
) -> np.float64:
    mse = 1 / np.prod(prediction.shape) * np.sum((prediction - target) ** 2)
    return mse


def mse_loss_backward(
    prediction: FloatArray,
    target: FloatArray,
) -> FloatArray:
    return 2 / np.prod(prediction.shape) * (prediction - target)
