import numpy as np
from core.primitives import FloatArray, NDArray, softmax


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

def cross_entropy(
    logits: FloatArray,
    targets: NDArray[np.int64],
) -> FloatArray:
    shifted_logits = logits - np.max(logits, axis=-1, keepdims=True)

    log_sum_exp = np.log(np.sum(np.exp(shifted_logits), axis=-1, keepdims=True))

    target_logits = np.take_along_axis(
        shifted_logits,
        targets[..., None],
        axis=-1
    )

    losses = log_sum_exp - target_logits

    return np.mean(losses)

def cross_entropy_backward(
    logits: FloatArray,
    targets: NDArray[np.int64],
    grad_output: FloatArray,
) -> FloatArray:
    probabilities = softmax(logits)

    one_hot_targets = np.zeros_like(logits)

    np.put_along_axis(
        one_hot_targets,
        targets[..., None],
        1.0,
        axis=-1
    )

    grad = (probabilities - one_hot_targets) / targets.size

    return grad * grad_output