import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def xavier_normal(shape: tuple[int, int]) -> FloatArray:
    return np.random.normal(0, np.sqrt(2.0 / (shape[0] + shape[1])), shape)


def xavier_uniform(shape: tuple[int, int]) -> FloatArray:
    bound = np.sqrt(6.0 / (shape[0] + shape[1]))
    return np.random.uniform(-bound, bound, shape)


def kaiming_normal(shape: tuple[int, int]) -> FloatArray:
    return np.random.normal(0, np.sqrt(2.0 / shape[1]), shape)


def kaiming_uniform(shape: tuple[int, int]) -> FloatArray:
    bound = np.sqrt(6.0 / shape[1])
    return np.random.uniform(-bound, bound, shape)


def normal(
    shape: tuple[int, ...],
    mean: float = 0.0,
    std: float = 0.02,
) -> FloatArray:
    return np.random.normal(mean, std, shape)
