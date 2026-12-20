import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def top_k_filter(
    logits: FloatArray,
    k: int,
) -> FloatArray:
    if k <= 0:
        raise ValueError("k must be positive")

    logits = np.asarray(logits, dtype=np.float64)
    filtered = logits.copy()
    vocab_size = logits.shape[-1]
    k = min(k, vocab_size)

    if k == vocab_size:
        return filtered

    # Indices of every logit outside the k largest values.
    indices_to_remove = np.argsort(logits, axis=-1)[..., :-k]
    np.put_along_axis(filtered, indices_to_remove, -np.inf, axis=-1)
    return filtered


def top_p_filter(
    logits: FloatArray,
    p: float,
) -> FloatArray:
    if not 0.0 < p <= 1.0:
        raise ValueError("p must be in the range (0, 1]")

    logits = np.asarray(logits, dtype=np.float64)
    filtered = logits.copy()

    # Sort from the most likely token to the least likely token.
    sorted_indices = np.argsort(logits, axis=-1)[..., ::-1]
    sorted_logits = np.take_along_axis(logits, sorted_indices, axis=-1)

    shifted_logits = sorted_logits - np.max(sorted_logits, axis=-1, keepdims=True)
    probabilities = np.exp(shifted_logits)
    probabilities = probabilities / np.sum(probabilities, axis=-1, keepdims=True)
    cumulative_probs = np.cumsum(probabilities, axis=-1)

    # Remove tokens after the cumulative probability has exceeded p.
    sorted_indices_to_remove = cumulative_probs > p

    # Keep the token that first crosses the threshold, and always keep
    # the most likely token.
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].copy()
    sorted_indices_to_remove[..., 0] = False

    indices_to_remove = np.zeros_like(sorted_indices_to_remove)
    np.put_along_axis(
        indices_to_remove,
        sorted_indices,
        sorted_indices_to_remove,
        axis=-1,
    )
    filtered[indices_to_remove] = -np.inf
    return filtered
