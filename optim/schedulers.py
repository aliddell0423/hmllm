def constant_lr(
    step: int,
    learning_rate: float,
) -> float:
    return learning_rate


def linear_warmup(
    step: int,
    warmup_steps: int,
    max_lr: float,
) -> float:
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    else:
        return max_lr


def cosine_decay(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
) -> float:
    if step < total_steps:
        return min_lr + (max_lr - min_lr) * (1 + np.cos(np.pi * step / total_steps)) / 2
    else:
        return min_lr


def warmup_cosine_decay(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
) -> float:
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    elif step < total_steps:
        return min_lr + (max_lr - min_lr) * (1 + np.cos(np.pi * (step - warmup_steps) / (total_steps - warmup_steps))) / 2
    else:
        return min_lr