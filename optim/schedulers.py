import math


class CosineAnnealingLR:
    def __init__(
        self,
        optimizer,
        T_max: int,
        eta_min: float = 0.0,
    ) -> None:
        self.optimizer = optimizer
        self.T_max = T_max
        self.eta_min = eta_min
        self.base_lr = optimizer.learning_rate
        self.last_epoch = 0

    def step(self) -> None:
        self.last_epoch += 1
        self.optimizer.learning_rate = self.eta_min + (
            self.base_lr - self.eta_min
        ) * (1 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2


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
        return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * step / total_steps)) / 2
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
        return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps))) / 2
    else:
        return min_lr