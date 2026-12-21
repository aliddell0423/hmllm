from pathlib import Path

import torch
import torch.nn as nn

from torch_backend.distributed import is_main_process
from torch_backend.trainer import Trainer


def save_checkpoint(
    trainer: Trainer,
    path: str | Path,
    next_step: int,
) -> None:
    if not is_main_process():
        return
    model = unwrap_model(trainer.model)
    checkpoint = {
        "model_config": model.config,
        "training_config": trainer.config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "scaler_state_dict": trainer.scaler.state_dict(),
        "next_step": next_step,
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    trainer: Trainer,
    path: str | Path,
) -> int:
    checkpoint = torch.load(path, weights_only=False)
    unwrap_model(trainer.model).load_state_dict(checkpoint["model_state_dict"])
    trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    trainer.scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint["next_step"]


def unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "module", model)
