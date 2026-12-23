from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from torch_backend.distributed import is_main_process

if TYPE_CHECKING:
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def load_checkpoint(
    trainer: Trainer,
    path: str | Path,
) -> int:
    model = unwrap_model(trainer.model)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if checkpoint["model_config"] != model.config:
        raise ValueError("Model configuration mismatch")

    model.load_state_dict(checkpoint["model_state_dict"])
    trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    trainer.scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint["next_step"]


def unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "module", model)
