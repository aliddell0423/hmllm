import math
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from contextlib import nullcontext

from torch_backend.checkpoint import save_checkpoint
from torch_backend.gpt import GPT
from training.trainer import TrainingConfig
from data_tools.dataset import LanguageModelDataset, get_batch
from optim.schedulers import warmup_cosine_decay
from torch_backend.distributed import (
    get_local_rank,
    get_world_size,
    is_distributed,
    is_main_process,
    setup_distributed,
)

class Trainer:
    def __init__(
        self,
        model: GPT,
        train_dataset: LanguageModelDataset,
        val_dataset: LanguageModelDataset,
        config: TrainingConfig,
        device: torch.device | str | None = None,
        use_amp: bool = False,
        gradient_accumulation_steps: int = 1,
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=use_amp,
        )
        self.gradient_accumulation_steps = gradient_accumulation_steps

        if gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        if not 0 <= config.warmup_steps < config.max_steps:
            raise ValueError(
                "warmup_steps must satisfy 0 <= warmup_steps < max_steps"
            )
        if not 0 <= config.min_learning_rate <= config.learning_rate:
            raise ValueError(
                "min_learning_rate must satisfy "
                "0 <= min_learning_rate <= learning_rate"
            )
        if config.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if config.checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be positive")

        self._is_distributed = is_distributed()
        if self._is_distributed and not dist.is_initialized():
            setup_distributed()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        if self._is_distributed:
            self.model = DDP(self.model, device_ids=[get_local_rank()])

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

    def prepare_batch(
        self,
        dataset: LanguageModelDataset,
    ) -> tuple[Tensor, Tensor]:
        inputs, targets = get_batch(dataset, self.config.batch_size)
        input_ids = torch.as_tensor(inputs, dtype=torch.long, device=self.device)
        target_ids = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        return input_ids, target_ids

    def train_step(self, step: int) -> float:
        self.model.train()
        lr = warmup_cosine_decay(
            step,
            warmup_steps=self.config.warmup_steps,
            total_steps=self.config.max_steps,
            max_lr=self.config.learning_rate,
            min_lr=self.config.min_learning_rate,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.last_lr = lr
        self.optimizer.zero_grad()
        microbatch_losses = []
        for micro_step in range(self.gradient_accumulation_steps):
            input_ids, targets = self.prepare_batch(self.train_dataset)
            sync_context = (
                self.model.no_sync()
                if self._is_distributed
                and micro_step < self.gradient_accumulation_steps - 1
                else nullcontext()
            )
            with sync_context:
                with torch.amp.autocast("cuda", enabled=self.scaler.is_enabled()):
                    logits = self.model(input_ids)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        targets.reshape(-1),
                    )
                self.scaler.scale(loss / self.gradient_accumulation_steps).backward()
            microbatch_losses.append(loss.detach())
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.max_grad_norm,
        )
        self.last_grad_norm = grad_norm.item()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        mean_loss = torch.stack(microbatch_losses).mean()
        if self._is_distributed:
            dist.all_reduce(mean_loss)
            mean_loss = mean_loss / get_world_size()
        return mean_loss.item()

    @torch.no_grad()
    def evaluate(
        self,
        dataset: LanguageModelDataset,
        num_batches: int,
    ) -> float:
        if num_batches <= 0:
            raise ValueError("num_batches must be positive")
        was_training = self.model.training
        self.model.eval()
        try:
            total_loss = 0.0
            for _ in range(num_batches):
                input_ids, targets = self.prepare_batch(dataset)
                logits = self.model(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                )
                total_loss += loss.item()
            mean_loss = total_loss / num_batches
            if self._is_distributed:
                loss_tensor = torch.tensor(mean_loss, device=self.device)
                dist.all_reduce(loss_tensor)
                mean_loss = (loss_tensor / get_world_size()).item()
            return mean_loss
        finally:
            self.model.train(was_training)

    @property
    def tokens_per_step(self) -> int:
        return (
            self.config.batch_size
            * self.config.sequence_length
            * self.gradient_accumulation_steps
            * get_world_size()
        )

    def train(
        self,
        start_step: int = 0,
        on_eval: Callable[[int], None] | None = None,
    ) -> None:
        if not 0 <= start_step <= self.config.max_steps:
            raise ValueError(
                "start_step must satisfy 0 <= start_step <= max_steps"
            )
        for step in range(start_step, self.config.max_steps):
            start_time = time.perf_counter()
            loss = self.train_step(step)
            elapsed = time.perf_counter() - start_time
            if is_main_process():
                print(
                    f"Step {step}, Loss: {loss:.4f}, PPL: {math.exp(loss):.2f}, "
                    f"LR: {self.last_lr:.2e}, Grad Norm: {self.last_grad_norm:.3f}, "
                    f"Tokens/sec: {self.tokens_per_step / elapsed:,.0f}, "
                    f"Tokens: {(step + 1) * self.tokens_per_step:,}"
                )
            if step % self.config.eval_interval == 0:
                val_loss = self.evaluate(
                    self.val_dataset,
                    self.config.eval_batches,
                )
                if is_main_process():
                    print(
                        f"Step {step}, Val Loss: {val_loss:.4f}, "
                        f"Val PPL: {math.exp(val_loss):.2f}"
                    )
                if on_eval is not None:
                    on_eval(step)
            next_step = step + 1
            if (
                next_step % self.config.checkpoint_interval == 0
                or next_step == self.config.max_steps
            ):
                path = (
                    Path(self.config.checkpoint_dir)
                    / f"checkpoint_step_{next_step}.pt"
                )
                save_checkpoint(self, path, next_step)
                if is_main_process():
                    print(f"Saved checkpoint: {path}")
