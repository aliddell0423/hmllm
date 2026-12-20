import torch
from torch import nn, Tensor
from torch.nn import functional as F

from torch_backend.gpt import GPT
from training.trainer import TrainingConfig
from data_tools.dataset import LanguageModelDataset, get_batch
from optim.schedulers import warmup_cosine_decay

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

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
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
        self.optimizer.zero_grad()
        microbatch_losses = []
        for _ in range(self.gradient_accumulation_steps):
            input_ids, targets = self.prepare_batch(self.train_dataset)
            with torch.amp.autocast("cuda", enabled=self.scaler.is_enabled()):
                logits = self.model(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                )
            self.scaler.scale(loss / self.gradient_accumulation_steps).backward()
            microbatch_losses.append(loss.detach())
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.max_grad_norm,
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return torch.stack(microbatch_losses).mean().item()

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
            return total_loss / num_batches
        finally:
            self.model.train(was_training)

    def train(self) -> None:
        for step in range(self.config.max_steps):
            loss = self.train_step(step)
            print(f"Step {step}, Loss: {loss}")
            if step % self.config.eval_interval == 0:
                val_loss = self.evaluate(
                    self.val_dataset,
                    self.config.eval_batches,
                )
                print(f"Step {step}, Val Loss: {val_loss}")
