from dataclasses import dataclass

from optim.optimizers import AdamW
from optim.schedulers import CosineAnnealingLR
from nn.gpt import GPT
from data_tools.dataset import LanguageModelDataset
from losses.losses import cross_entropy
from data_tools.dataset import get_batch


@dataclass
class TrainingConfig:
    batch_size: int = 4
    sequence_length: int = 32
    max_steps: int = 1000
    learning_rate: float = 0.001
    min_learning_rate: float = 0.0001
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 10
    checkpoint_interval: int = 1000
    checkpoint_dir: str = "checkpoints"

class Trainer:
    def __init__(
        self,
        model: GPT,
        train_dataset: LanguageModelDataset,
        val_dataset: LanguageModelDataset,
        config: TrainingConfig,
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config
        self.optimizer = AdamW(model.parameters(), learning_rate=config.learning_rate, weight_decay=config.weight_decay)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=config.max_steps, eta_min=config.min_learning_rate)

    def train_step(self, step: int) -> float:
        x, y = get_batch(
            self.train_dataset,
            self.config.batch_size,
        )
        self.optimizer.zero_grad()
        logits = self.model(x)
        loss = logits.cross_entropy(y)
        loss.backward()
        self.optimizer.clip_grad_norm(
            self.config.max_grad_norm
        )
        self.optimizer.step()
        self.scheduler.step()
        return float(loss.data)

    def evaluate(
        self,
        dataset: LanguageModelDataset,
        num_batches: int,
    ) -> float:
        if num_batches <= 0:
            raise ValueError("num_batches must be positive")

        losses = []

        for _ in range(num_batches):
            batch = get_batch(dataset, self.config.batch_size)
            x, y = batch
            logits = self.model(x)
            loss = logits.cross_entropy(y)
            losses.append(loss.data.item())

        return sum(losses) / len(losses)

    def train(self, start_step: int = 0) -> None:
        if not 0 <= start_step <= self.config.max_steps:
            raise ValueError(
                "start_step must satisfy 0 <= start_step <= max_steps"
            )
        for step in range(start_step, self.config.max_steps):
            loss = self.train_step(step)
            print(f"Step {step}, Loss: {loss}")
            if step % self.config.eval_interval == 0:
                val_loss = self.evaluate(self.val_dataset, self.config.eval_batches)
                print(f"Step {step}, Val Loss: {val_loss}")
