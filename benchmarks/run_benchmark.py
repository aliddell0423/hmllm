from dataclasses import replace

import numpy as np
import torch

from benchmarks.benchmark_training import benchmark_training
from data_tools.dataset import LanguageModelDataset, train_val_split
from nn.gpt import GPTConfig
from torch_backend.gpt import GPT
from torch_backend.trainer import Trainer
from training.trainer import TrainingConfig

model_config = GPTConfig(
    vocab_size=1024,
    context_length=128,
    embedding_dim=256,
    num_heads=8,
    num_layers=6,
    expansion_factor=4,
)

training_config = TrainingConfig(
    batch_size=16,
    sequence_length=128,
    max_steps=110,
    learning_rate=0.001,
    min_learning_rate=0.0001,
    warmup_steps=10,
    weight_decay=0.01,
    max_grad_norm=1.0,
)

np.random.seed(42)
torch.manual_seed(42)

# 90k train / 10k val tokens.
token_ids = np.random.randint(
    0,
    model_config.vocab_size,
    size=100_000,
    dtype=np.int64,
)
train_ids, val_ids = train_val_split(token_ids)
train_dataset = LanguageModelDataset(
    train_ids,
    sequence_length=training_config.sequence_length,
)
val_dataset = LanguageModelDataset(
    val_ids,
    sequence_length=training_config.sequence_length,
)


def run_benchmark(
    device: str,
    batch_size: int,
    use_amp: bool = False,
) -> dict[str, float | None]:
    # Re-seed so every configuration gets identical initial weights.
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    config = replace(training_config, batch_size=batch_size)

    # Instantiate a fresh model.
    model = GPT(model_config)
    # Instantiate a fresh trainer.
    trainer = Trainer(
        model,
        train_dataset,
        val_dataset,
        config,
        device=device,
        use_amp=use_amp,
    )
    # Run benchmark_training().
    results = benchmark_training(trainer)
    # Print and return the results.
    amp_label = "amp" if use_amp else "no amp"
    print(f"\n=== {device} | batch_size={batch_size} | {amp_label} ===")
    for key, value in results.items():
        print(f"  {key}: {value}")
    return results


if __name__ == "__main__":
    batch_sizes = [16, 32, 64, 128, 256]

    #run_benchmark("cpu", batch_size=16)

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            for batch_size in batch_sizes:
                print(
                    f"Running benchmark for cuda:{i} "
                    f"batch_size={batch_size} with amp"
                )
                run_benchmark(f"cuda:{i}", batch_size, use_amp=True)
                print(
                    f"Running benchmark for cuda:{i} "
                    f"batch_size={batch_size} without amp"
                )
                run_benchmark(f"cuda:{i}", batch_size, use_amp=False)
