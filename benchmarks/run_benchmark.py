
from torch_backend.config import GPTConfig, TrainingConfig
from benchmarks.benchmark_training import benchmark_training
import numpy as np
import torch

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

token_ids = np.random.randint(
    0,
    model_config.vocab_size,
    size=100_000,
    dtype=np.int64,
)

def run_benchmark(device: str) -> dict[str, float | None]:
    # Instantiate a fresh model.
    model = GPTModel(model_config)
    # Instantiate a fresh trainer.
    trainer = Trainer(model, training_config, device)
    # Run benchmark_training().
    results = benchmark_training(trainer)
    # Print and return the results.
    print(results)
    return results

if __name__ == "__main__":
    run_benchmark("cpu")

    if torch.cuda.is_available():
        run_benchmark("cuda:0")