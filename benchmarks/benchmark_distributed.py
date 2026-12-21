"""Single- vs dual-GPU benchmark at a fixed effective batch size.

Single GPU:
    python -m benchmarks.benchmark_distributed

Dual GPU:
    torchrun --nproc_per_node=2 --module benchmarks.benchmark_distributed

Microbatch per GPU is 128 // world_size, so the effective batch stays
256 either way (128 x 1 GPU or 64 x 2 GPUs at accumulation=2, i.e.
32,768 tokens per optimizer step).
"""

import numpy as np
import torch

from benchmarks.benchmark_training import benchmark_training
from data_tools.dataset import LanguageModelDataset, train_val_split
from nn.gpt import GPTConfig
from torch_backend.distributed import (
    cleanup_distributed,
    get_local_rank,
    get_rank,
    get_world_size,
    is_main_process,
)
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

WORLD_SIZE = get_world_size()
ACCUMULATION_STEPS = 2
BASE_MICROBATCH = 128

if BASE_MICROBATCH % WORLD_SIZE != 0:
    raise ValueError(
        f"world_size={WORLD_SIZE} does not divide microbatch={BASE_MICROBATCH}"
    )
MICROBATCH = BASE_MICROBATCH // WORLD_SIZE
if MICROBATCH < 1:
    raise ValueError("microbatch per GPU must be positive")

EFFECTIVE_BATCH = MICROBATCH * WORLD_SIZE * ACCUMULATION_STEPS
TOKENS_PER_UPDATE = EFFECTIVE_BATCH * model_config.context_length

training_config = TrainingConfig(
    batch_size=MICROBATCH,
    sequence_length=model_config.context_length,
    max_steps=110,
    learning_rate=0.001,
    min_learning_rate=0.0001,
    warmup_steps=10,
    weight_decay=0.01,
    max_grad_norm=1.0,
)


def run() -> dict[str, float | None]:
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # 90k train / 10k val tokens, identical on every rank.
    token_ids = np.random.randint(
        0,
        model_config.vocab_size,
        size=100_000,
        dtype=np.int64,
    )
    train_ids, val_ids = train_val_split(token_ids)

    # Decorrelate per-rank batch sampling so each GPU sees different data.
    np.random.seed(1234 + get_rank())

    train_dataset = LanguageModelDataset(
        train_ids,
        sequence_length=model_config.context_length,
    )
    val_dataset = LanguageModelDataset(
        val_ids,
        sequence_length=model_config.context_length,
    )

    model = GPT(
        model_config,
        fused_qkv=True,
        optimized_attention=True,
    )
    trainer = Trainer(
        model,
        train_dataset,
        val_dataset,
        training_config,
        device=f"cuda:{get_local_rank()}",
        use_amp=True,
        gradient_accumulation_steps=ACCUMULATION_STEPS,
    )

    results = benchmark_training(trainer)

    if is_main_process():
        print(
            f"\n=== gpus={WORLD_SIZE} | fused_qkv+sdpa | "
            f"context={model_config.context_length} | "
            f"microbatch={MICROBATCH} | "
            f"accumulation={ACCUMULATION_STEPS} | "
            f"effective_batch={EFFECTIVE_BATCH} | "
            f"tokens/update={TOKENS_PER_UPDATE} | amp ==="
        )
        for key, value in results.items():
            print(f"  {key}: {value}")

    return results


if __name__ == "__main__":
    try:
        run()
    finally:
        cleanup_distributed()
