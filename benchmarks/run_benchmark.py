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


def run_benchmark(
    device: str,
    batch_size: int,
    use_amp: bool = False,
    accumulation_steps: int = 1,
    fused_qkv: bool = False,
    optimized_attention: bool = False,
    context_length: int = 128,
) -> dict[str, float | None]:
    # Re-seed so every configuration gets identical initial weights.
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    config = replace(
        training_config,
        batch_size=batch_size,
        sequence_length=context_length,
    )
    gpt_config = replace(model_config, context_length=context_length)

    # Datasets sized to the context length.
    train_dataset = LanguageModelDataset(
        train_ids,
        sequence_length=context_length,
    )
    val_dataset = LanguageModelDataset(
        val_ids,
        sequence_length=context_length,
    )

    # Instantiate a fresh model.
    model = GPT(
        gpt_config,
        fused_qkv=fused_qkv,
        optimized_attention=optimized_attention,
    )
    # Instantiate a fresh trainer.
    trainer = Trainer(
        model,
        train_dataset,
        val_dataset,
        config,
        device=device,
        use_amp=use_amp,
        gradient_accumulation_steps=accumulation_steps,
    )
    # Run benchmark_training().
    results = benchmark_training(trainer)
    # Print and return the results.
    amp_label = "amp" if use_amp else "no amp"
    qkv_label = "fused_qkv" if fused_qkv else "qkv"
    attn_label = "sdpa" if optimized_attention else "manual"
    variant = f"{qkv_label}+{attn_label}"
    effective_batch = batch_size * accumulation_steps
    print(
        f"\n=== {device} | {variant} | context={context_length} | "
        f"microbatch={batch_size} | "
        f"accumulation={accumulation_steps} | "
        f"effective_batch={effective_batch} | {amp_label} ==="
    )
    for key, value in results.items():
        print(f"  {key}: {value}")
    return results


if __name__ == "__main__":
    # Context-length sweep: manual vs optimized (SDPA) attention.
    # Microbatch scales as 16384 / context_length so tokens per microbatch
    # stay ~constant (manual attention at T=1024 with microbatch=128 would
    # need ~36 GiB of saved attention tensors -> OOM). accumulation=2 keeps
    # 32,768 tokens per optimizer step across all configs.
    context_lengths = [128, 256, 512, 1024]
    tokens_per_microbatch = 16384

    if torch.cuda.is_available():
        for context_length in context_lengths:
            microbatch = max(1, tokens_per_microbatch // context_length)
            for optimized_attention in (False, True):
                attn_label = "optimized" if optimized_attention else "manual"
                print(
                    f"Running benchmark for cuda:0 "
                    f"{attn_label} attention context={context_length} "
                    f"microbatch={microbatch} accumulation_steps=2 with amp"
                )
                run_benchmark(
                    "cuda:0",
                    batch_size=microbatch,
                    accumulation_steps=2,
                    use_amp=True,
                    fused_qkv=True,
                    optimized_attention=optimized_attention,
                    context_length=context_length,
                )
