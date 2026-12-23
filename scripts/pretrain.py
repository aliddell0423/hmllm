"""HMLLM-Small pretraining on TinyStories.

Prepare data once:
    python -m data_tools.prepare_tinystories

Dual GPU:
    torchrun --standalone --nproc-per-node=2 -m scripts.pretrain

Resume:
    torchrun --standalone --nproc-per-node=2 -m scripts.pretrain \\
        --resume-from checkpoints/hmllm-small/checkpoint_step_500.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_tools.fast_tokenizer import FastBPETokenizer
from data_tools.memmap_dataset import MemmapLanguageModelDataset
from nn.gpt import GPTConfig
from torch_backend.checkpoint import load_checkpoint, save_checkpoint, unwrap_model
from torch_backend.distributed import (
    cleanup_distributed,
    get_local_rank,
    get_rank,
    is_distributed,
    is_main_process,
    setup_distributed,
)
from torch_backend.gpt import GPT
from torch_backend.trainer import Trainer
from training.trainer import TrainingConfig

# Must match between fresh runs and resumes: fused_qkv changes parameter names.
FUSED_QKV = True
OPTIMIZED_ATTENTION = True
USE_AMP = True
GRADIENT_ACCUMULATION_STEPS = 2

PROMPTS = [
    "Once upon a time,",
    "There was a little girl named",
    "One day, Tom went to the park.",
    '"Why are you sad?" asked Lucy.',
    "The little dog wanted to",
]
SAMPLE_INTERVAL = 500
SAMPLE_MAX_NEW_TOKENS = 80
SAMPLE_TEMPERATURE = 0.8
SAMPLE_TOP_K = 50
SAMPLE_SEED = 0

TRAINING_CONFIG = TrainingConfig(
    batch_size=16,
    sequence_length=512,
    max_steps=3000,
    learning_rate=3e-4,
    min_learning_rate=3e-5,
    warmup_steps=100,
    weight_decay=0.1,
    max_grad_norm=1.0,
    eval_interval=100,
    eval_batches=20,
    checkpoint_interval=500,
    checkpoint_dir="checkpoints/hmllm-small",
)


def sample_prompts(
    trainer: Trainer,
    tokenizer: FastBPETokenizer,
    step: int,
) -> None:
    model = unwrap_model(trainer.model)
    was_training = model.training
    model.eval()
    # Same seed every time so samples are comparable across training.
    generator = torch.Generator(device=trainer.device).manual_seed(SAMPLE_SEED)
    print(f"--- Samples at step {step} ---")
    for prompt in PROMPTS:
        token_ids = torch.tensor(
            [tokenizer.encode(prompt)], dtype=torch.long, device=trainer.device
        )
        output = model.generate(
            token_ids,
            max_new_tokens=SAMPLE_MAX_NEW_TOKENS,
            temperature=SAMPLE_TEMPERATURE,
            top_k=SAMPLE_TOP_K,
            generator=generator,
        )
        print(f"[{prompt}] {tokenizer.decode(output[0].tolist())!r}")
    print("---")
    model.train(was_training)


def main(
    data_dir: str | Path,
    resume_from: str | Path | None = None,
) -> None:
    data_dir = Path(data_dir)
    if is_distributed():
        setup_distributed()
    try:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        # Per-rank seed so each GPU samples different batches.
        np.random.seed(1234 + get_rank())

        metadata = json.loads((data_dir / "metadata.json").read_text())
        tokenizer = FastBPETokenizer.load(metadata["tokenizer_path"])
        config = TRAINING_CONFIG
        train_dataset = MemmapLanguageModelDataset(
            metadata["train_path"], config.sequence_length
        )
        val_dataset = MemmapLanguageModelDataset(
            metadata["validation_path"], config.sequence_length
        )

        model_config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=config.sequence_length,
            embedding_dim=384,
            num_heads=6,
            num_layers=8,
            expansion_factor=4,
        )
        model = GPT(
            model_config,
            fused_qkv=FUSED_QKV,
            optimized_attention=OPTIMIZED_ATTENTION,
        )
        device = f"cuda:{get_local_rank()}"
        trainer = Trainer(
            model,
            train_dataset,
            val_dataset,
            config,
            device=device,
            use_amp=USE_AMP,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        )

        start_step = 0
        if resume_from is not None:
            start_step = load_checkpoint(trainer, resume_from)

        if is_main_process():
            print(
                f"params={model.num_parameters():,} "
                f"train_tokens={train_dataset.num_tokens:,} "
                f"val_tokens={val_dataset.num_tokens:,} "
                f"tokens_per_step={trainer.tokens_per_step:,} "
                f"start_step={start_step} max_steps={config.max_steps}"
            )

        def on_eval(step: int) -> None:
            if is_main_process() and step % SAMPLE_INTERVAL == 0:
                sample_prompts(trainer, tokenizer, step)

        trainer.train(start_step=start_step, on_eval=on_eval)

        final_path = Path(config.checkpoint_dir) / "final.pt"
        save_checkpoint(trainer, final_path, config.max_steps)
        if is_main_process():
            sample_prompts(trainer, tokenizer, config.max_steps)
            print(f"Saved final checkpoint: {final_path}")
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/tinystories"))
    parser.add_argument("--resume-from", type=Path, default=None)
    args = parser.parse_args()
    main(args.data_dir, args.resume_from)
