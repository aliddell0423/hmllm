"""PyTorch GPT training entrypoint.

Single GPU:
    python -m training.train_torch

Dual GPU:
    torchrun --nproc_per_node=2 --module training.train_torch

Resume from a checkpoint:
    python -m training.train_torch --resume checkpoints/checkpoint_step_2500.pt
"""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from data_tools.dataset import LanguageModelDataset, train_val_split
from data_tools.tokenizer import BPETokenizer
from nn.gpt import GPTConfig
from torch_backend.checkpoint import load_checkpoint
from torch_backend.distributed import (
    get_local_rank,
    get_rank,
    get_world_size,
    is_main_process,
)
from torch_backend.gpt import GPT
from torch_backend.trainer import Trainer
from training.trainer import TrainingConfig

# Model architecture (GPT ~5.4M params at vocab_size=1024).
VOCAB_SIZE = 4096
CONTEXT_LENGTH = 512
EMBEDDING_DIM = 384
NUM_HEADS = 6
NUM_LAYERS = 8
EXPANSION_FACTOR = 4

# Training hyperparameters.
MAX_STEPS = 5000
LEARNING_RATE = 6e-4
MIN_LEARNING_RATE = 6e-5
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
EVAL_INTERVAL = 250
EVAL_BATCHES = 20
CHECKPOINT_INTERVAL = 500
CHECKPOINT_DIR = "checkpoints"

# Per-GPU microbatch derived from world size keeps the effective batch
# constant: 128 on one GPU, 64 on two.
WORLD_SIZE = get_world_size()
BASE_MICROBATCH = 64
ACCUMULATION_STEPS = 4

if BASE_MICROBATCH % WORLD_SIZE != 0:
    raise ValueError(
        f"world_size={WORLD_SIZE} does not divide microbatch={BASE_MICROBATCH}"
    )
MICROBATCH = BASE_MICROBATCH // WORLD_SIZE
EFFECTIVE_BATCH = MICROBATCH * WORLD_SIZE * ACCUMULATION_STEPS

# Must match between fresh runs and resumes or load_state_dict will fail
# (fused_qkv changes parameter names; optimized_attention does not).
FUSED_QKV = True
OPTIMIZED_ATTENTION = True
USE_AMP = True


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def build_datasets() -> tuple[LanguageModelDataset, LanguageModelDataset]:
    text = (DATA_DIR / "shakespeare.txt").read_text(encoding="utf-8")

    # Cache key covers vocab size and corpus content so stale artifacts
    # are never reused. Under DDP every rank may build the cache
    # redundantly; atomic renames keep concurrent writers safe.
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    tokenizer_path = DATA_DIR / f"tokenizer_{VOCAB_SIZE}_{digest}.pkl"
    ids_path = DATA_DIR / f"token_ids_{VOCAB_SIZE}_{digest}.npy"

    if tokenizer_path.exists() and ids_path.exists():
        token_ids = np.load(ids_path)
    else:
        tokenizer = BPETokenizer()
        tokenizer.train(text, vocab_size=VOCAB_SIZE)
        token_ids = np.array(tokenizer.encode(text), dtype=np.int64)

        tmp_ids = ids_path.with_name(ids_path.stem + ".tmp.npy")
        np.save(tmp_ids, token_ids)
        tmp_ids.replace(ids_path)

        tmp_tok = tokenizer_path.with_name(tokenizer_path.name + ".tmp")
        tokenizer.save(str(tmp_tok))
        tmp_tok.replace(tokenizer_path)

    train_ids, val_ids = train_val_split(token_ids)
    return (
        LanguageModelDataset(train_ids, sequence_length=CONTEXT_LENGTH),
        LanguageModelDataset(val_ids, sequence_length=CONTEXT_LENGTH),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="checkpoint path to resume from",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="override config max_steps",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="override config warmup_steps",
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    # Decorrelate per-rank batch sampling so each GPU sees different data.
    np.random.seed(1234 + get_rank())

    train_dataset, val_dataset = build_datasets()

    start_step = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_config = checkpoint["model_config"]
        training_config = checkpoint["training_config"]
    else:
        model_config = GPTConfig(
            vocab_size=VOCAB_SIZE,
            context_length=CONTEXT_LENGTH,
            embedding_dim=EMBEDDING_DIM,
            num_heads=NUM_HEADS,
            num_layers=NUM_LAYERS,
            expansion_factor=EXPANSION_FACTOR,
        )
        training_config = TrainingConfig(
            batch_size=MICROBATCH,
            sequence_length=CONTEXT_LENGTH,
            max_steps=MAX_STEPS,
            learning_rate=LEARNING_RATE,
            min_learning_rate=MIN_LEARNING_RATE,
            warmup_steps=WARMUP_STEPS,
            weight_decay=WEIGHT_DECAY,
            max_grad_norm=MAX_GRAD_NORM,
            eval_interval=EVAL_INTERVAL,
            eval_batches=EVAL_BATCHES,
            checkpoint_interval=CHECKPOINT_INTERVAL,
            checkpoint_dir=CHECKPOINT_DIR,
        )

    if args.max_steps is not None:
        training_config = replace(training_config, max_steps=args.max_steps)
    if args.warmup_steps is not None:
        training_config = replace(
            training_config, warmup_steps=args.warmup_steps
        )

    model = GPT(
        model_config,
        fused_qkv=FUSED_QKV,
        optimized_attention=OPTIMIZED_ATTENTION,
    )
    num_params = model.num_parameters()

    trainer = Trainer(
        model,
        train_dataset,
        val_dataset,
        training_config,
        device=f"cuda:{get_local_rank()}",
        use_amp=USE_AMP,
        gradient_accumulation_steps=ACCUMULATION_STEPS,
    )

    if is_main_process():
        print(
            f"world_size={WORLD_SIZE} microbatch={MICROBATCH} "
            f"accumulation={ACCUMULATION_STEPS} "
            f"effective_batch={EFFECTIVE_BATCH} "
            f"params={num_params:,} max_steps={training_config.max_steps}"
        )
        if args.resume is not None:
            print(f"Resuming from {args.resume}")

    if args.resume is not None:
        start_step = load_checkpoint(trainer, args.resume)
        trainer.train(start_step=start_step)
    else:
        trainer.train()


if __name__ == "__main__":
    main()
