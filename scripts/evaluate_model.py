"""Evaluate a pretrained HMLLM checkpoint.

    python -m scripts.evaluate_model \\
        --checkpoint checkpoints/hmllm-small/final.pt
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from data_tools.fast_tokenizer import FastBPETokenizer
from data_tools.memmap_dataset import MemmapLanguageModelDataset
from torch_backend.gpt import GPT

PROMPTS = {
    "Basic English": "Once upon a time,",
    "Narrative consistency": "Lucy had a little dog named Max.",
    "Dialogue": '"Why are you crying?" asked Tom.',
    "Causal reasoning": "It started raining, so Sarah decided to",
    "Simple arithmetic": "Tom had two apples. His mother gave him one more. Now Tom had",
    "Instruction following": "List three colors:",
}
BATCH_SIZE = 16
SAMPLE_SEED = 0


def load_model(
    checkpoint_path: str | Path,
    device: str,
) -> GPT:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_state_dict"]
    # fused_qkv isn't stored in the checkpoint; infer it from parameter names.
    fused_qkv = any(".qkv." in key for key in state_dict)
    model = GPT(
        checkpoint["model_config"],
        fused_qkv=fused_qkv,
        optimized_attention=True,
    )
    model.load_state_dict(state_dict)
    return model.to(device).eval()


@torch.no_grad()
def evaluate_model(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    validation_path: str | Path,
    device: str = "cuda:0",
    num_batches: int = 100,
) -> dict[str, float]:
    if num_batches <= 0:
        raise ValueError("num_batches must be positive")
    model = load_model(checkpoint_path, device)
    tokenizer = FastBPETokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("tokenizer and model vocab sizes differ")

    sequence_length = model.config.context_length
    dataset = MemmapLanguageModelDataset(validation_path, sequence_length)
    # Deterministic, non-overlapping windows so results are comparable
    # across checkpoints (training eval samples random windows).
    num_windows = min(num_batches * BATCH_SIZE, len(dataset) // sequence_length)

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    for batch_start in range(0, num_windows, BATCH_SIZE):
        indices = range(batch_start, min(batch_start + BATCH_SIZE, num_windows))
        samples = [dataset[i * sequence_length] for i in indices]
        inputs = torch.as_tensor([s[0] for s in samples], device=device)
        targets = torch.as_tensor([s[1] for s in samples], device=device)
        with torch.amp.autocast("cuda"):
            logits = model(inputs)
        logits = logits.float().reshape(-1, logits.size(-1))
        targets = targets.reshape(-1)
        total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
        total_correct += (logits.argmax(dim=-1) == targets).sum().item()
        total_tokens += targets.numel()

    loss = total_loss / total_tokens
    return {
        "val_loss": loss,
        "val_perplexity": math.exp(loss),
        "val_token_accuracy": total_correct / total_tokens,
        "val_tokens_evaluated": float(total_tokens),
        "uniform_baseline_loss": math.log(model.config.vocab_size),
    }


@torch.no_grad()
def evaluate_generation(
    model: GPT,
    tokenizer: FastBPETokenizer,
    prompts: list[str],
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
) -> list[str]:
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    completions = []
    for prompt in prompts:
        # Fixed seed per prompt so outputs are reproducible across checkpoints.
        generator = torch.Generator(device=device).manual_seed(SAMPLE_SEED)
        prompt_ids = tokenizer.encode(prompt)
        token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        output = model.generate(
            token_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
            eos_token_id=tokenizer.eos_token_id,
        )
        completions.append(tokenizer.decode(output[0, len(prompt_ids):].tolist()))
    model.train(was_training)
    return completions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/hmllm-small/final.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/tinystories"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-batches", type=int, default=100)
    args = parser.parse_args()

    metadata = json.loads((args.data_dir / "metadata.json").read_text())
    metrics = evaluate_model(
        args.checkpoint,
        metadata["tokenizer_path"],
        metadata["validation_path"],
        device=args.device,
        num_batches=args.num_batches,
    )
    print(json.dumps(metrics, indent=2))

    model = load_model(args.checkpoint, args.device)
    tokenizer = FastBPETokenizer.load(metadata["tokenizer_path"])
    completions = evaluate_generation(model, tokenizer, list(PROMPTS.values()))
    for (capability, prompt), completion in zip(PROMPTS.items(), completions):
        print(f"\n=== {capability} ===\n{prompt}{completion}")


if __name__ == "__main__":
    main()
