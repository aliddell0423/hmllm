# hmllm

Handwritten mini-LLM: numpy autograd reference implementation plus a PyTorch backend.

## Environment

- Venv: `.venv` (Python 3.14), activate with `.venv\Scripts\Activate.ps1`
- Install deps: `uv pip install -r requirements.txt`
- torch is NOT in requirements.txt — installed separately:
  `uv pip install "torch==2.16.0+cu132" --index-url https://download.pytorch.org/whl/cu132`
- GPUs: 2x Quadro RTX 6000 (24 GiB each), visible as `cuda:0`/`cuda:1`
- WSL2 (mirrored networking via ~/.wslconfig): both GPUs visible,
  torch 2.16.0+cu132 in `~/nccl-test` venv, NCCL verified working
  (2-GPU all_reduce passes). Repo reachable at /mnt/c/...

## Layout

- `nn/`, `core/`, `autograd/`, `optim/`, `losses/`, `data_tools/` — numpy reference stack
- `torch_backend/` — PyTorch reimplementation (`gpt.py`, `trainer.py`, `conversion.py`)
- `training/trainer.py` — numpy `Trainer` + shared `TrainingConfig` dataclass
- `benchmarks/` — `benchmark_training.py` (metric harness) + `run_benchmark.py` (sweep driver)
- `tests/` — pytest suite

## Commands

- Tests: `python -m pytest tests/`
- Benchmark: `python -m benchmarks.run_benchmark` (GPU batch-size x AMP sweep)

## Benchmark findings (GPT 6L/256d, seq_len=128, ~5.4M params)

- Sweet spot: **batch_size=128** — best tokens/sec per GB VRAM.
  bs=256 gains only ~5% tokens/s for ~2x memory.
- AMP (`use_amp=True` in Trainer) wins at batch_size>=64 (~30% at bs=128),
  loses slightly at bs=16/32 due to autocast overhead.
- Peak VRAM at bs=128: ~3.6 GiB allocated / ~4.5 GiB reserved (AMP),
  ~3.8 / ~4.9 GiB (no AMP).

## Gradient accumulation findings (effective batch 256, AMP, cuda:0)

- Sweet spot: **microbatch=128 x accumulation=2** — ~97% of peak
  throughput (174.6k vs 180.0k tokens/s) at ~50% the memory (3.7 vs 7.2 GiB).
- Throughput collapses below microbatch=64: 32x8 -> 91.8k, 16x16 -> 46.7k
  tokens/s (kernel-launch overhead dominates tiny microbatches).

## Fused QKV attention (microbatch=128, acc=2, effective 256, AMP, cuda:0)

- `GPT(fused_qkv=True)` / `TransformerBlock(fused_qkv=True)` swaps
  Q/K/V projections for a single fused `qkv` Linear.
- Gain is marginal: ~+3-4.5% tokens/s (178k vs 170-173k) and ~96 MiB less
  peak memory — fewer GEMM launches, but the model is too small for
  fused-QKV to matter much.

## SDPA attention (microbatch=128, acc=2, effective 256, AMP, cuda:0)

- `GPT(optimized_attention=True)` routes attention through
  `torch.nn.functional.scaled_dot_product_attention` (is_causal=True)
  via `optimized_scaled_dot_product_attention()` in
  `torch_backend/attention.py`. Combines with `fused_qkv` independently.
- Result: **+23% tokens/s** (213k vs 173k baseline) and ~670 MiB less peak
  memory vs qkv+manual; ~+20% / ~570 MiB vs fused_qkv+manual.
- PyTorch picks the backend automatically — on Turing (sm_75) it is NOT
  FlashAttention-2; verify which backend fires before assuming kernel gains.
  Memory benefit grows with context length (no materialized T x T matrix).
