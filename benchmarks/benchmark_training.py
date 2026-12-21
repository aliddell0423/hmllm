import time

import torch
import torch.distributed as dist

from torch_backend.trainer import Trainer


def benchmark_training(
    trainer: Trainer,
    num_steps: int = 100,
    warmup_steps: int = 10,
) -> dict[str, float | None]:
    # 1. Validate arguments.
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")

    # 2. Determine whether the device is CUDA.
    device = torch.device(trainer.device)
    is_cuda = device.type == "cuda"

    # 3. Execute warmup training steps (excluded from measurement).
    for step in range(warmup_steps):
        trainer.train_step(step)

    # 4. Synchronize GPU and reset peak memory statistics.
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # 5. Start performance timer.
    start_time = time.perf_counter()

    # 6. Execute measured training steps.
    for step in range(warmup_steps, warmup_steps + num_steps):
        trainer.train_step(step)

    # 7. Synchronize GPU and stop performance timer.
    if is_cuda:
        torch.cuda.synchronize(device)
    total_time = time.perf_counter() - start_time

    # 8. Calculate throughput metrics.
    steps_per_second = num_steps / total_time
    time_per_step = total_time / num_steps
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    tokens_per_step = (
        trainer.config.batch_size
        * trainer.gradient_accumulation_steps
        * trainer.config.sequence_length
        * world_size
    )
    tokens_per_second = num_steps * tokens_per_step / total_time

    # 9. Retrieve peak memory statistics if using CUDA.
    peak_allocated_mib = None
    peak_reserved_mib = None
    if is_cuda:
        peak_allocated_mib = (
            torch.cuda.max_memory_allocated(device) / 1024**2
        )
        peak_reserved_mib = (
            torch.cuda.max_memory_reserved(device) / 1024**2
        )

    # 10. Return metrics.
    return {
        "total_time_seconds": total_time,
        "steps_per_second": steps_per_second,
        "time_per_step_seconds": time_per_step,
        "tokens_per_second": tokens_per_second,
        "peak_allocated_mib": peak_allocated_mib,
        "peak_reserved_mib": peak_reserved_mib,
    }
