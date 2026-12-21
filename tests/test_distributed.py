"""NCCL all-reduce smoke test.

Single process:  python -m tests.test_distributed
two GPUs:        torchrun --nproc_per_node=2 --module tests.test_distributed
"""

import torch
import torch.distributed as dist

from torch_backend.distributed import cleanup_distributed, setup_distributed

__test__ = False


def test_all_reduce(
    rank: int,
    world_size: int,
    device: torch.device,
) -> None:
    assert dist.get_world_size() == world_size

    base = torch.arange(1, 129, dtype=torch.float32, device=device)
    tensor = base * (rank + 1)

    dist.all_reduce(tensor)

    expected = base * (world_size * (world_size + 1) // 2)
    torch.testing.assert_close(tensor, expected)

    if rank == 0:
        print(
            f"all_reduce passed: world_size={world_size} "
            f"tensor[0]={tensor[0].item():.0f} tensor[-1]={tensor[-1].item():.0f}"
        )


def main() -> None:
    rank, local_rank, world_size, device = setup_distributed()

    try:
        test_all_reduce(rank, world_size, device)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
