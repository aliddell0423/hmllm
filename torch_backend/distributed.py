import os
import torch
import torch.distributed as dist

def setup_distributed() -> tuple[int, int, int, torch.device]:
    RANK = int(os.environ.get("RANK", "0"))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
    WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
    DEVICE = torch.device(f"cuda:{LOCAL_RANK}")

    if not dist.is_initialized():
        if "MASTER_ADDR" in os.environ:
            dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(
                backend="nccl",
                init_method="tcp://127.0.0.1:29500",
                rank=RANK,
                world_size=WORLD_SIZE,
            )
    torch.cuda.set_device(DEVICE)

    return RANK, LOCAL_RANK, WORLD_SIZE, DEVICE


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()

def is_distributed() -> bool:
    return os.environ.get("WORLD_SIZE", "1") != "1"

def is_main_process() -> bool:
    return os.environ.get("RANK", "0") == "0"

def get_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))

def get_rank() -> int:
    return int(os.environ.get("RANK", "0"))

def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))