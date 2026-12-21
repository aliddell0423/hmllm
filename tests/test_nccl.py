import torch
import torch.distributed as dist

print("PyTorch:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)

    print(f"\nGPU {i}: {props.name}")
    print(f"VRAM: {props.total_memory / 1024**3:.2f} GiB")
    print(f"Compute capability: {props.major}.{props.minor}")

print("\nDistributed available:", dist.is_available())
print("NCCL available:", dist.is_nccl_available())