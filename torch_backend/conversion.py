import numpy as np
import torch

from nn.gpt import GPT as NumPyGPT
from torch_backend.gpt import GPT as TorchGPT


def numpy_to_torch(model: NumPyGPT) -> TorchGPT:
    torch_model = TorchGPT(model.config).double()

    # Embeddings
    copy_parameter(
        torch_model.embedding.weight,
        model.embedding.weights.data,
    )

    copy_parameter(
        torch_model.positional_embedding.weight,
        model.positional_embedding.weights.data,
    )

    # Transformer blocks
    for np_block, torch_block in zip(
        model.transformer_blocks,
        torch_model.transformer,
    ):
        # Attention projections
        copy_parameter(
            torch_block.attention.query.weight,
            np_block.attention.query_weight.data,
            transpose=True,
        )

        copy_parameter(
            torch_block.attention.key.weight,
            np_block.attention.key_weight.data,
            transpose=True,
        )

        copy_parameter(
            torch_block.attention.value.weight,
            np_block.attention.value_weight.data,
            transpose=True,
        )

        copy_parameter(
            torch_block.attention.out.weight,
            np_block.attention.output_weight.data,
            transpose=True,
        )

        # Feed-forward network
        copy_parameter(
            torch_block.feed_forward.fc1.weight,
            np_block.feed_forward.fc1.weights.data,
        )

        copy_parameter(
            torch_block.feed_forward.fc1.bias,
            np_block.feed_forward.fc1.bias.data,
        )

        copy_parameter(
            torch_block.feed_forward.fc2.weight,
            np_block.feed_forward.fc2.weights.data,
        )

        copy_parameter(
            torch_block.feed_forward.fc2.bias,
            np_block.feed_forward.fc2.bias.data,
        )

        # LayerNorm 1
        copy_parameter(
            torch_block.norm1.weight,
            np_block.ln1.gamma.data,
        )

        copy_parameter(
            torch_block.norm1.bias,
            np_block.ln1.beta.data,
        )

        # LayerNorm 2
        copy_parameter(
            torch_block.norm2.weight,
            np_block.ln2.gamma.data,
        )

        copy_parameter(
            torch_block.norm2.bias,
            np_block.ln2.beta.data,
        )

    # Final LayerNorm
    copy_parameter(
        torch_model.ln_f.weight,
        model.ln_final.gamma.data,
    )

    copy_parameter(
        torch_model.ln_f.bias,
        model.ln_final.beta.data,
    )

    # Language modeling head
    copy_parameter(
        torch_model.lm_head.weight,
        model.linear.weights.data,
    )

    copy_parameter(
        torch_model.lm_head.bias,
        model.linear.bias.data,
    )

    return torch_model

@torch.no_grad()
def copy_parameter(
    destination: torch.Tensor,
    source: np.ndarray,
    transpose: bool = False,
) -> None:
    if transpose:
        source = source.T

    if destination.shape != source.shape:
        raise ValueError(
            f"Shape mismatch: {destination.shape} != {source.shape}"
        )

    source_tensor = torch.from_numpy(source).to(
        device=destination.device,
        dtype=destination.dtype,
    )

    destination.copy_(source_tensor)