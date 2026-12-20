import numpy as np
import torch

from core.tensor import Tensor as NumPyTensor
from nn.gpt import GPT, GPTConfig
from torch_backend.conversion import numpy_to_torch


def compare_gradient(
    numpy_parameter: NumPyTensor,
    torch_parameter: torch.Tensor,
    transpose: bool = False,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> None:
    # 1. Retrieve the NumPy parameter gradient.
    numpy_gradient = numpy_parameter.grad

    # 2. Retrieve the PyTorch parameter gradient.
    if torch_parameter.grad is None:
        raise ValueError("PyTorch parameter has no gradient")
    torch_gradient = torch_parameter.grad

    # 3. Move the PyTorch gradient to the CPU and convert it to NumPy.
    torch_gradient = torch_gradient.detach().cpu().numpy()

    # 4. Account for transposed parameter layouts.
    if transpose:
        numpy_gradient = numpy_gradient.T

    # 5. Compare the gradients using np.testing.assert_allclose().
    np.testing.assert_allclose(
        numpy_gradient,
        torch_gradient,
        rtol=rtol,
        atol=atol,
    )


def test_gradient_parity():
    np.random.seed(42)
    torch.manual_seed(42)

    config = GPTConfig(
        vocab_size=256,
        context_length=16,
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
    )

    numpy_model = GPT(config)
    torch_model = numpy_to_torch(numpy_model).cpu().double()

    token_ids = np.random.randint(
        0, config.vocab_size, size=(2, 8)
    ).astype(np.int64)
    targets = np.random.randint(
        0, config.vocab_size, size=(2, 8)
    ).astype(np.int64)

    torch_token_ids = torch.from_numpy(token_ids)
    torch_targets = torch.from_numpy(targets)

    numpy_model.zero_grad()
    torch_model.zero_grad()

    # NumPy forward and backward
    numpy_logits = numpy_model(token_ids)
    numpy_loss = numpy_logits.cross_entropy(targets)
    numpy_loss.backward()

    # PyTorch forward and backward
    torch_logits = torch_model(torch_token_ids)
    torch_loss = torch.nn.functional.cross_entropy(
        torch_logits.reshape(-1, config.vocab_size),
        torch_targets.reshape(-1),
    )
    torch_loss.backward()

    np.testing.assert_allclose(
        numpy_loss.data,
        torch_loss.detach().cpu().numpy(),
        rtol=1e-7,
        atol=1e-8,
    )

    compared = 0

    # Embeddings
    compare_gradient(
        numpy_model.embedding.weights,
        torch_model.embedding.weight,
    )
    compared += 1

    compare_gradient(
        numpy_model.positional_embedding.weights,
        torch_model.positional_embedding.weight,
    )
    compared += 1

    # Transformer blocks, using the same mapping as numpy_to_torch()
    for np_block, torch_block in zip(
        numpy_model.transformer_blocks,
        torch_model.transformer,
    ):
        compare_gradient(
            np_block.attention.query_weight,
            torch_block.attention.query.weight,
            transpose=True,
        )
        compare_gradient(
            np_block.attention.key_weight,
            torch_block.attention.key.weight,
            transpose=True,
        )
        compare_gradient(
            np_block.attention.value_weight,
            torch_block.attention.value.weight,
            transpose=True,
        )
        compare_gradient(
            np_block.attention.output_weight,
            torch_block.attention.out.weight,
            transpose=True,
        )
        compared += 4

        compare_gradient(
            np_block.feed_forward.fc1.weights,
            torch_block.feed_forward.fc1.weight,
        )
        compare_gradient(
            np_block.feed_forward.fc1.bias,
            torch_block.feed_forward.fc1.bias,
        )
        compare_gradient(
            np_block.feed_forward.fc2.weights,
            torch_block.feed_forward.fc2.weight,
        )
        compare_gradient(
            np_block.feed_forward.fc2.bias,
            torch_block.feed_forward.fc2.bias,
        )
        compared += 4

        compare_gradient(
            np_block.ln1.gamma,
            torch_block.norm1.weight,
        )
        compare_gradient(
            np_block.ln1.beta,
            torch_block.norm1.bias,
        )
        compare_gradient(
            np_block.ln2.gamma,
            torch_block.norm2.weight,
        )
        compare_gradient(
            np_block.ln2.beta,
            torch_block.norm2.bias,
        )
        compared += 4

    # Final LayerNorm
    compare_gradient(
        numpy_model.ln_final.gamma,
        torch_model.ln_f.weight,
    )
    compare_gradient(
        numpy_model.ln_final.beta,
        torch_model.ln_f.bias,
    )
    compared += 2

    # Language modeling head
    compare_gradient(
        numpy_model.linear.weights,
        torch_model.lm_head.weight,
    )
    compare_gradient(
        numpy_model.linear.bias,
        torch_model.lm_head.bias,
    )
    compared += 2

    assert compared == len(numpy_model.parameters())
    assert compared == len(list(torch_model.parameters()))

    print(f"NumPy loss: {float(numpy_loss.data):.12f}")
    print(f"PyTorch loss: {torch_loss.item():.12f}")
    print(f"Compared gradients for {compared} parameters.")
    print("Gradient parity passed.")


if __name__ == "__main__":
    test_gradient_parity()
