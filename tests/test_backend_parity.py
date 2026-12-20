import numpy as np
import torch

from nn.gpt import GPT, GPTConfig
from torch_backend.conversion import numpy_to_torch


def test_backend_parity():
    np.random.seed(42)

    numpy_model = GPT(
        GPTConfig(
            vocab_size=256,
            context_length=16,
            embedding_dim=32,
            num_heads=4,
            num_layers=2,
        )
    )

    torch_model = numpy_to_torch(numpy_model)

    x = np.random.randint(
        0, 256, size=(2, 8)
    ).astype(np.int64)

    numpy_logits = numpy_model(x).data

    with torch.no_grad():
        torch_logits = torch_model(
            torch.from_numpy(x)
        ).cpu().numpy()

    assert numpy_logits.shape == torch_logits.shape

    np.testing.assert_allclose(
        numpy_logits,
        torch_logits,
        rtol=1e-7,
        atol=1e-8,
    )

    difference = np.abs(numpy_logits - torch_logits)

    print(f"Maximum difference: {difference.max():.3e}")
    print(f"Mean difference: {difference.mean():.3e}")

    assert (
        numpy_model.num_parameters()
        == torch_model.num_parameters()
    )

    print("Backend numerical parity passed.")


if __name__ == "__main__":
    test_backend_parity()