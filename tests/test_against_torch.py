import numpy as np
import torch

from core.tensor import Tensor

np.random.seed(42)

x_data = np.random.randn(8, 3)
w_data = np.random.randn(4, 3)
b_data = np.random.randn(4)

x = Tensor(x_data)
w = Tensor(w_data)
b = Tensor(b_data)

y = (x @ w.transpose() + b).gelu()
loss = (y ** 2).mean()

loss.backward()

tx = torch.tensor(
    x_data, dtype=torch.float64, requires_grad=True
)

tw = torch.tensor(
    w_data, dtype=torch.float64, requires_grad=True
)

tb = torch.tensor(
    b_data, dtype=torch.float64, requires_grad=True
)

ty = torch.nn.functional.gelu(
    tx @ tw.T + tb,
    approximate="tanh"
)

tloss = (ty ** 2).mean()
tloss.backward()

np.testing.assert_allclose(
    y.data, ty.detach().numpy(),
    rtol=1e-8, atol=1e-10
)

np.testing.assert_allclose(
    loss.data, tloss.item(),
    rtol=1e-8, atol=1e-10
)

for custom, reference in [(x, tx), (w, tw), (b, tb)]:
    np.testing.assert_allclose(
        custom.grad,
        reference.grad.numpy(),
        rtol=1e-8,
        atol=1e-10
    )

print("PyTorch verification passed.")