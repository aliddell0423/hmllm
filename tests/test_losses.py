import numpy as np
import torch
import torch.nn.functional as F

from core.primitives import layer_norm, layer_norm_backward

np.random.seed(42)

x = np.random.randn(2, 3, 4)
gamma = np.random.randn(4)
beta = np.random.randn(4)
grad_output = np.random.randn(2, 3, 4)

# Custom implementation
out = layer_norm(x, gamma, beta)

grad_x, grad_gamma, grad_beta = layer_norm_backward(
    x, gamma, grad_output
)

# PyTorch reference
tx = torch.tensor(x, requires_grad=True)
tg = torch.tensor(gamma, requires_grad=True)
tb = torch.tensor(beta, requires_grad=True)

tout = F.layer_norm(tx, (4,), tg, tb, eps=1e-5)
tout.backward(torch.tensor(grad_output))

# Verify forward and all three gradients
np.testing.assert_allclose(
    out, tout.detach().numpy(), atol=1e-10
)

np.testing.assert_allclose(
    grad_x, tx.grad.numpy(), atol=1e-10
)

np.testing.assert_allclose(
    grad_gamma, tg.grad.numpy(), atol=1e-10
)

np.testing.assert_allclose(
    grad_beta, tb.grad.numpy(), atol=1e-10
)

print("LayerNorm forward and backward verified.")