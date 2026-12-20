import numpy as np
from core.tensor import Tensor
from nn.attention import MultiHeadAttention

np.random.seed(42)

mha = MultiHeadAttention(
    embedding_dim=8,
    num_heads=4,
)

x = Tensor(np.random.randn(2, 5, 8))

out = mha(x)

assert out.shape == (2, 5, 8)

loss = (out ** 2).mean()
loss.backward()

for p in mha.parameters():
    assert p.grad.shape == p.data.shape
    assert np.all(np.isfinite(p.grad))
    assert np.any(p.grad != 0)

assert np.any(x.grad != 0)

print("Multi-head attention passed.")