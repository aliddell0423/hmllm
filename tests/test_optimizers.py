
from optim.optimizers import Adam, AdamW
from core.tensor import Tensor
import numpy as np

p = Tensor([1.0, 2.0, 3.0])
p.grad = np.array([0.1, -0.2, 0.3])

optimizer = Adam([p], learning_rate=0.01)
optimizer.step()

np.testing.assert_allclose(
    p.data,
    [0.99, 2.01, 2.99],
    atol=1e-8,
)

print("Adam first step passed.")

p = Tensor([1.0, 2.0, 3.0])
p.grad = np.array([0.1, -0.2, 0.3])

optimizer = AdamW(
    [p],
    learning_rate=0.01,
    weight_decay=0.1,
)

optimizer.step()

np.testing.assert_allclose(
    p.data,
    [0.989, 2.008, 2.987],
    atol=1e-8,
)

print("AdamW combined update passed.")