
from core.tensor import Tensor
import numpy as np

for axis in [None, 0, 1, 2, -1, (0, 2), (0, 1, 2)]:
    for keepdims in [True, False]:
        a = Tensor(np.ones((2, 3, 4)))
        b = a.sum(axis=axis, keepdims=keepdims)

        b.grad = np.ones_like(b.data)
        b._backward()

        assert a.grad.shape == a.shape
        np.testing.assert_allclose(a.grad, np.ones_like(a.data))

        print(f"Passed: axis={axis}, keepdims={keepdims}")

a = Tensor([[1, 2, 3], [4, 5, 6]])
b = a.sum(axis=1)

b.grad = np.array([2.0, 3.0])
b._backward()

np.testing.assert_allclose(
    a.grad,
    [[2, 2, 2], [3, 3, 3]]
)

a = Tensor([[1, 2, 3], [4, 5, 6]])
b = a.mean(axis=1)

b.grad = np.array([2.0, 3.0])
b._backward()

np.testing.assert_allclose(b.data, [2.0, 5.0])

np.testing.assert_allclose(
    a.grad,
    [
        [2/3, 2/3, 2/3],
        [1.0, 1.0, 1.0],
    ]
)

a = Tensor([[1, 2, 3], [4, 5, 6]])
b = Tensor([10, 20, 30])

c = a * b

c.grad = np.ones_like(c.data)
c._backward()

np.testing.assert_allclose(
    a.grad,
    [[10, 20, 30],
     [10, 20, 30]]
)

np.testing.assert_allclose(
    b.grad,
    [5, 7, 9]
)

a = Tensor(np.ones((2, 1, 3, 4)))
b = Tensor(np.ones((1, 5, 4, 6)))

c = a @ b

assert c.shape == (2, 5, 3, 6)

c.grad = np.ones_like(c.data)
c._backward()

assert a.grad.shape == a.shape
assert b.grad.shape == b.shape

np.testing.assert_allclose(c.data, 4.0)
np.testing.assert_allclose(a.grad, 30.0)
np.testing.assert_allclose(b.grad, 6.0)

print("Broadcasted matmul passed.")

a = Tensor([[1, 2, 3], [4, 5, 6]])
b = Tensor([10, 20, 30])

c = a + b
d = c ** 2
loss = d.sum()

loss.backward()

np.testing.assert_allclose(loss.data, 3811.0)

np.testing.assert_allclose(
    a.grad,
    [[22, 44, 66],
     [28, 50, 72]]
)

np.testing.assert_allclose(
    b.grad,
    [50, 94, 138]
)

print("Tensor autograd passed.")