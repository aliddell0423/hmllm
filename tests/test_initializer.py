import numpy as np
from nn.tensor_nn import Linear
from nn.initializers import kaiming_normal

layer = Linear(
    768,
    1024,
    initializer=kaiming_normal
)

assert layer.weights.shape == (1024, 768)
assert layer.bias.shape == (1024,)

np.testing.assert_allclose(
    layer.weights.data.var(),
    2 / 768,
    rtol=0.02
)

np.testing.assert_allclose(
    layer.bias.data,
    np.zeros(1024)
)

print("Linear initialization passed.")