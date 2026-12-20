from core.tensor import Tensor
from nn.tensor_nn import MLP
from optim.optimizers import Adam
import numpy as np

np.random.seed(42)

x = Tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
])

targets = Tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0],
])

model = MLP(2, [4, 1])
optimizer = Adam(model.parameters(), learning_rate=0.01)

epochs = 1000

for epoch in range(epochs):
    optimizer.zero_grad()
    predictions = model(x)
    loss = ((predictions - targets) ** 2).mean()
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f"Epoch {epoch}: loss = {loss.data}")
