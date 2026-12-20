import numpy as np
from nn.mlp import MLP
from losses.losses import mse_loss, mse_loss_backward

x = np.array([
    [0., 0.],
    [0., 1.],
    [1., 0.],
    [1., 1.],
])

target = np.array([
    [0.],
    [1.],
    [1.],
    [0.],
])

input_features = 2
hidden_features = 4
output_features = 1

learning_rate = 0.1
epochs = 10000

np.random.seed(42)

model = MLP(input_features, hidden_features, output_features)

for epoch in range(epochs):
    output = model.forward(x)
    loss = mse_loss(output, target)
    model.backward(mse_loss_backward(output, target))
    model.step(learning_rate)
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss}")

prediction = model.forward(x)

print("Predictions:")
print(prediction)

print("Targets:")
print(target)

print("Classification:")
print((prediction >= 0.5).astype(int))

print("Final loss:")
print(mse_loss(prediction, target))