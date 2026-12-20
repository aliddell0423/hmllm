from autograd.autograd import Value
from autograd.nn import MLP
import random

random.seed(42)

xs = [
    [Value(0.0), Value(0.0)],
    [Value(0.0), Value(1.0)],
    [Value(1.0), Value(0.0)],
    [Value(1.0), Value(1.0)],
]

targets = [0.0, 1.0, 1.0, 0.0]

model = MLP(2, [4, 1])

learning_rate = 0.1
epochs = 1000

for epoch in range(epochs):

    # 1. Calculate predictions for all samples
    predictions = [model(x) for x in xs]

    # 2. Calculate combined MSE as a Value object
    loss = sum((p - t) ** 2 for p, t in zip(predictions, targets)) / len(targets)

    # 3. Reset all parameter gradients
    for p in model.parameters():
        p.grad = 0.0

    # 4. Automatically calculate gradients
    loss.backward()

    # 5. Update parameter values
    for p in model.parameters():
        p.data -= learning_rate * p.grad

    # 6. Report progress
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.data}")

for x, target in zip(xs, targets):
    prediction = model(x)
    print(
        f"Input: {[v.data for v in x]}, "
        f"Prediction: {prediction.data:.6f}, "
        f"Target: {target}"
    )

for x in xs:
    hidden = model.layers[0](x)

    print(
        f"Input: {[v.data for v in x]}, "
        f"Hidden: {[round(v.data, 6) for v in hidden]}"
    )

for i, neuron in enumerate(model.layers[0].neurons):
    print(f"Neuron {i}")

    for p in neuron.parameters():
        print(f"  Data: {p.data:.6f}, Grad: {p.grad:.6f}")