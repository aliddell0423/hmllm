from nn.gpt import GPT, GPTConfig
import numpy as np
from losses.losses import cross_entropy, cross_entropy_backward
from optim.optimizers import AdamW
from core.tensor import Tensor

config = GPTConfig(
    vocab_size=16,
    context_length=8,
    embedding_dim=32,
    num_heads=4,
    num_layers=2,
)

model = GPT(config)

x = np.array([
    [1, 2, 3, 4, 5, 6, 7, 8],
    [8, 7, 6, 5, 4, 3, 2, 1],
], dtype=np.int64)

y = np.array([
    [2, 3, 4, 5, 6, 7, 8, 9],
    [7, 6, 5, 4, 3, 2, 1, 0],
], dtype=np.int64)

learning_rate = 0.001
epochs = 500

for epoch in range(epochs):
    optimizer = AdamW(model.parameters(), learning_rate=learning_rate)
    optimizer.zero_grad()
    logits = model(x)
    loss = logits.cross_entropy(y)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch}, Loss: {loss.data}")

logits = model(x)
predictions = np.argmax(logits.data, axis=-1)

print(predictions)
print(y)

accuracy = np.mean(predictions == y)
print(f"Accuracy: {accuracy:.2%}")