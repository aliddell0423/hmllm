from pathlib import Path

import numpy as np

from nn.gpt import GPT, GPTConfig
from data_tools.dataset import LanguageModelDataset, train_val_split
from data_tools.tokenizer import BPETokenizer
from training.trainer import Trainer, TrainingConfig

data_path = Path(__file__).resolve().parents[1] / "data" / "shakespeare.txt"
text = data_path.read_text(encoding="utf-8")

tokenizer = BPETokenizer()
tokenizer.train(text, vocab_size=512)
token_ids = np.array(tokenizer.encode(text), dtype=np.int64)
train_dataset, val_dataset = train_val_split(token_ids)

model_config = GPTConfig(
    vocab_size=tokenizer.vocab_size,
    context_length=32,
    embedding_dim=64,
    num_heads=4,
    num_layers=2,
    expansion_factor=4,
)

training_config = TrainingConfig(
    batch_size=4,
    sequence_length=32,
    max_steps=1000,
    learning_rate=0.001,
    min_learning_rate=0.0001,
    warmup_steps=100,
    weight_decay=0.01,
    max_grad_norm=1.0,
    eval_interval=100,
    eval_batches=10,
)

trainer = Trainer(
    model=GPT(model_config),
    train_dataset=LanguageModelDataset(
        token_ids=train_dataset,
        sequence_length=training_config.sequence_length,
    ),
    val_dataset=LanguageModelDataset(
        token_ids=val_dataset,
        sequence_length=training_config.sequence_length,
    ),
    config=training_config,
)

trainer.train()

prompt = "ROMEO:\n"
token_ids = np.array(
    [tokenizer.encode(prompt)],
    dtype=np.int64,
)
generated = trainer.model.generate(
    token_ids,
    max_new_tokens=200,
    temperature=0.8,
)
text = tokenizer.decode(generated[0].tolist(), errors="replace")
print("\nGenerated text:")
print(text)
