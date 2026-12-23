from datasets import load_dataset

dataset = load_dataset("roneneldan/TinyStories")

print(dataset)
print(dataset["train"][0]["text"])