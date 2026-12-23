from pathlib import Path
import json

from datasets import load_dataset

from data_tools.fast_tokenizer import FastBPETokenizer
from data_tools.preprocess import tokenize_corpus


def prepare_tinystories(
    output_dir: str | Path,
    vocab_size: int = 4096,
    tokenizer_train_samples: int = 100_000,
) -> dict[str, int | str]:
    if tokenizer_train_samples <= 0:
        raise ValueError("tokenizer_train_samples must be positive")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("roneneldan/TinyStories")
    train_split = dataset["train"]
    validation_split = dataset["validation"]

    tokenizer = FastBPETokenizer()
    num_samples = min(tokenizer_train_samples, len(train_split))
    tokenizer.train(
        (row["text"] for row in train_split.select(range(num_samples))),
        vocab_size=vocab_size,
    )
    tokenizer_path = output_dir / f"tokenizer_tinystories_{vocab_size}.json"
    tokenizer.save(tokenizer_path)

    train_path = output_dir / "train.bin"
    validation_path = output_dir / "validation.bin"
    metadata: dict[str, int | str] = {
        "vocab_size": tokenizer.vocab_size,
        "eos_token_id": tokenizer.eos_token_id,
        "dtype": "uint16",
        "tokenizer_path": str(tokenizer_path),
        "train_path": str(train_path),
        "validation_path": str(validation_path),
        "train_tokens": tokenize_corpus(
            (row["text"] for row in train_split), tokenizer, train_path
        ),
        "validation_tokens": tokenize_corpus(
            (row["text"] for row in validation_split), tokenizer, validation_path
        ),
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    print(json.dumps(prepare_tinystories("data/tinystories"), indent=2))
