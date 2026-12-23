"""Train the fast BPE tokenizer on the TinyStories corpus."""

from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from data_tools.fast_tokenizer import FastBPETokenizer

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
VOCAB_SIZE = 4096
OUTPUT_PATH = DATA_DIR / f"tokenizer_tinystories_{VOCAB_SIZE}.json"


def main() -> None:
    dataset = load_dataset("roneneldan/TinyStories", split="train")
    texts = (row["text"] for row in dataset)

    tokenizer = FastBPETokenizer()
    tokenizer.train(tqdm(texts, total=len(dataset), desc="BPE"), vocab_size=VOCAB_SIZE)
    tokenizer.save(OUTPUT_PATH)

    print(f"vocab_size: {tokenizer.vocab_size}")
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
