from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


class FastBPETokenizer:
    def __init__(self) -> None:
        self._tokenizer = Tokenizer(BPE())
        self._tokenizer.pre_tokenizer = ByteLevel(
            add_prefix_space=False,
        )
        self._tokenizer.decoder = ByteLevelDecoder()

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def eos_token_id(self) -> int:
        token_id = self._tokenizer.token_to_id("</s>")

        if token_id is None:
            raise ValueError("EOS token has not been registered")

        return token_id
        
    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = 4096,
    ) -> None:
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            initial_alphabet=ByteLevel.alphabet(),
            special_tokens=[
                "<|endoftext|>",
                "<|pad|>",
                "<|user|>",
                "<|assistant|>",
                "<|system|>",
                "</s>",
            ],
        )

        self._tokenizer.train_from_iterator(
            texts,
            trainer=trainer,
        )

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        return self._tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def save(self, path: str | Path) -> None:
        self._tokenizer.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "FastBPETokenizer":
        tokenizer = Tokenizer.from_file(str(path))
        instance = cls()
        instance._tokenizer = tokenizer
        return instance