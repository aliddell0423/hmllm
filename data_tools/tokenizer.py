def text_to_bytes(text: str) -> list[int]:
    encoded = text.encode('utf-8')
    return list(encoded)


def bytes_to_text(token_ids: list[int]) -> str:
    return bytes(token_ids).decode('utf-8')


def build_base_vocab() -> dict[int, bytes]:
    return {i: bytes([i]) for i in range(256)}

def count_pairs(
    token_ids: list[int],
) -> dict[tuple[int, int], int]:
    pairs = {}
    for i in range(len(token_ids) - 1):
        pair = (token_ids[i], token_ids[i + 1])
        pairs[pair] = pairs.get(pair, 0) + 1
    return pairs

def merge_pair(
    token_ids: list[int],
    pair: tuple[int, int],
    new_id: int,
) -> list[int]:
    result = []
    i = 0
    while i < len(token_ids):
        if i < len(token_ids) - 1 and (token_ids[i], token_ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(token_ids[i])
            i += 1
    return result

def train_bpe(
    text: str,
    vocab_size: int,
) -> tuple[
    dict[int, bytes],
    dict[tuple[int, int], int],
]:
    # Validate vocabulary size

    vocab = build_base_vocab()
    merges = {}
    bytes_tokens = text_to_bytes(text)

    for i in range(vocab_size - 256):
        pairs = count_pairs(bytes_tokens)

        if not pairs:
            break

        best_pair = max(pairs, key=pairs.get)

        # Assign new token ID
        next_id = len(vocab)

        # Record merge rule
        merges[best_pair] = next_id

        # Construct new vocabulary entry
        vocab[next_id] = vocab[best_pair[0]] + vocab[best_pair[1]]

        # Merge the token sequence
        bytes_tokens = merge_pair(bytes_tokens, best_pair, next_id)

    return vocab, merges

def encode(
    text: str,
    merges: dict[tuple[int, int], int],
) -> list[int]:
    token_ids = text_to_bytes(text)

    while len(token_ids) >= 2:
        # 1. Identify all adjacent pairs in the current sequence.
        pairs = count_pairs(token_ids)

        # 2. Filter out pairs that do not exist in the learned merge dictionary.
        applicable_pairs = [pair for pair in pairs if pair in merges]

        # 5. Stop when no applicable merge rules remain.
        if not applicable_pairs:
            break

        # 3. Select the pair with the lowest assigned merge ID.
        best_pair = min(applicable_pairs, key=merges.get)

        # 4. Merge all non-overlapping occurrences using merge_pair().
        token_ids = merge_pair(token_ids, best_pair, merges[best_pair])

    return token_ids

def decode(
    token_ids: list[int],
    vocab: dict[int, bytes],
    errors: str = "strict",
) -> str:
    lookups = [vocab[token_id] for token_id in token_ids]
    return b"".join(lookups).decode("utf-8", errors=errors)


class BPETokenizer:
    def __init__(self) -> None:
        self.vocab = build_base_vocab()
        self.merges = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(self, text: str, vocab_size: int) -> None:
        self.vocab, self.merges = train_bpe(text, vocab_size)

    def encode(self, text: str) -> list[int]:
        return encode(text, self.merges)

    def decode(self, token_ids: list[int], errors: str = "strict") -> str:
        return decode(token_ids, self.vocab, errors=errors)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            from pickle import dump
            dump((self.vocab, self.merges), f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "rb") as f:
            from pickle import load
            vocab, merges = load(f)
            tokenizer = cls()
            tokenizer.vocab = vocab
            tokenizer.merges = merges
            return tokenizer