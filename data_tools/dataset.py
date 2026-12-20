import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


class LanguageModelDataset:
    def __init__(
        self,
        token_ids: list[int] | IntArray,
        sequence_length: int,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if len(token_ids) <= sequence_length:
            raise ValueError("token_ids must be longer than sequence_length")
        self.token_ids = np.array(token_ids, dtype=np.int64)
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return len(self.token_ids) - self.sequence_length

    def __getitem__(
        self,
        index: int,
    ) -> tuple[IntArray, IntArray]:
        start = index
        end = start + self.sequence_length
        return self.token_ids[start:end], self.token_ids[start + 1:end + 1]


def get_batch(
    dataset: LanguageModelDataset,
    batch_size: int,
) -> tuple[IntArray, IntArray]:
    # 1. Randomly select batch_size valid indices from the dataset.
    indices = np.random.randint(0, len(dataset), batch_size)

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if len(dataset) == 0:
        raise ValueError("dataset must not be empty")

    # 2. Retrieve the input and target arrays for each selected index
    # using the dataset's __getitem__().
    samples = [dataset[int(index)] for index in indices]

    # 3. Stack the input arrays along a new batch axis.
    inputs = np.stack([sample[0] for sample in samples], axis=0)

    # 4. Stack the target arrays along a new batch axis.
    targets = np.stack([sample[1] for sample in samples], axis=0)

    # 5. Return the two arrays.
    return inputs, targets

def train_val_split(
    token_ids: IntArray,
    train_ratio: float = 0.9,
) -> tuple[IntArray, IntArray]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0.0 and 1.0")
    if len(token_ids) == 0:
        raise ValueError("token_ids must not be empty")
    train_size = int(len(token_ids) * train_ratio)
    if not 0 < train_size < len(token_ids):
        raise ValueError("train_size must be between 0 and len(token_ids)")
    train_token_ids = token_ids[:train_size]
    val_token_ids = token_ids[train_size:]
    return train_token_ids, val_token_ids