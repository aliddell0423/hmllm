from pathlib import Path

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


class MemmapLanguageModelDataset:
    def __init__(
        self,
        path: str | Path,
        sequence_length: int,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self._data = np.memmap(path, dtype=np.uint16, mode="r")
        if self._data.size <= sequence_length:
            raise ValueError("corpus must contain at least sequence_length + 1 tokens")
        self.sequence_length = sequence_length

    @property
    def num_tokens(self) -> int:
        return self._data.size

    def __len__(self) -> int:
        return self.num_tokens - self.sequence_length

    def __getitem__(
        self,
        index: int,
    ) -> tuple[IntArray, IntArray]:
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} out of range for dataset of length {len(self)}")
        start = index
        end = start + self.sequence_length
        input_ids = self._data[start:end].astype(np.int64)
        target_ids = self._data[start + 1:end + 1].astype(np.int64)
        return input_ids, target_ids
