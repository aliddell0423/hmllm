from pathlib import Path

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int16]


class MemmapLanguageModelDataset:
    def __init__(
        self,
        path: str | Path,
        sequence_length: int,
    ) -> None:
        self._data = np.fromfile(path, dtype=np.int16)
        self.sequence_length = sequence_length

    @property
    def num_tokens(self) -> int:
        return self._data.size

    def __len__(self) -> int:
        return self._data.size // self.sequence_length

    def __getitem__(
        self,
        index: int,
    ) -> tuple[IntArray, IntArray]:
        start = index * self.sequence_length
        end = start + self.sequence_length
        input_ids = np.memmap(self._data, dtype=np.int16, mode="r", offset=start, shape=(self.sequence_length,))
        target_ids = np.memmap(self._data, dtype=np.int16, mode="r", offset=start + 1, shape=(self.sequence_length,))
        return input_ids, target_ids