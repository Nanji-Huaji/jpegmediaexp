from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def rle_encode(values: Sequence[int] | np.ndarray) -> list[tuple[int, int]]:
    """Encode a 1D integer sequence as (run_length, value) pairs."""
    array = np.asarray(values, dtype=np.int32).reshape(-1)
    if array.size == 0:
        return []

    encoded: list[tuple[int, int]] = []
    current = int(array[0])
    run_length = 1
    for value in array[1:]:
        value_int = int(value)
        if value_int == current:
            run_length += 1
        else:
            encoded.append((run_length, current))
            current = value_int
            run_length = 1
    encoded.append((run_length, current))
    return encoded


def rle_decode(pairs: Sequence[tuple[int, int]], expected_length: int | None = None) -> np.ndarray:
    """Decode (run_length, value) pairs into a 1D int32 array."""
    values: list[int] = []
    for run_length, value in pairs:
        if run_length < 0:
            raise ValueError("run_length must be non-negative")
        values.extend([value] * run_length)

    decoded = np.asarray(values, dtype=np.int32)
    if expected_length is not None and decoded.size != expected_length:
        raise ValueError("decoded length does not match expected_length")
    return decoded


def rle_encoded_size(pairs: Sequence[tuple[int, int]]) -> int:
    """Estimate encoded size as the number of stored integer fields."""
    return len(pairs) * 2
