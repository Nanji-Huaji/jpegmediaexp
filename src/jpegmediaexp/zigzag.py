from __future__ import annotations

import numpy as np


ZIGZAG_INDICES = np.array(
    [
        (0, 0),
        (0, 1),
        (1, 0),
        (2, 0),
        (1, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (2, 1),
        (3, 0),
        (4, 0),
        (3, 1),
        (2, 2),
        (1, 3),
        (0, 4),
        (0, 5),
        (1, 4),
        (2, 3),
        (3, 2),
        (4, 1),
        (5, 0),
        (6, 0),
        (5, 1),
        (4, 2),
        (3, 3),
        (2, 4),
        (1, 5),
        (0, 6),
        (0, 7),
        (1, 6),
        (2, 5),
        (3, 4),
        (4, 3),
        (5, 2),
        (6, 1),
        (7, 0),
        (7, 1),
        (6, 2),
        (5, 3),
        (4, 4),
        (3, 5),
        (2, 6),
        (1, 7),
        (2, 7),
        (3, 6),
        (4, 5),
        (5, 4),
        (6, 3),
        (7, 2),
        (7, 3),
        (6, 4),
        (5, 5),
        (4, 6),
        (3, 7),
        (4, 7),
        (5, 6),
        (6, 5),
        (7, 4),
        (7, 5),
        (6, 6),
        (5, 7),
        (6, 7),
        (7, 6),
        (7, 7),
    ],
    dtype=np.intp,
)


def zigzag_scan(block: np.ndarray) -> np.ndarray:
    """Flatten an 8x8 block in JPEG zigzag order."""
    if block.shape != (8, 8):
        raise ValueError("zigzag_scan expects an 8x8 block")
    return block[ZIGZAG_INDICES[:, 0], ZIGZAG_INDICES[:, 1]]


def inverse_zigzag(values: np.ndarray) -> np.ndarray:
    """Restore a length-64 vector to an 8x8 block using JPEG zigzag order."""
    if values.shape != (64,):
        raise ValueError("inverse_zigzag expects a length-64 vector")
    block = np.empty((8, 8), dtype=values.dtype)
    block[ZIGZAG_INDICES[:, 0], ZIGZAG_INDICES[:, 1]] = values
    return block


def zigzag_blocks(blocks: np.ndarray) -> np.ndarray:
    """Apply zigzag scan to blocks with shape (n_blocks, 8, 8)."""
    if blocks.ndim != 3 or blocks.shape[1:] != (8, 8):
        raise ValueError("zigzag_blocks expects shape (n_blocks, 8, 8)")
    return blocks[:, ZIGZAG_INDICES[:, 0], ZIGZAG_INDICES[:, 1]]


def inverse_zigzag_blocks(values: np.ndarray) -> np.ndarray:
    """Restore vectors with shape (n_blocks, 64) to 8x8 blocks."""
    if values.ndim != 2 or values.shape[1] != 64:
        raise ValueError("inverse_zigzag_blocks expects shape (n_blocks, 64)")
    blocks = np.empty((values.shape[0], 8, 8), dtype=values.dtype)
    blocks[:, ZIGZAG_INDICES[:, 0], ZIGZAG_INDICES[:, 1]] = values
    return blocks
