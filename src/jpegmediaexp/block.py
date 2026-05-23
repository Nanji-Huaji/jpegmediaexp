from __future__ import annotations

import numpy as np


def pad_to_block_size(channel: np.ndarray, block_size: int = 8) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad a 2D channel by edge values so both dimensions are multiples of block_size."""
    if channel.ndim != 2:
        raise ValueError("channel must be a 2D array")

    height, width = channel.shape
    pad_h = (-height) % block_size
    pad_w = (-width) % block_size
    padded = np.pad(channel, ((0, pad_h), (0, pad_w)), mode="edge")
    return padded, (height, width)


def split_blocks(channel: np.ndarray, block_size: int = 8) -> np.ndarray:
    """Split a padded 2D channel into blocks with shape (n_blocks, block_size, block_size)."""
    if channel.ndim != 2:
        raise ValueError("channel must be a 2D array")
    height, width = channel.shape
    if height % block_size or width % block_size:
        raise ValueError("channel dimensions must be multiples of block_size")

    return (
        channel.reshape(height // block_size, block_size, width // block_size, block_size)
        .swapaxes(1, 2)
        .reshape(-1, block_size, block_size)
    )


def merge_blocks(blocks: np.ndarray, padded_shape: tuple[int, int], block_size: int = 8) -> np.ndarray:
    """Merge blocks back into a 2D padded channel."""
    height, width = padded_shape
    expected_blocks = (height // block_size) * (width // block_size)
    if blocks.shape != (expected_blocks, block_size, block_size):
        raise ValueError("blocks shape does not match padded_shape")

    return (
        blocks.reshape(height // block_size, width // block_size, block_size, block_size)
        .swapaxes(1, 2)
        .reshape(height, width)
    )


def crop_to_shape(channel: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Crop a padded channel back to its original shape."""
    height, width = shape
    return channel[:height, :width]
