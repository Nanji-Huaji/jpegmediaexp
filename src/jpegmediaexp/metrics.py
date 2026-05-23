from __future__ import annotations

import math

import numpy as np


def mse(original: np.ndarray, restored: np.ndarray) -> float:
    """Compute mean squared error between two images."""
    if original.shape != restored.shape:
        raise ValueError("images must have the same shape")
    diff = original.astype(np.float64) - restored.astype(np.float64)
    return float(np.mean(diff * diff))


def psnr(original: np.ndarray, restored: np.ndarray, max_value: float = 255.0) -> float:
    """Compute peak signal-to-noise ratio in dB."""
    error = mse(original, restored)
    if error == 0:
        return math.inf
    return 20 * math.log10(max_value / math.sqrt(error))


def compression_ratio(original_size: int, compressed_size: int) -> float:
    """Compute original_size / compressed_size."""
    if original_size <= 0:
        raise ValueError("original_size must be positive")
    if compressed_size <= 0:
        raise ValueError("compressed_size must be positive")
    return original_size / compressed_size
