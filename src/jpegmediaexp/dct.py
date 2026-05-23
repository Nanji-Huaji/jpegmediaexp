from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn


def block_dct(block: np.ndarray) -> np.ndarray:
    """Apply orthonormal 2D DCT to an 8x8 block."""
    return np.asarray(dctn(block, type=2, norm="ortho"))


def block_idct(coefficients: np.ndarray) -> np.ndarray:
    """Apply inverse orthonormal 2D DCT to an 8x8 coefficient block."""
    return np.asarray(idctn(coefficients, type=2, norm="ortho"))


def blocks_dct(blocks: np.ndarray) -> np.ndarray:
    """Apply 2D DCT to an array of blocks."""
    return np.asarray(dctn(blocks, type=2, axes=(-2, -1), norm="ortho"))


def blocks_idct(coefficients: np.ndarray) -> np.ndarray:
    """Apply inverse 2D DCT to an array of coefficient blocks."""
    return np.asarray(idctn(coefficients, type=2, axes=(-2, -1), norm="ortho"))
