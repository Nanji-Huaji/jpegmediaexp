from __future__ import annotations

import numpy as np


LUMINANCE_QUANT_TABLE = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)

CHROMINANCE_QUANT_TABLE = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float64,
)


def scaled_quant_table(base_table: np.ndarray, quality: int) -> np.ndarray:
    """Scale a JPEG quantization table by quality factor in [1, 100]."""
    if not 1 <= quality <= 100:
        raise ValueError("quality must be in [1, 100]")

    if quality < 50:
        scale = 5000 / quality
    else:
        scale = 200 - 2 * quality

    table = np.floor((base_table * scale + 50) / 100)
    return np.clip(table, 1, 255).astype(np.float64)


def quantize(coefficients: np.ndarray, quant_table: np.ndarray) -> np.ndarray:
    """Quantize DCT coefficients."""
    return np.rint(coefficients / quant_table).astype(np.int32)


def dequantize(quantized: np.ndarray, quant_table: np.ndarray) -> np.ndarray:
    """Restore quantized DCT coefficients to approximate DCT coefficients."""
    return quantized.astype(np.float64) * quant_table
