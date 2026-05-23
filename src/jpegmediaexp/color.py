from __future__ import annotations

import numpy as np


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 image to YCbCr float image."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb image must have shape (height, width, 3)")

    rgb_f = rgb.astype(np.float64)
    transform = np.array(
        [
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312],
        ],
        dtype=np.float64,
    )
    offset = np.array([0.0, 128.0, 128.0], dtype=np.float64)
    return rgb_f @ transform.T + offset


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """Convert a YCbCr float image to clipped RGB uint8 image."""
    if ycbcr.ndim != 3 or ycbcr.shape[2] != 3:
        raise ValueError("ycbcr image must have shape (height, width, 3)")

    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] - 128.0
    cr = ycbcr[..., 2] - 128.0

    rgb = np.empty_like(ycbcr, dtype=np.float64)
    rgb[..., 0] = y + 1.402 * cr
    rgb[..., 1] = y - 0.344136 * cb - 0.714136 * cr
    rgb[..., 2] = y + 1.772 * cb
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
