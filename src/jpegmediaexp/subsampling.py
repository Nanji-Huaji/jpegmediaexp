from __future__ import annotations

import numpy as np

from .codec_types import ChromaSubsampling


def downsample_chroma(channel: np.ndarray, mode: ChromaSubsampling) -> np.ndarray:
    """Downsample one chroma channel by simple 2-pixel averaging."""
    if channel.ndim != 2:
        raise ValueError("channel must be a 2D array")
    if mode == ChromaSubsampling.CS_444:
        return channel.copy()
    if mode == ChromaSubsampling.CS_422:
        return _downsample_2x(channel, vertical=False)
    if mode == ChromaSubsampling.CS_420:
        return _downsample_2x(channel, vertical=True)
    raise ValueError(f"unsupported chroma subsampling mode: {mode}")


def upsample_chroma(channel: np.ndarray, target_shape: tuple[int, int], mode: ChromaSubsampling) -> np.ndarray:
    """Upsample one chroma channel back to target shape using nearest-neighbor repeat."""
    if mode == ChromaSubsampling.CS_444:
        upsampled = channel
    elif mode == ChromaSubsampling.CS_422:
        upsampled = np.repeat(channel, 2, axis=1)
    elif mode == ChromaSubsampling.CS_420:
        upsampled = np.repeat(np.repeat(channel, 2, axis=0), 2, axis=1)
    else:
        raise ValueError(f"unsupported chroma subsampling mode: {mode}")
    height, width = target_shape
    return upsampled[:height, :width]


def _downsample_2x(channel: np.ndarray, vertical: bool) -> np.ndarray:
    height, width = channel.shape
    pad_h = height % 2 if vertical else 0
    pad_w = width % 2
    padded = np.pad(channel, ((0, pad_h), (0, pad_w)), mode="edge")

    if vertical:
        return padded.reshape(padded.shape[0] // 2, 2, padded.shape[1] // 2, 2).mean(axis=(1, 3))
    return padded.reshape(padded.shape[0], padded.shape[1] // 2, 2).mean(axis=2)
