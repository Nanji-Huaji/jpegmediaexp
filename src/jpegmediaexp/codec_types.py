from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .entropy import EntropyBlock


class ChromaSubsampling(StrEnum):
    """Supported chroma subsampling modes for YCbCr images."""

    CS_444 = "4:4:4"
    CS_422 = "4:2:2"
    CS_420 = "4:2:0"


@dataclass(frozen=True)
class JpegExperimentConfig:
    """Parameters that control the simplified JPEG experiment pipeline."""

    quality: int = 50
    block_size: int = 8
    chroma_subsampling: ChromaSubsampling = ChromaSubsampling.CS_420

    def __post_init__(self) -> None:
        if not 1 <= self.quality <= 100:
            raise ValueError("quality must be in [1, 100]")
        if self.block_size != 8:
            raise ValueError("only 8x8 JPEG blocks are supported")


@dataclass(frozen=True)
class EncodedChannel:
    """Encoded data and metadata for one image channel."""

    shape: tuple[int, int]
    padded_shape: tuple[int, int]
    symbol_blocks: list[EntropyBlock]
    quant_table: np.ndarray


@dataclass(frozen=True)
class EncodedImage:
    """Encoded simplified JPEG image with enough metadata for decoding."""

    original_shape: tuple[int, int, int]
    config: JpegExperimentConfig
    y: EncodedChannel
    cb: EncodedChannel
    cr: EncodedChannel
