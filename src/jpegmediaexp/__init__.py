"""Utilities for a teaching-oriented JPEG codec experiment."""

from .codec import estimate_encoded_size_bytes, estimate_huffman_encoded_size_bytes, jpeg_decode, jpeg_encode
from .codec_types import ChromaSubsampling, EncodedChannel, EncodedImage, JpegExperimentConfig
from .dataset_utils import ImageDatasetConfig

__all__ = [
    "ChromaSubsampling",
    "EncodedChannel",
    "EncodedImage",
    "ImageDatasetConfig",
    "JpegExperimentConfig",
    "estimate_encoded_size_bytes",
    "estimate_huffman_encoded_size_bytes",
    "jpeg_decode",
    "jpeg_encode",
]
