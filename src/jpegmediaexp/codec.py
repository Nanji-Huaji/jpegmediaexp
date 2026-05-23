from __future__ import annotations

import numpy as np

from .amplitude import encode_amplitude
from .bitstream import BitWriter
from .block import crop_to_shape, merge_blocks, pad_to_block_size, split_blocks
from .codec_types import EncodedChannel, EncodedImage, JpegExperimentConfig
from .color import rgb_to_ycbcr, ycbcr_to_rgb
from .dct import blocks_dct, blocks_idct
from .entropy import AC_SYMBOL, DC_SYMBOL, decode_entropy_blocks, encode_entropy_blocks, flatten_entropy_blocks, huffman_key
from .huffman import build_huffman_code_table, estimate_huffman_table_bits
from .quantization import (
    CHROMINANCE_QUANT_TABLE,
    LUMINANCE_QUANT_TABLE,
    dequantize,
    quantize,
    scaled_quant_table,
)
from .subsampling import downsample_chroma, upsample_chroma
from .zigzag import inverse_zigzag_blocks, zigzag_blocks


def jpeg_encode(rgb: np.ndarray, config: JpegExperimentConfig) -> EncodedImage:
    """Encode an RGB image with the simplified JPEG pipeline."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb image must have shape (height, width, 3)")

    ycbcr = rgb_to_ycbcr(rgb)
    y = ycbcr[..., 0]
    cb = downsample_chroma(ycbcr[..., 1], config.chroma_subsampling)
    cr = downsample_chroma(ycbcr[..., 2], config.chroma_subsampling)

    y_table = scaled_quant_table(LUMINANCE_QUANT_TABLE, config.quality)
    c_table = scaled_quant_table(CHROMINANCE_QUANT_TABLE, config.quality)

    return EncodedImage(
        original_shape=rgb.shape,
        config=config,
        y=_encode_channel(y, y_table, config.block_size),
        cb=_encode_channel(cb, c_table, config.block_size),
        cr=_encode_channel(cr, c_table, config.block_size),
    )


def jpeg_decode(encoded: EncodedImage) -> np.ndarray:
    """Decode a simplified JPEG image back to RGB."""
    config = encoded.config
    y = _decode_channel(encoded.y, config.block_size)
    cb = _decode_channel(encoded.cb, config.block_size)
    cr = _decode_channel(encoded.cr, config.block_size)

    target_shape = encoded.original_shape[:2]
    cb = upsample_chroma(cb, target_shape, config.chroma_subsampling)
    cr = upsample_chroma(cr, target_shape, config.chroma_subsampling)
    y = y[: target_shape[0], : target_shape[1]]

    ycbcr = np.stack([y, cb, cr], axis=-1)
    return ycbcr_to_rgb(ycbcr)


def estimate_encoded_size_bytes(encoded: EncodedImage) -> int:
    """Estimate size of the JPEG-style symbol stream before Huffman coding."""
    stored_fields = 0
    for channel in (encoded.y, encoded.cb, encoded.cr):
        stored_fields += sum(len(block) * 3 for block in channel.symbol_blocks)
        stored_fields += channel.quant_table.size

    metadata_fields = 12
    return (stored_fields + metadata_fields) * 4


def estimate_huffman_encoded_size_bytes(encoded: EncodedImage) -> int:
    """Estimate compressed size after JPEG-style Huffman entropy coding."""
    stream_size = _estimate_entropy_stream_size_bytes(encoded)
    table_bits = _estimate_entropy_table_bits(encoded)
    quant_bits = 2 * 64 * 8
    metadata_bits = 12 * 32
    return max(1, stream_size + (table_bits + quant_bits + metadata_bits + 7) // 8)


def _estimate_entropy_stream_size_bytes(encoded: EncodedImage) -> int:
    tables = _build_jpeg_huffman_tables(encoded)
    writer = BitWriter()
    _write_entropy_channel(writer, encoded.y, tables["y_dc"], tables["y_ac"])
    _write_entropy_channel(writer, encoded.cb, tables["c_dc"], tables["c_ac"])
    _write_entropy_channel(writer, encoded.cr, tables["c_dc"], tables["c_ac"])
    return len(writer.to_bytes(stuff_ff=True))


def _estimate_entropy_table_bits(encoded: EncodedImage) -> int:
    return sum(estimate_huffman_table_bits(table) for table in _build_jpeg_huffman_tables(encoded).values())


def _build_jpeg_huffman_tables(encoded: EncodedImage) -> dict[str, dict[object, str]]:
    y_dc, y_ac = _split_dc_ac_keys(encoded.y)
    cb_dc, cb_ac = _split_dc_ac_keys(encoded.cb)
    cr_dc, cr_ac = _split_dc_ac_keys(encoded.cr)
    return {
        "y_dc": build_huffman_code_table(y_dc),
        "y_ac": build_huffman_code_table(y_ac),
        "c_dc": build_huffman_code_table(cb_dc + cr_dc),
        "c_ac": build_huffman_code_table(cb_ac + cr_ac),
    }


def _split_dc_ac_keys(channel: EncodedChannel) -> tuple[list[object], list[object]]:
    dc_keys: list[object] = []
    ac_keys: list[object] = []
    for symbol in flatten_entropy_blocks(channel.symbol_blocks):
        key = huffman_key(symbol)
        if symbol[0] == DC_SYMBOL:
            dc_keys.append(key)
        else:
            ac_keys.append(key)
    return dc_keys, ac_keys


def _write_entropy_channel(
    writer: BitWriter,
    channel: EncodedChannel,
    dc_table: dict[object, str],
    ac_table: dict[object, str],
) -> None:
    for block in channel.symbol_blocks:
        for symbol in block:
            table = dc_table if symbol[0] == DC_SYMBOL else ac_table
            key = huffman_key(symbol)
            writer.write_code(table[key])
            if symbol[0] in (DC_SYMBOL, AC_SYMBOL):
                amplitude, size = encode_amplitude(symbol[2])
                writer.write_bits(amplitude, size)


def _encode_channel(channel: np.ndarray, quant_table: np.ndarray, block_size: int) -> EncodedChannel:
    padded, original_shape = pad_to_block_size(channel, block_size)
    centered = padded.astype(np.float64) - 128.0
    blocks = split_blocks(centered, block_size)
    coefficients = blocks_dct(blocks)
    quantized = quantize(coefficients, quant_table)
    vectors = zigzag_blocks(quantized)
    symbol_blocks = encode_entropy_blocks(vectors)
    return EncodedChannel(
        shape=original_shape,
        padded_shape=padded.shape,
        symbol_blocks=symbol_blocks,
        quant_table=quant_table,
    )


def _decode_channel(encoded: EncodedChannel, block_size: int) -> np.ndarray:
    vectors = decode_entropy_blocks(encoded.symbol_blocks)
    quantized = inverse_zigzag_blocks(vectors)
    coefficients = dequantize(quantized, encoded.quant_table)
    blocks = blocks_idct(coefficients) + 128.0
    padded = merge_blocks(blocks, encoded.padded_shape, block_size)
    return crop_to_shape(padded, encoded.shape)
