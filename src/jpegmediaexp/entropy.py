from __future__ import annotations

from typing import Literal, TypeAlias

import numpy as np

from .amplitude import amplitude_category

EntropySymbol: TypeAlias = tuple[str, int, int]
EntropyBlock: TypeAlias = list[EntropySymbol]

DC_SYMBOL: Literal["DC"] = "DC"
AC_SYMBOL: Literal["AC"] = "AC"
EOB_SYMBOL: Literal["EOB"] = "EOB"
ZRL_SYMBOL: Literal["ZRL"] = "ZRL"


def coefficient_category(value: int) -> int:
    """Return JPEG amplitude category, i.e. number of bits needed for abs(value)."""
    return amplitude_category(value)


def amplitude_bit_length(value: int) -> int:
    """Return the number of extra amplitude bits stored after a Huffman symbol."""
    return coefficient_category(value)


def encode_entropy_blocks(vectors: np.ndarray) -> list[EntropyBlock]:
    """Encode zigzag vectors using JPEG-style DC difference and AC RLE symbols."""
    if vectors.ndim != 2 or vectors.shape[1] != 64:
        raise ValueError("vectors must have shape (n_blocks, 64)")

    previous_dc = 0
    blocks: list[EntropyBlock] = []
    for vector in vectors:
        dc = int(vector[0])
        dc_diff = dc - previous_dc
        previous_dc = dc

        symbols: EntropyBlock = [(DC_SYMBOL, coefficient_category(dc_diff), dc_diff)]
        zero_run = 0
        for coefficient in vector[1:]:
            value = int(coefficient)
            if value == 0:
                zero_run += 1
                continue

            while zero_run >= 16:
                symbols.append((ZRL_SYMBOL, 15, 0))
                zero_run -= 16

            symbols.append((AC_SYMBOL, zero_run, value))
            zero_run = 0

        if zero_run > 0:
            symbols.append((EOB_SYMBOL, 0, 0))
        blocks.append(symbols)
    return blocks


def decode_entropy_blocks(blocks: list[EntropyBlock]) -> np.ndarray:
    """Decode JPEG-style entropy symbols back to zigzag coefficient vectors."""
    vectors = np.zeros((len(blocks), 64), dtype=np.int32)
    previous_dc = 0
    for block_index, symbols in enumerate(blocks):
        if not symbols or symbols[0][0] != DC_SYMBOL:
            raise ValueError("each entropy block must start with a DC symbol")

        _, _, dc_diff = symbols[0]
        dc = previous_dc + dc_diff
        previous_dc = dc
        vectors[block_index, 0] = dc

        position = 1
        for kind, run, value in symbols[1:]:
            if kind == EOB_SYMBOL:
                break
            if kind == ZRL_SYMBOL:
                position += 16
                continue
            if kind != AC_SYMBOL:
                raise ValueError(f"unexpected entropy symbol kind: {kind}")

            position += run
            if position >= 64:
                raise ValueError("AC coefficient position exceeds block length")
            vectors[block_index, position] = value
            position += 1
    return vectors


def huffman_key(symbol: EntropySymbol) -> tuple[str, int, int]:
    """Return the Huffman-coded portion of a JPEG-style entropy symbol."""
    kind, run, value = symbol
    if kind == DC_SYMBOL:
        return (kind, run, 0)
    if kind == AC_SYMBOL:
        return (kind, run, coefficient_category(value))
    return symbol


def amplitude_bits_for_symbol(symbol: EntropySymbol) -> int:
    """Return extra amplitude bits carried by a JPEG-style entropy symbol."""
    kind, _, value = symbol
    if kind in (DC_SYMBOL, AC_SYMBOL):
        return amplitude_bit_length(value)
    return 0


def flatten_entropy_blocks(blocks: list[EntropyBlock]) -> list[EntropySymbol]:
    """Flatten block-wise entropy symbols into one stream."""
    return [symbol for block in blocks for symbol in block]
