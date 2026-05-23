from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from typing import Hashable, TypeAlias

Symbol: TypeAlias = Hashable
CodeTable: TypeAlias = dict[Symbol, str]


@dataclass(frozen=True)
class HuffmanEncoded:
    """Huffman encoded symbol stream and its code table."""

    bits: str
    code_table: CodeTable


def build_huffman_code_table(symbols: list[Symbol]) -> CodeTable:
    """Build a canonical-free Huffman code table for RLE symbols."""
    if not symbols:
        return {}

    frequencies = Counter(symbols)
    unique = count()
    heap: list[tuple[int, int, Symbol | None, object | None, object | None]] = []
    for symbol, frequency in frequencies.items():
        heappush(heap, (frequency, next(unique), symbol, None, None))

    if len(heap) == 1:
        _, _, symbol, _, _ = heap[0]
        if symbol is None:
            raise ValueError("invalid Huffman tree")
        return {symbol: "0"}

    while len(heap) > 1:
        left = heappop(heap)
        right = heappop(heap)
        merged = (left[0] + right[0], next(unique), None, left, right)
        heappush(heap, merged)

    table: CodeTable = {}
    _fill_code_table(heap[0], "", table)
    return table


def huffman_encode(symbols: list[Symbol]) -> HuffmanEncoded:
    """Encode symbols into a bit string using a generated Huffman table."""
    table = build_huffman_code_table(symbols)
    bits = "".join(table[symbol] for symbol in symbols)
    return HuffmanEncoded(bits=bits, code_table=table)


def huffman_decode(bits: str, code_table: CodeTable) -> list[Symbol]:
    """Decode a bit string with the provided Huffman code table."""
    if not bits:
        return []

    reverse = {code: symbol for symbol, code in code_table.items()}
    decoded: list[Symbol] = []
    current = ""
    for bit in bits:
        current += bit
        symbol = reverse.get(current)
        if symbol is not None:
            decoded.append(symbol)
            current = ""
    if current:
        raise ValueError("bit stream ended with an incomplete Huffman code")
    return decoded


def huffman_bit_length(symbols: list[Symbol]) -> int:
    """Return encoded bit length for symbols using a generated Huffman table."""
    if not symbols:
        return 0
    table = build_huffman_code_table(symbols)
    return sum(len(table[symbol]) for symbol in symbols)


def estimate_huffman_table_bits(code_table: CodeTable) -> int:
    """Estimate side-information bits needed to store a simple Huffman table."""
    # For the teaching codec: run length, value, and code length per symbol.
    return len(code_table) * (8 + 16 + 8)


def _fill_code_table(
    node: tuple[int, int, Symbol | None, object | None, object | None],
    prefix: str,
    table: CodeTable,
) -> None:
    _, _, symbol, left, right = node
    if symbol is not None:
        table[symbol] = prefix or "0"
        return
    if left is None or right is None:
        raise ValueError("invalid Huffman tree")
    _fill_code_table(left, prefix + "0", table)  # type: ignore[arg-type]
    _fill_code_table(right, prefix + "1", table)  # type: ignore[arg-type]
