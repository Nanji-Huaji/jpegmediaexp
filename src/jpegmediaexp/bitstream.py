from __future__ import annotations


class BitWriter:
    """Write variable-length codes into a byte stream."""

    def __init__(self) -> None:
        self._bytes = bytearray()
        self._current = 0
        self._filled = 0
        self.bit_count = 0

    def write_bits(self, value: int, length: int) -> None:
        """Append the lowest `length` bits of value, most significant bit first."""
        if length < 0:
            raise ValueError("length must be non-negative")
        if length == 0:
            return
        if value < 0 or value >= (1 << length):
            raise ValueError("value does not fit in the requested bit length")

        for shift in range(length - 1, -1, -1):
            bit = (value >> shift) & 1
            self._current = (self._current << 1) | bit
            self._filled += 1
            self.bit_count += 1
            if self._filled == 8:
                self._bytes.append(self._current)
                self._current = 0
                self._filled = 0

    def write_code(self, code: str) -> None:
        """Append a code represented as a '0'/'1' string."""
        for bit in code:
            if bit not in "01":
                raise ValueError("code must contain only '0' and '1'")
            self.write_bits(1 if bit == "1" else 0, 1)

    def to_bytes(self, pad_bit: int = 1, stuff_ff: bool = False) -> bytes:
        """Return finalized bytes, optionally applying JPEG 0xFF byte stuffing."""
        if pad_bit not in (0, 1):
            raise ValueError("pad_bit must be 0 or 1")

        output = bytearray(self._bytes)
        if self._filled:
            current = self._current << (8 - self._filled)
            if pad_bit:
                current |= (1 << (8 - self._filled)) - 1
            output.append(current)

        if not stuff_ff:
            return bytes(output)

        stuffed = bytearray()
        for byte in output:
            stuffed.append(byte)
            if byte == 0xFF:
                stuffed.append(0x00)
        return bytes(stuffed)


class BitReader:
    """Read bits from a byte stream."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._bit_pos = 0

    def read_bits(self, length: int) -> int:
        """Read `length` bits, most significant bit first."""
        if length < 0:
            raise ValueError("length must be non-negative")
        if self._bit_pos + length > len(self._data) * 8:
            raise EOFError("not enough bits left")

        value = 0
        for _ in range(length):
            byte = self._data[self._bit_pos // 8]
            shift = 7 - (self._bit_pos % 8)
            value = (value << 1) | ((byte >> shift) & 1)
            self._bit_pos += 1
        return value
