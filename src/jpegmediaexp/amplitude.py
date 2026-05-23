from __future__ import annotations


def amplitude_category(value: int) -> int:
    """Return JPEG amplitude category for a coefficient value."""
    if value == 0:
        return 0
    return abs(value).bit_length()


def encode_amplitude(value: int) -> tuple[int, int]:
    """Encode a coefficient value as JPEG amplitude bits.

    Positive values use their direct binary representation. Negative values use
    the JPEG complement representation within the same category.
    """
    size = amplitude_category(value)
    if size == 0:
        return 0, 0
    if value > 0:
        return value, size
    return value + (1 << size) - 1, size


def decode_amplitude(bits: int, size: int) -> int:
    """Decode JPEG amplitude bits into a signed coefficient value."""
    if size < 0:
        raise ValueError("size must be non-negative")
    if size == 0:
        return 0
    if bits < 0 or bits >= (1 << size):
        raise ValueError("bits do not fit in size")

    threshold = 1 << (size - 1)
    if bits >= threshold:
        return bits
    return bits - (1 << size) + 1
