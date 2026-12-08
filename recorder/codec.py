"""Block codec helpers for the recorder library.

A recording block is exactly :data:`recorder.BLOCK_SIZE` (4000) bytes,
interpreted as 2000 little-endian signed 16-bit samples.  The recorder
itself treats blocks as opaque bytes; this module provides the sample
encoding/decoding and deterministic patterns used by the demo and tests.
"""

from __future__ import annotations

import struct
from typing import Iterable, List

BLOCK_SIZE = 4000
SAMPLE_COUNT = BLOCK_SIZE // 2  # 2000 little-endian int16 samples


def encode_samples(samples: Iterable[int]) -> bytes:
    """Pack an iterable of signed 16-bit samples into a 4000-byte block."""
    values = list(samples)
    if len(values) != SAMPLE_COUNT:
        raise ValueError(
            f"expected {SAMPLE_COUNT} samples, got {len(values)} "
            f"(block must be {BLOCK_SIZE} bytes)"
        )
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("samples must be integers")
        if not -(1 << 15) <= value < (1 << 15):
            raise ValueError(f"sample {value} out of signed int16 range")
    return struct.pack(f"<{SAMPLE_COUNT}h", *values)


def decode_samples(block: bytes) -> List[int]:
    """Decode a 4000-byte block into 2000 little-endian signed int16 samples."""
    if not isinstance(block, (bytes, bytearray, memoryview)) or len(block) != BLOCK_SIZE:
        raise ValueError(f"block must be {BLOCK_SIZE} bytes")
    return list(struct.unpack(f"<{SAMPLE_COUNT}h", bytes(block)))


def pattern_block(seed: int, point: int = 0) -> bytes:
    """Build a fast, deterministic, reproducible 4000-byte block.

    The byte pattern depends on ``seed`` and ``point`` so different
    corrections produce visibly different readback while staying cheap to
    generate (a 256-byte repeating base pattern).
    """
    seed &= 0xFF
    point &= 0xFF
    base = bytes(((seed + point * 7 + i * 3) & 0xFF) for i in range(256))
    return (base * ((BLOCK_SIZE + 255) // 256))[:BLOCK_SIZE]


_TAG_MAGIC = b"RWBLK1"  # 6 bytes


def tagged_block(cid: int, point: int, seed: int = 0) -> bytes:
    """Build a block whose first bytes identify the call and point.

    Used by subprocess kill tests so a reopened device can tell which
    correction version a surviving record belongs to.  Layout of the first
    24 bytes::

        0..5   magic b"RWBLK1"
        6..9   cid  (uint32 LE, unique correction call id)
        10..11 point (uint16 LE)
        12..15 seed (uint32 LE)
        16..23 reserved (0x00)
    The remaining bytes are a deterministic sample-like pattern.
    """
    cid = int(cid) & 0xFFFFFFFF
    point = int(point) & 0xFFFF
    seed = int(seed) & 0xFFFFFFFF
    header = _TAG_MAGIC + struct.pack("<IHI", cid, point, seed) + b"\x00" * 8
    assert len(header) == 24
    tail = pattern_block(seed + cid % 251, point)
    return header + tail[: BLOCK_SIZE - len(header)]


def parse_tag(block: bytes):
    """Return ``(cid, point, seed)`` for a :func:`tagged_block`, else None."""
    if len(block) < 16 or bytes(block[:6]) != _TAG_MAGIC:
        return None
    cid, point, seed = struct.unpack("<IHI", bytes(block[6:16]))
    return cid, point, seed
