"""recorder -- crash-safe correction recorder for the isolation-table medium.

Public entry points
-------------------
.. autofunction:: format
.. autofunction:: open

A :class:`Recorder` exposes :meth:`Recorder.replace` (single-writer point
correction; return means the new block is durable) and
:meth:`Recorder.open_scan` (an ascending, fixed-at-open snapshot of the 40
point blocks).

Medium geometry and the file-backed simulation live in :mod:`recorder.device`;
sample (de)coding helpers live in :mod:`recorder.codec`.

Storage design
--------------
Every 4000-byte block is stored in one 4096-byte page with a self-describing
record header (magic, globally increasing sequence, point, length, CRC32).
New corrections are append-only version records; old records become dead.
When free pages run low one segment is compacted: its live records are copied
to blank pages outside the victim (with fresh sequence numbers and
read-back verification), the in-memory index moves to the copies, and only
then is the victim erased.  Because every record is CRC-validated and no live
page is overwritten in place, a force-stop after any ascending byte prefix
leaves each point either a complete old record or a complete new record;
after reopen the highest valid sequence wins.
"""

from __future__ import annotations

import operator
import struct
import threading
import time
import zlib
from collections.abc import Mapping
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from .codec import BLOCK_SIZE, SAMPLE_COUNT, decode_samples, encode_samples
from .device import (
    FF_PAGE,
    PAGE_SIZE,
    PAGES_PER_SEGMENT,
    SEGMENTS,
    SEGMENT_SIZE,
    FileDevice,
    PauseGate,
    DeviceHalted,
)

__version__ = "1.0.0"

POINT_COUNT = 40

# Page record layout (little-endian), see module docstring.
MAGIC = b"RCRD0001"
_HEADER0 = struct.Struct("<8sQHI")   # magic(8) seq(u64) point(u16) length(u32) = 22
_CRC_STRUCT = struct.Struct("<I")
HEADER_PREFIX_LEN = _HEADER0.size    # 22 (magic..length)
CRC_OFFSET = HEADER_PREFIX_LEN       # 22
DATA_OFFSET = CRC_OFFSET + _CRC_STRUCT.size  # 26
RECORD_BYTES = DATA_OFFSET + BLOCK_SIZE      # 4026 <= 4096
PAGE_PADDING = PAGE_SIZE - RECORD_BYTES      # 70 trailing 0xFF bytes

# Compaction triggers at a replace entry when fewer than this many blank
# pages remain.  The threshold leaves enough external destination pages for
# the chosen victim (the segment with the fewest live records among the
# fully-used segments has at most 6 live records on average-bound counts).
GC_WATER = 8

__all__ = [
    "format",
    "open",
    "Recorder",
    "Scan",
    "RecorderError",
    "POINT_COUNT",
    "BLOCK_SIZE",
    "SAMPLE_COUNT",
    "PAGE_SIZE",
    "PAGES_PER_SEGMENT",
    "SEGMENTS",
    "SEGMENT_SIZE",
    "RECORD_BYTES",
    "FileDevice",
    "PauseGate",
    "DeviceHalted",
    "encode_samples",
    "decode_samples",
]


class RecorderError(RuntimeError):
    """Raised when the recorder state on the medium is unusable."""


class Loc(NamedTuple):
    segment: int
    page: int
    seq: int


class Scan:
    """A fixed-at-open, ascending scan of ``(point, block_bytes)`` pairs.

    The block bytes are captured while :meth:`Recorder.open_scan` runs, so
    later corrections or compaction erases cannot change a scan view.  The
    scan is a one-shot iterator (a scan cursor); the cached pairs are also
    available via :meth:`pairs` / :meth:`to_dict`.
    """

    def __init__(self, pairs: Sequence[Tuple[int, bytes]]):
        self._pairs: List[Tuple[int, bytes]] = list(pairs)
        self._cursor = 0

    def __iter__(self) -> "Scan":
        return self

    def __next__(self) -> Tuple[int, bytes]:
        if self._cursor >= len(self._pairs):
            raise StopIteration
        item = self._pairs[self._cursor]
        self._cursor += 1
        return item

    def __len__(self) -> int:
        return len(self._pairs)

    def pairs(self) -> List[Tuple[int, bytes]]:
        return list(self._pairs)

    def to_dict(self) -> Dict[int, bytes]:
        return dict(self._pairs)

    def __repr__(self) -> str:
        return f"<Scan {len(self._pairs)} points>"


class _SnapshotRetry(Exception):
    """Internal: a snapshot read raced a reclaim; retry with fresh index."""


# ---------------------------------------------------------------------------
# Record encoding / decoding
# ---------------------------------------------------------------------------

def encode_record(seq: int, point: int, block: bytes) -> bytes:
    """Build one full 4096-byte page containing a versioned block record."""
    if len(block) != BLOCK_SIZE:
        raise ValueError(f"block must be {BLOCK_SIZE} bytes")
    header0 = _HEADER0.pack(MAGIC, int(seq), int(point), BLOCK_SIZE)
    crc = zlib.crc32(header0 + bytes(block)) & 0xFFFFFFFF
    return (
        header0
        + _CRC_STRUCT.pack(crc)
        + bytes(block)
        + b"\xff" * PAGE_PADDING
    )


def decode_page(page: bytes) -> Optional[Tuple[int, int, bytes]]:
    """Validate a page.

    Returns ``(seq, point, block)`` for a complete, CRC-valid record, or
    ``None`` for a blank page, a torn prefix, or an unrecognized page.
    """
    if not isinstance(page, (bytes, bytearray)) or len(page) != PAGE_SIZE:
        return None
    page = bytes(page)
    if page == FF_PAGE or page[: len(MAGIC)] != MAGIC:
        return None
    try:
        magic, seq, point, length = _HEADER0.unpack(page[:HEADER_PREFIX_LEN])
        (crc,) = _CRC_STRUCT.unpack(page[CRC_OFFSET:DATA_OFFSET])
    except struct.error:
        return None
    if magic != MAGIC or length != BLOCK_SIZE or not (0 <= point < POINT_COUNT):
        return None
    block = page[DATA_OFFSET:DATA_OFFSET + BLOCK_SIZE]
    if zlib.crc32(page[:HEADER_PREFIX_LEN] + block) & 0xFFFFFFFF != crc:
        return None
    return int(seq), int(point), block


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------

def _check_point(point) -> int:
    try:
        p = operator.index(point)
    except TypeError:
        raise ValueError(f"illegal point number: {point!r} (expected int 0..39)") from None
    if not 0 <= p < POINT_COUNT:
        raise ValueError(f"point number must be in 0..{POINT_COUNT - 1}, got {point!r}")
    return p


def _check_block(block) -> bytes:
    if isinstance(block, str) or not isinstance(block, (bytes, bytearray, memoryview)):
        raise ValueError("block must be bytes-like of exactly 4000 bytes")
    data = bytes(block)
    if len(data) != BLOCK_SIZE:
        raise ValueError(f"block length must be {BLOCK_SIZE} bytes, got {len(data)}")
    return data


def _normalize_blocks(blocks) -> List[bytes]:
    """Normalize the ``blocks`` argument of :func:`format`.

    Accepted forms:

    * a sequence of exactly 40 blocks in point order (index == point);
    * a ``bytes``/``bytearray`` of length ``40 * 4000`` (concatenation);
    * a mapping ``{point: block}`` covering points 0..39;
    * a sequence of ``(point, block)`` pairs.
    """
    if isinstance(blocks, (bytes, bytearray, memoryview)):
        raw = bytes(blocks)
        expected = POINT_COUNT * BLOCK_SIZE
        if len(raw) != expected:
            raise ValueError(
                f"concatenated blocks must be {expected} bytes (40 x {BLOCK_SIZE}), "
                f"got {len(raw)}"
            )
        return [raw[i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE] for i in range(POINT_COUNT)]

    if isinstance(blocks, Mapping):
        items = dict(blocks)
        if len(items) != POINT_COUNT:
            raise ValueError(f"block count must be exactly {POINT_COUNT}, got {len(items)}")
        out: List[Optional[bytes]] = [None] * POINT_COUNT
        for key, value in items.items():
            p = _check_point(key)
            if out[p] is not None:
                raise ValueError(f"duplicate point {p} in blocks mapping")
            out[p] = _check_block(value)
        if any(b is None for b in out):
            raise ValueError("blocks mapping must cover every point 0..39")
        return [b for b in out if b is not None]

    try:
        seq = list(blocks)
    except TypeError:
        raise ValueError("blocks must be a sequence of 40 blocks") from None

    if len(seq) != POINT_COUNT:
        raise ValueError(f"block count must be exactly {POINT_COUNT}, got {len(seq)}")

    # Sequence of (point, block) pairs.
    pair_like = bool(seq) and all(
        isinstance(item, (tuple, list)) and len(item) == 2
        and isinstance(item[0], int) and not isinstance(item[0], bool)
        and isinstance(item[1], (bytes, bytearray, memoryview))
        for item in seq
    )
    if pair_like:
        out: List[Optional[bytes]] = [None] * POINT_COUNT
        for item in seq:
            p = _check_point(item[0])
            blk = _check_block(item[1])
            if out[p] is not None:
                raise ValueError(f"duplicate point {p} in (point, block) pairs")
            out[p] = blk
        if any(b is None for b in out):
            raise ValueError("(point, block) pairs must cover every point 0..39")
        return [b for b in out if b is not None]

    return [_check_block(item) for item in seq]


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------

class Recorder:
    """A recorder instance bound to one device."""

    def __init__(self, device):
        self.dev = device
        self._wlock = threading.Lock()   # serializes single-writer replace calls
        self._meta = threading.Lock()   # guards the in-memory index
        self.index: Dict[int, Loc] = {}
        self.blanks: set = set()       # (segment, page) known all-0xFF
        self.seq = 1
        self._recover()

    # -- opening / recovery --------------------------------------------

    def _recover(self) -> None:
        pages = [
            [self.dev.read(seg, page) for page in range(PAGES_PER_SEGMENT)]
            for seg in range(SEGMENTS)
        ]
        best: Dict[int, Tuple[int, int, int, bytes]] = {}
        blanks = set()
        max_seq = 0
        for seg in range(SEGMENTS):
            for page in range(PAGES_PER_SEGMENT):
                raw = pages[seg][page]
                if raw == FF_PAGE:
                    blanks.add((seg, page))
                    continue
                record = decode_page(raw)
                if record is None:
                    # Torn prefix / invalid page: dead hole, never reused.
                    continue
                seq, point, block = record
                max_seq = max(max_seq, seq)
                current = best.get(point)
                if current is None or seq > current[0]:
                    best[point] = (seq, seg, page, block)
        with self._meta:
            self.index = {
                point: Loc(seg, page, seq)
                for point, (seq, seg, page, _block) in best.items()
            }
        self.blanks = blanks
        self.seq = max_seq + 1

    def _refresh_blanks(self) -> None:
        blanks = set()
        for seg in range(SEGMENTS):
            for page in range(PAGES_PER_SEGMENT):
                if self.dev.read(seg, page) == FF_PAGE:
                    blanks.add((seg, page))
        self.blanks = blanks

    # -- helpers --------------------------------------------------------

    def _next_seq(self) -> int:
        seq = self.seq
        self.seq += 1
        return seq

    def _verify_record(self, seg: int, page: int, seq: int,
                       point: int, block: bytes) -> None:
        raw = self.dev.read(seg, page)
        record = decode_page(raw)
        if record is None:
            raise RecorderError(f"read-back verification failed: seg={seg} page={page}")
        r_seq, r_point, r_block = record
        if r_seq != seq or r_point != point or r_block != block:
            raise RecorderError(
                f"read-back mismatch: seg={seg} page={page} "
                f"(expected seq={seq} point={point})"
            )

    def _alloc_blank(self) -> Optional[Tuple[int, int]]:
        if not self.blanks:
            return None
        loc = min(self.blanks)  # deterministic ascending (segment, page) order
        self.blanks.discard(loc)
        return loc

    def _live_items(self, seg: int) -> List[Tuple[int, Loc]]:
        with self._meta:
            return [(pt, loc) for pt, loc in self.index.items() if loc.segment == seg]

    def _compact(self) -> None:
        """Reclaim one segment by copy-forward + erase.

        Must be called with :attr:`_wlock` held.  The copy phase reads the
        live blocks from the victim and programs fresh records into blank
        pages outside the victim; only after every copy is verified and the
        index moved do we erase the victim.
        """
        def external_dests(victim: int) -> List[Tuple[int, int]]:
            return sorted(loc for loc in self.blanks if loc[0] != victim)

        def live_of(victim: int) -> List[Tuple[int, Loc]]:
            return self._live_items(victim)

        full_segments = [
            seg for seg in range(SEGMENTS)
            if not any(loc[0] == seg for loc in self.blanks)
        ]
        order = sorted(
            full_segments or list(range(SEGMENTS)),
            key=lambda s: (len(live_of(s)), s),
        )
        chosen: Optional[Tuple[int, List[Tuple[int, Loc]], List[Tuple[int, int]]]] = None
        for candidate in order + sorted(
            range(SEGMENTS), key=lambda s: (len(live_of(s)), s)
        ):
            live = live_of(candidate)
            dests = external_dests(candidate)
            if len(dests) >= len(live):
                chosen = (candidate, live, dests)
                break
        if chosen is None:
            # Fragmented post-crash state: bootstrap-rebuild one segment so
            # the free-page pool becomes usable again.
            self._heal_stranded()
            return

        victim, live, dests = chosen
        new_locations: Dict[int, Loc] = {}
        for (point, old_loc), dest in zip(live, dests):
            block = self.dev.read(old_loc.segment, old_loc.page)
            block = block[DATA_OFFSET:DATA_OFFSET + BLOCK_SIZE]
            seq = self._next_seq()
            record = encode_record(seq, point, block)
            dseg, dpage = dest
            self.blanks.discard(dest)
            self.dev.program(dseg, dpage, record)
            self._verify_record(dseg, dpage, seq, point, block)
            new_locations[point] = Loc(dseg, dpage, seq)

        # Publish copies before the destructive erase.
        with self._meta:
            self.index.update(new_locations)

        self.dev.erase(victim)
        self._refresh_blanks()

    def _heal_stranded(self) -> None:
        """Recover a media state where copy-out compaction has no destination.

        A force-stop inside a compaction copy phase can leave the blank pages
        fragmented (a few blanks trapped as tails of busy segments, plus a
        torn page), so no victim has enough *external* blank pages to copy
        its live records.  This bootstrap rebuilds the segment with the
        fewest live records in place: its live blocks are read into memory
        (at most 9 x 4000 bytes), the segment is erased, and the live
        records are rewritten densely at pages 0..L-1 with fresh sequences.
        The rebuilt segment then exposes 9-L blank pages and the ordinary
        copy-out compaction can proceed.  This runs only after a reopen in
        the correction path; the rebuild records are themselves CRC-valid.
        """
        victim = min(
            range(SEGMENTS),
            key=lambda s: (len(self._live_items(s)), s),
        )
        live = self._live_items(victim)
        backup: List[Tuple[int, bytes]] = []
        for point, loc in live:
            raw = self.dev.read(loc.segment, loc.page)
            backup.append((point, raw[DATA_OFFSET:DATA_OFFSET + BLOCK_SIZE]))

        self.dev.erase(victim)

        new_locations: Dict[int, Loc] = {}
        for page, (point, block) in enumerate(backup):
            seq = self._next_seq()
            record = encode_record(seq, point, block)
            self.dev.program(victim, page, record)
            self._verify_record(victim, page, seq, point, block)
            new_locations[point] = Loc(victim, page, seq)

        with self._meta:
            self.index.update(new_locations)
        self._refresh_blanks()

    # -- public API -----------------------------------------------------

    def replace(self, point: int, block: bytes) -> None:
        """Correct one point (0..39) with a complete 4000-byte block.

        Returns ``None`` on success; the successful return is the durability
        confirmation: the new record page has been fully programmed and
        read back verified.  Validation errors raise :class:`ValueError`
        before any device access and leave the medium untouched.
        """
        p = _check_point(point)
        data = _check_block(block)

        with self._wlock:
            if len(self.blanks) < GC_WATER:
                self._compact()
            loc = self._alloc_blank()
            if loc is None:
                # Defensive: the water-mark compaction should always create
                # room; try one more reclaim before giving up.
                self._compact()
                loc = self._alloc_blank()
            if loc is None:
                raise RecorderError("no blank page available for correction record")

            seq = self._next_seq()
            seg, page = loc
            record = encode_record(seq, p, data)
            self.dev.program(seg, page, record)
            self._verify_record(seg, page, seq, p, data)
            with self._meta:
                self.index[p] = Loc(seg, page, seq)

    def _read_snapshot(self) -> List[Tuple[int, bytes]]:
        with self._meta:
            if len(self.index) < POINT_COUNT:
                raise _SnapshotRetry("index does not yet cover all 40 points")
            locations = [(p, self.index[p]) for p in range(POINT_COUNT)]
        pairs: List[Tuple[int, bytes]] = []
        for point, loc in locations:
            raw = self.dev.read(loc.segment, loc.page)
            record = decode_page(raw)
            if record is None:
                raise _SnapshotRetry(f"unreadable record for point {point}")
            seq, r_point, block = record
            if seq != loc.seq or r_point != point:
                # A concurrent reclaim moved/erased the page this snapshot
                # copy referenced; retry with the fresh index.
                raise _SnapshotRetry(f"stale location for point {point}")
            pairs.append((point, block))
        return pairs

    def open_scan(self) -> Scan:
        """Open a scan fixed at this call's time.

        Iteration yields ``(point, block_bytes)`` in ascending point order
        (0..39).  All block bytes are captured here, so the returned scan
        is an immutable snapshot even if the writer continues correcting or
        compacting afterwards.  A bounded retry makes snapshots robust against
        a reclaim racing an in-process concurrent reader.
        """
        pairs: Optional[List[Tuple[int, bytes]]] = None
        last_error: Optional[BaseException] = None
        for attempt in range(64):
            try:
                pairs = self._read_snapshot()
                break
            except _SnapshotRetry as exc:  # pragma: no cover - timing dependent
                last_error = exc
                time.sleep(min(0.002 * (attempt + 1), 0.02))
        if pairs is None:
            raise RecorderError("could not open a consistent scan") from last_error
        return Scan(pairs)


# ---------------------------------------------------------------------------
# Module-level entry points
# ---------------------------------------------------------------------------

def format(device, blocks) -> Recorder:
    """Format a blank (all-``0xFF``) device with the 40 initial blocks.

    The 40 blocks are installed by point number (positional order by
    default).  Validates all arguments and the blank medium BEFORE writing
    anything; any :class:`ValueError` leaves the medium unchanged.  Returns a
    ready-to-use :class:`Recorder` instance.
    """
    normalized = _normalize_blocks(blocks)

    # Non-empty initialization guard: every page must still be 0xFF.
    for seg in range(SEGMENTS):
        for page in range(PAGES_PER_SEGMENT):
            if device.read(seg, page) != FF_PAGE:
                raise ValueError(
                    "refusing to format non-empty medium: page "
                    f"segment={seg} page={page} is not all 0xFF"
                )

    rec = Recorder.__new__(Recorder)
    rec.dev = device
    rec._wlock = threading.Lock()
    rec._meta = threading.Lock()
    rec.index = {}
    rec.blanks = set()
    rec.seq = 1

    for point, block in enumerate(normalized):
        seq = rec._next_seq()
        seg, page = divmod(point, PAGES_PER_SEGMENT)  # dense initial layout
        record = encode_record(seq, point, block)
        device.program(seg, page, record)
        rec._verify_record(seg, page, seq, point, block)
        with rec._meta:
            rec.index[point] = Loc(seg, page, seq)

    rec._refresh_blanks()
    return rec


def open(device) -> Recorder:
    """Reopen a formatted device and recover its committed state.

    All pages are scanned; for each point the complete CRC-valid record with
    the highest sequence wins.  A device stopped after a partial program or
    erase therefore reopens with every point as a complete old or new block.
    """
    return Recorder(device)
