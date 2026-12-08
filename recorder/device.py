"""File-backed simulation of the recording medium.

Geometry (fixed by the task):

* 6 segments, numbered 0..5
* 9 pages per segment, numbered 0..8
* 4096 bytes per page
* a segment is 9 * 4096 = 36864 bytes and is the erase unit

The three device primitives match the contract used by :mod:`recorder`:

* :meth:`FileDevice.read`  -- read one 4096-byte page
* :meth:`FileDevice.program` -- program one whole page onto an all-``0xFF`` page,
  persisting bytes in ascending address order
* :meth:`FileDevice.erase` -- restore one whole segment to ``0xFF``, again in
  ascending address order

Fault injection is provided for the required real concurrency / force-stop
tests:

* ``pause`` is called at the very start of an operation, outside the device
  I/O lock, and may block (a gate).  A reader thread can therefore still
  call :meth:`read` while a writer is paused inside a compaction operation.
* ``crash_prefix`` is called at the start of a mutating operation and may
  return an integer prefix length.  The device persists exactly that
  ascending byte prefix (and fsyncs it), then invokes ``on_halt`` and raises
  :class:`DeviceHalted` -- modelling a strong stop immediately after partial
  persistence.  Subprocess tests supply an ``on_halt`` that writes a marker
  and blocks so the parent can deliver a real ``SIGKILL``.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, Optional

SEGMENTS = 6
PAGES_PER_SEGMENT = 9
PAGE_SIZE = 4096
SEGMENT_SIZE = PAGES_PER_SEGMENT * PAGE_SIZE  # 36864
MEDIA_SIZE = SEGMENTS * SEGMENT_SIZE         # 221184

FF_BYTE = 0xFF
FF_PAGE = b"\xff" * PAGE_SIZE

# Operation names used by fault hooks.
OP_PROGRAM = "program"
OP_ERASE = "erase"

PauseHook = Callable[[str, int, Optional[int], int, int], None]
CrashPrefixHook = Callable[[str, int, Optional[int], int, int], Optional[int]]
HaltHook = Callable[[dict], None]


class DeviceError(RuntimeError):
    """Raised when the simulated device violates its contract."""


class DeviceHalted(DeviceError):
    """Raised in-process after a fault prefix has been persisted.

    In a real subprocess force-stop the process is killed instead; the
    deterministic prefix has already been flushed to the segment files.
    """

    def __init__(self, operation: str, segment: int, page: Optional[int],
                 prefix: int, ordinal: int):
        self.operation = operation
        self.segment = segment
        self.page = page
        self.prefix = prefix
        self.ordinal = ordinal
        super().__init__(
            f"device halted during {operation} seg={segment} page={page} "
            f"after ascending prefix {prefix} bytes (op #{ordinal})"
        )


class PauseGate:
    """A reusable pause gate for device operations.

    The first operation matching ``predicate`` blocks the calling (writer)
    thread until :meth:`release` is called.  :attr:`entered` is set as soon
    as the hooked operation is entered, so a test can wait for the pause
    point deterministically.
    """

    def __init__(self, predicate: Optional[PauseHook] = None, timeout: float = 30.0):
        if predicate is None:
            predicate = lambda op, seg, page, size, ordinal: op == OP_ERASE
        self._predicate = predicate
        self._timeout = timeout
        self.entered = threading.Event()
        self._release = threading.Event()
        self.armed = True
        self.last_context: Optional[dict] = None
        self.paused_count = 0

    def pause(self, op: str, seg: int, page: Optional[int], size: int, ordinal: int) -> None:
        if not self.armed:
            return
        if not self._predicate(op, seg, page, size, ordinal):
            return
        ctx = {"op": op, "segment": seg, "page": page, "size": size, "ordinal": ordinal}
        self.last_context = ctx
        self.paused_count += 1
        self.entered.set()
        if not self._release.wait(timeout=self._timeout):
            raise DeviceError("pause gate was not released before timeout")

    def wait_entered(self, timeout: float = 15.0) -> dict:
        if not self.entered.wait(timeout=timeout):
            raise DeviceError("pause gate was never entered")
        return self.last_context or {}

    def release(self) -> None:
        self._release.set()

    def disarm(self) -> None:
        self.armed = False
        self._release.set()


class FileDevice:
    """File-backed medium: one ``segment-<s>.bin`` file per segment."""

    def __init__(self, root: os.PathLike | str, *,
                 pause: Optional[PauseHook] = None,
                 crash_prefix: Optional[CrashPrefixHook] = None,
                 on_halt: Optional[HaltHook] = None,
                 chunk_size: int = PAGE_SIZE,
                 fsync: bool = True,
                 strict_blank: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pause = pause
        self.crash_prefix = crash_prefix
        self.on_halt = on_halt
        self.chunk_size = max(1, int(chunk_size))
        self.fsync = fsync
        self.strict_blank = strict_blank
        self._io_lock = threading.Lock()
        self.erase_count = 0
        self.program_count = 0
        self.op_count = 0
        self._init_segment_files()

    # ---- file layout -------------------------------------------------

    def segment_path(self, segment: int) -> Path:
        return self.root / f"segment-{segment}.bin"

    def _init_segment_files(self) -> None:
        for seg in range(SEGMENTS):
            path = self.segment_path(seg)
            if path.exists() and path.stat().st_size == SEGMENT_SIZE:
                continue
            # Fresh medium is all 0xFF.  Write the fill in chunks so even
            # initialization behaves like an ascending sequential write.
            with open(path, "wb") as f:
                remaining = SEGMENT_SIZE
                chunk = b"\xff" * min(self.chunk_size, PAGE_SIZE)
                while remaining > 0:
                    n = min(len(chunk), remaining)
                    f.write(chunk[:n])
                    remaining -= n
                f.flush()
                if self.fsync:
                    os.fsync(f.fileno())

    # ---- geometry checks --------------------------------------------

    @staticmethod
    def _check_page(segment: int, page: int) -> None:
        if not isinstance(segment, int) or not (0 <= segment < SEGMENTS):
            raise DeviceError(f"segment out of range: {segment!r}")
        if not isinstance(page, int) or not (0 <= page < PAGES_PER_SEGMENT):
            raise DeviceError(f"page out of range: {page!r}")

    # ---- device primitives ------------------------------------------

    def read(self, segment: int, page: int) -> bytes:
        self._check_page(segment, page)
        offset = page * PAGE_SIZE
        with self._io_lock:
            with open(self.segment_path(segment), "rb") as f:
                f.seek(offset)
                data = f.read(PAGE_SIZE)
        if len(data) != PAGE_SIZE:
            raise DeviceError(
                f"short read seg={segment} page={page}: {len(data)} bytes"
            )
        return data

    def program(self, segment: int, page: int, data: bytes) -> None:
        self._check_page(segment, page)
        if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) != PAGE_SIZE:
            raise DeviceError("program data must be exactly one 4096-byte page")
        self.op_count += 1
        ordinal = self.op_count

        # Pause hooks run before any I/O lock is taken so concurrent reads
        # are not blocked by a stalled writer operation.
        if self.pause is not None:
            self.pause(OP_PROGRAM, segment, page, PAGE_SIZE, ordinal)

        prefix = PAGE_SIZE
        halted = False
        if self.crash_prefix is not None:
            asked = self.crash_prefix(OP_PROGRAM, segment, page, PAGE_SIZE, ordinal)
            if asked is not None:
                prefix = max(0, min(PAGE_SIZE, int(asked)))
                halted = True

        payload = bytes(data[:prefix])
        with self._io_lock:
            path = self.segment_path(segment)
            if self.strict_blank and prefix > 0:
                with open(path, "r+b") as f:
                    f.seek(page * PAGE_SIZE)
                    current = f.read(PAGE_SIZE)
                if current != FF_PAGE:
                    raise DeviceError(
                        f"program onto non-0xFF page seg={segment} page={page}"
                    )
            with open(path, "r+b") as f:
                f.seek(page * PAGE_SIZE)
                self._write_ascending(f, payload)
                f.flush()
                if self.fsync:
                    os.fsync(f.fileno())
        self.program_count += 1

        if halted:
            ctx = {"op": OP_PROGRAM, "segment": segment, "page": page,
                   "prefix": prefix, "ordinal": ordinal}
            if self.on_halt is not None:
                self.on_halt(ctx)
            raise DeviceHalted(OP_PROGRAM, segment, page, prefix, ordinal)

    def erase(self, segment: int) -> None:
        if not isinstance(segment, int) or not (0 <= segment < SEGMENTS):
            raise DeviceError(f"segment out of range: {segment!r}")
        self.op_count += 1
        ordinal = self.op_count

        if self.pause is not None:
            self.pause(OP_ERASE, segment, None, SEGMENT_SIZE, ordinal)

        prefix = SEGMENT_SIZE
        halted = False
        if self.crash_prefix is not None:
            asked = self.crash_prefix(OP_ERASE, segment, None, SEGMENT_SIZE, ordinal)
            if asked is not None:
                prefix = max(0, min(SEGMENT_SIZE, int(asked)))
                halted = True

        with self._io_lock:
            path = self.segment_path(segment)
            with open(path, "r+b") as f:
                f.seek(0)
                # Write 0xFF over the ascending address prefix of the segment.
                written = 0
                fill = b"\xff" * min(self.chunk_size, PAGE_SIZE)
                while written < prefix:
                    n = min(len(fill), prefix - written)
                    f.write(fill[:n])
                    written += n
                f.flush()
                if self.fsync:
                    os.fsync(f.fileno())
        self.erase_count += 1

        if halted:
            ctx = {"op": OP_ERASE, "segment": segment, "page": None,
                   "prefix": prefix, "ordinal": ordinal}
            if self.on_halt is not None:
                self.on_halt(ctx)
            raise DeviceHalted(OP_ERASE, segment, None, prefix, ordinal)

    # ---- helpers -----------------------------------------------------

    def _write_ascending(self, f, payload: bytes) -> None:
        """Write ``payload`` to the current file offset in ascending chunks."""
        if not payload:
            return
        step = max(1, self.chunk_size)
        for i in range(0, len(payload), step):
            f.write(payload[i:i + step])

    def snapshot_pages(self):
        """Return a deep copy of every page (used by tests)."""
        return [[self.read(s, p) for p in range(PAGES_PER_SEGMENT)]
                for s in range(SEGMENTS)]
