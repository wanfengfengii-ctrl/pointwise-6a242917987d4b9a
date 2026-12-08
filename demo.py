#!/usr/bin/env python3
"""Live demonstration of the recorder library.

Shows, with real file-backed media and actual read-back bytes:

1. format 40 waveform blocks (little-endian signed-16 samples) and scan them;
2. correct one point and read the changed samples back;
3. the mandated 64-cycle 0..39 workload with the erase-count budget;
4. the paused-compaction cross-thread scan behaviour;
5. a real subprocess force-stop (SIGKILL) after an ascending byte prefix.

Exits non-zero if any demonstrated invariant fails.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import recorder  # noqa: E402
from recorder import FileDevice, PauseGate, RECORD_BYTES  # noqa: E402
from recorder.codec import decode_samples, encode_samples, tagged_block  # noqa: E402

WORK = REPO / "work"
WORKER = REPO / "scripts" / "crash_worker.py"
PYTHON = sys.executable


def line(char: str = "-", n: int = 72) -> None:
    print(char * n, flush=True)


def waveform_block(point: int, phase: float = 0.0, freq: float = 1.0) -> bytes:
    """4000 bytes = 2000 little-endian int16 sine samples."""
    samples = []
    for k in range(2000):
        value = int(14000 * math.sin(2.0 * math.pi * freq * k / 200.0 + phase + point * 0.35))
        samples.append(max(-32768, min(32767, value)))
    return encode_samples(samples)


def short_hash(block: bytes) -> str:
    return hashlib.sha256(block).hexdigest()[:12]


def wait_marker(path: Path, timeout: float = 25.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("mode") == "prefix-kill":
                    return data
            except json.JSONDecodeError:
                pass
        time.sleep(0.02)
    raise RuntimeError(f"timeout waiting for marker {path}")


def demo_format_and_readback() -> None:
    line("=")
    print("1) FORMAT + OPEN_SCAN  (6 segments x 9 pages x 4096 bytes; block=4000)")
    media = WORK / "demo-media"
    shutil.rmtree(media, ignore_errors=True)
    blocks = [waveform_block(p) for p in range(recorder.POINT_COUNT)]
    dev = FileDevice(media, fsync=True)
    rec = recorder.format(dev, blocks)
    print(f"   formatted {recorder.POINT_COUNT} blocks into {media} "
          f"({recorder.SEGMENTS * recorder.PAGES_PER_SEGMENT * recorder.PAGE_SIZE} bytes)")

    scan = list(rec.open_scan())
    print(f"   open_scan returned {len(scan)} pairs in ascending order: "
          f"{[p for p, _ in scan][:10]} ...")
    for p in (0, 7, 39):
        blk = dict(scan)[p]
        samples = decode_samples(blk)
        print(f"   point {p:2d}: len={len(blk)} sha256={short_hash(blk)} "
              f"first6samples={samples[:6]} bytes[:8]={blk[:8].hex()}")

    new7 = waveform_block(7, phase=1.7, freq=2.0)
    before = decode_samples(blocks[7])[:6]
    rec.replace(7, new7)  # returns only after full-page program + read-back verify
    after = decode_samples(rec.open_scan().to_dict()[7])[:6]
    print(f"   replace(7, new waveform): before first6={before}")
    print(f"                              after  first6={after}")
    assert rec.open_scan().to_dict()[7] == new7
    print("   -> replace returned (confirmation); read-back matches the new block")


def demo_budget() -> None:
    line("=")
    print("2) FULL-LOAD WORKLOAD: correct points 0..39 cyclically, 64 times")
    media = WORK / "demo-budget"
    shutil.rmtree(media, ignore_errors=True)
    blocks = [waveform_block(p, phase=p * 0.1) for p in range(recorder.POINT_COUNT)]
    dev = FileDevice(media, fsync=True)
    rec = recorder.format(dev, blocks)
    expected = list(blocks)
    for i in range(64):
        p = i % recorder.POINT_COUNT
        nb = waveform_block(p, phase=i * 0.05, freq=1.0 + (i % 5) * 0.25)
        rec.replace(p, nb)
        expected[p] = nb
    view = rec.open_scan().to_dict()
    assert view == {p: expected[p] for p in range(40)}
    print(f"   64/64 corrections succeeded; final scan matches every block")
    print(f"   device counters: erase={dev.erase_count} (budget <= 128, init erases=0), "
          f"program={dev.program_count}")
    assert dev.erase_count <= 128

    rec2 = recorder.open(FileDevice(media, fsync=True))
    rb = rec2.open_scan().to_dict()[12]
    print(f"   reopen from files: point 12 sha256={short_hash(rb)} "
          f"first6samples={decode_samples(rb)[:6]}")
    assert rb == expected[12]


def demo_paused_scan_threads() -> None:
    line("=")
    print("3) THREAD CONCURRENCY: compaction paused while another thread reads a new scan")
    media = WORK / "demo-concurrency"
    shutil.rmtree(media, ignore_errors=True)
    blocks0 = [waveform_block(p, phase=0.0) for p in range(recorder.POINT_COUNT)]
    dev = FileDevice(media, fsync=False)
    rec = recorder.format(dev, blocks0)
    old_scan = rec.open_scan()  # fixed at original state

    for i in range(7):  # reach the compaction trigger boundary
        rec.replace(i, waveform_block(i, phase=0.3 * (i + 1)))

    gate = PauseGate(predicate=lambda op, s, pg, size, n: op == "erase", timeout=20)
    dev.pause = gate.pause
    box = {}

    def writer():
        try:
            rec.replace(7, waveform_block(7, phase=2.2))
            box["writer_ok"] = True
        except Exception as exc:  # pragma: no cover
            box["writer_err"] = repr(exc)

    wt = threading.Thread(target=writer, daemon=True)
    wt.start()
    ctx = gate.wait_entered(15)
    print(f"   writer paused inside device {ctx['op']} (segment={ctx['segment']}); "
          f"another thread opens a scan now ...")

    reader_box = {}

    def reader():
        t0 = time.monotonic()
        pairs = list(rec.open_scan())
        reader_box["pairs"] = pairs
        reader_box["elapsed_ms"] = round((time.monotonic() - t0) * 1000, 2)

    rt = threading.Thread(target=reader, daemon=True)
    rt.start()
    rt.join(timeout=15)
    assert not rt.is_alive(), "reader blocked"
    new_view = dict(reader_box["pairs"])
    changed_vs_original = [p for p in range(40) if new_view[p] != blocks0[p]]
    print(f"   new scan fully read in {reader_box['elapsed_ms']} ms; "
          f"points differing from original at pause time: {changed_vs_original}")
    old_view = dict(list(old_scan))
    assert old_view == {p: blocks0[p] for p in range(40)}
    print("   old scan (opened before corrections) still yields exactly the original 40 blocks")

    gate.release()
    wt.join(timeout=20)
    assert not wt.is_alive() and box.get("writer_ok"), box
    final7 = rec.open_scan().to_dict()[7]
    assert final7 == waveform_block(7, phase=2.2)
    print("   gate released; writer's correction confirmed; final scan shows the new point-7 block")


def demo_subprocess_sigkill() -> None:
    line("=")
    print("4) REAL SUBPROCESS FORCE-STOP: ascending prefix persisted, then SIGKILL")
    for k, label in ((100, "torn prefix (100 bytes)"), (RECORD_BYTES, "complete record prefix")):
        media = WORK / f"demo-crash-{k}"
        shutil.rmtree(media, ignore_errors=True)
        blocks0 = [pattern_demo(p) for p in range(recorder.POINT_COUNT)]
        recorder.format(FileDevice(media, fsync=False), blocks0)
        point = 4
        cid = 12000 + k
        intended = tagged_block(cid, point)
        marker = media / "marker.json"
        log = open(media / "worker.log", "wb")
        proc = subprocess.Popen(
            [PYTHON, "-B", str(WORKER), "--mode", "prefix-kill",
             "--dir", str(media), "--op", "program", "--point", str(point),
             "--prefix", str(k), "--cid", str(cid), "--marker", str(marker),
             "--chunk-size", "64"],
            cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            wait_marker(marker)
            proc.kill()
            rc = proc.wait(timeout=15)
        finally:
            log.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=15)
        assert rc == -signal.SIGKILL, rc
        view = recorder.open(FileDevice(media, fsync=False)).open_scan().to_dict()
        if k >= RECORD_BYTES:
            assert view[point] == intended
            outcome = "reopen shows the COMPLETE new block"
        else:
            assert view[point] == blocks0[point]
            outcome = "reopen keeps the COMPLETE old block"
        neighbors_ok = all(view[q] == blocks0[q] for q in range(40) if q != point)
        print(f"   prefix={k:5d} ({label}): child killed rc={rc}; {outcome}; "
              f"neighbors unchanged={neighbors_ok}")
        assert neighbors_ok
        # Continue correcting after the force-stop.
        rec3 = recorder.open(FileDevice(media, fsync=False))
        rec3.replace(0, pattern_demo(0, seed=9))
        assert len(rec3.open_scan()) == 40


def pattern_demo(point: int, seed: int = 1) -> bytes:
    from recorder.codec import pattern_block
    return pattern_block(seed + point, point)


def main() -> int:
    WORK.mkdir(exist_ok=True)
    print("recorder demo — file-simulated isolation-table recording medium")
    print(f"python={sys.version.split()[0]} repo={REPO}")
    demo_format_and_readback()
    demo_budget()
    demo_paused_scan_threads()
    demo_subprocess_sigkill()
    line("=")
    print("DEMO OK: all demonstrated read-backs and crash/concurrency invariants hold")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"DEMO FAILED: {exc!r}", file=sys.stderr)
        raise
