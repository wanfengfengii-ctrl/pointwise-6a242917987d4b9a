"""End-to-end tests for the recorder library.

Covers:
* argument validation and media-unchanged guarantees;
* format/open/open_scan readback and sample codec;
* the mandated 64-cycle / 0..39 correction workload with erase budget;
* the paused-compaction cross-thread scan scenario and concurrent readers;
* file-backed ascending-prefix crash recovery (in-process halt);
* real subprocess force-stop (SIGKILL) with deterministic prefixes and a
  confirmation journal.

Run via ``python3 -B verify.py`` or ``python3 -B -m unittest discover -s tests``.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import recorder  # noqa: E402
from recorder import (  # noqa: E402
    BLOCK_SIZE,
    POINT_COUNT,
    RECORD_BYTES,
    DeviceHalted,
    FileDevice,
    PauseGate,
)
from recorder.codec import decode_samples, encode_samples, parse_tag, pattern_block, tagged_block  # noqa: E402

WORKER = REPO / "scripts" / "crash_worker.py"
PYTHON = sys.executable


def initial_blocks(seed: int = 1) -> list[bytes]:
    return [pattern_block(seed, p) for p in range(POINT_COUNT)]


class TempDevice:
    """Helper giving each test a fresh device directory and cleanup."""

    def __init__(self, testcase: unittest.TestCase, fsync: bool = False):
        self.path = Path(tempfile.mkdtemp(prefix="recorder-test-"))
        self.fsync = fsync
        testcase.addCleanup(shutil.rmtree, self.path, ignore_errors=True)

    def device(self, **kwargs) -> FileDevice:
        kwargs.setdefault("fsync", self.fsync)
        return FileDevice(self.path, **kwargs)


def wait_for(path: Path, timeout: float = 20.0, predicate=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            if predicate is None:
                return True
            try:
                if predicate(path):
                    return True
            except Exception:
                pass
        time.sleep(0.02)
    return False


class TestCodec(unittest.TestCase):
    def test_sample_roundtrip_and_ranges(self):
        samples = [-32768, -1, 0, 1, 2, 32767] + [((k * 37) % 65536) - 32768 for k in range(1994)]
        self.assertEqual(len(samples), 2000)
        block = encode_samples(samples)
        self.assertEqual(len(block), BLOCK_SIZE)
        self.assertEqual(decode_samples(block), samples)
        with self.assertRaises(ValueError):
            encode_samples(list(range(1999)))
        with self.assertRaises(ValueError):
            encode_samples([32768] + [0] * 1999)
        with self.assertRaises(ValueError):
            decode_samples(b"\x00" * 4001)


class TestValidationAndReadback(unittest.TestCase):
    def test_format_scan_reopen_readback(self):
        tmp = TempDevice(self)
        dev = tmp.device()
        blocks = initial_blocks(7)
        rec = recorder.format(dev, blocks)
        scan = list(rec.open_scan())
        self.assertEqual([p for p, _ in scan], list(range(POINT_COUNT)))
        for p, blk in scan:
            self.assertEqual(len(blk), BLOCK_SIZE)
            self.assertEqual(blk, blocks[p])
            self.assertEqual(len(decode_samples(blk)), 2000)
        # Reopen through a brand-new device handle on the same files.
        rec2 = recorder.open(tmp.device())
        again = rec2.open_scan().to_dict()
        self.assertEqual(again, {p: blocks[p] for p in range(POINT_COUNT)})

    def test_format_accepts_mapping_concat_and_pairs(self):
        blocks = initial_blocks(3)
        for kind, payload in [
            ("mapping", {p: blocks[p] for p in reversed(range(POINT_COUNT))}),
            ("concat", b"".join(blocks)),
            ("pairs", [(p, blocks[p]) for p in range(POINT_COUNT)]),
        ]:
            tmp = TempDevice(self)
            rec = recorder.format(tmp.device(), payload)
            got = rec.open_scan().to_dict()
            self.assertEqual(got, {p: blocks[p] for p in range(POINT_COUNT)}, kind)

    def test_illegal_point_and_block_raise_value_error(self):
        tmp = TempDevice(self)
        rec = recorder.format(tmp.device(), initial_blocks())
        good = pattern_block(1, 0)
        for bad_point in (-1, 40, 41, 1000):
            with self.subTest(bad_point=bad_point):
                with self.assertRaises(ValueError):
                    rec.replace(bad_point, good)
        for bad_block in (b"", b"\xff" * 3999, b"\xff" * 4001, "not-bytes", 12345, None):
            with self.subTest(bad_block=type(bad_block).__name__):
                with self.assertRaises(ValueError):
                    rec.replace(0, bad_block)
        # bytes-like acceptable
        rec.replace(0, bytearray(good))
        rec.replace(1, memoryview(good))

    def test_format_bad_count_or_length(self):
        blocks = initial_blocks()
        cases = [
            ("39 blocks", blocks[:39]),
            ("41 blocks", blocks + [pattern_block(9, 0)]),
            ("bad length", blocks[:39] + [b"x" * 100]),
            ("concat bad size", b"\xff" * 100),
        ]
        for name, payload in cases:
            with self.subTest(name=name):
                tmp = TempDevice(self)
                with self.assertRaises(ValueError):
                    recorder.format(tmp.device(), payload)
                # Medium must remain pristine 0xFF.
                dev = tmp.device()
                for s in range(recorder.SEGMENTS):
                    for p in range(recorder.PAGES_PER_SEGMENT):
                        self.assertEqual(dev.read(s, p), recorder.FF_PAGE)

    def test_format_nonempty_medium_rejected_unchanged(self):
        tmp = TempDevice(self)
        dev = tmp.device()
        blocks = initial_blocks()
        rec = recorder.format(dev, blocks)
        before = dev.snapshot_pages()
        with self.assertRaises(ValueError):
            recorder.format(tmp.device(), [pattern_block(1, p) for p in range(40)])
        after = dev.snapshot_pages()
        self.assertEqual(after, before)

        # A device carrying one raw programmed page is also non-empty.
        tmp2 = TempDevice(self)
        raw = tmp2.device()
        raw.program(0, 0, b"\x00" * recorder.PAGE_SIZE)
        with self.assertRaises(ValueError):
            recorder.format(tmp2.device(), initial_blocks())
        self.assertEqual(raw.read(0, 0), b"\x00" * recorder.PAGE_SIZE)

    def test_failed_replace_leaves_media_unchanged(self):
        tmp = TempDevice(self)
        dev = tmp.device()
        rec = recorder.format(dev, initial_blocks())
        before = dev.snapshot_pages()
        with self.assertRaises(ValueError):
            rec.replace(40, pattern_block(1, 0))
        with self.assertRaises(ValueError):
            rec.replace(0, b"short")
        with self.assertRaises(ValueError):
            rec.replace("7", pattern_block(1, 7))
        self.assertEqual(dev.snapshot_pages(), before)
        self.assertEqual(rec.open_scan().to_dict(),
                         {p: initial_blocks()[p] for p in range(40)})


class TestWorkloadAndEraseBudget(unittest.TestCase):
    def test_64_cycle_corrections_and_erase_budget(self):
        tmp = TempDevice(self)
        dev = tmp.device(fsync=True)
        blocks = initial_blocks(11)
        rec = recorder.format(dev, blocks)
        expected = list(blocks)

        for i in range(64):
            point = i % POINT_COUNT
            new_block = pattern_block(1000 + i, point)
            rec.replace(point, new_block)  # success is confirmation
            expected[point] = new_block

        got = rec.open_scan().to_dict()
        self.assertEqual(got, {p: expected[p] for p in range(POINT_COUNT)})
        print(f"\n[budget] 64 cyclic corrections: erase={dev.erase_count} "
              f"program={dev.program_count} (limit 128, init erases=0)")
        self.assertLessEqual(dev.erase_count, 128)

        # Reopen from files with a fresh device handle and keep correcting.
        rec2 = recorder.open(tmp.device())
        self.assertEqual(rec2.open_scan().to_dict(),
                         {p: expected[p] for p in range(POINT_COUNT)})
        extra = pattern_block(4242, 0)
        rec2.replace(0, extra)
        self.assertEqual(rec2.open_scan().to_dict()[0], extra)
        self.assertLessEqual(dev.erase_count, 128 + 0)  # same device counter
        # A second FileDevice on the directory counts its own calls separately;
        # the reopen-only path performs no erase until a replace needs GC.


class TestScanConcurrency(unittest.TestCase):
    def test_paused_compaction_new_scan_reads_before_resume_old_scan_original(self):
        tmp = TempDevice(self)
        dev = tmp.device()
        blocks0 = initial_blocks(21)
        rec = recorder.format(dev, blocks0)

        # Old scan fixed at the original state.
        old_scan = rec.open_scan()

        # Seven confirmed corrections fill the append frontier so the 8th
        # replace enters compaction (blanks drop below GC_WATER).
        setup = {}
        for i in range(7):
            p = i
            nb = pattern_block(50 + i, p)
            setup[p] = nb
            rec.replace(p, nb)

        gate = PauseGate(
            predicate=lambda op, seg, page, size, ordinal: op == "erase",
            timeout=20,
        )
        dev.pause = gate.pause

        trigger_block = pattern_block(777, 7)
        writer_result = {}

        def writer():
            try:
                rec.replace(7, trigger_block)
                writer_result["ok"] = True
            except Exception as exc:  # pragma: no cover - reported below
                writer_result["error"] = repr(exc)

        wt = threading.Thread(target=writer, name="single-writer", daemon=True)
        wt.start()
        ctx = gate.wait_entered(15)
        self.assertEqual(ctx["op"], "erase")

        # Another thread must open and fully read a NEW scan while the
        # compaction device operation is paused, and finish before resume.
        scan_box = {}

        def reader():
            try:
                scan = rec.open_scan()
                scan_box["pairs"] = list(scan)
            except Exception as exc:  # pragma: no cover - reported below
                scan_box["error"] = repr(exc)

        rt = threading.Thread(target=reader, name="scan-reader", daemon=True)
        rt.start()
        rt.join(timeout=15)
        self.assertFalse(rt.is_alive(), "new scan did not finish while op paused")
        self.assertNotIn("error", scan_box, scan_box.get("error"))

        pairs = scan_box["pairs"]
        self.assertEqual([p for p, _ in pairs], list(range(POINT_COUNT)))
        new_view = dict(pairs)
        for p in range(POINT_COUNT):
            if p in setup:
                self.assertEqual(new_view[p], setup[p], f"new scan point {p}")
            else:
                self.assertEqual(new_view[p], blocks0[p], f"new scan point {p}")

        # The old scan still yields only the original state.
        old_view = dict(list(old_scan))
        self.assertEqual(old_view, {p: blocks0[p] for p in range(POINT_COUNT)})

        # Now resume the paused compaction and let the writer confirm.
        gate.release()
        wt.join(timeout=20)
        self.assertFalse(wt.is_alive(), "writer did not finish after resume")
        self.assertTrue(writer_result.get("ok"), writer_result)

        final = rec.open_scan().to_dict()
        self.assertEqual(final[7], trigger_block)
        for p in range(7):
            self.assertEqual(final[p], setup[p])
        for p in range(8, POINT_COUNT):
            self.assertEqual(final[p], blocks0[p])

    def test_concurrent_scan_threads_against_writer(self):
        tmp = TempDevice(self)
        rec = recorder.format(tmp.device(), initial_blocks(31))
        errors = []

        def reader(thread_id: int, scans: int):
            try:
                for _ in range(scans):
                    pairs = list(rec.open_scan())
                    assert [p for p, _ in pairs] == list(range(POINT_COUNT))
                    assert all(len(b) == BLOCK_SIZE for _, b in pairs)
            except Exception as exc:  # pragma: no cover - failure reporting
                errors.append((thread_id, repr(exc)))

        readers = [threading.Thread(target=reader, args=(i, 30), daemon=True)
                   for i in range(4)]
        for t in readers:
            t.start()
        for i in range(120):
            rec.replace(i % POINT_COUNT, pattern_block(200 + i, i % POINT_COUNT))
        for t in readers:
            t.join(timeout=30)
            self.assertFalse(t.is_alive(), "reader thread hung")
        self.assertEqual(errors, [])


class TestPrefixCrashRecovery(unittest.TestCase):
    COMMIT_PREFIXES = [0, 1, 21, 22, 25, 26, 100, 4025, RECORD_BYTES, 4027, 4095,
                      recorder.PAGE_SIZE]
    ERASE_PREFIXES = [0, 1, recorder.PAGE_SIZE, recorder.PAGE_SIZE + 1,
                      2 * recorder.PAGE_SIZE, recorder.SEGMENT_SIZE]

    def test_commit_prefix_boundary_each_case(self):
        for k in self.COMMIT_PREFIXES:
            with self.subTest(prefix=k):
                tmp = TempDevice(self)
                blocks0 = initial_blocks(41)
                recorder.format(tmp.device(), blocks0)
                point = 5
                cid = 5000 + k
                new_block = tagged_block(cid, point)

                fired = {"done": False}

                def crash_prefix(op, seg, page, size, ordinal, k=k, fired=fired):
                    if op == "program" and not fired["done"]:
                        fired["done"] = True
                        return k
                    return None

                dev = tmp.device(crash_prefix=crash_prefix)
                rec = recorder.open(dev)
                with self.assertRaises(DeviceHalted):
                    rec.replace(point, new_block)

                rec2 = recorder.open(tmp.device())
                view = rec2.open_scan().to_dict()
                if k >= RECORD_BYTES:
                    self.assertEqual(view[point], new_block,
                                     f"prefix {k}: complete new record must win")
                else:
                    self.assertEqual(view[point], blocks0[point],
                                     f"prefix {k}: torn record must be ignored")
                for q in range(POINT_COUNT):
                    if q != point:
                        self.assertEqual(view[q], blocks0[q], f"neighbor {q} changed")

                # Correction can continue after the forced stop/reopen.
                for j in range(30):
                    pp = (j + point) % POINT_COUNT
                    rec2.replace(pp, pattern_block(3000 + j, pp))
                final = rec2.open_scan().to_dict()
                self.assertEqual(len(final), POINT_COUNT)
                self.assertTrue(all(len(b) == BLOCK_SIZE for b in final.values()))

    def test_erase_prefix_during_compaction(self):
        for k in self.ERASE_PREFIXES:
            with self.subTest(erase_prefix=k):
                tmp = TempDevice(self)
                dev0 = tmp.device()
                blocks0 = initial_blocks(51)
                rec = recorder.format(dev0, blocks0)
                expected = list(blocks0)
                for i in range(7):  # reach the GC boundary
                    p = i
                    nb = pattern_block(50 + i, p)
                    rec.replace(p, nb)
                    expected[p] = nb

                fired = {"done": False}

                def crash_prefix(op, seg, page, size, ordinal, k=k, fired=fired):
                    if op == "erase" and not fired["done"]:
                        fired["done"] = True
                        return k
                    return None

                crashed_dev = tmp.device(crash_prefix=crash_prefix)
                rec2 = recorder.open(crashed_dev)
                with self.assertRaises(DeviceHalted):
                    rec2.replace(7, pattern_block(777, 7))  # triggers compaction erase

                rec3 = recorder.open(tmp.device())
                view = rec3.open_scan().to_dict()
                self.assertEqual(view, {p: expected[p] for p in range(POINT_COUNT)},
                                 f"erase prefix {k} changed committed state")
                for j in range(40):
                    pp = (j * 3 + k) % POINT_COUNT
                    rec3.replace(pp, pattern_block(6000 + j + k, pp))
                final = rec3.open_scan().to_dict()
                self.assertEqual(len(final), POINT_COUNT)

    def test_randomized_file_crash_campaign(self):
        rng = random.Random(20240607)
        crashes = 0
        for trial in range(45):
            tmp = TempDevice(self)
            blocks0 = initial_blocks(70 + trial)
            rec = recorder.format(tmp.device(), blocks0)
            confirmed = list(blocks0)

            for i in range(rng.randint(1, 22)):
                p = rng.randrange(POINT_COUNT)
                nb = pattern_block(900 + trial * 7 + i, p)
                state = {"armed": True}

                def crash_prefix(op, seg, page, size, ordinal, state=state, rng=rng):
                    if not state["armed"]:
                        return None
                    state["armed"] = False
                    if rng.random() < 0.75:
                        return rng.randint(0, size)
                    return None

                rec.dev.crash_prefix = crash_prefix
                try:
                    rec.replace(p, nb)
                    confirmed[p] = nb
                except DeviceHalted:
                    crashes += 1
                    rec.dev.crash_prefix = None
                    rec2 = recorder.open(tmp.device())
                    view = rec2.open_scan().to_dict()
                    confirmed[p] = view[p]  # rebaseline to recovered image
                    for q in range(POINT_COUNT):
                        self.assertEqual(view[q], confirmed[q],
                                         f"trial={trial} i={i} point={q}")
                    for j in range(40):
                        pp = (j + trial) % POINT_COUNT
                        nn = pattern_block(500 + trial + j, pp)
                        rec2.replace(pp, nn)
                        confirmed[pp] = nn
                    final = rec2.open_scan().to_dict()
                    for q in range(POINT_COUNT):
                        self.assertEqual(final[q], confirmed[q],
                                         f"post-continue trial={trial} point={q}")
                    break
                finally:
                    rec.dev.crash_prefix = None
        print(f"\n[crash campaign] randomized file-backed crashes recovered: {crashes}")
        self.assertGreater(crashes, 0)


class TestSubprocessForceStop(unittest.TestCase):
    def _start_worker(self, tmp: Path, args: list[str], log_name: str):
        log = open(tmp / log_name, "wb")
        proc = subprocess.Popen(
            [PYTHON, "-B", str(WORKER), *args],
            cwd=str(REPO),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        return proc, log

    def _kill_and_reap(self, proc, log):
        proc.kill()  # real SIGKILL from the parent
        try:
            rc = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait(timeout=15)
        log.close()
        return rc

    def test_deterministic_prefix_then_sigkill(self):
        for k in (0, 26, RECORD_BYTES, recorder.PAGE_SIZE):
            with self.subTest(prefix=k):
                tmp = Path(tempfile.mkdtemp(prefix="recorder-sub-"))
                self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
                blocks0 = initial_blocks(81)
                recorder.format(FileDevice(tmp, fsync=False), blocks0)

                point = 3
                cid = 9000 + k
                new_block = tagged_block(cid, point)
                marker = tmp / "crash-marker.json"
                args = [
                    "--mode", "prefix-kill",
                    "--dir", str(tmp),
                    "--op", "program", "--point", str(point),
                    "--prefix", str(k), "--cid", str(cid),
                    "--marker", str(marker), "--chunk-size", "64",
                ]
                proc, log = self._start_worker(tmp, args, f"worker-{k}.log")
                try:
                    ok = wait_for(marker, timeout=25,
                                  predicate=lambda m: json.loads(m.read_text()).get("mode") == "prefix-kill")
                    self.assertTrue(ok, f"worker did not reach prefix halt; log:\n"
                                        f"{(tmp / f'worker-{k}.log').read_text(errors='replace')}")
                    rc = self._kill_and_reap(proc, log)
                    self.assertEqual(rc, -signal.SIGKILL, f"worker rc={rc}")

                    rec2 = recorder.open(FileDevice(tmp, fsync=False))
                    view = rec2.open_scan().to_dict()
                    if k >= RECORD_BYTES:
                        self.assertEqual(view[point], new_block,
                                         f"SIGKILL after prefix {k}: confirmed-intent complete new block")
                    else:
                        self.assertEqual(view[point], blocks0[point],
                                         f"SIGKILL after prefix {k}: must keep old block")
                    for q in range(POINT_COUNT):
                        if q != point:
                            self.assertEqual(view[q], blocks0[q])
                    for j in range(15):
                        rec2.replace((j + point) % POINT_COUNT,
                                     pattern_block(7000 + j, (j + point) % POINT_COUNT))
                    self.assertEqual(len(rec2.open_scan()), POINT_COUNT)
                finally:
                    if proc.poll() is None:
                        self._kill_and_reap(proc, log)

    def test_timed_sigkill_with_confirmation_journal(self):
        tmp = Path(tempfile.mkdtemp(prefix="recorder-journal-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        blocks0 = initial_blocks(91)
        recorder.format(FileDevice(tmp, fsync=False), blocks0)
        journal = tmp / "journal.jsonl"
        args = [
            "--mode", "loop",
            "--dir", str(tmp),
            "--calls", "400", "--seed", "42", "--base-cid", "10000",
            "--chunk-size", "32", "--journal", str(journal),
        ]
        proc, log = self._start_worker(tmp, args, "loop-worker.log")
        try:
            # Wait until several corrections are confirmed, then kill at an
            # arbitrary point (likely mid-operation thanks to small chunks).
            def _has_enough_lines(path: Path) -> bool:
                with open(path, "rb") as handle:
                    return sum(1 for _ in handle) >= 12

            reached = wait_for(journal, timeout=25, predicate=_has_enough_lines)
            self.assertTrue(reached, "worker made no journal progress")
            time.sleep(0.08)
            rc = self._kill_and_reap(proc, log)
            self.assertEqual(rc, -signal.SIGKILL)
        finally:
            if proc.poll() is None:
                self._kill_and_reap(proc, log)

        entries = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
        self.assertGreaterEqual(len(entries), 12)
        last_confirmed: dict[int, dict] = {}
        for entry in entries:
            last_confirmed[entry["point"]] = entry  # later journal line wins

        rec2 = recorder.open(FileDevice(tmp, fsync=False))
        view = rec2.open_scan().to_dict()
        self.assertEqual(len(view), POINT_COUNT)
        for point, entry in last_confirmed.items():
            block = view[point]
            tag = parse_tag(block)
            self.assertIsNotNone(tag, f"point {point} lost tag after kill")
            seen_cid, seen_point, _seed = tag
            self.assertEqual(seen_point, point)
            self.assertGreaterEqual(seen_cid, entry["cid"],
                                    "a confirmed correction must not roll back after SIGKILL")
            if seen_cid == entry["cid"]:
                self.assertEqual(block, bytes.fromhex(entry["block_hex"]),
                                 "confirmed block bytes must be exact")

        # Medium remains fully correctable after the real force-stop.
        for j in range(40):
            p = j % POINT_COUNT
            rec2.replace(p, pattern_block(8000 + j, p))
        final = rec2.open_scan().to_dict()
        self.assertEqual(len(final), POINT_COUNT)
        self.assertTrue(all(len(b) == BLOCK_SIZE for b in final.values()))


class TestStrandedRecovery(unittest.TestCase):
    """Regression: a prefix crash mid-GC can fragment the free pool so no
    copy-out compaction has enough external destination pages; reopen must
    self-heal and keep correcting."""

    SCENARIOS = [(13, 26), (13, 0), (12, RECORD_BYTES), (14, 26), (13, recorder.SEGMENT_SIZE)]

    def test_fragmented_pool_self_heals_and_continues(self):
        for target, prefix in self.SCENARIOS:
            with self.subTest(target=target, prefix=prefix):
                tmp = TempDevice(self)
                blocks = [pattern_block(200 + p, p) for p in range(POINT_COUNT)]
                rec = recorder.format(tmp.device(), blocks)
                for i in range(14):  # drive into the GC region first
                    rec.replace(i % POINT_COUNT, pattern_block(300 + i, i % POINT_COUNT))

                state = {"n": 0}

                def crash_prefix(op, seg, page, size, ordinal,
                                 target=target, prefix=prefix, state=state):
                    state["n"] += 1
                    if state["n"] == target:
                        return min(prefix, size)
                    return None

                rec.dev.crash_prefix = crash_prefix
                crashed = False
                try:
                    for i in range(30):
                        rec.replace((14 + i) % POINT_COUNT,
                                    pattern_block(700 + i, (14 + i) % POINT_COUNT))
                except DeviceHalted:
                    crashed = True
                finally:
                    rec.dev.crash_prefix = None
                self.assertTrue(crashed, "planned crash was not reached")

                rec2 = recorder.open(tmp.device())
                view = rec2.open_scan().to_dict()
                self.assertEqual(len(view), POINT_COUNT)
                # Long continuation crosses several more compactions,
                # including the self-heal bootstrap if the pool is stranded.
                for j in range(50):
                    pp = (j * 7) % POINT_COUNT
                    rec2.replace(pp, pattern_block(4000 + j, pp))
                final = rec2.open_scan().to_dict()
                self.assertEqual(len(final), POINT_COUNT)
                self.assertTrue(all(len(b) == BLOCK_SIZE for b in final.values()))


class TestRuntimeManifest(unittest.TestCase):
    def test_manifest_registration(self):
        manifest_path = REPO / ".pointwise-runtime.json"
        self.assertTrue(manifest_path.exists(), ".pointwise-runtime.json missing")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("version"), 1)
        self.assertEqual(data.get("kind"), "cli")
        for key in ("verify", "demo"):
            cmd = data.get(key)
            self.assertIsInstance(cmd, list) and cmd
            self.assertTrue(all(isinstance(x, str) for x in cmd))
            script = cmd[-1]
            if script.endswith(".py"):
                self.assertTrue((REPO / script).exists(), f"manifest {key} entry {script} missing")
        setup = data.get("setup")
        self.assertTrue(setup)  # preparation commands registered


if __name__ == "__main__":
    unittest.main(verbosity=2)
