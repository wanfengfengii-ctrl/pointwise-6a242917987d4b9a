#!/usr/bin/env python3
"""Subprocess worker for recorder force-stop tests.

Modes
-----
prefix-kill:
    Open an already-formatted device and run one correction whose targeted
    device operation persists only an exact ascending byte prefix.  The
    fault hook then writes a marker and blocks forever; the parent test
    observes the marker and delivers a real SIGKILL.

loop:
    Run many corrections with uniquely tagged blocks, appending one JSON
    journal line per confirmed replace.  The parent kills the process at an
    arbitrary moment to exercise timed force-stop recovery.

This script is intentionally side-effect free outside the device directory
(and the optional journal/marker paths).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import recorder  # noqa: E402
from recorder.device import FileDevice  # noqa: E402
from recorder.codec import pattern_block, tagged_block  # noqa: E402


def _write_marker(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())


def run_prefix_kill(args) -> int:
    marker_path = Path(args.marker) if args.marker else Path(args.dir) / "crash-marker.json"
    state = {"fired": False}

    def crash_prefix(op, seg, page, size, ordinal):
        if op == args.op and not state["fired"]:
            state["fired"] = True
            return args.prefix
        return None

    def on_halt(ctx):
        _write_marker(marker_path, {
            "pid": os.getpid(),
            "mode": "prefix-kill",
            "op": args.op,
            "point": args.point,
            "prefix": args.prefix,
            "cid": args.cid,
            "context": ctx,
        })
        # Stay alive until the parent sends SIGKILL.  Do not exit: a real
        # external force-stop is what the test wants to observe.
        while True:
            time.sleep(3600)

    dev = FileDevice(
        args.dir,
        crash_prefix=crash_prefix,
        on_halt=on_halt,
        chunk_size=args.chunk_size,
        fsync=True,
    )
    rec = recorder.open(dev)

    if args.op == "program":
        block = tagged_block(args.cid, args.point, seed=args.seed)
        print(f"[worker] prefix-kill program point={args.point} cid={args.cid} "
              f"prefix={args.prefix}", flush=True)
        rec.replace(args.point, block)
        # If the fault did not fire (unexpected), record that and exit cleanly.
        _write_marker(marker_path, {"pid": os.getpid(), "mode": "prefix-kill-no-fault"})
        return 0

    # erase mode: drive a cycling workload until the first compaction erase
    # is faulted with the requested prefix.
    print(f"[worker] prefix-kill erase prefix={args.prefix} calls={args.calls}", flush=True)
    for i in range(args.calls):
        point = i % recorder.POINT_COUNT
        rec.replace(point, pattern_block(args.seed + i, point))
    _write_marker(marker_path, {"pid": os.getpid(), "mode": "prefix-kill-no-erase-fault"})
    return 0


def run_loop(args) -> int:
    journal_path = Path(args.journal)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    dev = FileDevice(args.dir, chunk_size=args.chunk_size, fsync=False)
    rec = recorder.open(dev)
    with open(journal_path, "a", encoding="utf-8") as journal:
        for i in range(args.calls):
            point = i % recorder.POINT_COUNT
            cid = args.base_cid + i
            block = tagged_block(cid, point, seed=args.seed)
            rec.replace(point, block)  # success == durable confirmation
            journal.write(json.dumps({
                "cid": cid,
                "point": point,
                "block_hex": block.hex(),
            }) + "\n")
            journal.flush()
    print(f"[worker] loop done calls={args.calls}", flush=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="recorder force-stop test worker")
    parser.add_argument("--mode", choices=["prefix-kill", "loop"], required=True)
    parser.add_argument("--dir", required=True, help="device directory (segment files)")
    parser.add_argument("--chunk-size", type=int, default=64)

    # prefix-kill options
    parser.add_argument("--op", choices=["program", "erase"], default="program")
    parser.add_argument("--point", type=int, default=0)
    parser.add_argument("--prefix", type=int, default=0)
    parser.add_argument("--cid", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--marker", default=None)
    parser.add_argument("--calls", type=int, default=20)

    # loop options
    parser.add_argument("--journal", default=None)
    parser.add_argument("--base-cid", type=int, default=10000)

    args = parser.parse_args(argv)
    if args.mode == "prefix-kill":
        return run_prefix_kill(args)
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
