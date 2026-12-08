#!/usr/bin/env python3
"""Single verification entry point for the recorder project.

Runs the full stdlib ``unittest`` suite in ``tests/test_recorder.py``,
including real thread-concurrency checks and real subprocess SIGKILL
force-stop recovery tests.  Exits non-zero if any check fails.

Registered as the ``verify`` command in ``.pointwise-runtime.json``.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName("tests.test_recorder")
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(suite)

    print("\n" + "=" * 72)
    if result.wasSuccessful():
        print(f"VERIFY OK: {result.testsRun} checks passed")
        return 0
    print(
        f"VERIFY FAILED: {result.testsRun} checks run, "
        f"{len(result.failures)} failures, {len(result.errors)} errors"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
