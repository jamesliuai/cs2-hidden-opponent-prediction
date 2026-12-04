"""Run the test suite and record the outcome next to the results the report reads.

python scripts/run_tests.py            # writes reports/results/test_suite.json

The record holds the counts, the reason of every skipped test, the code identity the suite ran against and the
names of the test modules, so the report's statement about the checks is tied to one run of one version of the code.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs2ab.evaluation.registry import identity_of, source_hashes      # noqa: E402
from cs2ab.paths import RESULTS, ensure                               # noqa: E402


class Recorder:
    def __init__(self) -> None:
        self.outcomes: dict[str, str] = {}
        self.skips: dict[str, str] = {}

    def pytest_runtest_logreport(self, report) -> None:
        if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
            self.outcomes[report.nodeid] = report.outcome
            if report.outcome == "skipped":
                reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
                self.skips[report.nodeid] = reason.removeprefix("Skipped: ")


def main() -> None:
    recorder = Recorder()
    started = time.time()
    code = pytest.main([str(ROOT / "tests"), "-q", "-p", "no:cacheprovider"], plugins=[recorder])
    counts = {name: sum(1 for v in recorder.outcomes.values() if v == name) for name in ("passed", "failed", "skipped")}
    modules = sorted({node.split("::")[0].replace("\\", "/").split("tests/")[-1] for node in recorder.outcomes})
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "exit_code": int(code), **counts, "seconds": round(time.time() - started, 1),
           "code_identity": identity_of(source_hashes()), "modules": modules,
           "per_module": {m: {name: sum(1 for node, v in recorder.outcomes.items() if v == name and m in node.replace("\\", "/")) for name in ("passed", "failed", "skipped")}
                          for m in modules},
           "skipped_tests": recorder.skips}
    path = ensure(RESULTS) / "test_suite.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped in {out['seconds']} s -> {path}")
    raise SystemExit(int(code))


if __name__ == "__main__":
    main()
