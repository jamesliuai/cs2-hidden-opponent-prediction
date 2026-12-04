"""Run registry: every evaluation is stored with its per-episode sufficient statistics and logged.

``RUNS/<experiment>/<name>.npz``  per-episode score sums (enough for any paired match bootstrap)
``reports/ledger.jsonl``          one line per run or event (including failures), append-only
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from cs2ab.evaluation.metrics import ScoreSums, aggregate
from cs2ab.paths import REPO_ROOT, REPORTS, RUNS, ensure

LEDGER = REPORTS / "ledger.jsonl"
PRESENTATION: tuple = ()                           # package files that only draw and cannot change a stored number (none at present)
_CODE = None


def source_hashes() -> dict:
    """SHA-256 of every source file of the package and of the scripts, as they are on disk now."""
    files = sorted((REPO_ROOT / "cs2ab").rglob("*.py")) + sorted((REPO_ROOT / "scripts").glob("*.py"))
    return {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def code_identity() -> str:
    """Short identity of the PACKAGE sources (``cs2ab/``) read when this process first asked for it.

    Stored with every registry row and ledger line, so results computed by different code states can be told apart.
    """
    global _CODE
    if _CODE is None:
        _CODE = identity_of(source_hashes())
    return _CODE


def identity_of(hashes: dict) -> str:
    """Identity of a set of source hashes (package files that can change a stored number)."""
    digest = hashlib.sha256()
    for name in sorted(hashes):
        if name.startswith("cs2ab/") and name not in PRESENTATION:
            digest.update(f"{name}:{hashes[name]}\n".encode())
    return digest.hexdigest()[:16]


def log_event(kind: str, **fields) -> None:
    """Append one line to the ledger. Several runners write concurrently, so the append is serialised by a lock file."""
    ensure(LEDGER.parent)
    row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, "code": code_identity(), **fields}
    line = json.dumps(row, default=float) + "\n"
    lock = LEDGER.with_suffix(".lock")
    for _ in range(200):
        try:
            handle = lock.open("x")
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 30:      # a crashed writer left the lock behind
                    lock.unlink()
            except OSError:
                pass
            time.sleep(0.02)
    else:
        handle = None
    try:
        with LEDGER.open("a", encoding="utf-8") as out:
            out.write(line)
    finally:
        if handle is not None:
            handle.close()
            try:
                lock.unlink()
            except OSError:
                pass


def save_result(experiment: str, name: str, result, meta: dict | None = None, calibrator=None) -> dict:
    """Persist a RolloutResult; returns the summary row that is also appended to the ledger."""
    out_dir = ensure(RUNS / experiment)
    arrays = {f"s_{k}": v for k, v in result.sums.to_dict().items()}
    arrays.update({f"r_{k}": v for k, v in result.sums_raw.to_dict().items()})
    summary = {"experiment": experiment, "name": name, "code": code_identity(), "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               **(meta or {}), **aggregate(result.sums),
               **{f"raw_{k}": v for k, v in aggregate(result.sums_raw).items() if k in ("brier_now", "logloss_now", "brier_fut", "logloss_fut")},
               **{f"cost_{k}": v for k, v in result.cost.items()}}
    if calibrator is not None:
        summary["calibrator"] = calibrator.to_dict()
    np.savez_compressed(out_dir / f"{name}.npz", meta=json.dumps(summary, default=float), **arrays)
    log_event("evaluation", **{k: v for k, v in summary.items() if not k.endswith("_cells")})
    return summary


def load_result(experiment: str, name: str) -> tuple[ScoreSums, ScoreSums, dict]:
    """Returns ``(calibrated sums, raw sums, summary)``."""
    path = Path(RUNS / experiment / f"{name}.npz")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))

        def unpack(prefix: str) -> ScoreSums:
            fields = {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}
            extra = {k[2:]: fields.pop(k) for k in list(fields) if k.startswith("x_")}
            return ScoreSums(extra=extra, **fields)

        return unpack("s_"), unpack("r_"), meta


def list_results(experiment: str) -> list[str]:
    return sorted(p.stem for p in (RUNS / experiment).glob("*.npz"))
