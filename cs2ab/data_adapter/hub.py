"""Pinned access to the CounterStrike-Dataset hub repository.

Every download goes through :func:`fetch`, which always resolves the recorded
dataset revision (never ``main``) and appends a size/hash record to a
provenance ledger. The upstream loader resolves the latest revision internally;
this adapter deliberately does not.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from cs2ab.paths import CONFIGS, HUB_DIR, ensure

REPO_ID = "ArnieRamesh/CounterStrike-Dataset"
# Pinned identifiers from the research plan (section 2, "Pinned provenance").
DATASET_REVISION = "4a431fb0123d1c8deb11059cca56d5cdc326232f"
CODE_REVISION = "0d9daef9280989f889a8ed7982d7e3f48d1bff4e"
PAPER_SHA256 = "6a7d512320e3da6adb5069a3d1b185b19336fe08c10e6db964de2011778e2fcc"
RELEASE = "1k"

LEDGER = CONFIGS / "provenance" / "hub_files.jsonl"


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _ledger_entries() -> dict[str, dict]:
    if not LEDGER.exists():
        return {}
    entries = {}
    for line in LEDGER.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            entries[record["path"]] = record
    return entries


def fetch(path: str, *, record: bool = True, local_dir: Path | None = None) -> Path:
    """Download ``path`` at the pinned revision and return its local location."""
    from huggingface_hub import hf_hub_download

    target_dir = HUB_DIR if local_dir is None else Path(local_dir)
    ensure(target_dir)
    local = Path(
        hf_hub_download(
            REPO_ID,
            filename=path,
            repo_type="dataset",
            revision=DATASET_REVISION,
            local_dir=str(target_dir),
        )
    )
    if record:
        known = _ledger_entries()
        size = local.stat().st_size
        if path not in known or known[path]["size"] != size:
            ensure(LEDGER.parent)
            entry = {
                "path": path,
                "size": size,
                "sha256": sha256_file(local),
                "revision": DATASET_REVISION,
                "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            with open(LEDGER, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
    return local


def match_dir(map_name: str, match_id: str) -> str:
    return f"map={map_name}/match={match_id}"


def label_path(map_name: str, match_id: str, table: str) -> str:
    if table == "visibility":
        return f"annotations/{match_dir(map_name, match_id)}/visibility.parquet"
    if table not in ("states", "events", "actions", "cameras"):
        raise ValueError(f"Unsupported label table: {table}")
    return f"labels/{match_dir(map_name, match_id)}/{table}.parquet"


def resolve_url(path: str) -> str:
    return f"https://huggingface.co/datasets/{REPO_ID}/resolve/{DATASET_REVISION}/{path}"
