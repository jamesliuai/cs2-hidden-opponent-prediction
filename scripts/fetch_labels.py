"""Download pinned label tables (states, events, visibility) for the matches of one or more maps.

Usage: python scripts/fetch_labels.py --maps de_dust2 [--tables states events visibility]
Media shards are NOT downloaded here.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from cs2ab.data_adapter import hub


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="+", required=True)
    parser.add_argument("--tables", nargs="+", default=["states", "events", "visibility"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    release = pd.read_parquet(hub.fetch(f"releases/{hub.RELEASE}/matches.parquet"))
    matches = pd.read_parquet(hub.fetch("metadata/matches.parquet"))
    selected = matches[matches.match_id.isin(release.match_id) & matches["map"].isin(args.maps)]
    jobs = [hub.label_path(row.map, row.match_id, table) for row in selected.itertuples() for table in args.tables]
    print(f"{len(selected)} matches, {len(jobs)} files", flush=True)

    # Ledger writes are appended from the main thread only.
    with ThreadPoolExecutor(args.workers) as pool:
        local = list(pool.map(lambda path: hub.fetch(path, record=False), jobs))
    total = 0
    for path in jobs:
        total += hub.fetch(path).stat().st_size
    print(f"done: {len(local)} files, {total / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
