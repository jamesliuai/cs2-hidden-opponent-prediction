"""Derive step tables, fit training-only regions and build the episode table for one or more maps."""

from __future__ import annotations

import argparse
import time

from cs2ab.data_adapter.derive import derive_map
from cs2ab.data_adapter.episodes import EpisodeTable, build_episodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="+", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for name in args.maps:
        started = time.time()
        derive_map(name, force=args.force)
        build_episodes(name, force=args.force)
        table = EpisodeTable.load(name)
        counts = {split: len(table.episodes_of(split)) for split in ("train", "val", "test")}
        print(f"{name}: {table.num_episodes} episodes {counts}, {len(table.Y)} steps, "
              f"mean occupied {float(table.Y.sum(1).mean()):.3f}, {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
