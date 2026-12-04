"""Export the top-view footprint of a map's 64 regions and how often each holds an opponent, for the report's region figure.

python scripts/export_region_map.py --map de_dust2

Training matches only, live steps only. The output is an aggregate: a coarse grid of the cells in which living players
stood, each cell assigned to the region that most of the positions in it belong to, and one occupancy rate per region and
side (the share of live steps at which at least one living opponent of that side's team stands in the region). No
position, frame or label of the dataset is stored. Descriptive; added after the freeze; no hypothesis refers to it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cs2ab.data_adapter.episodes import EpisodeTable  # noqa: E402
from cs2ab.data_adapter.regions import region_path  # noqa: E402
from cs2ab.paths import RESULTS, ensure  # noqa: E402

SIDES = {2: "T", 3: "CT"}                       # the side of the observing team, as coded in the episode table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--cell", type=float, default=50.0, help="grid cell in game units")
    parser.add_argument("--min-count", type=int, default=6, help="positions a cell needs to be drawn (removes stray positions)")
    args = parser.parse_args()

    regions = json.loads(region_path(args.map).read_text())
    table = EpisodeTable.load(args.map)
    k = int(regions["k"])
    train = table.episodes_of("train")
    live = np.concatenate([np.arange(table.span(e)[0], table.span(e)[0] + int(table.ep_live[e])) for e in train])
    side_of_step = np.concatenate([np.full(int(table.ep_live[e]), int(table.ep_side[e])) for e in train])

    alive = table.enemy_alive[live].astype(bool)
    xy = table.enemy_pos[live][alive][:, :2].astype(np.float64)
    region = table.enemy_region[live][alive].astype(np.int64)
    keep = region >= 0
    xy, region = xy[keep], region[keep]
    x0, y0 = np.floor(xy.min(0) / args.cell) * args.cell
    ix = np.floor((xy[:, 0] - x0) / args.cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - y0) / args.cell).astype(np.int64)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    counts = np.zeros((nx * ny, k), dtype=np.int64)
    np.add.at(counts, (ix * ny + iy, region), 1)
    total = counts.sum(1)
    drawn = np.flatnonzero(total >= args.min_count)
    owner = counts[drawn].argmax(1)
    cells = [[] for _ in range(k)]
    for flat, r in zip(drawn.tolist(), owner.tolist()):
        cells[r].append([flat // ny, flat % ny])

    rate, by_side = {}, {}
    for code, name in SIDES.items():
        steps = live[side_of_step == code]
        rate[name] = [float(v) for v in table.Y[steps].mean(0)]
        by_side[name] = {"episodes": int(sum(1 for e in train if int(table.ep_side[e]) == code)), "live_steps": int(len(steps))}
    out = {"map": args.map, "split": "train", "matches": int(len(np.unique(table.ep_match[train]))), "episodes": int(len(train)), "live_steps": int(len(live)),
           "positions": int(len(xy)), "cell": args.cell, "x0": float(x0), "y0": float(y0), "nx": nx, "ny": ny, "min_count": args.min_count,
           "cells_drawn": int(len(drawn)), "positions_in_drawn_cells": float(total[drawn].sum() / max(total.sum(), 1)),
           "rate_definition": "share of live steps at which at least one living opponent stands in the region; key = side of the observing team",
           "rate": rate, "by_side": by_side,
           "regions": [{"id": i, "label": regions["label"][i], "place": regions["place_name"][i], "center": [float(v) for v in regions["centers"][i][:2]],
                        "cells": cells[i]} for i in range(k)]}
    path = ensure(RESULTS) / f"region_map_{args.map}.json"
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    empty = [r["label"] for r in out["regions"] if not r["cells"]]
    print(f"{args.map}: {len(xy):,} positions from {out['episodes']} training episodes, grid {nx} x {ny} of {args.cell:g} units, {len(drawn)} cells drawn "
          f"({100 * out['positions_in_drawn_cells']:.2f} % of positions), regions without a cell: {empty or 'none'}")
    for name in SIDES.values():
        r = np.asarray(rate[name])
        top = np.argsort(-r)[:5]
        print(f"  observing side {name}: occupancy rate min {r.min():.4f} median {np.median(r):.4f} max {r.max():.4f}; highest: "
              + ", ".join(f"{regions['label'][i]} {r[i]:.3f}" for i in top))
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
