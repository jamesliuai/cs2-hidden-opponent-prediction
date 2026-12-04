"""Render the fixed region mapping of a map for visual inspection (plan: inspect clusters for poor geometry)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cs2ab.data_adapter.episodes import EpisodeTable, load_derived, map_matches
from cs2ab.data_adapter.regions import RegionMap, region_path
from cs2ab.paths import FIGURES, ensure


def main(map_name: str) -> None:
    regions = json.loads(region_path(map_name).read_text())
    region_map = RegionMap(regions)
    rng = np.random.default_rng(0)
    points, ids = [], []
    for row in map_matches(map_name).itertuples():
        if row.split != "train":
            continue
        d = load_derived(map_name, row.match_id)
        mask = d["alive"]
        pos, place = d["pos"][mask], d["place"][mask]
        keep = rng.choice(len(pos), min(len(pos), 6000), replace=False)
        points.append(pos[keep]); ids.append(region_map.assign(pos[keep], place[keep]))
    points, ids = np.concatenate(points), np.concatenate(ids)
    centers = np.asarray(regions["centers"])

    fig, axes = plt.subplots(1, 2, figsize=(22, 11), dpi=110)
    cmap = plt.get_cmap("tab20")
    colors = np.array([cmap((i * 7) % 20) for i in range(region_map.k)])
    ax = axes[0]
    ax.scatter(points[:, 0], points[:, 1], c=colors[ids], s=1.2, linewidths=0, alpha=0.6)
    for i, (x, y, _) in enumerate(centers):
        ax.text(x, y, str(i), fontsize=8, ha="center", va="center", weight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=colors[i], lw=1.2, alpha=0.9))
    ax.set_aspect("equal"); ax.set_title(f"{map_name}: {region_map.k} regions (training-only place-constrained clusters), top view")
    ax.set_xlabel("x (game units)"); ax.set_ylabel("y (game units)")
    ax = axes[1]
    ax.scatter(points[:, 0], points[:, 2], c=colors[ids], s=1.2, linewidths=0, alpha=0.6)
    for i, (x, _, z) in enumerate(centers):
        ax.text(x, z, str(i), fontsize=6, ha="center", va="center")
    ax.set_title("side view (x, z): vertical separation"); ax.set_xlabel("x"); ax.set_ylabel("z")
    ensure(FIGURES)
    fig.tight_layout(); fig.savefig(FIGURES / f"regions_{map_name}.png"); plt.close(fig)

    table = EpisodeTable.load(map_name)
    train = np.concatenate([np.arange(*table.span(e)) for e in table.episodes_of("train")])
    rate = table.Y[train].mean(0)
    print("region  label                 train_pts  spread_rms  occupancy_rate")
    for i in range(region_map.k):
        print(f"{i:3d}  {regions['label'][i]:22s} {regions['train_points'][i]:8d}  {regions['spread_rms'][i]:8.0f}  {rate[i]:.4f}")
    print("occupancy rate min/median/max:", rate.min(), np.median(rate), rate.max())
    print("spread rms min/median/max:", min(regions["spread_rms"]), float(np.median(regions["spread_rms"])), max(regions["spread_rms"]))


if __name__ == "__main__":
    main(sys.argv[1])
