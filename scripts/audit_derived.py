"""Descriptive statistics of the derived episode tables, per map and split.

Answers the questions the experiment design depends on: how many frames exist, how often a teammate
camera shows an opponent at all, how occupied cells split into the fixed-reference strata, and how
many frames are the post-death camera of a dead player. Output: ``reports/audit/derived_stats.json``.
"""

from __future__ import annotations

import json

import numpy as np

from cs2ab.data_adapter.derive import VIS_VISIBLE
from cs2ab.data_adapter.episodes import EpisodeTable
from cs2ab.evaluation.metrics import reference_strata
from cs2ab.paths import DERIVED, REPORTS, ensure

STRATA = ("visible_now", "hidden_0_2s", "hidden_2_8s", "hidden_8s_plus", "never_seen")


def live_rows(table: EpisodeTable, episodes) -> np.ndarray:
    rows = np.zeros(len(table.avail), dtype=bool)
    for e in episodes:
        lo = int(table.ep_offset[e])
        rows[lo: lo + int(table.ep_live[e])] = True
    return rows


def map_stats(name: str) -> dict:
    table = EpisodeTable.load(name)
    k = int(table.k)
    out = {"regions": k, "matches": int(len(table.match_ids)), "episodes": int(table.num_episodes), "splits": {}}
    shows = ((table.vis & VIS_VISIBLE) > 0) & table.enemy_alive[:, None, :]            # [N, 5 cams, 5 opponents]
    cam_shows = shows.any(-1)                                                            # camera shows >= 1 living opponent
    post = table.avail & ~table.cam_alive
    runs = []
    for e in range(table.num_episodes):
        lo, n = table.span(e)[0], int(table.ep_len[e])
        runs += [int(c) for c in post[lo: lo + n].sum(0) if c > 0]
    out["post_death_frames"] = {"frames": int(post.sum()), "share_of_available": float(post.sum() / table.avail.sum()),
                                "steps_per_case_median": float(np.median(runs)) if runs else 0.0, "steps_per_case_max": int(max(runs)) if runs else 0,
                                "alive_camera_without_frame": int((~table.avail & table.cam_alive).sum())}
    for split in ("train", "val", "test"):
        episodes = table.episodes_of(split)
        rows = live_rows(table, episodes)
        avail = table.avail[rows]
        alive = table.cam_alive[rows]
        cs = cam_shows[rows]
        block = {
            "matches": int(len(np.unique(table.ep_match[episodes]))), "rounds": int(len(episodes) // 2), "episodes": int(len(episodes)),
            "steps": int(table.ep_len[episodes].sum()), "live_steps": int(rows.sum()), "available_frames_live": int(avail.sum()),
            "mean_alive_cameras": float(alive.sum(1).mean()), "mean_alive_opponents": float(table.enemy_alive[rows].sum(1).mean()),
            "occupied_cell_rate": float(table.Y[rows].mean()), "occupied_regions_per_step": float(table.Y[rows].sum(1).mean()),
            "frame_shows_opponent": float((cs & avail & alive).sum() / max((avail & alive).sum(), 1)),
            "step_any_camera_shows_opponent": float(cs.any(1).mean()),
            "cameras_showing_given_any": float(cs.sum(1)[cs.any(1)].mean()) if cs.any() else 0.0,
            "opponent_steps_visible_to_team": float((shows[rows].any(1)).sum() / max(table.enemy_alive[rows].sum(), 1)),
        }
        cells = {s: 0.0 for s in STRATA}
        occupied = 0.0
        for lo in range(0, len(episodes), 64):
            chunk = episodes[lo: lo + 64]
            masks = reference_strata(table, chunk)
            live = (np.arange(masks["occupied"].shape[1])[None, :] < table.ep_live[chunk][:, None])[..., None]
            occupied += float((masks["occupied"].numpy() & live).sum())
            for s in STRATA:
                cells[s] += float((masks[s].numpy() & live).sum())
        block["occupied_cells"] = occupied
        block["strata_share_of_occupied"] = {s: cells[s] / max(occupied, 1.0) for s in STRATA}
        out["splits"][split] = block
    return out


def main() -> None:
    maps = sorted(p.name for p in DERIVED.glob("de_*") if (p / "episodes_v2.npz").exists())
    stats = {}
    for name in maps:
        stats[name] = map_stats(name)
        test = stats[name]["splits"]["test"]
        print(f"{name:12s} K {stats[name]['regions']} episodes {stats[name]['episodes']:5d} | test: frame shows opponent {test['frame_shows_opponent']:.3f} "
              f"any camera {test['step_any_camera_shows_opponent']:.3f} | strata {', '.join(f'{s} {v:.3f}' for s, v in test['strata_share_of_occupied'].items())} "
              f"| post-death {stats[name]['post_death_frames']['share_of_available']:.4f}", flush=True)
    path = ensure(REPORTS / "audit") / "derived_stats.json"
    path.write_text(json.dumps(stats, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
