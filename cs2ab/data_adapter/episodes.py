"""Episode tables: one episode = (match, round, observing team).

The observing team supplies five candidate cameras; the opposing team supplies
the target state. Camera slots are a seeded random permutation of the five
teammates, fixed per episode and identical for every policy.

Everything written here is PRIVATE (evaluator / environment only) except what
the replay environment chooses to return for a paid query.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cs2ab.data_adapter import hub
from cs2ab.data_adapter.derive import CT_TEAM, T_TEAM, VIS_VISIBLE
from cs2ab.data_adapter.frames import GRID_HZ
from cs2ab.data_adapter.regions import K_REGIONS, RegionMap, fit_regions, region_path
from cs2ab.paths import DERIVED

SPLIT_CODE = {"train": 0, "val": 1, "test": 2}
SLOT_SEED = 20261202
FORECAST_STEPS = GRID_HZ  # one second ahead
EPISODES_VERSION = 2


def map_matches(map_name: str) -> pd.DataFrame:
    release = pd.read_parquet(hub.fetch(f"releases/{hub.RELEASE}/matches.parquet"))
    matches = pd.read_parquet(hub.fetch("metadata/matches.parquet"))
    table = matches.merge(release[["match_id", "split"]], on="match_id")
    return table[table["map"] == map_name].sort_values("match_id").reset_index(drop=True)


def load_derived(map_name: str, match_id: str) -> dict:
    with np.load(DERIVED / map_name / f"{match_id}.npz") as data:
        return {name: data[name] for name in data.files}


def fit_map_regions(map_name: str, force: bool = False) -> RegionMap:
    """Fit regions from living-player positions in TRAINING matches only, during live play."""
    path = region_path(map_name)
    if path.exists() and not force:
        return RegionMap.load(map_name)
    places = json.loads((DERIVED / map_name / "places.json").read_text())
    names = {index: name for name, index in places.items()}
    positions, place_ids, used = [], [], []
    for row in map_matches(map_name).itertuples():
        if row.split != "train":
            continue
        d = load_derived(map_name, row.match_id)
        live = np.zeros(len(d["alive"]), dtype=bool)
        for r in range(len(d["steps"])):
            live[d["offsets"][r]: d["offsets"][r] + d["live_steps"][r]] = True
        mask = d["alive"] & live[:, None]
        positions.append(d["pos"][mask])
        place_ids.append(d["place"][mask])
        used.append(row.match_id)
    regions = fit_regions(np.concatenate(positions), np.concatenate(place_ids), names)
    regions["map"] = map_name
    regions["fit_matches"] = used
    regions["fit_split"] = "train"
    path.write_text(json.dumps(regions, indent=1))
    return RegionMap(regions)


def _slot_permutation(match_id: str, round_idx: int, side: int, seed: int = SLOT_SEED) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{match_id}:{round_idx}:{side}:{seed}".encode()))


def build_episodes(map_name: str, force: bool = False) -> Path:
    path = DERIVED / map_name / f"episodes_v{EPISODES_VERSION}.npz"
    if path.exists() and not force:
        return path
    regions = fit_map_regions(map_name)
    k = regions.k
    matches = map_matches(map_name)
    ep = {name: [] for name in ("match", "round_idx", "side", "len", "live", "split", "f0", "cams", "enemies")}
    st = {name: [] for name in ("avail", "cam_alive", "Y", "enemy_region", "enemy_alive", "cam_region", "cam_pos", "cam_yaw",
                                "cam_pitch", "vis", "vis_run", "bbox_area", "hidden_s", "team_fire", "enemy_fire", "enemy_speed",
                                "cam_flash", "cam_health", "enemy_pos")}
    for match_number, row in enumerate(matches.itertuples()):
        d = load_derived(map_name, row.match_id)
        region_all = regions.assign(d["pos"], d["place"])  # (N, 10)
        visible_all = (d["vis"] & VIS_VISIBLE) > 0          # (N, 10, 10)
        area_all = (d["bbox"][..., 2] - d["bbox"][..., 0]).astype(np.int32) * (d["bbox"][..., 3] - d["bbox"][..., 1]).astype(np.int32)
        for r in range(len(d["steps"])):
            lo, hi = int(d["offsets"][r]), int(d["offsets"][r + 1])
            steps = hi - lo
            team = d["team"][r]
            clip_steps = d["clip_steps"][r]
            for side in (T_TEAM, CT_TEAM):
                rng = _slot_permutation(row.match_id, int(d["round_idx"][r]), side)
                cams = rng.permutation(np.flatnonzero(team == side))
                enemies = rng.permutation(np.flatnonzero(team != side))
                if len(cams) != 5 or len(enemies) != 5:
                    raise ValueError("expected five players per side")
                avail = np.arange(steps)[:, None] < clip_steps[cams][None, :]
                enemy_alive = d["alive"][lo:hi][:, enemies]
                enemy_region = np.where(enemy_alive, region_all[lo:hi][:, enemies], -1).astype(np.int8)
                Y = np.zeros((steps, k), dtype=bool)
                rows, cols = np.nonzero(enemy_alive)
                Y[rows, enemy_region[rows, cols]] = True
                vis = d["vis"][lo:hi][:, cams][:, :, enemies]
                seen = visible_all[lo:hi][:, cams][:, :, enemies]            # (T, 5 cams, 5 enemies)
                # All-team reference: seconds since each enemy was last visible to ANY team camera.
                team_seen = seen.any(axis=1)
                hidden = np.full((steps, 5), np.inf, dtype=np.float32)
                last = np.full(5, -1, dtype=np.int64)
                for t in range(steps):
                    last = np.where(team_seen[t], t, last)
                    hidden[t] = np.where(last >= 0, (t - last) / GRID_HZ, np.inf)
                ep["match"].append(match_number); ep["round_idx"].append(int(d["round_idx"][r])); ep["side"].append(side)
                ep["len"].append(steps); ep["live"].append(int(d["live_steps"][r])); ep["split"].append(SPLIT_CODE[row.split])
                ep["f0"].append(int(d["frame0_tick"][r])); ep["cams"].append(cams); ep["enemies"].append(enemies)
                st["avail"].append(avail); st["cam_alive"].append(d["alive"][lo:hi][:, cams]); st["Y"].append(Y)
                st["enemy_region"].append(enemy_region); st["enemy_alive"].append(enemy_alive)
                st["cam_region"].append(region_all[lo:hi][:, cams].astype(np.int8))
                st["cam_pos"].append(d["pos"][lo:hi][:, cams]); st["cam_yaw"].append(d["yaw"][lo:hi][:, cams])
                st["cam_pitch"].append(d["pitch"][lo:hi][:, cams]); st["vis"].append(vis)
                st["vis_run"].append(d["vis_run"][lo:hi][:, cams][:, :, enemies])
                st["bbox_area"].append(area_all[lo:hi][:, cams][:, :, enemies])
                st["hidden_s"].append(hidden)
                st["team_fire"].append(d["fire"][lo:hi][:, cams].any(1)); st["enemy_fire"].append(d["fire"][lo:hi][:, enemies].any(1))
                st["enemy_speed"].append(np.linalg.norm(d["vel"][lo:hi][:, enemies, :2], axis=-1).astype(np.float32))
                st["cam_flash"].append(d["flash"][lo:hi][:, cams]); st["cam_health"].append(d["health"][lo:hi][:, cams])
                st["enemy_pos"].append(d["pos"][lo:hi][:, enemies])
    out = {f"ep_{name}": np.asarray(values) for name, values in ep.items()}
    out.update({name: np.concatenate(values) for name, values in st.items()})
    out["ep_offset"] = np.concatenate([[0], np.cumsum(out["ep_len"])]).astype(np.int64)
    out["match_ids"] = np.asarray(list(matches.match_id))
    out["match_split"] = np.asarray([SPLIT_CODE[s] for s in matches.split])
    out["k"] = np.int64(k)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(path)
    return path


@dataclass
class EpisodeTable:
    """Read-only view of a map's episode arrays (private recordings)."""

    map_name: str
    data: dict

    @classmethod
    def load(cls, map_name: str) -> "EpisodeTable":
        with np.load(build_episodes(map_name), allow_pickle=False) as data:
            return cls(map_name, {name: data[name] for name in data.files})

    def __getattr__(self, name: str):
        try:
            return self.data[name]
        except KeyError as error:
            raise AttributeError(name) from error

    @property
    def num_episodes(self) -> int:
        return len(self.data["ep_len"])

    def episodes_of(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.data["ep_split"] == SPLIT_CODE[split])

    def span(self, episode: int) -> tuple[int, int]:
        return int(self.data["ep_offset"][episode]), int(self.data["ep_offset"][episode + 1])


if __name__ == "__main__":
    import sys

    name = sys.argv[1]
    table = EpisodeTable.load(name) if "--force" not in sys.argv else EpisodeTable(name, dict(np.load(build_episodes(name, force=True))))
    print(name, "episodes", table.num_episodes, "steps", len(table.Y), "K", int(table.k))
    for split in ("train", "val", "test"):
        idx = table.episodes_of(split)
        print(split, len(idx), "episodes,", int(table.ep_len[idx].sum()), "steps,", int(table.ep_live[idx].sum()), "live steps")
    print("mean occupied regions per live step:", float(table.Y.sum(1).mean()))
