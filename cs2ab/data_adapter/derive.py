"""Join pinned label tables onto the 4 Hz decision grid of each round.

Output: one ``.npz`` per match under ``DERIVED/<map>/<match_id>.npz`` holding
private world state (positions, liveness, visibility) for every decision step.
These arrays are *private recordings*: only the replay environment and the
evaluator read them. Nothing here is a model input in the strict visual track.

Grid: step ``t`` of round ``r`` is demo tick ``frame0_tick[r] + 16 * t`` and
video frame ``8 * t`` of every POV clip of that round (all ten clips of a round
share ``frame0_tick``; checked below).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from cs2ab.data_adapter import hub
from cs2ab.data_adapter.frames import GRID_STRIDE_FRAMES, GRID_STRIDE_TICKS, grid_steps
from cs2ab.paths import DERIVED, ensure

VIS_IN_FRAME, VIS_LOS, VIS_SMOKE, VIS_VISIBLE = 1, 2, 4, 8
T_TEAM, CT_TEAM = 2, 3
SCHEMA_VERSION = 3


def _flatten_visibility(path: Path, round_ids: list[int]):
    """Return flat per-(frame, pov, target) arrays for the requested rounds at full 32 Hz."""
    table = pq.read_table(path, filters=[("round_idx", "in", round_ids)])
    players = table["players"].combine_chunks()
    parent = pc.list_parent_indices(players).to_numpy()
    flat = pc.list_flatten(players)
    target = flat.field("player_id").to_numpy(zero_copy_only=False).astype(np.int16)
    los = flat.field("line_of_sight").to_numpy(zero_copy_only=False).astype(bool)
    smoke = flat.field("smoke_possible").to_numpy(zero_copy_only=False).astype(bool)
    visible = flat.field("visible").to_numpy(zero_copy_only=False).astype(bool)
    bbox = flat.field("bbox").flatten().to_numpy(zero_copy_only=False).reshape(-1, 4).astype(np.int16)
    frame = {
        "round_idx": table["round_idx"].to_numpy().astype(np.int32),
        "pov_idx": table["pov_idx"].to_numpy().astype(np.int16),
        "frame_idx": table["frame_idx"].to_numpy().astype(np.int64),
        "tick": table["tick"].to_numpy().astype(np.int64),
        "camera_known": table["camera_known"].to_numpy(zero_copy_only=False).astype(bool),
    }
    return frame, parent, target, los, smoke, visible, bbox


def derive_match(map_name: str, match_id: str, places: dict[str, int], clips: pd.DataFrame) -> dict:
    """Build the per-step private state arrays for one match."""
    clips = clips[clips.match_id == match_id].sort_values(["round_idx", "pov_idx"])
    round_ids = sorted(int(r) for r in clips.round_idx.unique())
    states = pd.read_parquet(
        hub.fetch(hub.label_path(map_name, match_id, "states")),
        columns=["tick", "player_id", "round_idx", "pitch", "yaw", "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z",
                 "last_place_name", "duck_amount", "active_weapon_id", "is_scoped", "player_alive", "health", "has_bomb",
                 "flash_duration", "team_num"],
    )
    events = pd.read_parquet(hub.fetch(hub.label_path(map_name, match_id, "events")))

    # Some matches list an extra identity (spectator / disconnected connection) that is never alive
    # and never on team 2 or 3. It has no POV clip; keep the ten recorded players only.
    extra = states[states.player_id >= 10]
    if len(extra) and (extra.player_alive.fillna(False).any() or extra.team_num.isin([T_TEAM, CT_TEAM]).any()):
        raise ValueError(f"{match_id}: an unrecorded identity is alive or on a playing team")
    states = states[states.player_id < 10]

    meta = {k: [] for k in ("round_idx", "frame0_tick", "steps", "live_steps", "round_end_tick", "official_end_tick",
                            "bomb_plant_tick", "winner_team")}
    team_rows, clip_step_rows = [], []
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in (
        "pos", "vel", "yaw", "pitch", "alive", "health", "place", "flash", "weapon", "scoped", "has_bomb", "duck", "fire",
        "vis", "bbox", "vis_run")}

    vis_frame, parent, v_target, v_los, v_smoke, v_visible, v_bbox = _flatten_visibility(
        hub.fetch(hub.label_path(map_name, match_id, "visibility")), round_ids)

    state_index = states.set_index(["round_idx"]).sort_index()
    for rid in round_ids:
        rc = clips[clips.round_idx == rid]
        if len(rc) != 10 or rc.frame0_tick.nunique() != 1 or sorted(rc.pov_idx) != list(range(10)):
            raise ValueError(f"{match_id} round {rid}: expected ten POVs sharing frame0_tick")
        if not (rc.player_id.to_numpy() == rc.pov_idx.to_numpy()).all():
            raise ValueError(f"{match_id} round {rid}: player_id differs from pov_idx")
        f0 = int(rc.frame0_tick.iloc[0])
        clip_steps = np.array([grid_steps(int(n)) for n in rc.num_frames], dtype=np.int32)
        steps = int(clip_steps.max())
        ticks = f0 + GRID_STRIDE_TICKS * np.arange(steps, dtype=np.int64)

        rs = state_index.loc[rid]
        rs = rs[rs.tick.isin(ticks)].sort_values(["tick", "player_id"])
        if len(rs) != steps * 10:
            raise ValueError(f"{match_id} round {rid}: missing state rows on the grid ({len(rs)} != {steps * 10})")

        def grid(col, dtype):
            return rs[col].to_numpy(dtype=dtype, na_value=0 if np.issubdtype(dtype, np.integer) else np.nan).reshape(steps, 10)

        team = grid("team_num", np.uint8)
        if not (team == team[0]).all():
            raise ValueError(f"{match_id} round {rid}: team changed within a round")
        sides = np.where(rc.team_side.to_numpy() == "T", T_TEAM, CT_TEAM)
        if not (team[0] == sides).all():
            raise ValueError(f"{match_id} round {rid}: state team_num disagrees with clip team_side")

        pos = np.stack([grid("pos_x", np.float32), grid("pos_y", np.float32), grid("pos_z", np.float32)], -1)
        vel = np.stack([grid("vel_x", np.float32), grid("vel_y", np.float32), grid("vel_z", np.float32)], -1)
        alive = rs["player_alive"].to_numpy(dtype=bool, na_value=False).reshape(steps, 10)
        place = rs["last_place_name"].fillna("").map(lambda name: places.setdefault(name, len(places))).to_numpy(np.uint8).reshape(steps, 10)

        # A clip keeps 1.5 s of footage after death; a living player's clip must cover the step.
        avail = np.arange(steps)[:, None] < clip_steps[None, :]
        if (alive & ~avail).any():
            raise ValueError(f"{match_id} round {rid}: a living player has no recorded frame")

        ev = events[events.round_idx == rid]
        ends = ev[ev.event == "round_end"].tick
        officials = ev[ev.event == "round_officially_ended"].tick
        plants = ev[ev.event == "bomb_planted"].tick
        round_end = int(ends.max()) if len(ends) else int(ticks[-1])
        winner = ev[ev.event == "round_end"].winner.dropna()
        winner_team = {"T": T_TEAM, "CT": CT_TEAM}.get(str(winner.iloc[-1]) if len(winner) else "", 0)

        fire = np.zeros((steps, 10), dtype=bool)
        shots = ev[(ev.event == "weapon_fire") & ev.player_id.notna()]
        if len(shots):
            # A shot at tick s is attributed to the first grid step at or after s (causal).
            step_of = np.ceil((shots.tick.to_numpy(np.int64) - f0) / GRID_STRIDE_TICKS).astype(np.int64)
            ok = (step_of >= 0) & (step_of < steps)
            fire[step_of[ok], shots.player_id.to_numpy(np.int64)[ok]] = True

        # Visibility at full 32 Hz for this round, then sampled on the grid.
        max_frames = int(rc.num_frames.max())
        frame_sel = np.flatnonzero(vis_frame["round_idx"] == rid)
        expect = int(rc.num_frames.sum())
        if len(frame_sel) != expect:
            raise ValueError(f"{match_id} round {rid}: visibility rows {len(frame_sel)} != frames {expect}")
        if not (vis_frame["tick"][frame_sel] == f0 + 2 * vis_frame["frame_idx"][frame_sel]).all():
            raise ValueError(f"{match_id} round {rid}: visibility tick is not frame0_tick + 2 * frame_idx")
        row_to_local = -np.ones(len(vis_frame["round_idx"]), dtype=np.int64)
        row_to_local[frame_sel] = np.arange(len(frame_sel))
        child = np.flatnonzero(row_to_local[parent] >= 0)
        c_frame = vis_frame["frame_idx"][parent[child]]
        c_pov = vis_frame["pov_idx"][parent[child]].astype(np.int64)
        c_target = v_target[child].astype(np.int64)
        full = np.zeros((max_frames, 10, 10), dtype=np.uint8)
        full[c_frame, c_pov, c_target] = (VIS_IN_FRAME | (v_los[child] * VIS_LOS) | (v_smoke[child] * VIS_SMOKE) | (v_visible[child] * VIS_VISIBLE)).astype(np.uint8)
        full_bbox = np.zeros((max_frames, 10, 10, 4), dtype=np.int16)
        full_bbox[c_frame, c_pov, c_target] = v_bbox[child]
        visible_full = (full & VIS_VISIBLE) > 0
        run = np.zeros((max_frames, 10, 10), dtype=np.uint8)
        current = np.zeros((10, 10), dtype=np.int32)
        for frame in range(max_frames):
            current = np.where(visible_full[frame], current + 1, 0)
            run[frame] = np.minimum(current, 255)
        grid_frames = GRID_STRIDE_FRAMES * np.arange(steps)
        valid = grid_frames < max_frames
        vis = np.zeros((steps, 10, 10), dtype=np.uint8)
        bbox = np.zeros((steps, 10, 10, 4), dtype=np.int16)
        vis_run = np.zeros((steps, 10, 10), dtype=np.uint8)
        vis[valid], bbox[valid], vis_run[valid] = full[grid_frames[valid]], full_bbox[grid_frames[valid]], run[grid_frames[valid]]
        if (vis[~avail[:, :, None].repeat(10, 2)] != 0).any():
            raise ValueError(f"{match_id} round {rid}: visibility recorded for a missing frame")

        meta["round_idx"].append(rid); meta["frame0_tick"].append(f0); meta["steps"].append(steps)
        meta["live_steps"].append(int(np.searchsorted(ticks, round_end, side="right")))
        meta["round_end_tick"].append(round_end)
        meta["official_end_tick"].append(int(officials.max()) if len(officials) else -1)
        meta["bomb_plant_tick"].append(int(plants.min()) if len(plants) else -1)
        meta["winner_team"].append(winner_team)
        team_rows.append(team[0]); clip_step_rows.append(clip_steps)
        chunks["pos"].append(pos); chunks["vel"].append(vel)
        chunks["yaw"].append(grid("yaw", np.float32)); chunks["pitch"].append(grid("pitch", np.float32))
        chunks["alive"].append(alive); chunks["health"].append(grid("health", np.uint8)); chunks["place"].append(place)
        chunks["flash"].append(np.nan_to_num(grid("flash_duration", np.float32)))
        chunks["weapon"].append(grid("active_weapon_id", np.uint16))
        chunks["scoped"].append(rs["is_scoped"].to_numpy(dtype=bool, na_value=False).reshape(steps, 10))
        chunks["has_bomb"].append(rs["has_bomb"].to_numpy(dtype=bool, na_value=False).reshape(steps, 10))
        chunks["duck"].append(np.nan_to_num(grid("duck_amount", np.float32)))
        chunks["fire"].append(fire); chunks["vis"].append(vis); chunks["bbox"].append(bbox); chunks["vis_run"].append(vis_run)

    out = {name: np.concatenate(parts) for name, parts in chunks.items()}
    out.update({name: np.asarray(values, dtype=np.int64) for name, values in meta.items()})
    out["team"] = np.stack(team_rows).astype(np.uint8)
    out["clip_steps"] = np.stack(clip_step_rows).astype(np.int32)
    out["offsets"] = np.concatenate([[0], np.cumsum(out["steps"])]).astype(np.int64)
    out["schema_version"] = np.int64(SCHEMA_VERSION)
    return out


def derive_map(map_name: str, match_ids: list[str] | None = None, force: bool = False) -> list[Path]:
    """Derive every (or the selected) match of a map; returns the written paths."""
    release = pd.read_parquet(hub.fetch(f"releases/{hub.RELEASE}/matches.parquet"))
    matches = pd.read_parquet(hub.fetch("metadata/matches.parquet"))
    matches = matches[matches.match_id.isin(release.match_id) & (matches["map"] == map_name)]
    clips = pd.read_parquet(hub.fetch("metadata/clips.parquet"))
    target = DERIVED / map_name
    ensure(target)
    places_path = target / "places.json"
    places: dict[str, int] = json.loads(places_path.read_text()) if places_path.exists() else {"": 0}
    written = []
    for match_id in sorted(matches.match_id if match_ids is None else match_ids):
        path = target / f"{match_id}.npz"
        if path.exists() and not force:
            written.append(path)
            continue
        arrays = derive_match(map_name, match_id, places, clips)
        tmp = target / f"{match_id}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
        places_path.write_text(json.dumps(places, indent=1))
        written.append(path)
        print(f"derived {map_name}/{match_id}: {len(arrays['steps'])} rounds, {int(arrays['offsets'][-1])} steps", flush=True)
    return written


if __name__ == "__main__":
    import sys

    derive_map(sys.argv[1], sys.argv[2:] or None)
