"""Pinned data audit (plan days 1-2). Downloads metadata and labels only.

Checks the release-level quantities quoted in the research plan, the schema and
timing invariants the replay environment relies on, and re-runs a
glimpse-then-hidden candidate miner on the plan's reference match.

Writes reports/audit/pinned_audit.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cs2ab.data_adapter import hub
from cs2ab.data_adapter.derive import VIS_VISIBLE, _flatten_visibility
from cs2ab.paths import REPORTS, ensure

AUDIT_MAP, AUDIT_MATCH = "de_dust2", "6aed3f0c2a"


def release_checks() -> dict:
    release = pd.read_parquet(hub.fetch(f"releases/{hub.RELEASE}/matches.parquet"))
    matches = pd.read_parquet(hub.fetch("metadata/matches.parquet"))
    rounds = pd.read_parquet(hub.fetch("metadata/rounds.parquet"))
    clips = pd.read_parquet(hub.fetch("metadata/clips.parquet"))
    shards = pd.read_parquet(hub.fetch("indexes/shards.parquet"))
    splits = {name: pd.read_parquet(hub.fetch(f"releases/{hub.RELEASE}/{name}.parquet")) for name in ("train", "val", "test")}

    in_release = clips[clips.match_id.isin(release.match_id)]
    shards_in = shards[shards.match_id.isin(release.match_id)]
    split_sets = {name: set(table.match_id) for name, table in splits.items()}
    per_round = in_release.groupby(["match_id", "round_idx"])
    by_map = release.merge(matches[["match_id", "map"]], on="match_id").groupby(["map", "split"]).size().unstack(fill_value=0)
    return {
        "matches": int(release.match_id.nunique()),
        "rounds": int(per_round.ngroups),
        "pov_clips": int(len(in_release)),
        "pov_hours": float(in_release.num_frames.sum() / 32 / 3600),
        "maps": sorted(in_release["map"].unique()),
        "split_matches": {name: len(ids) for name, ids in split_sets.items()},
        "split_overlap": int(len(split_sets["train"] & split_sets["val"]) + len(split_sets["train"] & split_sets["test"]) + len(split_sets["val"] & split_sets["test"])),
        "split_matches_by_map": {m: {s: int(v) for s, v in row.items()} for m, row in by_map.iterrows()},
        "base_shards": int(len(shards_in)),
        "base_shard_bytes_tb": float(shards_in.bytes.sum() / 1e12),
        "median_shard_gb": float(shards_in.bytes.median() / 1e9),
        "mask_companion_gb": float(shards_in.masks_bytes.sum() / 1e9),
        "fps_values": sorted(int(v) for v in in_release.fps.unique()),
        "frame_tick_stride_values": sorted(int(v) for v in in_release.frame_tick_stride.unique()),
        "rounds_with_ten_povs": float((per_round.size() == 10).mean()),
        "rounds_with_shared_frame0_tick": float((per_round.frame0_tick.nunique() == 1).mean()),
        "rounds_with_five_per_side": float((per_round.team_side.apply(lambda s: (s == "T").sum()) == 5).mean()),
        "player_id_equals_pov_idx": float((in_release.player_id == in_release.pov_idx).mean()),
        "odd_frame0_tick_fraction": float((in_release.frame0_tick % 2).mean()),
        "hltv_url_non_null": int(matches.hltv_url.notna().sum()),
        "clip_columns": list(clips.columns),
    }


def match_checks(map_name: str, match_id: str) -> dict:
    clips = pd.read_parquet(hub.fetch("metadata/clips.parquet"))
    clips = clips[clips.match_id == match_id]
    states_path = hub.fetch(hub.label_path(map_name, match_id, "states"))
    events_path = hub.fetch(hub.label_path(map_name, match_id, "events"))
    vis_path = hub.fetch(hub.label_path(map_name, match_id, "visibility"))
    states = pd.read_parquet(states_path, columns=["tick", "player_id", "round_idx", "player_alive", "team_num"])
    events = pd.read_parquet(events_path)
    sizes = {name: Path(p).stat().st_size for name, p in (("states", states_path), ("events", events_path), ("visibility", vis_path))}

    # Clip end relative to death (missing-camera rule) and side assignment.
    tails, side_ok = [], []
    for row in clips.itertuples():
        player = states[(states.round_idx == row.round_idx) & (states.player_id == row.player_id)]
        dead = player[player.player_alive == False]  # noqa: E712
        end_tick = row.frame0_tick + 2 * (row.num_frames - 1)
        if len(dead):
            tails.append((end_tick - int(dead.tick.min())) / 64)
        team = int(player[player.tick == row.frame0_tick].team_num.iloc[0])
        side_ok.append((team == 2) == (row.team_side == "T"))

    schema = pq.read_schema(vis_path)
    identity_columns = [c for c in list(states.columns) + list(events.columns) if "steam" in c.lower() or "name" == c.lower()]
    return {
        "label_bytes": sizes,
        "label_megabytes_total": sum(sizes.values()) / 1e6,
        "rounds": int(clips.round_idx.nunique()),
        "state_rows_per_tick": {int(k): int(v) for k, v in states.groupby("tick").size().value_counts().items()},
        "death_tail_seconds_min_max": [float(min(tails)), float(max(tails))] if tails else None,
        "clips_ending_after_death": len(tails),
        "side_assignment_agrees": float(np.mean(side_ok)),
        "visibility_method": schema.metadata.get(b"method", b"").decode(),
        "visibility_map_version": schema.metadata.get(b"map_version", b"").decode(),
        "identity_like_columns": identity_columns,
        "event_counts": {str(k): int(v) for k, v in events.event.value_counts().items()},
    }


def mine_candidates(map_name: str, match_id: str, glimpse_s: float = 0.25, gaps_s=(1.0, 2.0, 4.0)) -> dict:
    """Count glimpse-then-hidden candidates under two explicit definitions.

    team: an enemy is visible to at least one camera of the observing team for a run of
          >= glimpse_s, then alive and visible to none of that team's cameras for >= gap.
    pov:  the same for a single observing camera (hidden from that camera only; the
          camera must still be recording for the whole gap).
    Runs are measured on annotated 32 Hz frames. No RGB or mask verification.
    """
    clips = pd.read_parquet(hub.fetch("metadata/clips.parquet"))
    clips = clips[clips.match_id == match_id]
    round_ids = sorted(int(r) for r in clips.round_idx.unique())
    states = pd.read_parquet(hub.fetch(hub.label_path(map_name, match_id, "states")), columns=["tick", "player_id", "round_idx", "player_alive", "team_num"])
    frame, parent, target, _, _, visible, _ = _flatten_visibility(hub.fetch(hub.label_path(map_name, match_id, "visibility")), round_ids)
    need = int(round(glimpse_s * 32))
    counts = {"team": {g: 0 for g in gaps_s}, "pov": {g: 0 for g in gaps_s}}

    for rid in round_ids:
        rc = clips[clips.round_idx == rid].sort_values("pov_idx")
        f0, frames = int(rc.frame0_tick.iloc[0]), int(rc.num_frames.max())
        num_frames = rc.num_frames.to_numpy()
        rs = states[(states.round_idx == rid) & (states.player_id < 10)]
        ticks = f0 + 2 * np.arange(frames)
        rs = rs[rs.tick.isin(ticks)].sort_values(["tick", "player_id"])
        alive = rs.player_alive.to_numpy(bool).reshape(frames, 10)
        team = rs.team_num.to_numpy(np.int64).reshape(frames, 10)[0]

        vis = np.zeros((frames, 10, 10), dtype=bool)
        rows = np.flatnonzero(frame["round_idx"] == rid)
        local = -np.ones(len(frame["round_idx"]), dtype=np.int64)
        local[rows] = 1
        child = np.flatnonzero(local[parent] > 0)
        vis[frame["frame_idx"][parent[child]], frame["pov_idx"][parent[child]].astype(int), target[child].astype(int)] = visible[child]
        recording = np.arange(frames)[:, None] < num_frames[None, :]

        def count_runs(seen: np.ndarray, valid: np.ndarray, bucket: dict) -> None:
            # seen/valid: (frames,) booleans. valid = target alive and the observer side still recording.
            f = 0
            while f < frames:
                if seen[f]:
                    start = f
                    while f < frames and seen[f]:
                        f += 1
                    if f - start >= need:
                        hidden = 0
                        g = f
                        while g < frames and valid[g] and not seen[g]:
                            hidden += 1
                            g += 1
                        for gap in bucket:
                            if hidden >= int(round(gap * 32)):
                                bucket[gap] += 1
                else:
                    f += 1

        for side in (2, 3):
            cams = np.flatnonzero(team == side)
            enemies = np.flatnonzero(team != side)
            for j in enemies:
                team_seen = vis[:, cams, j].any(axis=1)
                team_valid = alive[:, j] & recording[:, cams].any(axis=1)
                count_runs(team_seen, team_valid, counts["team"])
                for i in cams:
                    count_runs(vis[:, i, j], alive[:, j] & recording[:, i], counts["pov"])
    return {"glimpse_seconds": glimpse_s, "definitions": mine_candidates.__doc__.strip().split("\n\n")[0],
            "team_level": {f"gap_{g:g}s": v for g, v in counts["team"].items()},
            "single_pov": {f"gap_{g:g}s": v for g, v in counts["pov"].items()}}


def main() -> None:
    report = {
        "dataset_repo": hub.REPO_ID,
        "dataset_revision": hub.DATASET_REVISION,
        "code_revision": hub.CODE_REVISION,
        "plan_reference_values": {
            "matches": 318, "rounds": 6508, "pov_clips": 65080, "pov_hours": 1208.91, "split": [233, 43, 42],
            "base_shards": 1419, "base_shard_bytes_tb": 1.905, "median_shard_gb": 1.389, "mask_companion_gb": 205,
            "audit_match_candidates_1s": 71, "audit_match_candidates_4s": 30, "audit_label_megabytes": 31,
        },
        "release": release_checks(),
        "audit_match": {"map": AUDIT_MAP, "match_id": AUDIT_MATCH, **match_checks(AUDIT_MAP, AUDIT_MATCH)},
        "candidate_mining": mine_candidates(AUDIT_MAP, AUDIT_MATCH),
    }
    target = REPORTS / "audit"
    ensure(target)
    (target / "pinned_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("release", "candidate_mining")}, indent=1))
    print(json.dumps({k: v for k, v in report["audit_match"].items() if k != "event_counts"}, indent=1))


if __name__ == "__main__":
    main()
