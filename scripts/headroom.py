"""How long do sightings last, and what can a blind rotation catch? Label tables only; no model is trained or run.

python scripts/headroom.py                       # every map with a derived episode table
python scripts/headroom.py --maps de_dust2 de_mirage

For each map and split the script reports
  * how rare direct evidence is (share of frames / steps with a visible opponent, cameras showing one at a time),
  * the length distribution of camera-level sighting runs and of team-level sighting events,
  * what an ideal rotation over the living cameras (1 or 2 frames per step) catches: the share of sighting events
    with at least one purchased sighting, the delay to the first one, and the share of visible opponent-steps for
    which a sighting was purchased within the last second,
  * the same for an "every camera every step" reference (1 by construction) and for one fixed camera.

These numbers bound what any selector can add to a rotation through better-timed sightings, before any model
enters. Intervals resample matches and rounds. Output: ``reports/results/headroom_tables.json``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from cs2ab.data_adapter.episodes import EpisodeTable
from cs2ab.evaluation.analysis import bootstrap_sums, summarize
from cs2ab.evaluation.sightings import LONG_EVENT_STEPS, RATIOS, episode_stats, ideal_rotation, run_lengths, sees_of
from cs2ab.paths import DERIVED, RESULTS, ensure

SHOWN = ("coverage", "enemy_coverage", "event_coverage", "long_event_coverage", "event_delay_steps", "enemy_recent_1s", "hit_rate")


def fixed_camera(table, episode: int) -> np.ndarray:
    live = int(table.ep_live[episode])
    lo = int(table.ep_offset[episode])
    trace = np.zeros((live, 5), dtype=np.int8)
    trace[:, 0] = np.where(table.avail[lo: lo + live, 0], 1, 2)
    return trace


def describe_lengths(lengths: np.ndarray) -> dict:
    if not len(lengths):
        return {"n": 0}
    seconds = lengths / 4.0
    return {"n": int(len(lengths)), "mean_s": float(seconds.mean()), "median_s": float(np.median(seconds)), "p25_s": float(np.quantile(seconds, 0.25)),
            "p75_s": float(np.quantile(seconds, 0.75)), "p90_s": float(np.quantile(seconds, 0.9)),
            "share_one_step": float((lengths == 1).mean()), "share_at_least_1s": float((lengths >= LONG_EVENT_STEPS).mean()),
            "time_share_in_runs_of_at_least_1s": float(lengths[lengths >= LONG_EVENT_STEPS].sum() / lengths.sum())}


def analyse(table: EpisodeTable, split: str) -> dict:
    episodes = table.episodes_of(split)
    match_of, round_of = table.ep_match[episodes], table.ep_round_idx[episodes]
    out = {"episodes": int(len(episodes)), "matches": int(len(np.unique(match_of)))}
    # rarity of direct evidence
    frames = shown = steps = any_steps = cameras_showing = 0
    for e in episodes:
        sees = sees_of(table, int(e))
        lo = int(table.ep_offset[int(e)])
        shows = sees.any(-1)
        frames += int(table.avail[lo: lo + len(sees)].sum())
        shown += int(shows.sum())
        steps += len(sees)
        any_steps += int(shows.any(1).sum())
        cameras_showing += int(shows.sum())
    out["rarity"] = {"frame_shows_opponent": shown / max(frames, 1), "step_any_camera_shows_opponent": any_steps / max(steps, 1),
                     "cameras_showing_given_any": cameras_showing / max(any_steps, 1), "living_cameras_per_step": frames / max(steps, 1)}
    lengths = run_lengths(table, episodes)
    out["camera_runs"] = describe_lengths(lengths["camera"])
    out["team_events"] = describe_lengths(lengths["team"])
    # blind-rotation catch probability from run lengths alone: a run of L steps among n living cameras is visited by a
    # one-frame rotation with probability min(1, L / n) when the phase is uniform
    n = np.maximum(lengths["alive_at_start"], 1)
    out["camera_runs"]["rotation_catch_probability_k1"] = float(np.minimum(1.0, lengths["camera"] / n).mean())
    out["camera_runs"]["rotation_catch_probability_k2"] = float(np.minimum(1.0, 2 * lengths["camera"] / n).mean())
    schedules = {"rotation_k1": lambda e: ideal_rotation(table, e, 1), "rotation_k2": lambda e: ideal_rotation(table, e, 2),
                 "fixed_camera": lambda e: fixed_camera(table, e)}
    out["schedules"] = {}
    for name, make in schedules.items():
        rows = [episode_stats(table, int(e), make(int(e))) for e in episodes]
        sums = {k: np.array([row[k] for row in rows]) for k in rows[0]}
        boot = bootstrap_sums(match_of, round_of, sums, n_boot=1000, seed=0)
        entry = {}
        for ratio in SHOWN:
            num, den = RATIOS[ratio]
            if sums[den].sum() > 0:
                entry[ratio] = summarize(boot[num] / np.maximum(boot[den], 1e-9))
        out["schedules"][name] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="*", default=None)
    parser.add_argument("--splits", nargs="*", default=["test", "train"])
    args = parser.parse_args()
    maps = args.maps or sorted(p.name for p in DERIVED.iterdir() if p.is_dir())
    out = {}
    for map_name in maps:
        try:
            table = EpisodeTable.load(map_name)
        except Exception as error:
            print(f"{map_name}: no episode table ({error})")
            continue
        out[map_name] = {}
        for split in args.splits:
            block = analyse(table, split)
            out[map_name][split] = block
            r, c, t, s1, s2 = block["rarity"], block["camera_runs"], block["team_events"], block["schedules"]["rotation_k1"], block["schedules"]["rotation_k2"]
            print(f"{map_name:12s} {split:5s} frames with opponent {100 * r['frame_shows_opponent']:.2f}% steps {100 * r['step_any_camera_shows_opponent']:.2f}% | "
                  f"camera runs median {c['median_s']:.2f}s mean {c['mean_s']:.2f}s >=1s {100 * c['share_at_least_1s']:.0f}% | events median {t['median_s']:.2f}s | "
                  f"rotation k1: events {s1['event_coverage']['point']:.3f} long {s1['long_event_coverage']['point']:.3f} recent {s1['enemy_recent_1s']['point']:.3f} "
                  f"delay {s1['event_delay_steps']['point'] / 4:.2f}s | k2: events {s2['event_coverage']['point']:.3f} recent {s2['enemy_recent_1s']['point']:.3f}", flush=True)
    path = ensure(RESULTS) / "headroom_tables.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main()
