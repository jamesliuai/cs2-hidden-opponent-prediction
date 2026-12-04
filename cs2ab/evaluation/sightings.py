"""Sighting statistics of an acquisition trace (PRIVATE labels; analysis only, never an input of a policy).

A *sighting* is a recorded frame of a living teammate camera in which the visibility annotation marks a living
opponent. A *sighting event* is a maximal run of decision steps during which one opponent is visible to at least
one living teammate camera. The functions here compare which frames a policy purchased with where the sightings
were, and describe how long sightings last: the quantity that decides how much a selector could gain over a blind
rotation.
"""

from __future__ import annotations

import numpy as np

from cs2ab.data_adapter.derive import VIS_VISIBLE

LONG_EVENT_STEPS = 4            # one second
RATIOS = {
    "coverage": ("covered_steps", "sighting_steps"),            # steps with a sighting somewhere at which a purchased frame shows an opponent
    "hit_rate": ("hit_frames", "valid_frames"),                 # purchased frames that show an opponent
    "enemy_coverage": ("enemy_covered", "enemy_visible"),       # (opponent, step) pairs visible to the team that a purchased frame shows
    "no_frame": ("no_frame", "paid"),                           # paid queries answered with "no frame"
    "switch_rate": ("switches", "pairs"),                       # k = 1: consecutive decisions that change camera
    "stay_after_hit": ("stays_after_hit", "hits_with_next"),    # k = 1: same camera again right after it showed an opponent
    "event_coverage": ("events_caught", "events"),              # sighting events with at least one purchased sighting
    "long_event_coverage": ("long_events_caught", "long_events"),
    "event_delay_steps": ("event_delay_sum", "events_caught"),  # steps from the start of a caught event to the first purchased sighting
    "enemy_recent_1s": ("enemy_recent", "enemy_visible"),       # visible (opponent, step) pairs with a purchased sighting now or in the last second
}


def sees_of(table, episode: int) -> np.ndarray:
    """``[live steps, 5 cameras, 5 opponents]``: the camera's recorded frame shows the living opponent."""
    lo, live = int(table.ep_offset[episode]), int(table.ep_live[episode])
    return ((table.vis[lo: lo + live] & VIS_VISIBLE) > 0) & table.enemy_alive[lo: lo + live][:, None, :] & table.avail[lo: lo + live][:, :, None]


def runs_of(column: np.ndarray):
    """Start and end (exclusive) indices of the maximal runs of True in a 1-d boolean array."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], column.astype(np.int8), [0]])))
    return edges[::2], edges[1::2]


def episode_stats(table, episode: int, trace: np.ndarray) -> dict:
    """Sums for one episode. ``trace`` ``[T, 5]``: 0 not queried, 1 frame delivered, 2 paid but no frame."""
    live = int(table.ep_live[episode])
    trace = trace[:live]
    sees = sees_of(table, episode)
    shows = sees.any(-1)                                    # [T, cam]
    bought = trace == 1
    out = {"sighting_steps": shows.any(1).sum(), "covered_steps": (shows & bought).any(1).sum(), "hit_frames": (shows & bought).sum(),
           "valid_frames": bought.sum(), "paid": (trace != 0).sum(), "no_frame": (trace == 2).sum(),
           "enemy_visible": sees.any(1).sum(), "enemy_covered": (sees & bought[:, :, None]).any(1).sum(), "steps": live}
    single = (trace != 0).sum(1) == 1
    choice = (trace != 0).argmax(1)
    pair = single[:-1] & single[1:]
    out["pairs"], out["switches"] = pair.sum(), (pair & (choice[:-1] != choice[1:])).sum()
    hit = single & (shows & bought).any(1)
    out["hits_with_next"] = (hit[:-1] & single[1:]).sum()
    out["stays_after_hit"] = (hit[:-1] & single[1:] & (choice[:-1] == choice[1:])).sum()
    team = sees.any(1)                                      # [T, enemy] visible to some living teammate camera
    caught_at = (sees & bought[:, :, None]).any(1)          # [T, enemy] a purchased frame shows this opponent
    events = caught = long_events = long_caught = 0
    delay = 0.0
    for j in range(team.shape[1]):
        if not team[:, j].any():
            continue
        for start, end in zip(*runs_of(team[:, j])):
            events += 1
            is_long = (end - start) >= LONG_EVENT_STEPS
            long_events += is_long
            hits = np.flatnonzero(caught_at[start:end, j])
            if len(hits):
                caught += 1
                long_caught += is_long
                delay += float(hits[0])
    recent = np.zeros_like(caught_at)
    for lag in range(0, LONG_EVENT_STEPS + 1):
        recent[lag:] |= caught_at[: len(caught_at) - lag]
    out.update(events=events, events_caught=caught, long_events=long_events, long_events_caught=long_caught, event_delay_sum=delay,
               enemy_recent=(team & recent).sum())
    return {k: float(v) for k, v in out.items()}


def ideal_rotation(table, episode: int, budget: int = 1, phase: int = 0) -> np.ndarray:
    """Trace of a rotation over the cameras that have a frame at each step (a round robin that never polls a gone player).

    A model-free stand-in for the deployed round robin, which additionally pays one query per player to find out
    that the player is gone; used to describe the structure of a map without training anything.
    """
    lo, live = int(table.ep_offset[episode]), int(table.ep_live[episode])
    avail = table.avail[lo: lo + live]
    trace = np.zeros((live, 5), dtype=np.int8)
    pointer = phase % 5
    for t in range(live):
        row = avail[t]
        bought = 0
        for step in range(5):
            slot = (pointer + step) % 5
            if row[slot]:
                trace[t, slot] = 1
                bought += 1
                last = slot
                if bought == budget:
                    break
        if bought:
            pointer = (last + 1) % 5
    return trace


def run_lengths(table, episodes) -> dict:
    """Lengths (decision steps) of camera-level sighting runs and of team-level sighting events."""
    camera, team, alive_at_start = [], [], []
    for episode in episodes:
        sees = sees_of(table, int(episode))
        lo = int(table.ep_offset[int(episode)])
        n_alive = table.avail[lo: lo + len(sees)].sum(1)
        for j in range(sees.shape[2]):
            for cam in range(sees.shape[1]):
                if sees[:, cam, j].any():
                    starts, ends = runs_of(sees[:, cam, j])
                    camera.extend((ends - starts).tolist())
                    alive_at_start.extend(n_alive[starts].tolist())
            column = sees[:, :, j].any(1)
            if column.any():
                starts, ends = runs_of(column)
                team.extend((ends - starts).tolist())
    return {"camera": np.asarray(camera, dtype=np.int64), "team": np.asarray(team, dtype=np.int64), "alive_at_start": np.asarray(alive_at_start, dtype=np.int64)}
