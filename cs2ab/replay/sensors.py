"""Observation payloads returned for a paid camera query.

Two families:

* strict visual track: frozen image-encoder features of the purchased frame
  (see ``cs2ab.models.encoder`` / the feature caches);
* PRIVILEGED diagnostic tracks built from labels. They are never deployable
  competitors of the visual track; they separate perception from belief
  retention (plan: "visible-only object-token diagnostic").

Every payload row describes exactly one recorded frame of one camera at one
decision step. Nothing from other cameras or other times enters a row.
"""

from __future__ import annotations

import numpy as np
import torch

from cs2ab.data_adapter.derive import VIS_VISIBLE
from cs2ab.data_adapter.episodes import EpisodeTable

POS_SCALE = np.array([2000.0, 2000.0, 200.0], dtype=np.float32)


def token_layout(k: int = 64) -> dict:
    """Column layout of the ``full`` privileged token (also the target layout of the visual evidence head)."""
    return {
        "own": slice(0, k),                 # one-hot region of the camera itself
        "pos": slice(k, k + 3),             # camera position / POS_SCALE
        "yaw": slice(k + 3, k + 5),         # sin, cos of camera yaw
        "pitch": k + 5,
        "alive": k + 6,
        "flash": k + 7,
        "health": k + 8,
        "det": slice(k + 9, 2 * k + 9),     # count of opponents annotated visible, by region
        "nvis": 2 * k + 9,
        "dim": 2 * k + 10,
    }


def privileged_tokens(table: EpisodeTable, variant: str = "full", min_area: int = 0) -> torch.Tensor:
    """Label-derived per-frame tokens ``[N, 5, D]`` (float16).

    variant:
      ``full``  camera pose + regions of opponents annotated visible in this frame
      ``self``  camera pose only (no opponent information at all)
      ``det``   visible-opponent regions only (no camera pose)
    ``min_area`` restricts detections to sizable annotated evidence in the current frame.

    The ``full`` and ``self`` tokens also carry the camera player's health, flash state and alive flag. The released
    frames show no health bar (see the data audit), so this is information a frame does not contain: one more reason
    why these tokens are a privileged diagnostic and not a competitor of the visual track.
    """
    if variant not in ("full", "self", "det"):
        raise ValueError(variant)
    n, k = len(table.avail), int(table.k)
    alive = table.cam_alive.astype(np.float32)                                       # (N, 5)
    parts = []
    if variant in ("full", "self"):
        own = np.zeros((n, 5, k), dtype=np.float32)
        rows, slots = np.nonzero(table.avail)
        own[rows, slots, table.cam_region[rows, slots].astype(np.int64)] = 1.0
        yaw = np.deg2rad(table.cam_yaw)
        pose = np.concatenate([
            table.cam_pos / POS_SCALE,
            np.stack([np.sin(yaw), np.cos(yaw), table.cam_pitch / 90.0], -1),
            np.stack([alive, np.clip(table.cam_flash, 0, 5) / 5.0, table.cam_health / 100.0], -1),
        ], -1).astype(np.float32)
        parts += [own, pose]
    if variant in ("full", "det"):
        seen = (table.vis & VIS_VISIBLE) > 0                                          # (N, 5 cams, 5 enemies)
        if min_area:
            seen &= table.bbox_area >= min_area
        seen &= table.cam_alive[:, :, None] & table.enemy_alive[:, None, :]
        det = np.zeros((n, 5, k), dtype=np.float32)
        rows, cams, enemies = np.nonzero(seen)
        np.add.at(det, (rows, cams, table.enemy_region[rows, enemies].astype(np.int64)), 1.0)
        parts += [det, seen.sum(-1, keepdims=True).astype(np.float32) / 5.0]
    payload = np.concatenate(parts, -1)
    payload *= table.avail[:, :, None]
    return torch.from_numpy(payload.astype(np.float16))


def beacon_tokens(table: EpisodeTable, mean_dwell: float = 12.0, seed: int = 0) -> tuple:
    """Positive control for camera selection (not a model of the game): ``full`` tokens with one "beacon" feed.

    At every step exactly one available camera slot, the beacon, reports ALL living opponents by region instead of
    only the ones in its view. The beacon stays on a slot for a geometric number of decision steps (mean
    ``mean_dwell``, 3 s at the default) and then moves to another available slot; it also moves when its slot stops
    delivering frames. Every other slot keeps its real token. In this world a selector that keeps looking at the
    feed that was informative a moment ago, and searches when it stops being so, gains a lot over a blind rotation,
    and that structure is visible in the permitted history. The track therefore tests whether the selector training
    pipeline finds selection gains when they exist.

    Returns ``(payload [N, 5, D] float16, shown [N, 5] float32, beacon [N] int64)``: ``shown`` is the number of
    opponents each slot's current frame reports (the PRIVATE quantity hindsight diagnostics and reward labels read),
    ``beacon`` the beacon slot of every step (-1 when no slot is available).
    """
    layout = token_layout(int(table.k))
    payload = privileged_tokens(table, "full").numpy().astype(np.float32)
    n, k = len(table.avail), int(table.k)
    truth = np.zeros((n, k), dtype=np.float32)
    rows, enemies = np.nonzero(table.enemy_alive)
    np.add.at(truth, (rows, table.enemy_region[rows, enemies].astype(np.int64)), 1.0)
    alive = table.enemy_alive.sum(-1).astype(np.float32)
    beacon = np.full(n, -1, dtype=np.int64)
    for e in range(table.num_episodes):
        rng = np.random.default_rng([seed, e])
        lo, length = int(table.ep_offset[e]), int(table.ep_len[e])
        avail = table.avail[lo: lo + length]
        jump, pick = rng.random(length) < 1.0 / mean_dwell, rng.random(length)
        b = -1
        for t in range(length):
            options = np.flatnonzero(avail[t])
            if len(options) == 0:
                b = -1
                continue
            if b < 0 or not avail[t, b]:
                b = int(options[int(pick[t] * len(options))])
            elif jump[t] and len(options) > 1:
                others = options[options != b]
                b = int(others[int(pick[t] * len(others))])
            beacon[lo + t] = b
    rows = np.flatnonzero(beacon >= 0)
    payload[rows, beacon[rows], layout["det"]] = truth[rows]
    payload[rows, beacon[rows], layout["nvis"]] = alive[rows] / 5.0
    seen = ((table.vis & VIS_VISIBLE) > 0) & table.cam_alive[:, :, None] & table.enemy_alive[:, None, :]
    shown = seen.sum(-1).astype(np.float32)
    shown[rows, beacon[rows]] = alive[rows]
    return torch.from_numpy(payload.astype(np.float16)), shown, beacon


def state_reference_tokens(table: EpisodeTable) -> torch.Tensor:
    """Privileged reference: the true current occupancy vector, copied to every slot."""
    occupancy = table.Y.astype(np.float16)
    return torch.from_numpy(np.repeat(occupancy[:, None, :], 5, axis=1))
