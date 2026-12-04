"""Cached single-frame visual features and their alignment with the episode table.

A cache holds, for every match, one row per (decision step, POV camera): the output of the
frozen image encoder (optionally followed by the trained evidence adapter) for exactly that
recorded frame. Rows of frames that do not exist stay zero. The replay store built from a cache
serves a row only when the corresponding camera slot was paid for at that step.

Layout: ``FEATURES/<name>/<map>/<match>.npy`` float16 ``[steps_in_match, 10, D]`` aligned with the
derived step tables, plus ``FEATURES/<name>/<map>/meta.json``.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from cs2ab.data_adapter.episodes import EpisodeTable, load_derived
from cs2ab.paths import FEATURES


def feature_dir(name: str, map_name: str):
    return FEATURES / name / map_name


def load_meta(name: str, map_name: str) -> dict:
    return json.loads((feature_dir(name, map_name) / "meta.json").read_text())


def load_visual_payload(table: EpisodeTable, name: str):
    """Assemble ``[N, 5, D]`` float16 in episode-table order. Returns ``(payload, detect_fn)``.

    ``detect_fn`` reads the adapter's opponent-visible score from a purchased frame's payload when
    the cache carries one (meta key ``detect_column``); otherwise it returns zeros.
    """
    meta = load_meta(name, table.map_name)
    dim = int(meta["dim"])
    payload = np.zeros((len(table.avail), 5, dim), dtype=np.float16)
    by_match: dict[int, list[int]] = {}
    for e in range(table.num_episodes):
        by_match.setdefault(int(table.ep_match[e]), []).append(e)
    missing = 0
    for m, episodes in by_match.items():
        match_id = str(table.match_ids[m])
        feats = np.load(feature_dir(name, table.map_name) / f"{match_id}.npy", mmap_mode="r")
        derived = load_derived(table.map_name, match_id)
        position = {int(r): i for i, r in enumerate(derived["round_idx"])}
        offsets = derived["offsets"]
        for e in episodes:
            r = position[int(table.ep_round_idx[e])]
            lo, hi = int(offsets[r]), int(offsets[r + 1])
            dst = int(table.ep_offset[e])
            if hi - lo != int(table.ep_len[e]):
                raise ValueError(f"episode {e} length mismatch with derived steps")
            block = np.asarray(feats[lo:hi])[:, table.ep_cams[e]]                 # [T, 5, D]
            payload[dst: dst + hi - lo] = block
            avail = table.avail[dst: dst + hi - lo]
            missing += int((avail & ~np.any(block != 0, axis=-1)).sum())
    if missing:
        share = missing / max(int(table.avail.sum()), 1)
        if share > 0.001:
            raise ValueError(f"{missing} available frames ({share:.2%}) have no cached feature in '{name}'")
    column = meta.get("detect_column")
    if column is None:
        detect = lambda p: torch.zeros(p.shape[:-1], device=p.device)             # noqa: E731
        detect.threshold = None
    else:
        # Operating point of the "opponent visible" read-out: 1 % false positives on TRAINING frames without a
        # visible opponent (training features are out-of-fold, so the threshold transfers to held-out matches).
        from cs2ab.data_adapter.derive import VIS_VISIBLE

        train_rows = np.zeros(len(table.avail), dtype=bool)
        for e in table.episodes_of("train"):
            train_rows[int(table.ep_offset[e]): int(table.ep_offset[e]) + int(table.ep_len[e])] = True
        shows = (((table.vis & VIS_VISIBLE) > 0) & table.enemy_alive[:, None, :]).any(-1)
        score = payload[..., column].astype(np.float32)
        negatives = score[train_rows[:, None] & table.avail & ~shows]
        threshold = float(np.quantile(negatives, 0.99)) if len(negatives) else 0.5
        detect = lambda p: (p[..., column].float() > threshold).float()          # noqa: E731
        detect.threshold = threshold
    return torch.from_numpy(payload), detect
