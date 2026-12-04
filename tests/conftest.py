"""Shared fixtures: a small synthetic episode table that exercises the real replay / rollout code on CPU."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cs2ab.data_adapter.episodes import EpisodeTable
from cs2ab.models.observer import BeliefObserver, ObserverConfig
from cs2ab.replay.env import ReplayStore

K, D = 8, 6


def make_table(seed: int = 0, episodes: int = 12) -> EpisodeTable:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(20, 41, episodes)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    n = int(offsets[-1])
    avail = np.zeros((n, 5), dtype=bool)
    for e in range(episodes):
        lo, length = int(offsets[e]), int(lengths[e])
        death = rng.integers(5, length + 15, 5)               # some cameras die before the episode ends
        avail[lo: lo + length] = np.arange(length)[:, None] < death[None, :]
    data = {
        "ep_len": lengths.astype(np.int64), "ep_live": (lengths - 3).astype(np.int64), "ep_offset": offsets,
        "ep_side": rng.choice([2, 3], episodes), "ep_split": np.array([0] * (episodes - 4) + [1, 1, 2, 2]),
        "ep_match": np.repeat(np.arange(episodes // 2), 2), "ep_round_idx": np.tile(np.arange(2), episodes // 2),
        "avail": avail, "Y": rng.random((n, K)) < 0.2, "k": np.int64(K),
        "enemy_region": rng.integers(-1, K, (n, 5)).astype(np.int8), "hidden_s": rng.choice([0.0, 1.0, 5.0, 20.0, np.inf], (n, 5)).astype(np.float32),
        "team_fire": rng.random(n) < 0.1, "enemy_fire": rng.random(n) < 0.1,
    }
    data["cam_alive"] = avail.copy()
    data["enemy_alive"] = data["enemy_region"] >= 0
    data["vis"] = ((rng.random((n, 5, 5)) < 0.08) * 8).astype(np.uint8)          # VIS_VISIBLE bit for a few (camera, opponent) pairs
    return EpisodeTable("synthetic", data)


@pytest.fixture()
def table() -> EpisodeTable:
    return make_table()


@pytest.fixture()
def payload(table) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1)
    return torch.randn(len(table.avail), 5, D, generator=gen)


@pytest.fixture()
def store(table, payload) -> ReplayStore:
    return ReplayStore(table, payload.clone(), "synthetic", device="cpu")


@pytest.fixture(params=["gru", "gru_evidence_memory"])
def observer(request) -> BeliefObserver:
    torch.manual_seed(3)
    taus = (0.25, 4.0, 16.0) if request.param == "gru_evidence_memory" else ()
    return BeliefObserver(ObserverConfig(obs_dim=D, k=K, hidden=16, slot_dim=8, dropout=0.0, trace_taus=taus)).eval()
