"""The positive control for camera selection (``ctrl_beacon``): one feed at a time reports every living opponent."""

from __future__ import annotations

import numpy as np
import pytest

from cs2ab.data_adapter.episodes import EpisodeTable
from cs2ab.evaluation.rollout import VisibilityLabels
from cs2ab.paths import DERIVED
from cs2ab.replay.sensors import beacon_tokens, privileged_tokens, token_layout

MAP = "de_dust2"
pytestmark = pytest.mark.skipif(not (DERIVED / MAP / "episodes_v2.npz").exists(), reason="derived tables of the development map are not on this machine")


@pytest.fixture(scope="module")
def built():
    table = EpisodeTable.load(MAP)
    payload, shown, beacon = beacon_tokens(table)
    return table, payload.numpy(), shown, beacon


def test_exactly_one_available_slot_is_the_beacon(built):
    table, payload, shown, beacon = built
    has_slot = table.avail.any(1)
    assert np.array_equal(beacon >= 0, has_slot)
    rows = np.flatnonzero(beacon >= 0)
    assert table.avail[rows, beacon[rows]].all()


def test_beacon_reports_the_true_occupancy_and_other_slots_keep_their_token(built):
    table, payload, shown, beacon = built
    layout = token_layout(int(table.k))
    rows = np.flatnonzero(beacon >= 0)
    frame = payload[rows, beacon[rows]]
    assert np.array_equal(frame[:, layout["det"]] > 0, table.Y[rows] > 0)
    assert np.allclose(frame[:, layout["nvis"]] * 5.0, table.enemy_alive[rows].sum(-1), atol=1e-2)
    other = np.ones(payload.shape[:2], dtype=bool)
    other[rows, beacon[rows]] = False
    assert np.array_equal(payload[other], privileged_tokens(table, "full").numpy()[other])


def test_beacon_is_sticky_and_reproducible(built):
    table, payload, shown, beacon = built
    inside = np.ones(len(beacon) - 1, dtype=bool)
    inside[table.ep_offset[1:-1] - 1] = False                         # pairs of steps that straddle two episodes
    moved = (beacon[1:] != beacon[:-1]) & (beacon[1:] >= 0) & (beacon[:-1] >= 0) & inside
    rate = moved.sum() / inside.sum()
    assert 0.05 < rate < 0.12, rate                                    # about one move every twelve steps
    again = beacon_tokens(table)[2]
    assert np.array_equal(again, beacon)
    assert not np.array_equal(beacon_tokens(table, seed=1)[2], beacon)


def test_private_labels_follow_the_control_frames(built):
    table, payload, shown, beacon = built
    rows = np.flatnonzero(beacon >= 0)
    assert np.array_equal(shown[rows, beacon[rows]], table.enemy_alive[rows].sum(-1).astype(np.float32))
    plain = VisibilityLabels(table)._count.numpy()
    control = EpisodeTable.load(MAP)
    control.shown_override = shown
    labels = VisibilityLabels(control)._count.numpy()
    assert np.array_equal(labels, shown)
    other = np.ones(shown.shape, dtype=bool)
    other[rows, beacon[rows]] = False
    assert np.array_equal(labels[other], plain[other])                 # elsewhere the labels are the annotated sightings
