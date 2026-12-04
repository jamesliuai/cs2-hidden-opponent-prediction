"""Integrity checks on the real derived tables (skipped when the data root is not present).

They cover the parts of the leakage checklist that concern data rather than code: whole-match splits,
training-only fitting of everything that is fitted, and accounting for every source frame.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cs2ab.paths import DERIVED, FRAMES

MAPS = sorted(p.name for p in DERIVED.glob("de_*") if (p / "episodes_v2.npz").exists()) if DERIVED.exists() else []
pytestmark = pytest.mark.skipif(not MAPS, reason="derived data not available on this machine")


@pytest.fixture(scope="module", params=MAPS)
def table(request):
    from cs2ab.data_adapter.episodes import EpisodeTable

    return EpisodeTable.load(request.param)


def test_splits_are_whole_matches(table):
    # Every episode inherits the split of its match, so no match contributes to two splits.
    assert np.array_equal(table.ep_split, table.match_split[table.ep_match])
    for split in (0, 1, 2):
        assert (table.match_split == split).sum() > 0
    by_split = [set(np.unique(table.ep_match[table.ep_split == s]).tolist()) for s in (0, 1, 2)]
    assert not (by_split[0] & by_split[1]) and not (by_split[0] & by_split[2]) and not (by_split[1] & by_split[2])
    assert len(set(map(str, table.match_ids))) == len(table.match_ids)


def test_both_sides_of_a_round_stay_together(table):
    key = table.ep_match.astype(np.int64) * 1000 + table.ep_round_idx
    for k in np.unique(key):
        rows = np.flatnonzero(key == k)
        assert len(rows) == 2 and set(table.ep_side[rows].tolist()) == {2, 3}
        assert len(set(table.ep_split[rows].tolist())) == 1
        assert table.ep_len[rows[0]] == table.ep_len[rows[1]] and table.ep_f0[rows[0]] == table.ep_f0[rows[1]]
        # The five cameras of one episode are exactly the five targets of the other.
        assert set(table.ep_cams[rows[0]].tolist()) == set(table.ep_enemies[rows[1]].tolist())
        assert not set(table.ep_cams[rows[0]].tolist()) & set(table.ep_cams[rows[1]].tolist())


def test_regions_are_fitted_on_training_matches_only(table):
    meta = json.loads((DERIVED / table.map_name / "regions_k64.json").read_text())
    train = {str(m) for m, s in zip(table.match_ids, table.match_split) if s == 0}
    assert meta["fit_split"] == "train" and set(meta["fit_matches"]) <= train and len(meta["fit_matches"]) == len(train)


def test_labels_are_consistent_with_private_state(table):
    # Target occupancy is exactly "some living opponent is assigned to the region".
    n, k = table.Y.shape
    rebuilt = np.zeros((n, k), dtype=bool)
    rows, slots = np.nonzero(table.enemy_region >= 0)
    rebuilt[rows, table.enemy_region[rows, slots].astype(np.int64)] = True
    assert np.array_equal(rebuilt, table.Y)
    assert np.array_equal(table.enemy_region >= 0, table.enemy_alive)
    # Every living camera has a frame. The recorded stream continues for at most 1.5 s (six decision steps) after a
    # player's death (third-person death camera); those frames are purchasable and flagged as not alive.
    assert not (table.cam_alive & ~table.avail).any()
    post = table.avail & ~table.cam_alive
    assert post.sum() < 0.025 * table.avail.sum()
    for e in range(0, table.num_episodes, 7):
        lo, n = int(table.ep_offset[e]), int(table.ep_len[e])
        block, alive = post[lo: lo + n], table.cam_alive[lo: lo + n]
        assert block.sum(0).max() <= 6
        for slot in np.flatnonzero(block.any(0)):
            first = int(np.flatnonzero(block[:, slot])[0])
            assert first > 0 and alive[first - 1, slot] and not alive[first:, slot].any()


def test_prior_and_filter_use_training_episodes_only(table):
    from cs2ab.baselines.priors import TimePrior, _train_steps

    rows, eps, _ = _train_steps(table)
    assert (table.ep_split[eps] == 0).all()
    assert rows.min() >= 0 and rows.max() < len(table.Y)
    prior = TimePrior(table)
    assert float(prior.p_now.min()) >= 0 and float(prior.p_now.max()) <= 1


def test_every_extracted_frame_is_accounted_for(table):
    """For matches whose frames are extracted: packed frames == frames the label tables expect, one per (round, POV, step)."""
    from cs2ab.data_adapter.episodes import load_derived
    from cs2ab.data_adapter.frames import FrameStore

    tag = "448x252_q85"
    checked = 0
    for match_id in map(str, table.match_ids):
        if not (FRAMES / tag / match_id).exists():
            continue
        derived = load_derived(table.map_name, match_id)
        keys = FrameStore(tag, match_id).keys()
        assert len(keys) == len(set(keys)) == int(derived["clip_steps"].sum()), match_id
        checked += 1
        if checked >= 6:
            break
    if not checked:
        pytest.skip("no extracted frames for this map")


def test_an_unavailable_camera_never_returns_within_a_round(table):
    # Deployable policies skip a camera once it has answered "unavailable". That rule discards nothing only if
    # availability never comes back within an episode; a single returning camera would make the rule a handicap.
    avail = np.asarray(table.avail)
    for e in range(table.num_episodes):
        a = avail[table.ep_offset[e]: table.ep_offset[e] + table.ep_len[e]]
        gone_before = np.maximum.accumulate(~a, 0)
        assert not (a & gone_before).any(), f"episode {e}: a camera slot is available again after being unavailable"
