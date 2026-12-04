"""Checks of the fixed-trace evidence-removal machinery."""

from __future__ import annotations

import numpy as np
import torch

from cs2ab.baselines import schedules as S
from cs2ab.evaluation import removal as R
from cs2ab.evaluation.metrics import episode_targets
from cs2ab.evaluation.rollout import rollout
from cs2ab.models.observer import DELETED
from cs2ab.replay.env import FRAME, ReplayStore


def recorded(table, store, observer, budget=2):
    episodes = np.arange(table.num_episodes)
    base = rollout(observer, S.RandomCamera(seed=3), store, episodes, budget, keep_logits=True, keep_trace=True, amp=False)
    return episodes, base, base.trace != 0


def test_intact_replay_reproduces_the_closed_loop_run(table, store, observer):
    episodes, base, trace = recorded(table, store, observer)
    logit_now, logit_fut = R.replay_trace(observer, store, episodes, trace)
    targets = episode_targets(table, episodes, max_len=trace.shape[1])
    assert float((logit_now - torch.as_tensor(base.logit_now.astype(np.float32)))[targets.m_now].abs().max()) < 2e-2
    assert float((logit_fut - torch.as_tensor(base.logit_fut.astype(np.float32)))[targets.m_fut].abs().max()) < 2e-2


def test_masks_remove_only_delivered_frames_and_are_count_matched(table, store, observer):
    episodes, _, trace = recorded(table, store, observer)
    masks = R.removal_masks(table, episodes, trace, seed=0)
    delivered = np.zeros_like(trace)
    for i, e in enumerate(episodes):
        lo, n = int(table.ep_offset[e]), int(table.ep_len[e])
        delivered[i, :n] = trace[i, :n] & table.avail[lo: lo + n]
    relevant = masks["remove_sightings"]
    assert relevant.sum() > 0
    for mask in masks.values():
        assert not (mask & ~delivered).any()
    assert not (masks["remove_matched"] & relevant).any()                                   # irrelevant frames only
    per_episode = relevant.sum((1, 2))
    pool = (delivered & ~relevant).sum((1, 2))
    assert np.array_equal(masks["remove_matched"].sum((1, 2)), np.minimum(per_episode, pool))
    assert np.array_equal(masks["remove_random"].sum((1, 2)), per_episode)


def test_withheld_frames_cannot_influence_the_output(table, payload, observer):
    """A removed frame is replaced by a DELETED token: its content must not reach the observer."""
    store = ReplayStore(table, payload.clone(), "a")
    episodes, _, trace = recorded(table, store, observer)
    delete = R.removal_masks(table, episodes, trace, seed=0)["remove_sightings"]
    base = R.replay_trace(observer, store, episodes, trace, delete=delete)
    rows = np.zeros((len(table.avail), 5), dtype=bool)
    for i, e in enumerate(episodes):
        lo, n = int(table.ep_offset[e]), int(table.ep_len[e])
        rows[lo: lo + n] = delete[i, :n]
    noise = torch.randn(payload.shape, generator=torch.Generator().manual_seed(8)) * 50
    tampered = torch.where(torch.as_tensor(rows)[..., None], noise, payload)
    other = R.replay_trace(observer, ReplayStore(table, tampered, "b"), episodes, trace, delete=delete)
    assert torch.equal(base[0], other[0]) and torch.equal(base[1], other[1])
    intact = R.replay_trace(observer, store, episodes, trace)
    assert not torch.equal(base[0], intact[0])                                              # the removal itself is effective


def test_withhold_keeps_timestamps_and_cost(table, store, observer):
    episodes, _, trace = recorded(table, store, observer)
    delete = torch.as_tensor(R.removal_masks(table, episodes, trace, seed=0)["remove_sightings"])
    payload, response, _ = store.gather_open_loop(torch.as_tensor(episodes), torch.as_tensor(trace))
    new_payload, new_response = R.withhold(payload, response, delete)
    assert torch.equal(new_response != 0, response != 0)                                    # the same slots are paid for at the same steps
    assert (new_response[delete] == DELETED).all() and (new_payload[delete] == 0).all()
    assert torch.equal(new_response[~delete], response[~delete]) and torch.equal(new_payload[~delete], payload[~delete])


def test_time_shuffle_is_a_permutation_within_each_slot(table, store, observer):
    episodes, _, trace = recorded(table, store, observer, budget=5)
    payload, response, _ = store.gather_open_loop(torch.as_tensor(episodes), torch.as_tensor(trace))
    shuffled = R.shuffle_in_time(payload, response, torch.Generator().manual_seed(1))
    got = response == FRAME
    assert (shuffled[~got] == 0).all()
    assert not torch.equal(shuffled, payload)
    for b in range(len(episodes)):
        for s in range(5):
            before = payload[b, got[b, :, s], s]
            after = shuffled[b, got[b, :, s], s]
            assert torch.equal(torch.sort(before[:, 0]).values, torch.sort(after[:, 0]).values)


def test_run_removal_scores_every_condition_on_the_same_cells(table, store, observer):
    episodes, _, trace = recorded(table, store, observer)
    out = R.run_removal(observer, store, table, episodes, trace, resets=(4,))
    assert set(out) == {"intact", "remove_sightings", "remove_matched", "remove_random", "shuffle_order", "reset_4", "intact_late", "shuffle_early"}
    for name, value in out.items():
        reference = out["intact_late"] if name in R.LATE_SCORED else out["intact"]
        assert np.array_equal(value["sums"].cells_now, reference["sums"].cells_now) and np.array_equal(value["sums"].cells_fut, reference["sums"].cells_fut)
        assert value["retention"]["count"].sum() == out["intact"]["retention"]["count"].sum()
    assert out["remove_sightings"]["removed"] == out["remove_random"]["removed"] > 0
    # the late conditions are scored on the second half of the scored steps only
    k = out["intact"]["sums"].cells_now / np.maximum(table.ep_live[episodes], 1)
    assert np.array_equal(out["intact_late"]["sums"].cells_now, (table.ep_live[episodes] - R.late_cut(table, episodes)) * k)
    assert (out["intact_late"]["sums"].cells_now < out["intact"]["sums"].cells_now).all()


def test_shuffling_old_frames_leaves_every_later_frame_in_place(table, store, observer):
    episodes, _, trace = recorded(table, store, observer, budget=5)
    payload, response, _ = store.gather_open_loop(torch.as_tensor(episodes), torch.as_tensor(trace))
    cut = torch.as_tensor(R.late_cut(table, episodes))
    shuffled = R.shuffle_in_time(payload, response, torch.Generator().manual_seed(1), before=cut)
    got = response == FRAME
    early = torch.arange(payload.shape[1])[None, :] < cut[:, None]
    assert torch.equal(shuffled[~early], payload[~early])                             # nothing at or after the cut moved
    assert (shuffled[~got] == 0).all() and not torch.equal(shuffled, payload)
    for b in range(len(episodes)):
        for s in range(5):
            mine = got[b, :, s] & early[b]
            assert torch.equal(torch.sort(payload[b, mine, s][:, 0]).values, torch.sort(shuffled[b, mine, s][:, 0]).values)


def test_shuffled_old_evidence_cannot_change_an_observer_without_memory(table, store):
    """The condition must measure memory and nothing else: with no memory the scored outputs are the intact ones, bit for bit."""
    from cs2ab.models.observer import BeliefObserver, ObserverConfig
    from tests.conftest import D, K

    episodes = np.arange(table.num_episodes)
    torch.manual_seed(3)
    memoryless = BeliefObserver(ObserverConfig(obs_dim=D, k=K, hidden=16, slot_dim=8, dropout=0.0, memory="frame")).eval()
    recurrent = BeliefObserver(ObserverConfig(obs_dim=D, k=K, hidden=16, slot_dim=8, dropout=0.0, memory="gru")).eval()
    trace = rollout(memoryless, S.AllCameras(), store, episodes, 5, keep_trace=True, amp=False).trace != 0
    cut = R.late_cut(table, episodes)
    late = torch.arange(trace.shape[1])[None, :] >= torch.as_tensor(cut)[:, None]
    for observer, expect_same in ((memoryless, True), (recurrent, False)):
        intact, _ = R.replay_trace(observer, store, episodes, trace)
        moved, _ = R.replay_trace(observer, store, episodes, trace, shuffle_seed=1, shuffle_before=cut)
        whole, _ = R.replay_trace(observer, store, episodes, trace, shuffle_seed=1)
        assert torch.equal(intact[late], moved[late]) == expect_same
        assert not torch.equal(intact[late], whole[late])                             # the whole-episode shuffle moves both: it is no test of memory
    out = R.run_removal(memoryless, store, table, episodes, trace, resets=(4,))
    assert np.array_equal(out["shuffle_early"]["sums"].brier_now, out["intact_late"]["sums"].brier_now)
    assert not np.array_equal(out["shuffle_order"]["sums"].brier_now, out["intact"]["sums"].brier_now)
