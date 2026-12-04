"""Automated checks of the observation contract (plan section 9).

Each test runs the real replay environment, rollout loop, observer and selector code on a small
synthetic table, so a leak introduced anywhere along that path changes an output and fails a test.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cs2ab.baselines import schedules as S
from cs2ab.evaluation.metrics import episode_targets
from cs2ab.evaluation.rollout import Clairvoyant, rollout
from cs2ab.models.selector import ScoredPolicy, Scorer, SlotFeatures, SlotScorer, memory_features
from cs2ab.replay.env import FRAME, NOT_QUERIED, UNAVAILABLE, BudgetedReplay, ReplayStore


SCORERS = ("mlp", "slot")          # the flat scorer of the first design and the slot scorer the study uses


def learned_policy(observer, budget: int = 1, scorer: str = "mlp") -> ScoredPolicy:
    """A memory-conditioned selector with random weights: any dependence on forbidden inputs would move its choices."""
    torch.manual_seed(5)
    if scorer == "slot":
        features = SlotFeatures(observer)
        net = SlotScorer(features.global_dim, features.slot_dim, budget, hidden=32)
        return ScoredPolicy(net, features, budget, name="random_slot_scorer")
    n_candidates = {1: 5, 2: 10}[budget]
    net = Scorer(observer.memory_dim + 39, n_candidates, hidden=32)
    return ScoredPolicy(net, memory_features, budget, name="random_scorer")


def replay_store(table, payload, name: str) -> ReplayStore:
    """A store with a detection read-out, so that the per-camera sighting recency a selector may read is exercised too."""
    store = ReplayStore(table, payload, name)
    store.detect_fn = lambda p: p[..., 0]
    return store


def run(observer, policy, store, episodes, budget=1, **kwargs):
    return rollout(observer, policy, store, episodes, budget, keep_logits=True, keep_trace=True, amp=False, **kwargs)


class ScoreProbe:
    """Rollout hook: the selector's score of every candidate at every decision step.

    Comparing choices alone would miss a forbidden input that moves a score without flipping the arg max."""

    def __init__(self, policy):
        self.policy, self.scores = policy, []

    def before_query(self, ctx, env, observer, state, tracker, side, targets):
        self.scores.append(self.policy.scores(ctx).cpu().clone())

    def after_step(self, *args):
        pass


def run_probed(observer, policy, store, episodes, budget=1):
    """``(rollout result, scores [steps, episodes, candidates])``."""
    probe = ScoreProbe(policy)
    result = run(observer, policy, store, episodes, budget, collector=probe)
    return result, torch.stack(probe.scores)


# ---- what a query returns ------------------------------------------------------------------------
def test_unselected_slots_return_nothing(table, store):
    episodes = np.arange(table.num_episodes)
    env = BudgetedReplay(store, episodes, budget=1)
    choice = torch.zeros(len(episodes), 5, dtype=torch.bool)
    choice[:, 2] = True
    payload, response = env.query(choice)
    assert (response[:, [0, 1, 3, 4]] == NOT_QUERIED).all()          # no availability information about other cameras
    assert (payload[:, [0, 1, 3, 4]] == 0).all()
    assert set(response[:, 2].tolist()) <= {FRAME, UNAVAILABLE}


def test_unavailable_is_learned_only_by_paying_and_is_charged(table, store):
    episodes = np.arange(table.num_episodes)
    env = BudgetedReplay(store, episodes, budget=5)
    for _ in range(int(table.ep_len.max())):
        payload, response = env.query(torch.ones(len(episodes), 5, dtype=torch.bool))
        assert (payload[response != FRAME] == 0).all()
        env.advance()
    assert int(env.ledger.paid.sum()) == 5 * int(env.ledger.steps.sum())            # unavailable responses cost the same
    assert int(env.ledger.valid.sum()) == int(table.avail.sum())


def test_budget_and_single_query_per_step_enforced(table, store):
    env = BudgetedReplay(store, np.arange(4), budget=1)
    with pytest.raises(ValueError):
        env.query(torch.ones(4, 5, dtype=torch.bool))
    env.query(torch.zeros(4, 5, dtype=torch.bool))
    with pytest.raises(RuntimeError):
        env.query(torch.zeros(4, 5, dtype=torch.bool))


def test_privileged_access_is_mode_gated(table, store):
    deploy = BudgetedReplay(store, np.arange(4), budget=1, mode="deploy")
    with pytest.raises(PermissionError):
        deploy.peek_all()
    with pytest.raises(PermissionError):
        deploy.peek_ahead(1)
    not_train = table.episodes_of("test")
    with pytest.raises(PermissionError):
        BudgetedReplay(store, not_train, budget=1, mode="label_generation")
    BudgetedReplay(store, table.episodes_of("train"), budget=1, mode="label_generation").peek_all()


def test_hindsight_policy_cannot_run_in_deploy_mode(table, store, observer):
    with pytest.raises(PermissionError):
        rollout(observer, Clairvoyant(), store, table.episodes_of("val"), 1, mode="deploy")


# ---- invariance of outputs to forbidden information ----------------------------------------------
@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("budget", [1, 2])
def test_outputs_do_not_depend_on_unpurchased_payloads(table, payload, observer, budget, scorer):
    episodes = np.arange(table.num_episodes)
    base, base_scores = run_probed(observer, learned_policy(observer, budget, scorer), replay_store(table, payload.clone(), "a"), episodes, budget)
    # Replace the content of every frame that was NOT purchased (in recorded order) by noise.
    purchased = np.zeros((len(table.avail), 5), dtype=bool)
    for i, e in enumerate(episodes):
        lo, n = int(table.ep_offset[e]), int(table.ep_len[e])
        purchased[lo: lo + n] = base.trace[i, :n] == FRAME
    noise = torch.randn(payload.shape, generator=torch.Generator().manual_seed(9)) * 50
    tampered = torch.where(torch.as_tensor(purchased)[..., None], payload, noise)
    other, other_scores = run_probed(observer, learned_policy(observer, budget, scorer), replay_store(table, tampered, "b"), episodes, budget)
    assert np.array_equal(base.trace, other.trace) and torch.equal(base_scores, other_scores)
    assert np.array_equal(base.logit_now, other.logit_now) and np.array_equal(base.logit_fut, other.logit_fut)
    # The check has teeth only if the scores react to what was bought: the same noise in the PURCHASED frames moves them.
    _, moved_scores = run_probed(observer, learned_policy(observer, budget, scorer), replay_store(table, noise, "c"), episodes, budget)
    assert not torch.equal(base_scores, moved_scores)


@pytest.mark.parametrize("scorer", SCORERS)
def test_outputs_do_not_depend_on_future_frames(table, payload, observer, scorer):
    episodes = np.arange(table.num_episodes)
    base, base_scores = run_probed(observer, learned_policy(observer, scorer=scorer), replay_store(table, payload.clone(), "a"), episodes)
    cut = 9
    future = np.zeros(len(table.avail), dtype=bool)
    for e in episodes:
        lo, n = int(table.ep_offset[e]), int(table.ep_len[e])
        future[lo + cut + 1: lo + n] = True
    tampered = payload.clone()
    tampered[torch.as_tensor(future)] = torch.randn(int(future.sum()), 5, payload.shape[-1], generator=torch.Generator().manual_seed(4)) * 50
    other, other_scores = run_probed(observer, learned_policy(observer, scorer=scorer), replay_store(table, tampered, "b"), episodes)
    assert np.array_equal(base.trace[:, : cut + 1], other.trace[:, : cut + 1])
    assert torch.equal(base_scores[: cut + 1], other_scores[: cut + 1]) and not torch.equal(base_scores[cut + 2:], other_scores[cut + 2:])
    assert np.array_equal(base.logit_now[:, : cut + 1], other.logit_now[:, : cut + 1])
    assert np.array_equal(base.logit_fut[:, : cut + 1], other.logit_fut[:, : cut + 1])
    assert not np.array_equal(base.logit_now[:, cut + 1:], other.logit_now[:, cut + 1:])     # the tampering is otherwise effective


@pytest.mark.parametrize("scorer", SCORERS)
def test_outputs_do_not_depend_on_private_labels(table, payload, observer, scorer):
    """Flipping every private label must leave queries and predictions untouched (only the score changes)."""
    episodes = np.arange(table.num_episodes)
    base, base_scores = run_probed(observer, learned_policy(observer, scorer=scorer), replay_store(table, payload.clone(), "a"), episodes)
    from tests.conftest import make_table

    flipped = make_table()
    flipped.data["Y"] = ~flipped.data["Y"]
    flipped.data["enemy_region"] = np.roll(flipped.data["enemy_region"], 1, axis=1)
    other, other_scores = run_probed(observer, learned_policy(observer, scorer=scorer), replay_store(flipped, payload.clone(), "b"), episodes)
    assert np.array_equal(base.trace, other.trace) and np.array_equal(base.logit_now, other.logit_now) and torch.equal(base_scores, other_scores)
    assert not np.allclose(base.sums.brier_now, other.sums.brier_now)


# ---- determinism and bookkeeping ------------------------------------------------------------------
def test_identical_query_traces_give_identical_outputs_and_scores(table, store, observer):
    episodes = np.arange(table.num_episodes)
    a = run(observer, S.RoundRobin(skip_dead=True), store, episodes)
    b = run(observer, S.RoundRobin(skip_dead=True), store, episodes[::-1].copy())
    assert np.array_equal(a.trace, b.trace[::-1]) and np.array_equal(a.logit_now, b.logit_now[::-1])
    assert np.allclose(a.sums.brier_now, b.sums.brier_now[::-1]) and np.array_equal(a.sums.cells_now, b.sums.cells_now[::-1])


def test_every_policy_is_scored_on_the_same_cells(table, store, observer):
    episodes = np.arange(table.num_episodes)
    results = [run(observer, policy, store, episodes, budget) for policy, budget in
               ((S.NoQuery(), 1), (S.RoundRobin(), 1), (S.RandomCamera(seed=1), 2), (S.AllCameras(), 5))]
    for result in results[1:]:
        assert np.array_equal(result.sums.cells_now, results[0].sums.cells_now)
        assert np.array_equal(result.sums.cells_fut, results[0].sums.cells_fut)
    expected = table.ep_live[episodes] * int(table.k)
    assert np.array_equal(results[0].sums.cells_now, expected)


def test_open_loop_and_closed_loop_agree(table, store, observer):
    episodes = np.arange(table.num_episodes)
    T = int(table.ep_len.max())
    schedule = S.round_robin_schedule(len(episodes), T, k=1)
    ep = torch.as_tensor(episodes)
    payload, response, _ = store.gather_open_loop(ep, schedule)
    with torch.no_grad():
        logit_now, _ = observer(payload, response, store.static_context(ep)["side"])
    closed = run(observer, S.RoundRobin(), store, episodes)
    targets = episode_targets(table, episodes, max_len=T)
    diff = (torch.as_tensor(closed.logit_now.astype(np.float32)) - logit_now)[targets.m_now].abs().max()
    assert float(diff) < 2e-2                                                              # float16 storage of the logits


def test_forecast_targets_are_the_labels_one_second_later(table):
    episodes = np.arange(table.num_episodes)
    targets = episode_targets(table, episodes)
    for i, e in enumerate(episodes):
        live = int(table.ep_live[e])
        assert torch.equal(targets.y_fut[i, : live - 4], targets.y_now[i, 4: live])
        assert int(targets.m_fut[i].sum()) == live - 4


def test_slot_relabelling_is_a_pure_permutation(table, store):
    episodes = np.arange(table.num_episodes)
    perm = torch.argsort(torch.rand(len(episodes), 5, generator=torch.Generator().manual_seed(2)), dim=1)
    plain = BudgetedReplay(store, episodes, budget=5)
    shuffled = BudgetedReplay(store, episodes, budget=5, slot_perm=perm)
    everything = torch.ones(len(episodes), 5, dtype=torch.bool)
    p0, r0 = plain.query(everything)
    p1, r1 = shuffled.query(everything)
    assert torch.equal(r1, r0.gather(1, perm)) and torch.equal(p1, p0.gather(1, perm[:, :, None].expand_as(p0)))
    single = BudgetedReplay(store, episodes, budget=1, slot_perm=perm)
    choice = torch.zeros(len(episodes), 5, dtype=torch.bool)
    choice[:, 0] = True
    p2, r2 = single.query(choice)
    assert torch.equal(p2[:, 0], p0[torch.arange(len(episodes)), perm[:, 0]])
    assert (r2[:, 1:] == NOT_QUERIED).all()


# ---- learned selectors never re-buy a camera they know to be dead --------------------------------
def requeried_known_dead(trace: np.ndarray, lengths: np.ndarray) -> int:
    """Purchases from a slot that had already answered UNAVAILABLE while some slot was not yet known to be dead."""
    wasted = 0
    for e in range(trace.shape[0]):
        known = np.zeros(5, dtype=bool)
        for t in range(int(lengths[e])):
            queried = trace[e, t] != NOT_QUERIED
            if not known.all():
                wasted += int((queried & known).sum())
            known |= trace[e, t] == UNAVAILABLE
    return wasted


def test_learned_selectors_never_requery_a_camera_known_to_be_dead(table, store, observer):
    """A camera that answered UNAVAILABLE stays unavailable for the round. The rotation every selector is compared with
    skips such cameras; the learned selectors and the adapted Q-learning selectors must do the same, or the comparison
    measures wasted purchases instead of the choice of camera."""
    from cs2ab.baselines.prior_work import GlanceState, MVSelectNet, QPolicy, SchedulerNet, SchedulerState, _StaleState
    from cs2ab.models.selector import PerCameraPolicy

    episodes = np.arange(table.num_episodes)
    lengths = table.ep_len[episodes]
    torch.manual_seed(11)
    per_camera = PerCameraPolicy(Scorer(observer.memory_dim + 39, 5, hidden=32), memory_features, 1, name="random_per_camera")
    glance = GlanceState(observer)
    policies = [
        (learned_policy(observer, 1), 1), (learned_policy(observer, 2), 2), (per_camera, 1),
        (learned_policy(observer, 1, "slot"), 1), (learned_policy(observer, 2, "slot"), 2),
        (QPolicy(SchedulerNet(SchedulerState.dim).eval(), SchedulerState(), 1, "sharma_reacquire"), 1),
        (QPolicy(SchedulerNet(SchedulerState.dim).eval(), SchedulerState(), 1, "sharma_reacquire", eps=0.5, seed=3), 1),
        (QPolicy(MVSelectNet(observer.cfg.slot_dim).eval(), _StaleState(glance), 1, "mvselect_stale"), 1),
        (QPolicy(MVSelectNet(observer.cfg.slot_dim).eval(), glance, 2, "mvselect_seq", sequential=True), 2),
    ]
    for policy, budget in policies:
        result = run(observer, policy, store, episodes, budget)
        dead_answers = int((result.trace == UNAVAILABLE).sum())
        assert dead_answers > 0, policy.name                                          # the table has cameras that die; the check is not vacuous
        if budget == 1:
            assert requeried_known_dead(result.trace, lengths) == 0, policy.name
        else:                                                                         # two picks: a dead slot may be bought only when fewer than two others remain
            for e in range(len(episodes)):
                known = np.zeros(5, dtype=bool)
                for t in range(int(lengths[e])):
                    queried = result.trace[e, t] != NOT_QUERIED
                    if (~known).sum() >= budget:
                        assert not (queried & known).any(), (policy.name, e, t)
                    known |= result.trace[e, t] == UNAVAILABLE

    unmasked = learned_policy(observer, 1)
    unmasked.skip_dead = False
    assert requeried_known_dead(run(observer, unmasked, store, episodes).trace, lengths) > 0    # the mask is what prevents it


def test_exploration_never_buys_a_camera_known_to_be_dead(table, store, observer):
    """A selector is trained on histories collected by an exploring policy. Its random queries must skip cameras known to be
    dead, or the training histories contain purchases no deployed policy would ever make."""
    from cs2ab.models.selector import EpsilonGreedy

    episodes = np.arange(table.num_episodes)
    lengths = table.ep_len[episodes]
    assert requeried_known_dead(run(observer, S.RandomCamera(seed=4), store, episodes).trace, lengths) > 0     # unmasked random queries do it
    seen_slots = np.zeros(5, dtype=bool)
    for eps in (1.0, 0.5):
        result = run(observer, EpsilonGreedy(S.RoundRobin(skip_dead=True), eps, seed=4), store, episodes)
        assert int((result.trace == UNAVAILABLE).sum()) > 0
        assert requeried_known_dead(result.trace, lengths) == 0, eps
        seen_slots |= (result.trace != NOT_QUERIED).any((0, 1))
    assert seen_slots.all()                                                                                     # exploration still reaches every camera
    two = run(observer, EpsilonGreedy(S.RoundRobin(skip_dead=True), 1.0, seed=4), store, episodes, 2)
    for e in range(len(episodes)):
        known = np.zeros(5, dtype=bool)
        for t in range(int(lengths[e])):
            queried = two.trace[e, t] != NOT_QUERIED
            if (~known).sum() >= 2:
                assert not (queried & known).any(), (e, t)
            known |= two.trace[e, t] == UNAVAILABLE


# ---- the slot scorer treats the anonymous camera slots alike ---------------------------------------
@pytest.mark.parametrize("budget", [1, 2])
def test_slot_scorer_scores_follow_a_relabelling_of_the_cameras(observer, budget):
    """Renumbering the cameras must renumber the scores of the slot scorer and change nothing else."""
    from cs2ab.evaluation.rollout import candidate_sets

    features = SlotFeatures(observer)
    torch.manual_seed(7)
    scorer = SlotScorer(features.global_dim, features.slot_dim, budget, hidden=32).eval()
    x = torch.randn(6, features.global_dim + 5 * features.slot_dim)
    perm = torch.tensor([3, 0, 4, 1, 2])                                              # new slot i holds what old slot perm[i] held
    slots = x[:, features.global_dim:].view(6, 5, features.slot_dim)
    x_perm = torch.cat([x[:, : features.global_dim], slots[:, perm].flatten(1)], 1)
    sets = candidate_sets(budget)                                                     # [C, 5], new numbering
    old_numbers = torch.zeros_like(sets)
    old_numbers[:, perm] = sets                                                       # the same cameras under their old numbers
    index = torch.tensor([int((sets == row).all(1).nonzero()[0]) for row in old_numbers])
    with torch.no_grad():
        assert torch.allclose(scorer(x_perm), scorer(x)[:, index], atol=1e-5)
        assert not torch.allclose(scorer(x_perm), scorer(x), atol=1e-5)               # the relabelling is not the identity


def test_slot_features_put_each_camera_in_its_own_block(table, store, observer):
    """Every per-camera input of the slot scorer must sit in that camera's block: the layout is what makes the scorer symmetric."""
    from cs2ab.evaluation.rollout import NEVER

    features = SlotFeatures(observer)
    assert features.global_dim == observer.memory_dim - 5 * observer.n_traces + 14 and features.slot_dim == 7 + observer.n_traces
    seen = {}

    class Probe:
        def before_query(self, ctx, env, obs, state, tracker, side, targets):
            if ctx.t == 6:
                seen["ctx"], seen["x"] = ctx, features(ctx)

        def after_step(self, *args):
            pass

    store.detect_fn = lambda p: p[..., 0]
    rollout(observer, S.RoundRobin(skip_dead=True), store, np.arange(table.num_episodes), 1, amp=False, collector=Probe())
    ctx, x = seen["ctx"], seen["x"]
    assert x.shape[1] == features.global_dim + 5 * features.slot_dim
    block = x[:, features.global_dim:].view(-1, 5, features.slot_dim)
    assert torch.allclose(block[..., 0], torch.log1p(ctx.stale.float()) / 5.0)
    assert torch.equal(block[..., 2], ctx.dead.float()) and torch.equal(block[..., 4], (ctx.since_query >= NEVER).float())
    assert torch.equal(block[..., 6], (ctx.since_det >= NEVER).float())
    assert (block[..., 6] == 0).any()                                                 # some purchased frame did show a detection
    if observer.n_traces:
        assert torch.equal(block[..., 7:].flatten(1), ctx.memory.float()[:, -5 * observer.n_traces:])
    bookkeeping_only = SlotFeatures(observer, use_memory=False)
    assert bookkeeping_only(ctx).shape[1] == 14 + 5 * 5 and bookkeeping_only.global_dim == 14 and bookkeeping_only.slot_dim == 5
