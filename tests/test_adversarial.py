"""Adversarial review of the leakage guarantees and of the evaluation protocol.

Written by an independent reviewer before any result was reported. Two groups of tests:

* FINDINGS. Each test states a property the study relies on that the reviewed code did NOT have. They were
  delivered as strict expected failures; every one has since been fixed and its marker removed, so they now
  pass and guard the fix. Three were restated because the chosen fix differs from the one the original test
  assumed (noted in their docstrings); ``reports/review/ADVERSARIAL_REVIEW.md`` lists every finding and its fix.
* ATTACKS THAT DID NOT SUCCEED. Attempts to break a guarantee that held.

Everything runs on CPU on small synthetic tables. The few tests that read the real derived episode tables or the
ledger are skipped when those files are absent; none of them reads or writes the run registry.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cs2ab.baselines import schedules as S
from cs2ab.baselines.prior_work import GlanceState, MVSelectNet, QPolicy, QTrainConfig, SchedulerNet, SchedulerState, train_q_selector
from cs2ab.evaluation import removal as R
from cs2ab.evaluation.analysis import bootstrap_sums
from cs2ab.evaluation.rollout import VisibilityLabels, batch_rows, evaluate, rollout
from cs2ab.models.observer import BeliefObserver, ObserverConfig
from cs2ab.models.selector import (BOOK_DIM, GainCollector, ScoredPolicy, Scorer, SelectorConfig, SlotFeatures, SlotScorer, memory_features,
                                   train_gain_selector)
from cs2ab.models.train import TrainConfig, train_observer
from cs2ab.paths import CONFIGS, DERIVED, REPORTS
from cs2ab.replay.env import FRAME, NUM_SLOTS, UNAVAILABLE, BudgetedReplay, ReplayStore
from cs2ab.replay.sensors import privileged_tokens, token_layout
from tests.conftest import D, K, make_table

REAL_MAPS = sorted(p.name for p in DERIVED.glob("de_*") if (p / "episodes_v2.npz").exists()) if DERIVED.exists() else []
LEDGER_FILE = REPORTS / "ledger.jsonl"
STEP_ARRAYS = ("avail", "cam_alive", "Y", "enemy_region", "enemy_alive", "vis", "hidden_s", "team_fire", "enemy_fire")


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True, scope="module")
def single_cpu_thread():
    """Tiny tensors on a machine that is busy with experiments: one thread is several times faster than many."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def fresh(seed: int = 0, episodes: int = 12):
    """A new synthetic table and payload (labels are cached on the table object, so every variant gets its own)."""
    table = make_table(seed, episodes)
    payload = torch.randn(len(table.avail), 5, D, generator=torch.Generator().manual_seed(1))
    return table, payload


def small_observer(taus=(0.25, 4.0)) -> BeliefObserver:
    torch.manual_seed(3)
    return BeliefObserver(ObserverConfig(obs_dim=D, k=K, hidden=16, slot_dim=8, dropout=0.0, trace_taus=taus)).eval()


def random_scorer(observer, budget: int = 1, threshold: float | None = None, scorer: str = "mlp") -> ScoredPolicy:
    """A memory-conditioned selector with random weights: any dependence on a forbidden input moves its choices."""
    torch.manual_seed(5)
    if scorer == "slot":
        features = SlotFeatures(observer)
        net = SlotScorer(features.global_dim, features.slot_dim, budget, hidden=32)
        return ScoredPolicy(net, features, budget, name="random_slot_scorer", threshold=threshold)
    net = Scorer(observer.memory_dim + BOOK_DIM, {1: 5, 2: 10}[budget], hidden=32)
    return ScoredPolicy(net, memory_features, budget, name="random_scorer", threshold=threshold)


def run(observer, policy, store, episodes, budget: int = 1, **kwargs):
    return rollout(observer, policy, store, episodes, budget, keep_logits=True, keep_trace=True, amp=False, **kwargs)


def rows_of(table, split: str) -> np.ndarray:
    mask = np.zeros(len(table.avail), dtype=bool)
    for e in table.episodes_of(split):
        mask[int(table.ep_offset[e]): int(table.ep_offset[e]) + int(table.ep_len[e])] = True
    return mask


def scramble(table, payload: torch.Tensor, splits) -> None:
    """Overwrite every private array and every payload row of the given splits (in place)."""
    rng = np.random.default_rng(99)
    gen = torch.Generator().manual_seed(98)
    for split in splits:
        rows = rows_of(table, split)
        n = int(rows.sum())
        region = rng.integers(-1, K, (n, 5)).astype(np.int8)
        table.data["enemy_region"][rows] = region
        table.data["enemy_alive"][rows] = region >= 0
        table.data["Y"][rows] = ~table.data["Y"][rows]
        table.data["vis"][rows] = ((rng.random((n, 5, 5)) < 0.5) * 8).astype(np.uint8)
        table.data["hidden_s"][rows] = rng.choice([0.0, 3.0, np.inf], (n, 5)).astype(np.float32)
        for name in ("cam_region", "cam_pos", "cam_yaw"):
            if name in table.data:
                table.data[name][rows] = np.roll(table.data[name][rows], 1, axis=0)
        payload[torch.as_tensor(rows)] = torch.randn(n, 5, payload.shape[-1], generator=gen) * 7


def rich_table(seed: int = 0, episodes: int = 12):
    """The synthetic table plus the camera-pose columns the privileged token and the transition filter read."""
    table = make_table(seed, episodes)
    rng = np.random.default_rng(seed + 100)
    n = len(table.avail)
    table.data.update(
        cam_region=rng.integers(0, K, (n, 5)).astype(np.int8), cam_pos=rng.normal(0, 800, (n, 5, 3)).astype(np.float32),
        cam_yaw=rng.uniform(-180, 180, (n, 5)).astype(np.float32), cam_pitch=rng.uniform(-60, 60, (n, 5)).astype(np.float32),
        cam_flash=rng.uniform(0, 3, (n, 5)).astype(np.float32), cam_health=rng.integers(1, 101, (n, 5)).astype(np.float32))
    return table


def weights_of(module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in module.parameters()])


class SilentAfterRoundEnd(S.Policy):
    """Test instrument: buys what ``base`` buys on scored steps and nothing once the round is over.

    It reads the private round length on purpose; the point is the cost accounting, not the policy.
    """

    name = "silent_after_round_end"

    def __init__(self, base: S.Policy, live_by_row: np.ndarray):
        self.base, self.live = base, torch.as_tensor(np.asarray(live_by_row))

    def reset(self, batch, device):
        self.base.reset(batch, device)

    def select(self, ctx):
        return self.base.select(ctx) & (ctx.t < self.live.to(ctx.stale.device))[:, None]


class RowRank(S.Policy):
    """Uses nothing but its position in the batch: row i of B asks for slot floor(5 i / B)."""

    name = "row_rank"

    def select(self, ctx):
        batch = ctx.stale.shape[0]
        slot = torch.arange(batch, device=ctx.stale.device) * NUM_SLOTS // batch
        return torch.nn.functional.one_hot(slot, NUM_SLOTS).bool()


@pytest.fixture()
def scratch_registry(tmp_path, monkeypatch):
    """Redirect the run registry and the ledger to a temporary directory; nothing under the data root is touched."""
    from cs2ab import experiments as X
    from cs2ab.evaluation import registry

    monkeypatch.setattr(X, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(registry, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(registry, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(X, "RESUME", False)
    assert registry.RUNS == tmp_path / "runs" and X.RUNS == tmp_path / "runs" and registry.LEDGER.parent == tmp_path
    return tmp_path


def synthetic_track(X):
    table, payload = fresh()
    store = ReplayStore(table, payload, "synthetic")
    return X.Track("adversarial", "synthetic", table, store, detect_fn=lambda p: p[..., 0], privileged=True)


def cost_accounting_runs():
    table, payload = fresh()
    store = ReplayStore(table, payload, "synthetic")
    observer = small_observer()
    episodes = np.arange(table.num_episodes)
    rows = episodes[batch_rows(table, episodes)[0]]                                 # row order used inside rollout (one batch)
    full = run(observer, S.RoundRobin(), store, episodes)
    silent = run(observer, SilentAfterRoundEnd(S.RoundRobin(), table.ep_live[rows]), store, episodes)
    return table, episodes, full, silent


def table_with_death_cameras(seed: int = 0):
    """Synthetic table in which the last six frames of every camera that drops out are death-camera frames (not alive)."""
    table = make_table(seed)
    alive = table.data["avail"].copy()
    for e in range(table.num_episodes):
        lo, n = int(table.ep_offset[e]), int(table.ep_len[e])
        for slot in range(5):
            frames = np.flatnonzero(table.avail[lo: lo + n, slot])
            if len(frames) < n:
                alive[lo + frames[-6:], slot] = False
    table.data["cam_alive"] = alive
    return table


def control_composition(table, episodes, trace):
    """Counts describing where the matched-control deletions and the sighting deletions come from."""
    masks = R.removal_masks(table, episodes, trace, seed=0)
    out = dict(sightings=0, matched=0, delivered=0, matched_dead=0, sightings_dead=0, delivered_dead=0, matched_late=0, sightings_late=0)
    for i, e in enumerate(episodes):
        lo, n, live = int(table.ep_offset[e]), int(table.ep_len[e]), int(table.ep_live[e])
        delivered = trace[i, :n] & table.avail[lo: lo + n]
        dead = table.avail[lo: lo + n] & ~table.cam_alive[lo: lo + n]
        matched, sightings = masks["remove_matched"][i, :n], masks["remove_sightings"][i, :n]
        out["sightings"] += int(sightings.sum()); out["matched"] += int(matched.sum()); out["delivered"] += int(delivered.sum())
        out["matched_dead"] += int((matched & dead).sum()); out["sightings_dead"] += int((sightings & dead).sum())
        out["delivered_dead"] += int((delivered & dead).sum())
        out["matched_late"] += int(matched[live:].sum()); out["sightings_late"] += int(sightings[live:].sum())
    return out


def real_episode_arrays(map_name: str, names) -> dict:
    with np.load(DERIVED / map_name / "episodes_v2.npz", allow_pickle=False) as data:
        return {name: data[name] for name in names}


# =============================================================================================
# FINDINGS (properties the reviewed code did not have; fixed, now guarded by these tests)
# =============================================================================================
def test_reported_cost_covers_scored_steps_only():
    """Two policies that buy exactly the same frames on every scored step must report the same acquisition rate."""
    table, episodes, full, silent = cost_accounting_runs()
    scored_steps = int(table.ep_live[episodes].sum())
    assert full.cost["paid_per_step"] == pytest.approx(silent.cost["paid_per_step"]), (
        f"same scores, rate {full.cost['paid_per_step']:.3f} vs {silent.cost['paid_per_step']:.3f}; "
        f"{full.cost['decision_steps']} charged steps, {scored_steps} scored steps")
    assert full.cost["decision_steps"] == scored_steps


def test_real_test_split_is_charged_for_scored_steps_only():
    """Restated. The original test asserted that the recorded tail after the round end is under 1 % of the steps;
    it is 6-8 % in the data and stays in the replay. The fix is in the accounting: a rollout on a real test split
    reports cost over the scored steps and lists the recorded total separately."""
    if "de_dust2" not in REAL_MAPS:
        pytest.skip("derived data not available on this machine")
    from cs2ab.data_adapter.episodes import EpisodeTable

    table = EpisodeTable.load("de_dust2")
    episodes = table.episodes_of("test")[:40]
    store = ReplayStore(table, torch.zeros(len(table.avail), 5, 2, dtype=torch.float16), "zeros")
    torch.manual_seed(3)
    observer = BeliefObserver(ObserverConfig(obs_dim=2, k=int(table.k), hidden=8, slot_dim=4, dropout=0.0)).eval()
    result = rollout(observer, S.RoundRobin(), store, episodes, 1, amp=False)
    scored, recorded = int(table.ep_live[episodes].sum()), int(table.ep_len[episodes].sum())
    assert recorded > scored
    assert result.cost["decision_steps"] == scored and result.cost["decision_steps_recorded"] == recorded
    assert result.cost["paid_queries"] == scored and result.cost["paid_per_step"] == pytest.approx(1.0)
    assert result.cost["paid_queries_recorded"] == recorded


def test_sparse_stage_skips_selectors_that_are_defined_for_one_decision_per_step(scratch_registry):
    """Restated. The adapted Q-selectors are trained and defined for one decision per step; instead of letting them
    run untrained at thinned rates, the sparse stage leaves them out and logs that it did (it used to raise)."""
    from cs2ab import experiments as X
    from cs2ab.evaluation import registry

    track = synthetic_track(X)
    torch.manual_seed(0)
    observer = small_observer()
    policy = QPolicy(SchedulerNet(SchedulerState.dim).eval(), SchedulerState(), 1, "sharma_reacquire")
    assert policy.supports_sparse is False and S.RoundRobin().supports_sparse is True
    X.stage_sparse(track, observer, {"sharma_reacquire": (policy, 1), "last_frame_salience": (S.SalienceLastFrame(track.detect_fn), 1)},
                   seed=0, name="obs", rates=(2,))
    stored = registry.list_results(track.experiment)
    assert stored == [X.tag_of(0, "obs", "last_frame_salience", 1, 2)]
    rows = [json.loads(line) for line in registry.LEDGER.read_text(encoding="utf-8").splitlines()]
    assert any(r["kind"] == "sparse_skipped" and r["policies"] == ["sharma_reacquire"] for r in rows)
    with pytest.raises(ValueError):                                                   # the guard itself stays in place
        rollout(observer, policy, track.store, np.arange(track.table.num_episodes), 1, every=2, amp=False)


def test_no_smoke_run_scores_the_test_split_after_the_freeze(scratch_registry):
    """Restated. Before the freeze, smoke runs on the development map scored its test split (58 ledger rows; that
    history is kept and is the reason de_dust2 is reported as the development map). The property that can hold from
    the freeze on: a smoke configuration scores validation, and the ledger shows no later smoke row on a test split."""
    from cs2ab import experiments as X

    track = synthetic_track(X)
    X.EVAL_SPLIT = "val"                                                              # what scripts/run_track.py --quick sets
    try:
        row = X.run_eval(track, X.tag_of(0, "obs", "round_robin_alive", 1), small_observer(), S.RoundRobin(skip_dead=True), 1, verbose=False)
    finally:
        X.EVAL_SPLIT = "test"
    assert row["split"] == "val"
    sums, _, _ = X.load_result(track.experiment, X.tag_of(0, "obs", "round_robin_alive", 1))
    assert np.array_equal(sums.episodes, track.table.episodes_of("val"))

    freeze = CONFIGS / "protocol_freeze.json"
    if not (LEDGER_FILE.exists() and freeze.exists()):
        pytest.skip("no ledger or no freeze record on this machine")
    frozen_at = json.loads(freeze.read_text())["frozen_at"]
    rows = [json.loads(line) for line in LEDGER_FILE.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    hits = [r for r in rows if r.get("kind") == "evaluation" and "_smoke/" in str(r.get("experiment")) and r.get("split") == "test"
            and r.get("time", "") >= frozen_at]
    assert not hits, f"{len(hits)} test-split evaluations logged by smoke runs after the freeze"


def test_matched_control_is_drawn_from_living_cameras_like_the_sightings():
    table = table_with_death_cameras()
    episodes = np.arange(table.num_episodes)
    trace = np.zeros((len(episodes), int(table.ep_len.max()), 5), dtype=bool)
    for i, e in enumerate(episodes):
        trace[i, : int(table.ep_len[e])] = True
    c = control_composition(table, episodes, trace)
    assert c["sightings"] > 0 and c["sightings_dead"] == 0
    assert c["matched_dead"] == 0, c
    assert c["matched_late"] == 0 and c["sightings_late"] == 0, c                    # and from scored steps only


def test_real_matched_control_does_not_over_sample_death_camera_frames():
    if not REAL_MAPS:
        pytest.skip("derived data not available on this machine")
    from cs2ab.data_adapter.episodes import EpisodeTable

    table = EpisodeTable.load("de_dust2" if "de_dust2" in REAL_MAPS else REAL_MAPS[0])
    episodes = table.episodes_of("test")
    trace = np.zeros((len(episodes), int(table.ep_len[episodes].max()), 5), dtype=bool)
    for i, e in enumerate(episodes):
        n = int(table.ep_len[e])
        trace[i, np.arange(n), np.arange(n) % 5] = True                             # one camera per step, cycling
    c = control_composition(table, episodes, trace)
    share_matched, share_delivered = c["matched_dead"] / max(c["matched"], 1), c["delivered_dead"] / max(c["delivered"], 1)
    assert c["sightings_dead"] == 0
    assert share_matched <= 2.0 * share_delivered, {**c, "share_matched": round(share_matched, 4), "share_delivered": round(share_delivered, 4)}


def test_removal_rows_keep_their_uncalibrated_scores(scratch_registry):
    from cs2ab import experiments as X
    from cs2ab.evaluation.registry import load_result

    track = synthetic_track(X)
    X.stage_removal(track, small_observer(), {"round_robin_alive": (S.RoundRobin(skip_dead=True), 1)}, seed=0, name="obs", resets=(4,))
    calibrated, raw, meta = load_result(track.experiment, X.tag_of(0, "obs", "round_robin_alive+intact", 1))
    assert abs(meta["calibrator"]["a_now"] - 1.0) > 1e-3                            # the calibrator is not the identity here
    assert not np.allclose(raw.brier_now, calibrated.brier_now)


def test_random_baseline_does_not_depend_on_batching():
    table, payload = fresh()
    store = ReplayStore(table, payload, "synthetic")
    observer = small_observer()
    episodes = np.arange(table.num_episodes)
    one = run(observer, S.RandomCamera(seed=11), store, episodes, batch_size=512)
    many = run(observer, S.RandomCamera(seed=11), store, episodes, batch_size=5)
    assert np.array_equal(one.trace, many.trace)
    other_seed = run(observer, S.RandomCamera(seed=12), store, episodes, batch_size=512)
    assert not np.array_equal(one.trace, other_seed.trace)
    picks = (one.trace != 0).reshape(-1, 5).sum(0) / (one.trace != 0).sum()          # each slot is drawn about one time in five
    assert picks.min() > 0.12 and picks.max() < 0.28


def test_batch_position_says_nothing_about_how_long_the_episode_lasts():
    table, payload = fresh()
    store = ReplayStore(table, payload, "synthetic")
    episodes = np.arange(table.num_episodes)
    result = run(small_observer(), RowRank(), store, episodes)
    first_slot = (result.trace[:, 0] != 0).argmax(1)
    lengths = table.ep_len[episodes]
    assert lengths[first_slot == 0].min() < lengths[first_slot == 4].max()


def test_token_cannot_be_filtered_by_the_length_of_a_visibility_run():
    """Restated. ``privileged_tokens`` had a ``min_run`` option that filtered detections by ``vis_run``, a run length
    over earlier 32 Hz frames that were never purchased. No shipped track used it; the option was removed, and the
    token does not change when that array does."""
    table = make_table()
    with pytest.raises(TypeError):
        privileged_tokens(table, "det", min_run=2)
    table.data["vis_run"] = np.full(table.vis.shape, 3, dtype=np.uint8)
    base = privileged_tokens(table, "det")
    table.data["vis_run"] = np.ones(table.vis.shape, dtype=np.uint8)                # same current frames, different past
    assert float(base.float().abs().sum()) > 0
    assert torch.equal(base, privileged_tokens(table, "det"))


def test_sighting_labels_cannot_be_collected_from_a_deploy_rollout():
    """The gain labels are refused outside their declared mode (see the gating test below); the sighting labels are not."""
    from cs2ab.models.selector import SightCollector, SightingLabels

    table, payload = fresh()
    store = ReplayStore(table, payload, "synthetic")
    observer = small_observer()
    collected = {}
    for split in ("val", "test"):
        collector = SightCollector(memory_features, SightingLabels(table), None, 1.0)
        try:
            rollout(observer, S.RoundRobin(), store, table.episodes_of(split), 1, mode="deploy", collector=collector)
        except PermissionError:
            pass
        collected[split] = sum(len(y) for y in collector.y)
    assert collected == {"val": 0, "test": 0}, f"(history features, private sighting label) pairs harvested in deploy mode: {collected}"
    env = BudgetedReplay(store, table.episodes_of("test"), 1, mode="deploy")
    with pytest.raises(PermissionError):
        VisibilityLabels(table).current(env)


@pytest.mark.parametrize("script", ["confirm.py", "freeze_protocol.py", "analyze.py", "coverage.py", "gain_audit.py", "headroom.py", "reliability.py", "run_track.py"])
def test_analysis_scripts_import(script):
    """The map-replication script imported a name from the wrong module and could not run; every analysis script is imported here."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / script
    spec = importlib.util.spec_from_file_location(f"{path.stem}_under_test", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_the_confirmatory_analysis_names_exactly_the_maps_that_have_data():
    if not REAL_MAPS:
        pytest.skip("derived data not available on this machine")
    from cs2ab.protocol import CONFIRMATORY_MAPS, DEVELOPMENT_MAP

    assert sorted([DEVELOPMENT_MAP, *CONFIRMATORY_MAPS]) == REAL_MAPS
    assert DEVELOPMENT_MAP not in CONFIRMATORY_MAPS


# =============================================================================================
# ATTACKS THAT DID NOT SUCCEED
# =============================================================================================
def test_frames_bought_after_the_last_scored_step_cannot_change_any_score():
    """Companion of the cost finding: the purchases that differ between the two runs are pure cost."""
    table, episodes, full, silent = cost_accounting_runs()
    for i, e in enumerate(episodes):
        live = int(table.ep_live[e])
        assert np.array_equal(full.trace[i, :live], silent.trace[i, :live]) and not silent.trace[i, live:].any()
    assert int((full.trace != 0).sum()) > int((silent.trace != 0).sum())
    for name in ("brier_now", "logloss_now", "brier_fut", "logloss_fut", "cells_now", "cells_fut"):
        assert np.array_equal(getattr(full.sums, name), getattr(silent.sums, name))


@pytest.mark.parametrize("scorer", ["mlp", "slot"])
@pytest.mark.parametrize("budget", [1, 2])
def test_outputs_do_not_depend_on_the_availability_of_unqueried_cameras(budget, scorer):
    """No all-camera availability vector: flipping the existence of every frame that was not asked for changes nothing."""
    table, payload = fresh()
    observer = small_observer()
    episodes = np.arange(table.num_episodes)
    base = run(observer, random_scorer(observer, budget, scorer=scorer), ReplayStore(table, payload.clone(), "a"), episodes, budget)
    other_table, _ = fresh()
    asked = np.zeros((len(table.avail), 5), dtype=bool)
    for i, e in enumerate(episodes):
        lo, n = int(table.ep_offset[e]), int(table.ep_len[e])
        asked[lo: lo + n] = base.trace[i, :n] != 0
    other_table.data["avail"] = np.where(asked, table.avail, ~table.avail)
    other_table.data["cam_alive"] = other_table.data["avail"].copy()
    assert (other_table.avail != table.avail).mean() > 0.5
    other = run(observer, random_scorer(observer, budget, scorer=scorer), ReplayStore(other_table, payload.clone(), "b"), episodes, budget)
    assert np.array_equal(base.trace, other.trace)
    assert np.array_equal(base.logit_now, other.logit_now) and np.array_equal(base.logit_fut, other.logit_fut)


@pytest.mark.parametrize("scorer", ["mlp", "slot"])
def test_outputs_do_not_depend_on_when_the_round_ends(scorer):
    table, payload = fresh()
    observer = small_observer()
    episodes = np.arange(table.num_episodes)
    base = run(observer, random_scorer(observer, scorer=scorer), ReplayStore(table, payload.clone(), "a"), episodes)
    other_table, _ = fresh()
    other_table.data["ep_live"] = table.ep_live - 7
    other = run(observer, random_scorer(observer, scorer=scorer), ReplayStore(other_table, payload.clone(), "b"), episodes)
    assert np.array_equal(base.trace, other.trace) and np.array_equal(base.logit_now, other.logit_now)
    assert not np.array_equal(base.sums.cells_now, other.sums.cells_now)             # only the evaluator noticed


def test_sparse_gated_and_sequential_policies_are_scored_on_the_same_cells():
    table, payload = fresh()
    store = ReplayStore(table, payload, "synthetic")
    observer = small_observer()
    episodes = np.arange(table.num_episodes)
    torch.manual_seed(0)
    sequential = QPolicy(MVSelectNet(observer.cfg.slot_dim).eval(), GlanceState(observer), 2, "mvselect_seq", sequential=True)
    configs = [(S.NoQuery(), 1, 1), (S.RoundRobin(skip_dead=True), 1, 4), (random_scorer(observer, threshold=0.0), 1, 1),
               (random_scorer(observer, threshold=1e9), 1, 1), (sequential, 2, 1), (S.AllCameras(), 5, 5),
               (random_scorer(observer, threshold=1e9, scorer="slot"), 1, 1)]
    expected = table.ep_live[episodes] * K
    bought = []
    for policy, budget, every in configs:
        result = run(observer, policy, store, episodes, budget, every=every)
        assert np.array_equal(result.sums.cells_now, expected)
        assert np.array_equal(result.sums.cells_fut, (table.ep_live[episodes] - 4) * K)
        assert int((result.trace != 0).sum(-1).max()) <= budget                       # the sequential relaxation stays inside the budget
        bought.append(int((result.trace != 0).sum()))
    assert bought[0] == 0 and bought[3] == 0 and bought[6] == 0 and 0 < bought[2] <= int(table.ep_len[episodes].sum()) < bought[4]


def test_label_generation_and_peeks_stay_gated_inside_the_rollout_loop():
    table, payload = fresh()
    store = ReplayStore(table, payload, "synthetic")
    observer = small_observer()
    train, val, test = (table.episodes_of(s) for s in ("train", "val", "test"))
    for episodes in (val, test, np.concatenate([train, test[:1]])):
        with pytest.raises(PermissionError):
            rollout(observer, S.RoundRobin(), store, episodes, 1, mode="label_generation")
    collector = GainCollector(memory_features, 1, horizon=2, continuation=S.RoundRobin())
    for episodes in (train, val, test):                                               # counterfactual branches need a declared mode
        with pytest.raises(PermissionError):
            rollout(observer, S.RoundRobin(), store, episodes, 1, mode="deploy", collector=collector)
    assert not collector.x


def test_calibration_reads_validation_labels_and_never_test_labels():
    def calibrator_for(splits):
        table, payload = fresh()
        clean = payload.clone()
        scramble(table, payload, splits)
        store = ReplayStore(table, clean, "synthetic")                               # labels scrambled, frames untouched
        observer = small_observer()
        result, calibrator = evaluate(observer, S.RoundRobin(skip_dead=True), store, table, 1, with_strata=False)
        return calibrator.to_dict(), result.sums.brier_now

    base, base_score = calibrator_for(())
    test_changed, test_score = calibrator_for(("test",))
    val_changed, _ = calibrator_for(("val",))
    assert base == test_changed and not np.allclose(base_score, test_score)
    assert base != val_changed


def test_selector_and_observer_training_ignore_everything_in_the_test_split():
    """Bit-identical trained weights when all test labels, visibility flags and frames are overwritten."""
    def trained(splits):
        table, payload = fresh(episodes=16)
        scramble(table, payload, splits)
        store = ReplayStore(table, payload, "synthetic")
        store.detect_fn = lambda p: p[..., 0]
        observer = small_observer()
        out = {}
        for scorer in ("slot", "mlp"):
            cfg = SelectorConfig(budget=1, horizon=2, rounds=1, sample_prob=1.0, hidden=16, slot_hidden=16, epochs=1, scorer=scorer)
            gain, _ = train_gain_selector(observer, store, table, cfg, S.RoundRobin(skip_dead=True), verbose=False)
            assert isinstance(gain.scorer, SlotScorer if scorer == "slot" else Scorer)
            out[f"gain_{scorer}"] = weights_of(gain.scorer)
        for kind in ("sharma_reacquire", "mvselect_stale"):
            policy, _ = train_q_selector(observer, store, table, QTrainConfig(kind=kind, budget=1, rounds=1, steps_per_round=3, batch=64),
                                         verbose=False, batch_size=8)
            out[kind] = weights_of(policy.net)
        cfg = ObserverConfig(obs_dim=D, k=K, hidden=16, slot_dim=8, dropout=0.0, trace_taus=(0.25, 4.0))
        tuned, _ = train_observer(store, cfg, TrainConfig(steps=4, batch=6, eval_every=2, amp=False, warmup=2), verbose=False)
        out["observer"] = weights_of(tuned)
        return out

    base, test_changed, train_changed = trained(()), trained(("test",)), trained(("train",))
    for name in base:
        assert torch.equal(base[name], test_changed[name]), name
    assert not torch.equal(base["gain_slot"], train_changed["gain_slot"])            # the overwrite itself is effective
    assert not torch.equal(base["gain_mlp"], train_changed["gain_mlp"])
    assert not torch.equal(base["observer"], train_changed["observer"])


def test_sighting_forecaster_trains_without_the_test_split_and_deploys_without_labels():
    """The selector family that was added last is fitted from PRIVATE visibility labels; they must stay in training."""
    from cs2ab.models.selector import SightConfig, train_sight_selector

    def trained(splits):
        table, payload = fresh(episodes=16)
        scramble(table, payload, splits)
        store = ReplayStore(table, payload, "synthetic")
        observer = small_observer()
        policy, log = train_sight_selector(observer, store, table, SightConfig(budget=1, rounds=1, hidden=16, epochs=2),
                                           S.RoundRobin(skip_dead=True), verbose=False, name="sight_new")
        return observer, policy, weights_of(policy.scorer), log

    observer, policy, base, log = trained(())
    assert 0.0 < log[0]["label_rate"] < 1.0                                          # the labels carry something to learn from
    assert torch.equal(base, trained(("test",))[2])
    assert not torch.equal(base, trained(("train",))[2])                             # the overwrite itself is effective

    # Deployed on test episodes whose private arrays are overwritten while the frames stay as they were:
    # same purchases, same forecasts, different scores.
    table, payload = fresh(episodes=16)
    episodes = table.episodes_of("test")
    clean = run(observer, policy, ReplayStore(table, payload.clone(), "a"), episodes)
    other_table, throwaway = fresh(episodes=16)
    scramble(other_table, throwaway, ("test",))
    tampered = run(observer, policy, ReplayStore(other_table, payload.clone(), "b"), episodes)
    assert (clean.trace != 0).any()
    assert np.array_equal(clean.trace, tampered.trace)
    assert np.array_equal(clean.logit_now, tampered.logit_now) and np.array_equal(clean.logit_fut, tampered.logit_fut)
    assert not np.allclose(clean.sums.brier_now, tampered.sums.brier_now)


def test_prior_and_transition_filter_are_fitted_on_training_rows_only(monkeypatch):
    from cs2ab.baselines import priors

    centers = np.random.default_rng(7).normal(0, 800, (K, 3)).astype(np.float32)
    monkeypatch.setattr(priors.RegionMap, "load", staticmethod(lambda name: SimpleNamespace(centers=centers)))

    def fitted(splits):
        table = rich_table()
        scramble(table, torch.zeros(len(table.avail), 5, D), splits)
        prior, filt = priors.TimePrior(table), priors.TransitionFilter(table)
        return {"p_now": prior.p_now, "p_fut": prior.p_fut, "A": filt.A, "init": filt.init, "detect": filt.detect}

    base, held_out_changed, train_changed = fitted(()), fitted(("val", "test")), fitted(("train",))
    for name in base:
        assert torch.equal(base[name], held_out_changed[name]), name
        assert not torch.equal(base[name], train_changed[name]), name


def test_privileged_token_of_a_frame_reads_only_that_frame():
    table = rich_table()
    base = privileged_tokens(table, "full")
    n = len(table.avail)
    rng = np.random.default_rng(3)

    # (a) no other time: shuffling the step axis shuffles the tokens and nothing else
    order = rng.permutation(n)
    shuffled = rich_table()
    for name, value in table.data.items():
        if not name.startswith("ep_") and np.ndim(value) > 0 and len(value) == n:
            shuffled.data[name] = value[order]
    assert torch.equal(privileged_tokens(shuffled, "full"), base[order])

    # (b) no other camera: rewriting everything camera 0 sees or is leaves the other four tokens untouched
    other = rich_table()
    for name in ("cam_region", "cam_pos", "cam_yaw", "cam_pitch", "cam_flash", "cam_health", "cam_alive", "avail"):
        other.data[name][:, 0] = np.roll(table.data[name][:, 0], 5, axis=0)
    other.data["vis"][:, 0] = ((rng.random((n, 5)) < 0.5) * 8).astype(np.uint8)
    changed = privileged_tokens(other, "full")
    assert torch.equal(changed[:, 1:], base[:, 1:]) and not torch.equal(changed[:, 0], base[:, 0])

    # (c) no hidden-opponent channel: moving every opponent that no living camera sees changes the labels, not one token
    moved = rich_table()
    seen = ((table.vis & 8) > 0) & table.cam_alive[:, :, None] & table.enemy_alive[:, None, :]
    unseen = table.enemy_alive & ~seen.any(1)
    moved.data["enemy_region"] = np.where(unseen, (table.enemy_region.astype(np.int64) + 1) % K, table.enemy_region).astype(np.int8)
    assert unseen.sum() > 0
    assert torch.equal(privileged_tokens(moved, "full"), base)


def test_private_visibility_labels_follow_the_slot_relabelling():
    table, payload = fresh()
    store = ReplayStore(table, payload, "synthetic")
    episodes = np.arange(table.num_episodes)
    perm = torch.argsort(torch.rand(len(episodes), 5, generator=torch.Generator().manual_seed(2)), dim=1)
    labels = VisibilityLabels(table)
    plain = BudgetedReplay(store, episodes, 5, mode="oracle_diagnostic")
    relabelled = BudgetedReplay(store, episodes, 5, mode="oracle_diagnostic", slot_perm=perm)
    everything = torch.ones(len(episodes), 5, dtype=torch.bool)
    for _ in range(12):
        assert torch.equal(labels.current(relabelled), labels.current(plain).gather(1, perm))
        _, r0 = plain.query(everything)
        _, r1 = relabelled.query(everything)
        assert torch.equal(r1, r0.gather(1, perm))
        shows = labels.current(plain) > 0
        assert not (shows & (r0 != FRAME)).any()                                     # a camera never "shows" an opponent without a frame
        plain.advance(); relabelled.advance()


def test_hierarchical_bootstrap_resamples_whole_matches_then_whole_rounds():
    matches, rounds = 4, 3
    match_of = np.repeat(np.arange(matches), 2 * rounds)
    round_of = np.tile(np.repeat(np.arange(rounds), 2), matches)
    n = len(match_of)
    boot = bootstrap_sums(match_of, round_of, {f"e{i}": np.eye(n)[i] for i in range(n)}, n_boot=300, seed=0)
    weight = np.stack([boot[f"e{i}"] for i in range(n)], 1)                          # [301, n] multiplicity of every episode
    assert np.array_equal(weight[0], np.ones(n))                                     # index 0 is the unresampled total
    reps = weight[1:]
    assert np.array_equal(reps[:, 0::2], reps[:, 1::2])                              # both sides of a round always travel together
    per_match = reps.reshape(-1, matches, 2 * rounds).sum(2)
    assert (per_match % (2 * rounds) == 0).all() and (per_match.sum(1) == n).all()   # a drawn match brings all of its rounds' worth
    assert (per_match == 0).any() and (reps > 2).any()                               # matches and rounds are both resampled


def test_interval_coverage_with_five_matches_depends_on_the_unknown_match_effect():
    """Not a defect of the code path, a limit of the design: with five test matches the nominal 95 % interval of the
    hierarchical percentile bootstrap covers a true zero difference far too rarely when match effects dominate and too
    often when there are none. The statement "95 %" cannot be verified per map."""
    def coverage(sd_match: float, sd_round: float, trials: int = 240, n_boot: int = 200) -> float:
        rng = np.random.default_rng(0)
        n_matches, rounds = 5, 17
        match_of = np.repeat(np.arange(n_matches), 2 * rounds)
        round_of = np.tile(np.repeat(np.arange(rounds), 2), n_matches)
        hits = 0
        for trial in range(trials):
            diff = rng.normal(0, sd_match, n_matches)[match_of] + np.repeat(rng.normal(0, sd_round, n_matches * rounds), 2)
            boot = bootstrap_sums(match_of, round_of, {"n": diff, "d": np.ones(len(diff))}, n_boot=n_boot, seed=trial)
            lo, hi = np.quantile((boot["n"] / boot["d"])[1:], [0.025, 0.975])
            hits += int(lo <= 0.0 <= hi)
        return hits / trials

    assert coverage(1.0, 1e-4) < 0.90
    assert coverage(0.0, 1.0) > 0.95


def test_no_two_real_matches_share_a_round_signature_across_splits():
    """A duplicated demo under two match ids would put one match into two splits; round-length sequences would repeat."""
    if not REAL_MAPS:
        pytest.skip("derived data not available on this machine")
    for name in REAL_MAPS:
        d = real_episode_arrays(name, ("ep_match", "ep_len", "ep_live", "ep_side", "ep_f0", "match_split"))
        signature = {}
        for m in np.unique(d["ep_match"]):
            rows = np.flatnonzero((d["ep_match"] == m) & (d["ep_side"] == 2))
            signature.setdefault((tuple(d["ep_len"][rows].tolist()), tuple(d["ep_live"][rows].tolist())), []).append(int(m))
        assert all(len(v) == 1 for v in signature.values()), name
        lives = {int(m): d["ep_live"][(d["ep_match"] == m) & (d["ep_side"] == 2)] for m in np.unique(d["ep_match"])}
        ids = sorted(lives)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                width = min(len(lives[a]), len(lives[b]))
                same = int((lives[a][:width] == lives[b][:width]).sum())
                assert same < 0.5 * width, (name, a, b, same, width)


# =============================================================================================
# SECOND REVIEW: fairness of the comparisons, before the protocol was frozen
# =============================================================================================
def token_track(X, monkeypatch, episodes: int = 12):
    """A scratch track in the privileged-token layout, which the two classical trackers can read."""
    from cs2ab.baselines import priors

    centers = np.random.default_rng(7).normal(0, 800, (K, 3)).astype(np.float32)
    monkeypatch.setattr(priors.RegionMap, "load", staticmethod(lambda name: SimpleNamespace(centers=centers)))
    table = rich_table(episodes=episodes)
    store = ReplayStore(table, privileged_tokens(table, "full"), "priv_full")
    layout = token_layout(K)
    detect = lambda p: p[..., layout["nvis"]] * 5.0                                    # noqa: E731
    store.detect_fn = detect
    return X.Track("priv_full", "synthetic", table, store, detect_fn=detect, privileged=True, det_start=layout["det"].start)


def test_classical_baselines_are_tuned_on_the_score_they_are_judged_by(scratch_registry, monkeypatch):
    """The persistence rule and the transition filter must get the parameters that minimise the reported validation score
    (Brier after validation recalibration, both heads), separately for every acquisition setting they are compared in."""
    from cs2ab import experiments as X
    from cs2ab.baselines.priors import Persistence, TimePrior, TransitionFilter
    from cs2ab.evaluation.metrics import aggregate
    from cs2ab.evaluation.registry import load_result

    grid = {"tau": (3.0, 12.0, 48.0), "hit": (0.8, 0.9), "miss_power": (0.35, 1.0), "det_gain": (1.0, 2.3),
            "det_threshold_privileged": (0.0,), "det_threshold_visual": (0.5,)}
    monkeypatch.setattr(X, "CLASSICAL_GRID", grid)
    track = token_track(X, monkeypatch)
    table, store = track.table, track.store
    X.stage_classical(track)
    events = [json.loads(line) for line in (scratch_registry / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    tuned = {e["setting"]: e for e in events if e["kind"] == "tune_classical"}
    assert set(tuned) == {"round_robin_alive_k1", "round_robin_alive_k2", "all_five_k5"}

    def judged(observer, policy, budget) -> tuple:
        """The reporting path, pointed at validation: calibrate on validation, score validation."""
        scores = aggregate(evaluate(observer, policy, store, table, budget, split="val", with_strata=False)[0].sums)
        return scores["brier_now"], scores["brier_fut"]

    prior = TimePrior(table)
    for policy, budget in ((S.RoundRobin(skip_dead=True), 1), (S.AllCameras(), 5)):
        event = tuned[f"{policy.name}_k{budget}"]
        # persistence: brute force over every (hit, tau for the current head, tau for the forecast head)
        best = {}
        for hit in grid["hit"]:
            per_tau = [judged(Persistence(prior, tau_now=tau, tau_fut=tau, hit=hit), policy, budget) for tau in grid["tau"]]
            best[hit] = min(s[0] for s in per_tau) + min(s[1] for s in per_tau)
        assert event["persistence_val_score"] == pytest.approx(min(best.values()), rel=1e-4)
        chosen = Persistence(prior, tau_now=event["persistence_tau_now"], tau_fut=event["persistence_tau_fut"], hit=event["persistence_hit"])
        assert sum(judged(chosen, policy, budget)) == pytest.approx(min(best.values()), rel=1e-4)        # one rule with two forgetting times reaches it
        # filter: brute force over every (weight of negative evidence, intensity of a sighting)
        scores = {(power, gain): sum(judged(TransitionFilter(table, miss_power=power, det_gain=gain), policy, budget))
                  for power in grid["miss_power"] for gain in grid["det_gain"]}
        assert event["filter_val_score"] == pytest.approx(min(scores.values()), rel=1e-4)
        assert scores[(event["filter_miss_power"], event["filter_det_gain"])] == pytest.approx(min(scores.values()), rel=1e-4)
        assert len(set(round(v, 7) for v in scores.values())) > 1                                         # the two parameters matter on this table
        # what is stored is what was chosen, and picks on the edge of the grid are flagged
        row_p = load_result(track.experiment, X.tag_of("x", "persistence", policy.name, budget))[2]
        row_f = load_result(track.experiment, X.tag_of("x", "filter", policy.name, budget))[2]
        assert (row_p["tau_now"], row_p["tau_fut"], row_p["hit"]) == (event["persistence_tau_now"], event["persistence_tau_fut"], event["persistence_hit"])
        assert (row_f["miss_power"], row_f["det_gain"]) == (event["filter_miss_power"], event["filter_det_gain"])
        assert row_p["split"] == row_f["split"] == "test"
        edges = event["pick_on_grid_edge"]
        assert edges["persistence_tau_now"] == (event["persistence_tau_now"] in (3.0, 48.0)) and edges["persistence_hit"] is True
        assert edges["filter_miss_power"] is True and edges["persistence_det_threshold"] is False        # a grid of one value has no edge


def test_classical_tuning_for_visual_readouts_searches_the_threshold_again_at_the_chosen_parameters(scratch_registry, monkeypatch):
    """Probabilistic read-outs get a sighting threshold. It is chosen at the default strength first and searched again at the
    chosen parameters, so the stored pick is at least as good as every candidate on both passes."""
    from cs2ab import experiments as X
    from cs2ab.baselines.priors import Persistence, TimePrior, TransitionFilter
    from cs2ab.evaluation.metrics import aggregate

    grid = {"tau": (3.0, 24.0), "hit": (0.9,), "hit_visual": (0.5, 0.9), "miss_power": (1.0,), "miss_power_visual": (0.35, 1.0), "det_gain": (0.5, 1.0),
            "det_threshold_privileged": (0.0,), "det_threshold_visual": (0.1, 0.5)}
    monkeypatch.setattr(X, "CLASSICAL_GRID", grid)
    track = token_track(X, monkeypatch)
    track.privileged = False                                    # same tokens, tuned as a probabilistic read-out
    table, store = track.table, track.store
    X.stage_classical(track)
    events = [json.loads(line) for line in (scratch_registry / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    tuned = {e["setting"]: e for e in events if e["kind"] == "tune_classical"}
    assert set(tuned) == {"round_robin_alive_k1", "round_robin_alive_k2", "all_five_k5"}

    def judged(observer, policy, budget) -> tuple:
        scores = aggregate(evaluate(observer, policy, store, table, budget, split="val", with_strata=False)[0].sums)
        return scores["brier_now"], scores["brier_fut"]

    prior = TimePrior(table)
    policy, budget = S.RoundRobin(skip_dead=True), 1
    event = tuned[f"{policy.name}_k{budget}"]
    assert event["persistence_hit"] in grid["hit_visual"] and event["persistence_det_threshold"] in grid["det_threshold_visual"]
    assert event["filter_det_threshold"] in grid["det_threshold_visual"]

    def persistence_score(hit, threshold) -> float:
        per_tau = [judged(Persistence(prior, tau_now=tau, tau_fut=tau, hit=hit, det_threshold=threshold), policy, budget) for tau in grid["tau"]]
        return min(s[0] for s in per_tau) + min(s[1] for s in per_tau)

    picked = event["persistence_val_score"]
    assert picked == pytest.approx(persistence_score(event["persistence_hit"], event["persistence_det_threshold"]), rel=1e-4)
    for threshold in grid["det_threshold_visual"]:                 # both passes over the threshold
        assert picked <= persistence_score(0.9, threshold) * (1 + 1e-4)
        assert picked <= persistence_score(event["persistence_hit"], threshold) * (1 + 1e-4)

    def filter_score(power, gain, threshold) -> float:
        return sum(judged(TransitionFilter(table, miss_power=power, det_gain=gain, det_threshold=threshold), policy, budget))

    picked = event["filter_val_score"]
    assert picked == pytest.approx(filter_score(event["filter_miss_power"], event["filter_det_gain"], event["filter_det_threshold"]), rel=1e-4)
    for threshold in grid["det_threshold_visual"]:
        assert picked <= filter_score(event["filter_miss_power"], event["filter_det_gain"], threshold) * (1 + 1e-4)
        for power in grid["miss_power_visual"]:
            assert picked <= filter_score(power, 1.0, threshold) * (1 + 1e-4)
    assert event["filter_miss_power"] in grid["miss_power_visual"]
    assert event["pick_on_grid_edge"]["persistence_hit"] is True          # a grid of two values has only edges


def test_filter_sighting_gain_changes_what_a_sighting_adds_and_nothing_else(monkeypatch):
    from cs2ab import experiments as X
    from cs2ab.baselines.priors import TransitionFilter

    table = token_track(X, monkeypatch).table
    base, strong = TransitionFilter(table), TransitionFilter(table, det_gain=2.3)
    for name in ("A", "A4", "init", "detect"):
        assert torch.equal(getattr(base, name), getattr(strong, name)), name                # no fitted table depends on the gain
    layout = token_layout(K)
    rows = np.arange(0, len(table.avail), 3)
    frames = privileged_tokens(table, "full")[torch.as_tensor(rows)].float()
    avail = torch.as_tensor(table.avail[rows])
    response = torch.where(avail, FRAME, UNAVAILABLE)
    side = torch.zeros(len(rows), dtype=torch.long)
    (now_a, fut_a, state_a), (now_b, fut_b, state_b) = (f.step(frames, response, side, f.init_state(len(rows), "cpu")) for f in (base, strong))
    living = avail & (frames[..., layout["alive"]] > 0.5)
    counts = (frames[..., layout["det"]] * living[..., None]).max(1).values                 # [rows, K]: sighted opponents per region, largest count over cameras
    sighted = counts > 0
    assert sighted.any() and (~sighted).any()
    assert torch.allclose(state_b["lam"] - state_a["lam"], 1.3 * counts, atol=1e-5)          # intensity: gain times sighted opponents, nothing else
    assert (now_b[sighted] > now_a[sighted]).all() and torch.equal(now_b[~sighted], now_a[~sighted])
    quiet = ~sighted.any(1)
    assert (fut_b >= fut_a).all() and torch.equal(fut_b[quiet], fut_a[quiet]) and quiet.any()
    assert torch.allclose(torch.sigmoid(now_a), (1 - torch.exp(-state_a["lam"])).clamp(1e-4, 1 - 1e-4), atol=1e-5)


def test_adaptive_thresholds_are_searched_in_the_range_of_predicted_gains(scratch_registry):
    """Once every camera is known to be dead the best score of a step is the dead-camera penalty, not a predicted gain.
    If such steps set the range the thresholds are searched in, twelve bisection steps cannot tell two query rates apart."""
    from cs2ab import experiments as X
    from cs2ab.evaluation.registry import load_result

    table, payload = fresh(episodes=16)
    for e in table.episodes_of("val"):                                                   # every camera of a validation round goes dark early
        lo, n = int(table.ep_offset[e]), int(table.ep_len[e])
        for name in ("avail", "cam_alive"):
            if name in table.data:
                table.data[name][lo + n // 2: lo + n] = False
    store = ReplayStore(table, payload, "synthetic")
    track = X.Track("adversarial", "synthetic", table, store, detect_fn=lambda p: p[..., 0], privileged=True)
    observer = small_observer()
    policy = random_scorer(observer, 1, scorer="slot")
    val = table.episodes_of("val")
    trace = run(observer, policy, store, val).trace
    dark = sum(int((trace[i, :t] == UNAVAILABLE).any(0).all()) for i, e in enumerate(val) for t in range(int(table.ep_live[e])))
    assert dark > 0                                                                      # scored steps on which all five cameras are known dead
    rates = (0.5, 0.125)
    X.stage_adaptive(track, observer, policy, seed=0, name="obs", rates=rates)
    rows = [load_result(track.experiment, X.tag_of(0, "obs", f"{policy.name}_rate{int(round(rate * 1000)):04d}", 1))[2] for rate in rates]
    assert all(abs(row["threshold"]) < 50 for row in rows)                               # far from the penalty of 1000
    assert rows[0]["threshold"] < rows[1]["threshold"]                                   # a lower rate needs a higher bar
    for row, rate in zip(rows, rates):
        assert abs(row["validation_rate"] - rate) < 0.1, (row["validation_rate"], rate)


def test_control_of_the_selection_machinery_is_reported_per_map(tmp_path, monkeypatch):
    """``confirm.control`` reads the control track only, reports each control map on its own and needs every one to pass."""
    import importlib.util

    from cs2ab import protocol as P

    spec = importlib.util.spec_from_file_location("confirm_under_test", Path(__file__).resolve().parents[1] / "scripts" / "confirm.py")
    confirm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(confirm)

    class FakeResults:
        """Stands in for the stored rows of one control map."""

        seen = []

        def __init__(self, experiment):
            FakeResults.seen.append(experiment)
            self.map = experiment.split("/")[1]
            self.groups = {P.CONTROL["x"]: None, P.CONTROL["lo"]: None, P.CONTROL["hi"]: None}
            self.runs = [SimpleNamespace(meta={"evaluated_at": "2999-01-01T00:00:00"})]
            self.table = SimpleNamespace(ep_match=np.array([1, 1, 2, 3]), episodes_of=lambda split: np.array([0, 1, 2, 3]))

        def recovered(self, x, lo, hi, metric, n_boot):
            good = self.map == P.DEVELOPMENT_MAP
            return {"point": 0.7 if good else 0.45, "ci95": [0.6, 0.8] if good else [0.3, 0.6]}

        def compare(self, a, b, metric, n_boot):
            return {"relative": -0.4, "relative_ci95": [-0.5, -0.3]}

        def row(self, *key):
            return {"brier_now": 0.01}

        def code_identities(self):
            return ["abc"]

    monkeypatch.setattr(confirm, "Results", FakeResults)
    monkeypatch.setattr(confirm, "list_results", lambda experiment: ["row"])
    monkeypatch.setattr(confirm, "FREEZE", tmp_path / "missing.json")
    out = confirm.control(n_boot=10)
    assert FakeResults.seen == [f"{P.CONTROL['track']}/{m}" for m in P.CONTROL["maps"]]
    assert out["complete"] and not out["passed"]                                         # one map short of the bound fails the control
    assert out["maps"][P.DEVELOPMENT_MAP]["passed"] and not out["maps"][P.VISUAL_CONFIRMATORY_MAP]["passed"]
    assert out["maps"][P.DEVELOPMENT_MAP]["test_matches"] == 3 and out["maps"][P.DEVELOPMENT_MAP]["after_the_freeze"] is False
    monkeypatch.setattr(confirm, "list_results", lambda experiment: ["row"] if experiment.endswith(P.DEVELOPMENT_MAP) else [])
    partial = confirm.control(n_boot=10)
    assert not partial["complete"] and not partial["passed"] and list(partial["maps"]) == [P.DEVELOPMENT_MAP]


def test_a_fine_tuned_observer_is_never_worse_on_validation_than_its_start():
    """The specialists are fine-tuned copies of the general observer. Whatever the fine-tuning does, the checkpoint that is
    kept must score at least as well on the validation rounds of its schedule as the observer it started from."""
    from cs2ab.models.train import open_loop_scores

    table, payload = fresh(episodes=16)
    store = ReplayStore(table, payload, "synthetic")
    val = table.episodes_of("val")

    def score(observer) -> float:
        s = open_loop_scores(observer, store, val, "rr1")
        return s["logloss_now"] + s["logloss_fut"]

    def copy_of(observer):
        clone = BeliefObserver(observer.cfg)
        clone.load_state_dict(observer.state_dict())
        return clone

    torch.manual_seed(0)
    cfg = ObserverConfig(obs_dim=D, k=K, hidden=16, slot_dim=8, dropout=0.0)
    start, _ = train_observer(store, cfg, TrainConfig(steps=40, batch=6, eval_every=20, amp=False, warmup=2, schedule="rr1"), val_panel=("rr1",), verbose=False)
    before, weights = score(start), weights_of(start)
    # a learning rate that wrecks the model: the start is kept, bit for bit
    wrecked, history = train_observer(store, cfg, TrainConfig(steps=6, batch=6, eval_every=2, amp=False, warmup=1, lr=30.0, schedule="rr1"),
                                      val_panel=("rr1",), init=copy_of(start), keep_start=True, verbose=False)
    assert history["history"][0]["step"] == 0 and history["history"][0]["val_score"] == pytest.approx(before, rel=1e-6)
    assert min(row["val_score"] for row in history["history"][1:]) > before
    assert torch.equal(weights_of(wrecked), weights) and score(wrecked) == pytest.approx(before, rel=1e-6)
    # without the safeguard the same fine-tuning returns the wrecked weights
    unguarded, _ = train_observer(store, cfg, TrainConfig(steps=6, batch=6, eval_every=2, amp=False, warmup=1, lr=30.0, schedule="rr1"),
                                  val_panel=("rr1",), init=copy_of(start), verbose=False)
    assert score(unguarded) > before and not torch.equal(weights_of(unguarded), weights)
    # an ordinary fine-tuning run: whatever is returned is no worse than the start
    tuned, history = train_observer(store, cfg, TrainConfig(steps=20, batch=6, eval_every=5, amp=False, warmup=2, lr=3e-4, schedule="rr1"),
                                    val_panel=("rr1",), init=copy_of(start), keep_start=True, verbose=False)
    assert score(tuned) <= before + 1e-9 and history["best_val_score"] <= before + 1e-9
    assert torch.equal(weights_of(start), weights)                                       # the observer that was copied is untouched

