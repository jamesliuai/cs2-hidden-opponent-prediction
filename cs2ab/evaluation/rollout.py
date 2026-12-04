"""Closed-loop rollouts under the paid-query contract.

The same loop serves three declared uses:

* ``mode="deploy"``: a deployable policy chooses slots from permitted history only;
* ``mode="oracle_diagnostic"``: hindsight policies (clairvoyant query) that are reported
  as non-executable upper-bound diagnostics;
* ``mode="label_generation"``: counterfactual branches on TRAINING episodes that produce
  supervision for a selector.

Scoring happens here, outside the observer and the policy, from private targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from cs2ab.baselines.schedules import Policy, PolicyContext
from cs2ab.evaluation.metrics import EpisodeTargets, ScoreSums, concat_sums, episode_targets, reference_strata, score_batch
from cs2ab.replay.env import FRAME, NOT_QUERIED, NUM_SLOTS, BudgetedReplay, ReplayStore

NEVER = 4000  # "never queried" sentinel for since_query (longer than any episode)
ROW_SEED = 20261202  # fixed seed of the within-batch row shuffle (see batch_rows)


def batch_rows(table, episodes, batch_size: int = 512) -> list:
    """Row order used by :func:`rollout`: index arrays into ``episodes``, one per batch.

    Episodes are grouped by recorded length (so a batch wastes little padding) and then shuffled inside each
    batch with a fixed seed, so the position of a row in its batch says nothing about how long the episode lasts.
    """
    episodes = np.asarray(episodes)
    order = np.argsort(-table.ep_len[episodes], kind="stable")
    rng = np.random.default_rng(ROW_SEED)
    out = []
    for lo in range(0, len(episodes), batch_size):
        index = order[lo: lo + batch_size]
        out.append(index[rng.permutation(len(index))])
    return out


# ---------------------------------------------------------------------------------------------
# Calibration (fit on validation only)
# ---------------------------------------------------------------------------------------------
@dataclass
class Calibrator:
    """Two-parameter logistic recalibration per head: logit' = a * logit + b."""

    a_now: float = 1.0
    b_now: float = 0.0
    a_fut: float = 1.0
    b_fut: float = 0.0

    def __call__(self, logit_now: torch.Tensor, logit_fut: torch.Tensor):
        return self.a_now * logit_now + self.b_now, self.a_fut * logit_fut + self.b_fut

    def to_dict(self) -> dict:
        return {"a_now": self.a_now, "b_now": self.b_now, "a_fut": self.a_fut, "b_fut": self.b_fut}


def _fit_platt(logit: torch.Tensor, y: torch.Tensor, iters: int = 50) -> tuple[float, float]:
    """Minimise pooled log loss over (a, b) with Newton steps. logit, y: 1-D float tensors."""
    logit, y = logit.double(), y.double()
    a = torch.ones((), dtype=torch.float64, device=logit.device)
    b = torch.zeros((), dtype=torch.float64, device=logit.device)
    for _ in range(iters):
        p = torch.sigmoid(a * logit + b)
        g = p - y
        w = (p * (1 - p)).clamp_min(1e-9)
        ga, gb = (g * logit).mean(), g.mean()
        haa, hab, hbb = (w * logit * logit).mean() + 1e-9, (w * logit).mean(), w.mean() + 1e-9
        det = haa * hbb - hab * hab
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a - da, b - db
        if float(da.abs() + db.abs()) < 1e-8:
            break
    return float(a), float(b)


def fit_calibrator(logit_now: np.ndarray, logit_fut: np.ndarray, targets: EpisodeTargets, device="cuda") -> Calibrator:
    """Fit on padded validation logits [E, T, K] with the evaluator's masks."""
    ln = torch.as_tensor(logit_now, device=device).float()
    lf = torch.as_tensor(logit_fut, device=device).float()
    mn = targets.m_now.to(device)
    mf = targets.m_fut.to(device)
    a_now, b_now = _fit_platt(ln[mn].flatten(), targets.y_now.to(device)[mn].flatten())
    a_fut, b_fut = _fit_platt(lf[mf].flatten(), targets.y_fut.to(device)[mf].flatten())
    return Calibrator(a_now, b_now, a_fut, b_fut)


# ---------------------------------------------------------------------------------------------
# Public bookkeeping
# ---------------------------------------------------------------------------------------------
class Tracker:
    """History features a policy may read: derived only from its own past queries and responses."""

    HISTORY = 20

    def __init__(self, batch: int, dim: int, k: int, device, detect_fn=None, detect_threshold: float = 0.5):
        self.since = torch.full((batch, NUM_SLOTS), NEVER, dtype=torch.long, device=device)
        self.last_payload = torch.zeros(batch, NUM_SLOTS, dim, device=device)
        self.belief = torch.zeros(batch, k, device=device)
        self.since_det = torch.full((batch, NUM_SLOTS), NEVER, dtype=torch.long, device=device)
        self.picks = torch.zeros(batch, self.HISTORY, NUM_SLOTS, dtype=torch.bool, device=device)
        self.detect_fn, self.detect_threshold = detect_fn, detect_threshold

    def context(self, t: int, budget: int, every: int, observer, state: dict, side: torch.Tensor) -> PolicyContext:
        return PolicyContext(t=t, budget=budget, every=every, memory=observer.memory_vector(state), stale=state["stale"],
                             seen=state["seen"], dead=state["dead"], since_query=self.since, last_payload=self.last_payload,
                             belief_now=self.belief, side=side, since_det=self.since_det, picks=self.picks)

    def update(self, payload: torch.Tensor, response: torch.Tensor, p_now: torch.Tensor) -> None:
        queried = response != NOT_QUERIED
        got = response == 1
        self.since = torch.where(queried, torch.ones_like(self.since), (self.since + 1).clamp(max=NEVER))
        self.last_payload = torch.where(got[..., None], payload.to(self.last_payload.dtype), self.last_payload)
        self.belief = p_now.float()
        self.picks = torch.cat([self.picks[:, 1:], queried[:, None, :]], 1)
        if self.detect_fn is not None:
            # A detection can only come from a frame that was paid for and returned.
            detected = got & (self.detect_fn(payload).float() > self.detect_threshold)
            self.since_det = torch.where(detected, torch.ones_like(self.since_det), (self.since_det + 1).clamp(max=NEVER))

    def repeat(self, c: int) -> "Tracker":
        out = Tracker.__new__(Tracker)
        out.since = self.since.repeat_interleave(c, 0)
        out.last_payload = self.last_payload.repeat_interleave(c, 0)
        out.belief = self.belief.repeat_interleave(c, 0)
        out.since_det = self.since_det.repeat_interleave(c, 0)
        out.picks = self.picks.repeat_interleave(c, 0)
        out.detect_fn, out.detect_threshold = self.detect_fn, self.detect_threshold
        return out


def repeat_state(state: dict, c: int) -> dict:
    """Replicate every batch element ``c`` times (branching). ``h`` is [layers, B, H]; the rest are [B, ...]."""
    out = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            out[key] = value
        else:
            out[key] = value.repeat_interleave(c, 1 if key == "h" else 0)
    return out


def candidate_sets(k: int, device="cpu", include_null: bool = False) -> torch.Tensor:
    """All subsets of exactly ``k`` slots as a bool matrix [C, 5] (optionally preceded by the empty query)."""
    rows = [[i in combo for i in range(NUM_SLOTS)] for combo in combinations(range(NUM_SLOTS), k)]
    if include_null:
        rows = [[False] * NUM_SLOTS] + rows
    return torch.tensor(rows, dtype=torch.bool, device=device)


def step_loss(p_now: torch.Tensor, p_fut: torch.Tensor, targets: EpisodeTargets, t: int, rep: int = 1) -> torch.Tensor:
    """Equal-weight current + one-second Brier, summed over regions, for decision step t. Returns [B * rep]."""
    if t >= targets.y_now.shape[1]:
        return torch.zeros(p_now.shape[0], device=p_now.device)
    y_now, y_fut = targets.y_now[:, t], targets.y_fut[:, t]
    m_now, m_fut = targets.m_now[:, t].float(), targets.m_fut[:, t].float()
    if rep > 1:
        y_now, y_fut = y_now.repeat_interleave(rep, 0), y_fut.repeat_interleave(rep, 0)
        m_now, m_fut = m_now.repeat_interleave(rep, 0), m_fut.repeat_interleave(rep, 0)
    return ((p_now.float() - y_now) ** 2).sum(-1) * m_now + ((p_fut.float() - y_fut) ** 2).sum(-1) * m_fut


@torch.no_grad()
def branch_losses(observer, env: BudgetedReplay, state: dict, tracker: Tracker, side: torch.Tensor, targets: EpisodeTargets,
                  candidates: torch.Tensor, *, budget: int, every: int = 1, horizon: int = 1,
                  continuation: Policy | None = None, gamma: float = 1.0) -> torch.Tensor:
    """PRIVILEGED. Loss over the next ``horizon`` steps for each candidate query at the current step.

    Every branch starts from the same pre-query state, reveals only the candidate's frames at the
    current step, and then follows the deployable ``continuation`` policy for ``horizon - 1`` further
    steps. Returns [B, C]. Requires ``label_generation`` or ``oracle_diagnostic`` mode.
    """
    B, C = env.batch, len(candidates)
    t = env.t
    cand = candidates[None].expand(B, C, NUM_SLOTS).reshape(B * C, NUM_SLOTS)
    payload_all, response_all = env.peek_all()
    payload = payload_all.repeat_interleave(C, 0) * cand[..., None]
    response = torch.where(cand, response_all.repeat_interleave(C, 0), torch.zeros_like(cand, dtype=response_all.dtype))
    side_rep = side.repeat_interleave(C, 0)
    use_amp = payload.is_cuda and isinstance(observer, torch.nn.Module)
    with torch.autocast("cuda", enabled=use_amp):
        logit_now, logit_fut, branch_state = observer.step(payload, response, side_rep, repeat_state(state, C))
    p_now, p_fut = torch.sigmoid(logit_now.float()), torch.sigmoid(logit_fut.float())
    loss = step_loss(p_now, p_fut, targets, t, rep=C)
    if horizon > 1:
        if continuation is None:
            raise ValueError("a continuation policy is required for horizon > 1")
        track = tracker.repeat(C)
        track.update(payload, response, p_now)
        for h in range(1, horizon):
            if t + h >= env.max_steps:
                break
            ctx = track.context(t + h, budget, every, observer, branch_state, side_rep)
            choice = continuation.select(ctx)
            payload_all, response_all = env.peek_ahead(h)
            payload = payload_all.repeat_interleave(C, 0) * choice[..., None]
            response = torch.where(choice, response_all.repeat_interleave(C, 0), torch.zeros_like(choice, dtype=response_all.dtype))
            with torch.autocast("cuda", enabled=use_amp):
                logit_now, logit_fut, branch_state = observer.step(payload, response, side_rep, branch_state)
            p_now, p_fut = torch.sigmoid(logit_now.float()), torch.sigmoid(logit_fut.float())
            loss = loss + (gamma ** h) * step_loss(p_now, p_fut, targets, t + h, rep=C)
            track.update(payload, response, p_now)
    return loss.view(B, C)


class Clairvoyant(Policy):
    """Hindsight diagnostic: the query that minimises the realised loss (not executable).

    ``horizon = 1`` is the plan's clairvoyant one-step best query. Larger horizons add the realised
    loss over the following steps under a deployable continuation policy.
    """

    privileged = True

    def __init__(self, horizon: int = 1, continuation: Policy | None = None, gamma: float = 1.0):
        self.horizon, self.continuation, self.gamma = horizon, continuation, gamma
        self.name = "clairvoyant_1step" if horizon == 1 else f"clairvoyant_h{horizon}"

    def select_privileged(self, ctx: PolicyContext, env, observer, state, tracker, side, targets) -> torch.Tensor:
        if not self.is_query_step(ctx):
            return self.empty(ctx)
        candidates = candidate_sets(ctx.budget, device=ctx.stale.device)
        losses = branch_losses(observer, env, state, tracker, side, targets, candidates, budget=ctx.budget, every=ctx.every,
                               horizon=self.horizon, continuation=self.continuation, gamma=self.gamma)
        return candidates[losses.argmin(1)]


class VisibilityOracle(Policy):
    """Hindsight diagnostic that reads PRIVATE visibility flags instead of realised losses.

    It queries the slots whose current frame shows the most annotated-visible opponents and
    otherwise cycles through cameras not known to be dead. Unlike the clairvoyant loss oracle it
    cannot profit from chance agreement between a noisy prediction and the outcome, so it isolates
    the value of knowing where the direct evidence is.
    """

    privileged = True
    name = "visibility_oracle"

    def __init__(self, table):
        self.labels = VisibilityLabels(table)

    def select_privileged(self, ctx: PolicyContext, env, observer, state, tracker, side, targets) -> torch.Tensor:
        if not self.is_query_step(ctx):
            return self.empty(ctx)
        device = ctx.stale.device
        count = self.labels.current(env)
        fallback = ctx.since_query.float().clamp(max=NEVER) / NEVER - 10.0 * ctx.dead.float()
        return self.top_k(100.0 * count + fallback - 1e-4 * torch.arange(NUM_SLOTS, device=device).float()[None, :], ctx.budget)


class VisibilityLabels:
    """PRIVATE per-camera counts of annotated-visible living opponents (training rewards, hindsight diagnostics)."""

    def __init__(self, table):
        from cs2ab.data_adapter.derive import VIS_VISIBLE

        override = getattr(table, "shown_override", None)       # control tracks whose frames report more than the annotated view
        if override is not None:
            count = np.asarray(override, dtype="float32")
        else:
            seen = ((table.vis & VIS_VISIBLE) > 0) & table.cam_alive[:, :, None] & table.enemy_alive[:, None, :]
            count = seen.sum(-1).astype("float32")
        self._count = torch.as_tensor(count)                                             # [N, 5]
        self._offset = torch.as_tensor(table.ep_offset[:-1].astype("int64"))
        self._length = torch.as_tensor(table.ep_len.astype("int64"))

    def current(self, env: BudgetedReplay) -> torch.Tensor:
        """[B, 5] counts for the environment's current step, in presented slot order (zeros after the episode end)."""
        if env.mode == "deploy":
            raise PermissionError("visibility labels are private: label generation or hindsight diagnostics only")
        device = env.episodes.device
        if self._count.device != device:
            self._count, self._offset, self._length = self._count.to(device), self._offset.to(device), self._length.to(device)
        inside = env.t < self._length[env.episodes]
        row = self._offset[env.episodes] + torch.clamp(torch.full_like(env.episodes, env.t), max=self._length[env.episodes] - 1)
        count = self._count[row] * inside[:, None]
        if env.slot_perm is not None:
            count = count.gather(1, env.slot_perm)
        return count


# ---------------------------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------------------------
@dataclass
class RolloutResult:
    episodes: np.ndarray
    sums: ScoreSums                 # scored with the calibrator when one is given, else raw
    sums_raw: ScoreSums
    cost: dict
    lengths: np.ndarray
    logit_now: np.ndarray | None = None    # [E, T, K] float16, raw (uncalibrated)
    logit_fut: np.ndarray | None = None
    trace: np.ndarray | None = None        # [E, T, 5] uint8 response codes

    def metrics(self) -> dict:
        from cs2ab.evaluation.metrics import aggregate

        return {**aggregate(self.sums), **{f"cost_{k}": v for k, v in self.cost.items()}}


@torch.no_grad()
def rollout(observer, policy: Policy, store: ReplayStore, episodes, budget: int, *, every: int = 1, mode: str = "deploy",
            batch_size: int = 512, keep_logits: bool = False, keep_trace: bool = False, with_strata: bool = False,
            calibrator: Calibrator | None = None, collector=None, amp: bool = True, permute_seed: int | None = None) -> RolloutResult:
    """Run ``policy`` with ``observer`` over ``episodes`` and score every live step of every episode.

    ``permute_seed``: re-label the anonymous camera slots of every episode with a seeded random
    permutation (augmentation for selector training; camera-ID permutation test).
    """
    perm_gen = None if permute_seed is None else torch.Generator().manual_seed(permute_seed)
    episodes = np.asarray(episodes)
    table = store.table
    device = store.device
    if getattr(policy, "privileged", False) and mode == "deploy":
        raise PermissionError(f"{policy.name} needs privileged access and cannot run in deploy mode")
    if hasattr(observer, "eval"):
        observer.eval()
    k = int(table.k)
    T_all = int(table.ep_len[episodes].max())
    sums, sums_raw = [None] * len(episodes), [None] * len(episodes)
    logit_now_all = np.zeros((len(episodes), T_all, k), dtype=np.float16) if keep_logits else None
    logit_fut_all = np.zeros((len(episodes), T_all, k), dtype=np.float16) if keep_logits else None
    trace_all = np.zeros((len(episodes), T_all, NUM_SLOTS), dtype=np.uint8) if keep_trace else None
    # Cost is reported over SCORED decision steps only (live steps of the round); the replay keeps running for the
    # few recorded steps after the round has ended, and what is bought there is listed separately.
    totals = {"paid_queries": 0, "valid_frames": 0, "decision_steps": 0, "privileged_peeks": 0, "paid_queries_recorded": 0, "decision_steps_recorded": 0}
    parts, parts_raw, part_index = [], [], []
    use_amp = amp and device.type == "cuda" and isinstance(observer, torch.nn.Module)

    for index in batch_rows(table, episodes, batch_size):
        eps = episodes[index]
        slot_perm = None if perm_gen is None else torch.argsort(torch.rand(len(eps), NUM_SLOTS, generator=perm_gen), dim=1)
        env = BudgetedReplay(store, eps, budget, mode=mode, record_trace=keep_trace, slot_perm=slot_perm,
                             sequential=bool(getattr(policy, "sequential", False)))
        B, T = env.batch, env.max_steps
        side = env.static_context()["side"]
        targets = episode_targets(table, eps, device=device, max_len=T)
        state = observer.init_state(B, device)
        tracker = Tracker(B, store.dim, k, device, detect_fn=getattr(store, "detect_fn", None))
        policy.reset(B, device)
        policy.bind_rows(torch.as_tensor(eps, device=device))
        ln_buf = torch.empty(B, T, k, device=device)
        lf_buf = torch.empty(B, T, k, device=device)
        paid_live = torch.zeros((), dtype=torch.long, device=device)
        valid_live = torch.zeros((), dtype=torch.long, device=device)
        for t in range(T):
            ctx = tracker.context(t, budget, every, observer, state, side)
            if collector is not None:
                collector.before_query(ctx, env, observer, state, tracker, side, targets)
            if getattr(policy, "privileged", False):
                choice = policy.select_privileged(ctx, env, observer, state, tracker, side, targets)
            else:
                choice = policy.select(ctx)
            payload, response = env.query(choice)
            if getattr(policy, "sequential", False):
                # Within-step sequential acquisition (a RELAXATION of the simultaneous-choice contract, used only by
                # baselines that are defined that way): later picks may read frames already purchased at this step.
                more = policy.select_more(ctx, payload, response) & ~choice
                payload_2, response_2 = env.query(more)
                payload, response, choice = payload + payload_2, torch.maximum(response, response_2), choice | more
            with torch.autocast("cuda", enabled=use_amp):
                logit_now, logit_fut, state = observer.step(payload, response, side, state)
            logit_now, logit_fut = logit_now.float(), logit_fut.float()
            ln_buf[:, t], lf_buf[:, t] = logit_now, logit_fut
            live_t = targets.m_now[:, t]
            paid_live += ((response != NOT_QUERIED).sum(1) * live_t).sum()
            valid_live += ((response == FRAME).sum(1) * live_t).sum()
            p_now = torch.sigmoid(logit_now)
            tracker.update(payload, response, p_now)
            if collector is not None:
                collector.after_step(ctx, env, choice, payload, response, p_now, torch.sigmoid(logit_fut), targets)
            env.advance()
        strata = reference_strata(table, eps, device=device, max_len=T) if with_strata else None
        raw = score_batch(torch.sigmoid(ln_buf), torch.sigmoid(lf_buf), targets, eps, strata)
        parts_raw.append(raw)
        if calibrator is not None:
            cn, cf = calibrator(ln_buf, lf_buf)
            parts.append(score_batch(torch.sigmoid(cn), torch.sigmoid(cf), targets, eps, strata))
        else:
            parts.append(raw)
        part_index.append(index)
        ledger = env.ledger.summary()
        totals["paid_queries"] += int(paid_live.item())
        totals["valid_frames"] += int(valid_live.item())
        totals["decision_steps"] += int(targets.m_now.sum().item())
        totals["privileged_peeks"] += ledger["privileged_peeks"]
        totals["paid_queries_recorded"] += ledger["paid_queries"]
        totals["decision_steps_recorded"] += ledger["decision_steps"]
        if keep_logits:
            logit_now_all[index, :T] = ln_buf.cpu().numpy().astype(np.float16)
            logit_fut_all[index, :T] = lf_buf.cpu().numpy().astype(np.float16)
        if keep_trace:
            trace_all[index, :T] = np.stack(env.ledger.trace, 1)

    # Restore the caller's episode order so paired comparisons line up.
    inverse = np.argsort(np.concatenate(part_index), kind="stable")

    def reorder(chunks: list[ScoreSums]) -> ScoreSums:
        merged = concat_sums(chunks)
        fields = ("episodes", "cells_now", "cells_fut", "brier_now", "logloss_now", "brier_fut", "logloss_fut")
        return ScoreSums(**{f: getattr(merged, f)[inverse] for f in fields}, extra={n: v[inverse] for n, v in merged.extra.items()})

    final, final_raw = reorder(parts), reorder(parts_raw)
    assert np.array_equal(final.episodes, episodes)
    steps = max(totals["decision_steps"], 1)
    cost = {**totals, "paid_per_step": totals["paid_queries"] / steps, "valid_per_step": totals["valid_frames"] / steps,
            "paid_per_second": 4.0 * totals["paid_queries"] / steps, "valid_per_second": 4.0 * totals["valid_frames"] / steps}
    return RolloutResult(episodes=episodes, sums=final, sums_raw=final_raw, cost=cost, lengths=table.ep_len[episodes],
                         logit_now=logit_now_all, logit_fut=logit_fut_all, trace=trace_all)


def evaluate(observer, policy: Policy, store: ReplayStore, table, budget: int, *, every: int = 1, split: str = "test",
             calibration_split: str = "val", mode: str | None = None, with_strata: bool = True, batch_size: int = 512,
             permute_seed: int | None = None, keep_trace: bool = False, keep_logits: bool = False):
    """Calibrate on validation with the same observer/policy/budget, then score ``split``.

    Returns ``(result, calibrator)``. Privileged policies are run in ``oracle_diagnostic`` mode.
    """
    if mode is None:
        mode = "oracle_diagnostic" if getattr(policy, "privileged", False) else "deploy"
    val_eps = table.episodes_of(calibration_split)
    val = rollout(observer, policy, store, val_eps, budget, every=every, mode=mode, keep_logits=True, batch_size=batch_size,
                  permute_seed=permute_seed)
    targets = episode_targets(table, val_eps, device=store.device, max_len=val.logit_now.shape[1])
    calibrator = fit_calibrator(val.logit_now, val.logit_fut, targets, device=store.device)
    result = rollout(observer, policy, store, table.episodes_of(split), budget, every=every, mode=mode,
                     calibrator=calibrator, with_strata=with_strata, batch_size=batch_size, permute_seed=permute_seed,
                     keep_trace=keep_trace, keep_logits=keep_logits)
    return result, calibrator
