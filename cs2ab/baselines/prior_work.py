"""Selectors adapted from prior camera-selection work.

The adaptations follow ``reports/literature/evidence_table.md`` (section 13). Both originals are
"no-preview" methods, so that property carries over; what had to change is stated here and in
the report. Every adapted selector feeds the same frozen observer as the proposed selector.

MVSelect (Hou, Gould, Zheng): Q-learning view selection. State = multi-hot of the cameras already
chosen + element-wise max of the features of the views already acquired; two-branch Q-network
(summed learnable camera embeddings, feature branch, sum, linear to N action values).

  * ``mvselect_seq`` (port A, k = 2). Within a decision step the first camera comes from a fixed
    rule; the Q-network picks the second camera AFTER seeing the first purchased frame of the same
    step. Reward: minus the task loss after both frames are integrated (terminal, so the discount
    is inactive). This is the faithful port; it relaxes the simultaneous-choice contract in the
    baseline's favour and is reported as such.
  * ``mvselect_stale`` (port B, any k). There is no current view to condition on, so the state is
    built from the frames bought at the PREVIOUS step (one step stale). Per-step reward, TD
    bootstrap across steps. A deviation from the paper, named accordingly.

Sharma, Anand, Kaul (WACV 2022): camera scheduling for target tracking with a pixel-free state
(camera of the last sighting, time since that sighting, pick history) and a re-acquisition reward.

  * ``sharma_reacquire``: state = one-hot of the slot whose purchased frame most recently showed an
    opponent, time since that sighting, the last twenty picks; reward shaped like the paper's Eq. 1
    with the ground-truth camera replaced by the set of cameras that currently show a living opponent
    (training labels); 2048-1024-256 network; replay stratified by reward class.
  * ``sharma_belief``: identical state and network, reward swapped for minus the task loss, which
    separates the effect of the state from the effect of the reward.

Departures common to all ports: fitted Q iteration on logged epsilon-greedy rollouts instead of an
online replay loop; rewards are standardised; the paper's LSTM autoencoder over the pick history is
replaced by the raw twenty-pick history (a superset of its information); hyper-parameters the papers
leave unstated are ours.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn

from cs2ab.baselines.schedules import Policy, PolicyContext, RoundRobin
from cs2ab.evaluation.rollout import NEVER, VisibilityLabels, rollout, step_loss
from cs2ab.replay.env import FRAME, NUM_SLOTS


# ---------------------------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------------------------
class MVSelectNet(nn.Module):
    """Two-branch controller: summed camera embeddings + feature branch -> one action value per camera."""

    def __init__(self, feat_dim: int, width: int = 128):
        super().__init__()
        self.cam = nn.Linear(NUM_SLOTS, width, bias=False)            # multi-hot @ E == sum of the selected embeddings
        self.cam_fc = nn.Sequential(nn.Linear(width, width), nn.ReLU())
        self.feat_fc = nn.Sequential(nn.Linear(feat_dim, width), nn.ReLU())
        self.out = nn.Linear(width, NUM_SLOTS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.cam_fc(self.cam(x[..., :NUM_SLOTS])) + self.feat_fc(x[..., NUM_SLOTS:]))


class SchedulerNet(nn.Module):
    """Fully connected 2048-1024-256 Q-network over a pixel-free scheduling state."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 2048), nn.ReLU(), nn.Linear(2048, 1024), nn.ReLU(), nn.Linear(1024, 256), nn.ReLU(),
                                 nn.Linear(256, NUM_SLOTS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------------------------
# States (permitted history only)
# ---------------------------------------------------------------------------------------------
class GlanceState:
    """MVSelect state from purchased frames: [multi-hot of their cameras | max over their frozen encodings]."""

    def __init__(self, observer):
        self.observer = observer
        self.dim = NUM_SLOTS + observer.cfg.slot_dim

    def _build(self, cams: torch.Tensor, payload: torch.Tensor, have: torch.Tensor) -> torch.Tensor:
        B = payload.shape[0]
        with torch.no_grad():
            enc = self.observer.payload(payload.reshape(B * NUM_SLOTS, -1).float()).view(B, NUM_SLOTS, -1).float()
        enc = torch.where(have[..., None], enc, torch.full_like(enc, -1e4)).max(1).values
        enc = torch.where(have.any(1, keepdim=True), enc, torch.zeros_like(enc))
        return torch.cat([cams.float(), enc], -1)

    def stale(self, ctx: PolicyContext) -> torch.Tensor:
        """Port B: the frames bought at the previous step."""
        have = ctx.seen & (ctx.stale == 0)
        return self._build(ctx.picks[:, -1], ctx.last_payload, have)

    def current(self, first: torch.Tensor, payload: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
        """Port A: the frame(s) already purchased at the current step."""
        return self._build(first, payload, response == FRAME)


class SchedulerState:
    """Sharma-style state without pixels: last-sighting camera, time since the sighting, pick history."""

    dim = NUM_SLOTS + 2 + 20 * NUM_SLOTS

    def __call__(self, ctx: PolicyContext) -> torch.Tensor:
        best = ctx.since_det.min(1)
        none = best.values >= NEVER
        cam = torch.nn.functional.one_hot(best.indices, NUM_SLOTS).float() * (~none)[:, None]
        tau = torch.stack([torch.log1p(best.values.clamp(max=NEVER).float()) / 8.0, none.float()], -1)
        return torch.cat([cam, tau, ctx.picks.flatten(1).float()], -1)


# ---------------------------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------------------------
class QPolicy(Policy):
    """Greedy (or epsilon-greedy) policy over per-camera action values.

    Cameras that have answered UNAVAILABLE are masked out of the action set (they stay unavailable for the rest of the
    round), in exploration, in the greedy choice and in the bootstrap target, as for every other deployable policy.
    """

    supports_sparse = False     # trained and defined for one decision per 4 Hz step only

    def __init__(self, net: nn.Module, state, budget: int, name: str, *, sequential: bool = False, eps: float = 0.0, seed: int = 0,
                 record: bool = False):
        self.net, self.state, self.k, self.name = net, state, budget, name
        self.sequential, self.eps, self.seed, self.record = sequential, eps, seed, record
        self.first_rule = RoundRobin(skip_dead=True)
        self.log_x, self.log_a, self.log_b = [], [], []

    def reset(self, batch, device):
        self.gen = torch.Generator().manual_seed(self.seed)
        self.seed += 1
        self.log_x, self.log_a, self.log_b = [], [], []

    def _choose(self, x: torch.Tensor, n: int, blocked: torch.Tensor) -> torch.Tensor:
        self.net.eval()
        with torch.no_grad():
            q = self.net(x).float() - 1e4 * blocked.float()
        choice = self.top_k(q, n)
        if self.eps > 0:
            B = x.shape[0]
            random = self.top_k(torch.rand(B, NUM_SLOTS, generator=self.gen).to(x.device) - 1e4 * blocked.float(), n)
            explore = (torch.rand(B, generator=self.gen) < self.eps).to(x.device)
            choice = torch.where(explore[:, None], random, choice)
        if self.record:
            self.log_x.append(x.cpu())
            self.log_a.append(choice.cpu())
            self.log_b.append(blocked.bool().cpu())
        return choice

    def select(self, ctx: PolicyContext) -> torch.Tensor:
        if ctx.every != 1:
            raise ValueError("adapted Q-selectors are defined for one decision per 4 Hz step")
        if self.sequential:
            self._first = self.first_rule.select(replace(ctx, budget=ctx.budget - 1))
            return self._first
        return self._choose(self.state(ctx), ctx.budget, ctx.dead)

    def select_more(self, ctx: PolicyContext, payload: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
        return self._choose(self.state.current(self._first, payload, response), 1, self._first | ctx.dead)


class _StaleState:
    def __init__(self, glance: GlanceState):
        self.glance, self.dim = glance, glance.dim

    def __call__(self, ctx: PolicyContext) -> torch.Tensor:
        return self.glance.stale(ctx)


# ---------------------------------------------------------------------------------------------
# Rewards (training supervision; label-generation mode on training episodes)
# ---------------------------------------------------------------------------------------------
class RewardCollector:
    def __init__(self, kind: str, labels: VisibilityLabels | None = None):
        self.kind, self.labels = kind, labels
        self.r, self.live, self.cls = [], [], []

    def before_query(self, *args):
        pass

    def after_step(self, ctx, env, choice, payload, response, p_now, p_fut, targets):
        inside = ctx.t < targets.m_now.shape[1]
        live = targets.m_now[:, ctx.t] if inside else torch.zeros(choice.shape[0], dtype=torch.bool, device=choice.device)
        if self.kind == "belief":
            reward = -step_loss(p_now, p_fut, targets, ctx.t)[:, None].expand(-1, NUM_SLOTS)
            cls = torch.zeros_like(reward, dtype=torch.long)
        else:
            shows = self.labels.current(env) > 0                                   # which cameras show a living opponent now
            tau = ctx.since_det.min(1).values[:, None]                              # steps since the last sighting on a purchased frame
            empty = ~shows.any(1, keepdim=True)
            hit = torch.where(tau > 8, torch.ones_like(shows, dtype=torch.float), torch.full_like(shows, 0.5, dtype=torch.float))
            miss = torch.where(empty, torch.full_like(hit, 0.01), torch.full_like(hit, -1.0))
            reward = torch.where(shows, hit, miss)
            cls = torch.where(shows, torch.full_like(shows, 2, dtype=torch.long), torch.where(empty, 0, 1).expand_as(shows))
        self.r.append(reward.float().cpu())
        self.live.append(live.cpu())
        self.cls.append(cls.cpu())


@dataclass
class QTrainConfig:
    kind: str = "mvselect_stale"      # mvselect_stale | mvselect_seq | sharma_reacquire | sharma_belief
    budget: int = 1
    rounds: int = 5
    gamma: float = 0.99
    eps_start: float = 0.95
    eps_end: float = 0.05
    lr: float = 3e-4
    batch: int = 4096
    steps_per_round: int = 600
    seed: int = 0


def train_q_selector(observer, store, table, cfg: QTrainConfig, *, verbose: bool = True, batch_size: int = 418):
    """Fitted Q iteration on logged epsilon-greedy rollouts of TRAINING episodes; model selection on validation."""
    device = store.device
    torch.manual_seed(cfg.seed)
    kind = cfg.kind
    if kind.startswith("mvselect"):
        glance = GlanceState(observer)
        sequential = kind == "mvselect_seq"
        if sequential and cfg.budget < 2:
            raise ValueError("the sequential MVSelect port needs a budget of at least two cameras per step")
        state = glance if sequential else _StaleState(glance)
        net = MVSelectNet(observer.cfg.slot_dim).to(device)
        reward_kind, gamma, stratified = "belief", (0.0 if sequential else cfg.gamma), False
    elif kind.startswith("sharma"):
        state, sequential = SchedulerState(), False
        net = SchedulerNet(SchedulerState.dim).to(device)
        reward_kind = "reacquire" if kind == "sharma_reacquire" else "belief"
        gamma, stratified = (0.9 if reward_kind == "reacquire" else cfg.gamma), reward_kind == "reacquire"
    else:
        raise ValueError(kind)
    labels = VisibilityLabels(table) if reward_kind == "reacquire" else None
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    train_eps, val_eps = table.episodes_of("train"), table.episodes_of("val")
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    best, best_state, log, buffer, r_stats = float("inf"), None, [], [], None
    for it in range(cfg.rounds):
        eps = cfg.eps_start + (cfg.eps_end - cfg.eps_start) * it / max(cfg.rounds - 1, 1)
        parts = []
        order = rng.permutation(train_eps)
        for lo in range(0, len(order), batch_size):
            policy = QPolicy(net, state, cfg.budget, kind, sequential=sequential, eps=eps, seed=cfg.seed + 1000 * it + lo, record=True)
            collector = RewardCollector(reward_kind, labels)
            rollout(observer, policy, store, order[lo: lo + batch_size], cfg.budget, mode="label_generation", collector=collector,
                    batch_size=batch_size, permute_seed=cfg.seed + 1000 * it + lo)
            x, a = torch.stack(policy.log_x), torch.stack(policy.log_a)                 # [T, B, F], [T, B, 5]
            blocked = torch.stack(policy.log_b)                                         # [T, B, 5] actions masked at each step
            r, live, cls = torch.stack(collector.r), torch.stack(collector.live), torch.stack(collector.cls)
            nxt = torch.cat([x[1:], torch.zeros_like(x[:1])])
            nxt_live = torch.cat([live[1:], torch.zeros_like(live[:1])])
            nxt_blocked = torch.cat([blocked[1:], torch.zeros_like(blocked[:1])])
            keep = live
            parts.append((x[keep], a[keep], r[keep], nxt[keep], nxt_live[keep], cls[keep], nxt_blocked[keep]))
        buffer.append(tuple(torch.cat([p[i] for p in parts]) for i in range(7)))
        buffer = buffer[-3:]
        x, a, r, nxt, nxt_live, cls, nxt_blocked = (torch.cat([b[i] for b in buffer]).to(device) for i in range(7))
        nxt_blocked = nxt_blocked & ~nxt_blocked.all(1, keepdim=True)                   # nothing left to choose from: leave the row unmasked
        if r_stats is None:
            chosen = r[a]
            r_stats = (float(chosen.mean()), float(chosen.std().clamp_min(1e-6))) if reward_kind == "belief" else (0.0, 1.0)
        r = (r - r_stats[0]) / r_stats[1]
        target_net = type(net)(observer.cfg.slot_dim).to(device) if kind.startswith("mvselect") else SchedulerNet(SchedulerState.dim).to(device)
        target_net.load_state_dict(net.state_dict())
        target_net.eval()
        if stratified:
            row_cls = (cls * a).max(1).values                                            # reward class of the chosen camera(s)
            pools = [torch.nonzero(row_cls == c).squeeze(1) for c in range(3)]
            pools = [p for p in pools if len(p)]
        net.train()
        for _ in range(cfg.steps_per_round):
            if stratified:
                idx = torch.cat([p[torch.randint(0, len(p), (cfg.batch // len(pools),), generator=gen).to(device)] for p in pools])
            else:
                idx = torch.randint(0, len(x), (cfg.batch,), generator=gen).to(device)
            with torch.no_grad():
                boot = target_net(nxt[idx]).masked_fill(nxt_blocked[idx], -1e4).max(-1).values * nxt_live[idx] if gamma > 0 else 0.0
            target = r[idx] + gamma * (boot[:, None] if gamma > 0 else 0.0)
            q = net(x[idx])
            loss = (((q - target) ** 2) * a[idx]).sum() / a[idx].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        policy = QPolicy(net, state, cfg.budget, kind, sequential=sequential)
        val = rollout(observer, policy, store, val_eps, cfg.budget).metrics()
        score = val["brier_now"] + val["brier_fut"]
        log.append({"round": it, "eps": eps, "transitions": int(len(x)), "val_brier_now": val["brier_now"], "val_brier_fut": val["brier_fut"],
                    "valid_per_step": val["cost_valid_per_step"], "td_loss": float(loss.detach())})
        if verbose:
            print(f"  [{kind}] round {it} eps {eps:.2f}: val brier now {val['brier_now']:.5f} fut {val['brier_fut']:.5f} valid/step {val['cost_valid_per_step']:.2f}", flush=True)
        if score < best:
            best, best_state = score, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return QPolicy(net, state, cfg.budget, kind, sequential=sequential), log
