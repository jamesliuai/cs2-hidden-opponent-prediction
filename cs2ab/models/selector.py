"""Learned acquisition policies.

Main method (plan section 6): freeze the observer; on TRAINING histories branch the replay for
every candidate query, measure the realised loss with and without the candidate's frames, and
train a small scorer to predict that gain from the pre-query history only (memory, camera slot,
staleness, elapsed time). The deployed selector never sees a candidate's current frame.

Extensions implemented here:
  * multi-step gains (``horizon`` > 1): the branch continues with a deployable continuation
    policy, so the label also credits what the frame keeps contributing through memory;
  * history refresh / approximate policy iteration: gains are re-collected on the selector's own
    deployment histories and the selector is refit;
  * adaptive rate: with a threshold on the predicted gain the selector also decides WHEN looking
    is worth the cost.

Two scorers exist. The first design is a flat MLP on the concatenated history features (``Scorer``).
The one the study uses (``SlotScorer``) shares one network across the five anonymous camera slots;
it replaced the flat scorer before the protocol was frozen, after a positive control showed that the
flat scorer needs several refresh rounds to learn what the shared one has by construction. The flat
scorer stays available (``SelectorConfig.scorer = "mlp"``) and is reported next to it.

A second, simpler family is the sighting forecaster (``train_sight_selector``): the same history
features, but the target is whether a camera's current frame shows an opponent (optionally only an
opponent the belief does not already place). It was added after the first hindsight diagnostics as a
direct test of how predictable the direct evidence is; see the report for how it is labelled.

Baseline selectors adapted from prior work live in :mod:`cs2ab.baselines.prior_work`; they share
the same frozen observer and the same replay contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from cs2ab.baselines.schedules import Policy, PolicyContext
from cs2ab.evaluation.rollout import NEVER, branch_losses, candidate_sets, rollout
from cs2ab.models.observer import time_features
from cs2ab.replay.env import NUM_SLOTS


# ---------------------------------------------------------------------------------------------
# Features a selector may read (permitted history only)
# ---------------------------------------------------------------------------------------------
def bookkeeping_features(ctx: PolicyContext) -> torch.Tensor:
    """Staleness, known-dead flags, query recency, elapsed time, side: [B, BOOK_DIM]."""
    B = ctx.stale.shape[0]
    step = torch.full((B,), ctx.t, device=ctx.stale.device, dtype=torch.long)
    side = torch.nn.functional.one_hot(ctx.side, 2).float()
    return torch.cat([
        torch.log1p(ctx.stale.float()) / 5.0, ctx.seen.float(), ctx.dead.float(),
        torch.log1p(ctx.since_query.clamp(max=NEVER).float()) / 8.0, (ctx.since_query >= NEVER).float(),
        time_features(step), side], -1)


def memory_features(ctx: PolicyContext) -> torch.Tensor:
    """Observer memory + bookkeeping (the full pre-query history summary)."""
    return torch.cat([ctx.memory.float(), bookkeeping_features(ctx)], -1)


BOOK_DIM = 5 * NUM_SLOTS + 12 + 2          # bookkeeping_features width


class Scorer(nn.Module):
    """Small MLP from history features to one score per candidate query."""

    def __init__(self, in_dim: int, n_candidates: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_candidates))
        self.register_buffer("scale", torch.ones(()))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features) * self.scale


class SlotFeatures:
    """The same permitted history as :func:`memory_features`, laid out as ``[global | 5 x per-camera]``.

    Everything that belongs to one camera sits in that camera's block: staleness, the seen and known-dead flags, steps
    since it was last asked and, with observer memory, steps since one of its purchased frames showed an opponent and
    the decayed strength of the evidence it delivered (the per-camera part of the observer's memory). The global block
    holds the rest of the observer's memory, the elapsed time and the side. ``use_memory=False`` keeps the query
    bookkeeping only.
    """

    def __init__(self, observer=None, use_memory: bool = True):
        self.use_memory = bool(use_memory and observer is not None)
        self.n_traces = int(observer.n_traces) if self.use_memory else 0
        core = int(observer.memory_dim) - NUM_SLOTS * self.n_traces if self.use_memory else 0
        self.global_dim = core + 12 + 2
        self.slot_dim = (7 if self.use_memory else 5) + self.n_traces

    def __call__(self, ctx: PolicyContext) -> torch.Tensor:
        B = ctx.stale.shape[0]
        step = torch.full((B,), ctx.t, device=ctx.stale.device, dtype=torch.long)
        side = torch.nn.functional.one_hot(ctx.side, 2).float()
        slots = [torch.log1p(ctx.stale.float()) / 5.0, ctx.seen.float(), ctx.dead.float(),
                 torch.log1p(ctx.since_query.clamp(max=NEVER).float()) / 8.0, (ctx.since_query >= NEVER).float()]
        parts = [time_features(step), side]
        if self.use_memory:
            memory = ctx.memory.float()
            slots += [torch.log1p(ctx.since_det.clamp(max=NEVER).float()) / 8.0, (ctx.since_det >= NEVER).float()]
            slots = torch.stack(slots, -1)                                           # [B, 5, 7]
            if self.n_traces:
                slots = torch.cat([slots, memory[:, -NUM_SLOTS * self.n_traces:].view(B, NUM_SLOTS, self.n_traces)], -1)
                memory = memory[:, : -NUM_SLOTS * self.n_traces]
            parts = [memory] + parts
        else:
            slots = torch.stack(slots, -1)                                           # [B, 5, 5]
        return torch.cat(parts + [slots.flatten(1)], -1)


class SlotScorer(nn.Module):
    """Scorer that treats the five anonymous camera slots alike.

    One shared network embeds every camera from its own block of :class:`SlotFeatures`. A candidate query is scored from
    the sum of its cameras' embeddings and a context made of the global block and the mean and maximum over all five
    cameras. Relabelling the camera slots therefore relabels the scores and changes nothing else: the symmetry of the
    task, in which a slot number carries no meaning. The flat :class:`Scorer` has to learn that symmetry from data.
    """

    def __init__(self, global_dim: int, slot_dim: int, budget: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.global_dim, self.slot_dim = global_dim, slot_dim
        self.g = nn.Sequential(nn.LayerNorm(global_dim), nn.Linear(global_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.s = nn.Sequential(nn.Linear(slot_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("members", candidate_sets(budget).float())             # [C, 5]: which cameras a candidate asks

    def net(self, features: torch.Tensor) -> torch.Tensor:
        B = features.shape[0]
        g = self.g(features[:, : self.global_dim])
        s = self.s(features[:, self.global_dim:].view(B, NUM_SLOTS, self.slot_dim))
        candidate = torch.einsum("cj,bjh->bch", self.members.to(s.dtype), s)
        context = torch.cat([g, s.mean(1), s.max(1).values], -1)[:, None].expand(-1, candidate.shape[1], -1)
        return self.out(torch.cat([candidate, context], -1)).squeeze(-1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features) * self.scale


# ---------------------------------------------------------------------------------------------
# Deployable policies
# ---------------------------------------------------------------------------------------------
class ScoredPolicy(Policy):
    """Choose the candidate with the highest predicted score; optionally only when it exceeds a threshold.

    ``skip_dead``: a camera that has answered UNAVAILABLE stays unavailable for the rest of the round, so querying it again
    buys nothing. Like the rotation it is compared with, the policy therefore never prefers a camera it already knows to be
    dead (known only from responses it paid for) over one it does not know to be dead.
    """

    def __init__(self, scorer: Scorer, features, budget: int, name: str, threshold: float | None = None, skip_dead: bool = True):
        self.scorer, self.features, self.name, self.threshold, self.skip_dead = scorer, features, name, threshold, skip_dead
        self.k = budget
        self.candidates = None

    def scores(self, ctx: PolicyContext) -> torch.Tensor:
        if self.candidates is None or self.candidates.device != ctx.stale.device:
            self.candidates = candidate_sets(self.k, device=ctx.stale.device)
        self.scorer.eval()
        with torch.no_grad():
            scores = self.scorer(self.features(ctx)).float()
        if self.skip_dead:
            scores = scores - 1e3 * (self.candidates[None].float() * ctx.dead[:, None, :].float()).sum(-1)
        return scores

    def select(self, ctx: PolicyContext) -> torch.Tensor:
        if not self.is_query_step(ctx):
            return self.empty(ctx)
        scores = self.scores(ctx)
        best = scores.argmax(1)
        choice = self.candidates[best]
        if self.threshold is not None:
            choice = choice & (scores.gather(1, best[:, None]) > self.threshold)
        return choice


class EpsilonGreedy(Policy):
    """Behaviour policy for data collection: follow ``base``, replace a share of decisions by random queries.

    The random queries skip cameras known to be dead, like every deployed policy, so the histories a selector is trained
    on contain no purchase its deployment would never make.
    """

    def __init__(self, base: Policy, eps: float, seed: int = 0):
        self.base, self.eps, self.seed = base, eps, seed
        self.name = f"eps{eps:g}_{base.name}"

    def reset(self, batch, device):
        self.base.reset(batch, device)
        self.gen = torch.Generator().manual_seed(self.seed)
        self.seed += 1

    def bind_rows(self, keys):
        self.base.bind_rows(keys)

    def select(self, ctx: PolicyContext) -> torch.Tensor:
        choice = self.base.select(ctx)
        if not self.is_query_step(ctx):
            return choice
        B = ctx.stale.shape[0]
        random_choice = self.top_k(torch.rand(B, NUM_SLOTS, generator=self.gen).to(ctx.stale.device) - 2.0 * ctx.dead.float(), ctx.budget)
        explore = (torch.rand(B, generator=self.gen) < self.eps).to(ctx.stale.device)
        return torch.where(explore[:, None], random_choice, choice)


class Thinned(Policy):
    """Behaviour policy for data collection: follow ``base`` but skip decisions at an episode-specific random rate.

    It exposes the scorer to the stale memories an adaptive-rate deployment produces.
    """

    def __init__(self, base: Policy, keep=(1.0, 0.5, 0.25, 0.125, 0.0625), seed: int = 0):
        self.base, self.keep, self.seed = base, torch.tensor(keep), seed
        self.name = f"thinned_{base.name}"

    def reset(self, batch, device):
        self.base.reset(batch, device)
        self.gen = torch.Generator().manual_seed(self.seed)
        self.seed += 1
        self.rate = self.keep[torch.randint(0, len(self.keep), (batch,), generator=self.gen)].to(device)

    def bind_rows(self, keys):
        self.base.bind_rows(keys)

    def select(self, ctx: PolicyContext) -> torch.Tensor:
        choice = self.base.select(ctx)
        look = (torch.rand(choice.shape[0], generator=self.gen).to(choice.device) < self.rate)
        return choice & look[:, None]


class EpisodeMixture(Policy):
    """Assign every episode of a rollout batch to one of several policies (behaviour mixture)."""

    def __init__(self, policies: list[Policy], weights: list[float], seed: int = 0):
        self.policies, self.weights, self.seed = policies, torch.tensor(weights), seed
        self.name = "mixture(" + ",".join(p.name for p in policies) + ")"

    def reset(self, batch, device):
        gen = torch.Generator().manual_seed(self.seed)
        self.seed += 1
        self.assign = torch.multinomial(self.weights, batch, replacement=True, generator=gen).to(device)
        for policy in self.policies:
            policy.reset(batch, device)

    def bind_rows(self, keys):
        for policy in self.policies:
            policy.bind_rows(keys)

    def select(self, ctx: PolicyContext) -> torch.Tensor:
        out = self.empty(ctx)
        for i, policy in enumerate(self.policies):
            mine = self.assign == i
            if mine.any():
                out = torch.where(mine[:, None], policy.select(ctx), out)
        return out


# ---------------------------------------------------------------------------------------------
# Counterfactual gain labels
# ---------------------------------------------------------------------------------------------
class GainCollector:
    """Rollout hook (training episodes, label-generation mode): gains of every candidate at sampled steps."""

    def __init__(self, features, budget: int, horizon: int = 1, continuation: Policy | None = None, gamma: float = 1.0,
                 sample_prob: float = 1.0, seed: int = 0):
        self.features, self.k, self.horizon, self.continuation, self.gamma = features, budget, horizon, continuation, gamma
        self.sample_prob = sample_prob
        self.gen = torch.Generator().manual_seed(seed)
        self.x, self.y, self.null = [], [], []

    def before_query(self, ctx, env, observer, state, tracker, side, targets):
        if ctx.t % ctx.every != 0 or ctx.t >= targets.m_now.shape[1]:
            return
        # Whole decision steps are sampled (not single episodes): branching costs the same for one episode as for the batch.
        if self.sample_prob < 1.0 and float(torch.rand((), generator=self.gen)) >= self.sample_prob:
            return
        live = targets.m_now[:, ctx.t]
        if not live.any():
            return
        candidates = candidate_sets(self.k, device=live.device, include_null=True)
        losses = branch_losses(observer, env, state, tracker, side, targets, candidates, budget=self.k, every=ctx.every,
                               horizon=self.horizon, continuation=self.continuation, gamma=self.gamma)
        with torch.no_grad():
            feats = self.features(ctx)
        self.x.append(feats[live].float().cpu())
        self.y.append((losses[:, :1] - losses[:, 1:])[live].float().cpu())
        self.null.append(losses[live, 0].float().cpu())

    def after_step(self, *args):
        pass

    def dataset(self):
        return torch.cat(self.x), torch.cat(self.y)


def collect_gains(observer, behaviour: Policy, features, store, episodes, budget: int, *, horizon: int, continuation: Policy | None,
                  every: int = 1, sample_prob: float = 1.0, seed: int = 0, batch_size: int = 256, permute: bool = True):
    collector = GainCollector(features, budget, horizon=horizon, continuation=continuation, sample_prob=sample_prob, seed=seed)
    result = rollout(observer, behaviour, store, episodes, budget, every=every, mode="label_generation", collector=collector,
                     batch_size=batch_size, permute_seed=seed if permute else None)
    x, y = collector.dataset()
    return x, y, result


def fit_scorer(x: torch.Tensor, y: torch.Tensor, *, hidden: int = 256, epochs: int = 6, batch: int = 4096, lr: float = 1e-3,
               weight_decay: float = 1e-4, seed: int = 0, device="cuda", init: nn.Module | None = None, loss: str = "mse") -> nn.Module:
    """Regress realised gains on history features (the conditional mean is the expected gain).

    ``init``: a scorer to fit instead of a new flat :class:`Scorer` (any module with ``net`` and a ``scale`` buffer).
    """
    torch.manual_seed(seed)
    scale = float(y.std().clamp_min(1e-6))
    scorer = init if init is not None else Scorer(x.shape[1], y.shape[1], hidden=hidden)
    scorer = scorer.to(device)
    scorer.scale.fill_(scale)
    opt = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * max(len(x) // batch, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    x_dev, y_dev = x.to(device), (y / scale).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    scorer.train()
    for _ in range(steps):
        idx = torch.randint(0, len(x_dev), (batch,), device=device, generator=gen)
        pred = scorer.net(x_dev[idx])
        err = pred - y_dev[idx]
        value = (err ** 2).mean() if loss == "mse" else torch.nn.functional.smooth_l1_loss(pred, y_dev[idx])
        opt.zero_grad(set_to_none=True)
        value.backward()
        opt.step()
        sched.step()
    scorer.eval()
    return scorer


@dataclass
class SelectorConfig:
    budget: int = 1
    every: int = 1
    horizon: int = 8
    rounds: int = 3                 # policy-iteration rounds (history refresh)
    eps: float = 0.2
    sample_prob: float = 0.25       # share of decision steps at which every candidate is branched
    hidden: int = 256               # width of the flat scorer
    epochs: int = 6
    use_memory: bool = True
    seed: int = 0
    scorer: str = "slot"            # "slot": SlotScorer on SlotFeatures; "mlp": the flat Scorer on memory_features (first design)
    slot_hidden: int = 128          # width of the slot scorer


def train_gain_selector(observer, store, table, cfg: SelectorConfig, base_policy: Policy, *, verbose: bool = True, name: str = "gain"):
    """Approximate policy iteration on counterfactual gains. Returns ``(policy, log)``; model selection on validation."""
    if cfg.scorer == "slot":
        features = SlotFeatures(observer, use_memory=cfg.use_memory)
    elif cfg.scorer == "mlp":
        features = memory_features if cfg.use_memory else bookkeeping_features
    else:
        raise ValueError(f"unknown scorer {cfg.scorer!r}")
    train_eps, val_eps = table.episodes_of("train"), table.episodes_of("val")
    current: Policy = base_policy
    xs, ys, log = [], [], []
    best, best_policy = float("inf"), None
    scorer = None
    for it in range(cfg.rounds):
        behaviour = EpisodeMixture([EpsilonGreedy(current, cfg.eps, seed=cfg.seed + 10 * it), EpsilonGreedy(base_policy, 0.5, seed=cfg.seed + 10 * it + 1),
                                    Thinned(EpsilonGreedy(current, cfg.eps, seed=cfg.seed + 10 * it + 2), seed=cfg.seed + 10 * it + 3)],
                                   [0.5, 0.2, 0.3], seed=cfg.seed + it)
        x, y, _ = collect_gains(observer, behaviour, features, store, train_eps, cfg.budget, horizon=cfg.horizon, continuation=current,
                                every=cfg.every, sample_prob=cfg.sample_prob, seed=cfg.seed + 100 * it)
        xs.append(x); ys.append(y)
        init = None
        if cfg.scorer == "slot":
            torch.manual_seed(cfg.seed + it)                    # the scorer is built here, so its initial weights are seeded here
            init = SlotScorer(features.global_dim, features.slot_dim, cfg.budget, hidden=cfg.slot_hidden)
        scorer = fit_scorer(torch.cat(xs), torch.cat(ys), hidden=cfg.hidden, epochs=cfg.epochs, seed=cfg.seed + it, device=store.device, init=init)
        policy = ScoredPolicy(scorer, features, cfg.budget, name=name)
        val = rollout(observer, policy, store, val_eps, cfg.budget, every=cfg.every).metrics()
        score = val["brier_now"] + val["brier_fut"]
        log.append({"round": it, "samples": int(sum(len(v) for v in xs)), "val_brier_now": val["brier_now"], "val_brier_fut": val["brier_fut"],
                    "val_logloss_now": val["logloss_now"], "valid_per_step": val["cost_valid_per_step"], "gain_mean": float(y.mean()), "gain_std": float(y.std())})
        if verbose:
            print(f"  [{name}] round {it}: {log[-1]['samples']} samples, val brier now {val['brier_now']:.5f} fut {val['brier_fut']:.5f} valid/step {val['cost_valid_per_step']:.2f}", flush=True)
        if score < best:
            best, best_policy = score, policy
        current = policy
    return best_policy, log


# ---------------------------------------------------------------------------------------------
# Sighting forecaster: predict which camera currently shows an opponent, from the pre-query history
# ---------------------------------------------------------------------------------------------
class SightingLabels:
    """PRIVATE: which living opponents each camera's current frame shows, and the region of every opponent."""

    def __init__(self, table):
        from cs2ab.data_adapter.derive import VIS_VISIBLE

        seen = ((table.vis & VIS_VISIBLE) > 0) & table.cam_alive[:, :, None] & table.enemy_alive[:, None, :]
        self._seen = torch.as_tensor(seen)                                               # [N, 5 cameras, 5 opponents]
        self._region = torch.as_tensor(table.enemy_region.astype("int64"))               # [N, 5], -1 = dead
        self._offset = torch.as_tensor(table.ep_offset[:-1].astype("int64"))
        self._length = torch.as_tensor(table.ep_len.astype("int64"))

    def current(self, env):
        """``(seen [B, 5, 5] in presented slot order, region [B, 5])`` for the environment's current step."""
        if env.mode == "deploy":
            raise PermissionError("sighting labels are private: label generation or hindsight diagnostics only")
        device = env.episodes.device
        if self._seen.device != device:
            self._seen, self._region = self._seen.to(device), self._region.to(device)
            self._offset, self._length = self._offset.to(device), self._length.to(device)
        inside = env.t < self._length[env.episodes]
        row = self._offset[env.episodes] + torch.clamp(torch.full_like(env.episodes, env.t), max=self._length[env.episodes] - 1)
        seen = self._seen[row] & inside[:, None, None]
        if env.slot_perm is not None:
            seen = seen.gather(1, env.slot_perm[:, :, None].expand(-1, -1, seen.shape[-1]))
        return seen, self._region[row]


class SightCollector:
    """Rollout hook (training episodes, label-generation mode): per-camera sighting labels at sampled decision steps.

    ``novel_below``: when set, a sighting only counts if the observer's previous belief on that opponent's region is
    below the value, i.e. the frame would be news rather than a re-sighting of an opponent the belief already places.
    """

    def __init__(self, features, labels: SightingLabels, novel_below: float | None = None, sample_prob: float = 1.0, seed: int = 0):
        self.features, self.labels, self.novel_below, self.sample_prob = features, labels, novel_below, sample_prob
        self.gen = torch.Generator().manual_seed(seed)
        self.x, self.y = [], []

    def before_query(self, ctx, env, observer, state, tracker, side, targets):
        if ctx.t % ctx.every != 0 or ctx.t >= targets.m_now.shape[1]:
            return
        if self.sample_prob < 1.0 and float(torch.rand((), generator=self.gen)) >= self.sample_prob:
            return
        live = targets.m_now[:, ctx.t]
        if not live.any():
            return
        seen, region = self.labels.current(env)
        if self.novel_below is not None:
            belief = ctx.belief_now.gather(1, region.clamp(min=0))                       # [B, 5 opponents]
            seen = seen & (belief < self.novel_below)[:, None, :]
        with torch.no_grad():
            feats = self.features(ctx)
        self.x.append(feats[live].float().cpu())
        self.y.append(seen.any(-1)[live].float().cpu())

    def after_step(self, *args):
        pass

    def dataset(self):
        return torch.cat(self.x), torch.cat(self.y)


class PerCameraPolicy(Policy):
    """Query the cameras with the highest per-camera score (optionally only when the best score exceeds a threshold)."""

    def __init__(self, scorer: Scorer, features, budget: int, name: str, threshold: float | None = None):
        self.scorer, self.features, self.k, self.name, self.threshold = scorer, features, budget, name, threshold

    def scores(self, ctx: PolicyContext) -> torch.Tensor:
        self.scorer.eval()
        with torch.no_grad():
            scores = self.scorer(self.features(ctx)).float()
        return scores - 1e3 * ctx.dead.float()                       # never prefer a camera already known to be dead (see ScoredPolicy)

    def select(self, ctx: PolicyContext) -> torch.Tensor:
        if not self.is_query_step(ctx):
            return self.empty(ctx)
        scores = self.scores(ctx)
        choice = self.top_k(scores, ctx.budget)
        if self.threshold is not None:
            choice = choice & (scores.max(1).values > self.threshold)[:, None]
        return choice


def fit_classifier(x: torch.Tensor, y: torch.Tensor, *, hidden: int = 256, epochs: int = 6, batch: int = 4096, lr: float = 1e-3,
                   weight_decay: float = 1e-4, seed: int = 0, device="cuda") -> Scorer:
    """Per-camera logistic model of the sighting labels (binary cross-entropy)."""
    torch.manual_seed(seed)
    scorer = Scorer(x.shape[1], y.shape[1], hidden=hidden).to(device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * max(len(x) // batch, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    x_dev, y_dev = x.to(device), y.to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    scorer.train()
    for _ in range(steps):
        idx = torch.randint(0, len(x_dev), (batch,), device=device, generator=gen)
        value = torch.nn.functional.binary_cross_entropy_with_logits(scorer.net(x_dev[idx]), y_dev[idx])
        opt.zero_grad(set_to_none=True)
        value.backward()
        opt.step()
        sched.step()
    scorer.eval()
    return scorer


def ranking_auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    """Area under the ROC curve of pooled (camera, step) scores; ties are broken arbitrarily."""
    score, label = score.flatten().double(), label.flatten().double()
    pos, neg = label.sum(), (1 - label).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    rank = torch.empty_like(score)
    rank[score.argsort()] = torch.arange(1, len(score) + 1, dtype=torch.float64)
    return float((rank[label > 0.5].sum() - pos * (pos + 1) / 2) / (pos * neg))


@dataclass
class SightConfig:
    budget: int = 1
    every: int = 1
    rounds: int = 3
    eps: float = 0.2
    sample_prob: float = 1.0
    hidden: int = 256
    epochs: int = 6
    novel_below: float | None = 0.5
    seed: int = 0


def train_sight_selector(observer, store, table, cfg: SightConfig, base_policy: Policy, *, verbose: bool = True, name: str = "sight"):
    """Fit the sighting forecaster on the histories its own deployment produces (same refresh loop as the gain selector)."""
    train_eps, val_eps = table.episodes_of("train"), table.episodes_of("val")
    labels = SightingLabels(table)
    current: Policy = base_policy
    xs, ys, log = [], [], []
    best, best_policy = float("inf"), None
    for it in range(cfg.rounds):
        behaviour = EpisodeMixture([EpsilonGreedy(current, cfg.eps, seed=cfg.seed + 10 * it), EpsilonGreedy(base_policy, 0.5, seed=cfg.seed + 10 * it + 1),
                                    Thinned(EpsilonGreedy(current, cfg.eps, seed=cfg.seed + 10 * it + 2), seed=cfg.seed + 10 * it + 3)],
                                   [0.5, 0.2, 0.3], seed=cfg.seed + it)
        collector = SightCollector(memory_features, labels, cfg.novel_below, cfg.sample_prob, seed=cfg.seed + 100 * it)
        rollout(observer, behaviour, store, train_eps, cfg.budget, every=cfg.every, mode="label_generation", collector=collector,
                batch_size=256, permute_seed=cfg.seed + 100 * it)
        x, y = collector.dataset()
        xs.append(x); ys.append(y)
        scorer = fit_classifier(torch.cat(xs), torch.cat(ys), hidden=cfg.hidden, epochs=cfg.epochs, seed=cfg.seed + it, device=store.device)
        policy = PerCameraPolicy(scorer, memory_features, cfg.budget, name=name)
        probe = SightCollector(memory_features, labels, cfg.novel_below, 1.0, seed=0)
        # Validation labels are read for a diagnostic only (how predictable the sightings are); the policy itself stays deployable.
        val = rollout(observer, policy, store, val_eps, cfg.budget, every=cfg.every, mode="oracle_diagnostic", collector=probe).metrics()
        vx, vy = probe.dataset()
        with torch.no_grad():
            auroc = ranking_auroc(scorer(vx.to(store.device)).float().cpu(), vy)
        score = val["brier_now"] + val["brier_fut"]
        log.append({"round": it, "samples": int(sum(len(v) for v in xs)), "val_brier_now": val["brier_now"], "val_brier_fut": val["brier_fut"],
                    "val_logloss_now": val["logloss_now"], "valid_per_step": val["cost_valid_per_step"], "label_rate": float(y.mean()),
                    "val_label_rate": float(vy.mean()), "val_auroc_on_policy": auroc})
        if verbose:
            print(f"  [{name}] round {it}: {log[-1]['samples']} samples, label rate {log[-1]['label_rate']:.4f}, val AUROC {auroc:.3f}, "
                  f"val brier now {val['brier_now']:.5f} fut {val['brier_fut']:.5f}", flush=True)
        if score < best:
            best, best_policy = score, policy
        current = policy
    return best_policy, log
