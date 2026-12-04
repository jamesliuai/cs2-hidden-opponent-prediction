"""Camera schedules.

Open-loop generators return a full ``[B, T, 5]`` boolean schedule that does not
depend on any observation. Closed-loop policies implement ``select(ctx)`` and
may use only the permitted history carried by :class:`PolicyContext`.

Budget convention: at most ``k`` cameras on a query step; with ``every = n`` a
query step happens every ``n``-th decision step (acquired frames per second =
``4 * k / n``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cs2ab.replay.env import NUM_SLOTS


# ---------------------------------------------------------------------------------------------
# Open-loop schedules
# ---------------------------------------------------------------------------------------------
def none_schedule(B: int, T: int, device="cpu") -> torch.Tensor:
    return torch.zeros(B, T, NUM_SLOTS, dtype=torch.bool, device=device)


def all_schedule(B: int, T: int, device="cpu", every: int = 1) -> torch.Tensor:
    s = torch.zeros(B, T, NUM_SLOTS, dtype=torch.bool, device=device)
    s[:, ::every] = True
    return s


def fixed_schedule(B: int, T: int, slot: int = 0, device="cpu", every: int = 1) -> torch.Tensor:
    s = torch.zeros(B, T, NUM_SLOTS, dtype=torch.bool, device=device)
    s[:, ::every, slot] = True
    return s


def round_robin_schedule(B: int, T: int, k: int = 1, every: int = 1, device="cpu", phase: torch.Tensor | None = None) -> torch.Tensor:
    """Cycle through the five slots, ``k`` consecutive slots per query step."""
    s = torch.zeros(B, T, NUM_SLOTS, dtype=torch.bool, device=device)
    query_steps = torch.arange(0, T, every, device=device)
    start = (torch.arange(len(query_steps), device=device) * k)[None, :]
    if phase is not None:
        start = start + phase.to(device)[:, None]
    else:
        start = start.expand(B, -1)
    for i in range(k):
        slot = (start + i) % NUM_SLOTS
        s[torch.arange(B, device=device)[:, None], query_steps[None, :], slot] = True
    return s


def random_schedule(B: int, T: int, k: int = 1, every: int = 1, device="cpu", generator: torch.Generator | None = None) -> torch.Tensor:
    """Uniformly random ``k`` distinct slots on each query step."""
    s = torch.zeros(B, T, NUM_SLOTS, dtype=torch.bool, device=device)
    n_q = len(range(0, T, every))
    scores = torch.rand(B, n_q, NUM_SLOTS, generator=generator, device=generator.device if generator is not None else "cpu").to(device)
    top = scores.topk(k, dim=-1).indices
    picked = torch.zeros(B, n_q, NUM_SLOTS, dtype=torch.bool, device=device).scatter_(-1, top, True)
    s[:, ::every] = picked
    return s


def sticky_schedule(B: int, T: int, mean_dwell: float, device="cpu", generator: torch.Generator | None = None) -> torch.Tensor:
    """Stay on one slot for a geometric dwell time, then jump to a random slot."""
    gen_device = generator.device if generator is not None else "cpu"
    switch = torch.rand(B, T, generator=generator, device=gen_device) < (1.0 / mean_dwell)
    switch[:, 0] = True
    target = torch.randint(0, NUM_SLOTS, (B, T), generator=generator, device=gen_device)
    index = torch.where(switch, torch.arange(T, device=gen_device)[None, :].expand(B, T), torch.zeros(B, T, dtype=torch.long, device=gen_device))
    last_switch = index.cummax(1).values
    slot = target.gather(1, last_switch)
    return torch.nn.functional.one_hot(slot, NUM_SLOTS).bool().to(device)


def bernoulli_schedule(B: int, T: int, device="cpu", generator: torch.Generator | None = None, max_p: float = 0.6) -> torch.Tensor:
    gen_device = generator.device if generator is not None else "cpu"
    p = torch.rand(B, 1, 1, generator=generator, device=gen_device) * max_p
    return (torch.rand(B, T, NUM_SLOTS, generator=generator, device=gen_device) < p).to(device)


def training_mixture(B: int, T: int, device="cpu", generator: torch.Generator | None = None) -> torch.Tensor:
    """Randomized camera schedules mixed with round-robin schedules (observer training distribution)."""
    gen_device = generator.device if generator is not None else "cpu"
    kind = torch.rand(B, generator=generator, device=gen_device)
    out = torch.zeros(B, T, NUM_SLOTS, dtype=torch.bool, device=device)

    def pick(options):
        return options[int(torch.randint(0, len(options), (1,), generator=generator, device=gen_device).item())]

    for b in range(B):
        u = float(kind[b])
        if u < 0.22:
            sched = random_schedule(1, T, k=pick([1, 1, 2]), every=1, device=device, generator=generator)
        elif u < 0.42:
            phase = torch.randint(0, NUM_SLOTS, (1,), generator=generator, device=gen_device)
            sched = round_robin_schedule(1, T, k=pick([1, 1, 2]), every=1, device=device, phase=phase)
        elif u < 0.54:
            sched = all_schedule(1, T, device=device, every=pick([1, 1, 2, 4]))
        elif u < 0.72:
            every = pick([2, 4, 8, 16, 32])
            if float(torch.rand(1, generator=generator, device=gen_device)) < 0.5:
                phase = torch.randint(0, NUM_SLOTS, (1,), generator=generator, device=gen_device)
                sched = round_robin_schedule(1, T, k=1, every=every, device=device, phase=phase)
            else:
                sched = random_schedule(1, T, k=1, every=every, device=device, generator=generator)
        elif u < 0.86:
            sched = sticky_schedule(1, T, mean_dwell=pick([2.0, 4.0, 8.0, 16.0]), device=device, generator=generator)
        elif u < 0.97:
            sched = bernoulli_schedule(1, T, device=device, generator=generator)
        else:
            sched = none_schedule(1, T, device=device)
        out[b] = sched[0]
    return out


# ---------------------------------------------------------------------------------------------
# Closed-loop policies
# ---------------------------------------------------------------------------------------------
@dataclass
class PolicyContext:
    """Everything a deployable policy may read before choosing (permitted history only)."""

    t: int                                # public step counter (elapsed time)
    budget: int
    every: int
    memory: torch.Tensor                  # [B, H] pre-query observer memory
    stale: torch.Tensor                   # [B, 5] steps since each slot last returned a frame (as of the previous step)
    seen: torch.Tensor                    # [B, 5] slot has returned at least one frame
    dead: torch.Tensor                    # [B, 5] slot has returned UNAVAILABLE (learned only by paying)
    since_query: torch.Tensor             # [B, 5] steps since each slot was last queried (large if never)
    last_payload: torch.Tensor            # [B, 5, D] most recent purchased frame per slot (zeros if none)
    belief_now: torch.Tensor              # [B, K] observer's previous current-occupancy probabilities
    side: torch.Tensor                    # [B] declared static context
    since_det: torch.Tensor | None = None  # [B, 5] steps since a purchased frame of the slot showed a detection (large if never)
    picks: torch.Tensor | None = None      # [B, 20, 5] the last twenty queries (most recent last)


_MIX_1 = 0xFF51AFD7ED558CCD - (1 << 64)          # 64-bit finaliser constants, written as signed integers
_MIX_2 = 0xC4CEB9FE1A85EC53 - (1 << 64)


def hashed_uniform(seed: int, keys: torch.Tensor, t: int, n: int) -> torch.Tensor:
    """Counter-based uniform numbers in [0, 1): ``[len(keys), n]``, a pure function of (seed, key, step, column).

    Used by random baselines so that the random schedule of an episode does not depend on which other episodes
    share its batch or on its position in the batch.
    """
    column = torch.arange(1, n + 1, device=keys.device, dtype=torch.int64)[None, :]
    offset = (int(seed) * 2685821657736338717) % (1 << 64)                 # wrapped to 64 bits in Python, then to the signed range
    offset = offset - (1 << 64) if offset >= (1 << 63) else offset
    x = (keys.to(torch.int64)[:, None] * 1_000_003 + int(t)) * 6364136223846793005 + column * 1442695040888963407 + offset
    for constant in (_MIX_1, _MIX_2):
        x = (x ^ ((x >> 33) & 0x7FFFFFFF)) * constant
    x = x ^ ((x >> 33) & 0x7FFFFFFF)
    return ((x >> 11) & ((1 << 53) - 1)).double() / float(1 << 53)


class Policy:
    name = "policy"
    privileged = False
    supports_sparse = True          # defined for query rates below one decision per step (``every`` > 1)

    def reset(self, batch: int, device) -> None:  # noqa: D401
        """Called once per rollout."""

    def bind_rows(self, keys: torch.Tensor) -> None:
        """One integer per batch row naming its random-number stream. Only random baselines use it; no learned
        policy implements it, and nothing but a stream id may be derived from it."""

    def select(self, ctx: PolicyContext) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    def is_query_step(ctx: PolicyContext) -> bool:
        return ctx.t % ctx.every == 0

    @staticmethod
    def top_k(scores: torch.Tensor, k: int) -> torch.Tensor:
        top = scores.topk(k, dim=-1).indices
        return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True)

    @staticmethod
    def empty(ctx: PolicyContext) -> torch.Tensor:
        return torch.zeros(ctx.stale.shape, dtype=torch.bool, device=ctx.stale.device)


class NoQuery(Policy):
    name = "no_observation"

    def select(self, ctx):
        return self.empty(ctx)


class AllCameras(Policy):
    name = "all_five"

    def select(self, ctx):
        return ~self.empty(ctx) if self.is_query_step(ctx) else self.empty(ctx)


class FixedCamera(Policy):
    """Always the same slot; with ``switch_on_death`` it moves to the next slot once its camera is known dead."""

    def __init__(self, slot: int = 0, switch_on_death: bool = False):
        self.slot, self.switch = slot, switch_on_death
        self.name = "fixed_switch_on_death" if switch_on_death else "fixed_camera"

    def select(self, ctx):
        if not self.is_query_step(ctx):
            return self.empty(ctx)
        B = ctx.stale.shape[0]
        order = (self.slot + torch.arange(NUM_SLOTS, device=ctx.stale.device)) % NUM_SLOTS
        scores = -torch.arange(NUM_SLOTS, device=ctx.stale.device).float()[None, :].expand(B, -1).clone()
        ranked = torch.zeros(B, NUM_SLOTS, device=ctx.stale.device)
        ranked[:, order] = scores
        if self.switch:
            ranked = ranked - 100.0 * ctx.dead.float()
        return self.top_k(ranked, ctx.budget)


class RandomCamera(Policy):
    """Uniformly random distinct slots; the draws of an episode depend on (seed, episode stream, step) only."""

    def __init__(self, seed: int = 0, skip_dead: bool = False):
        self.seed, self.skip_dead = seed, skip_dead
        self.name = "random_alive" if skip_dead else "random"
        self.keys = None

    def reset(self, batch, device):
        self.keys = None

    def bind_rows(self, keys):
        self.keys = keys.long()

    def select(self, ctx):
        if not self.is_query_step(ctx):
            return self.empty(ctx)
        keys = self.keys if self.keys is not None else torch.arange(ctx.stale.shape[0])
        scores = hashed_uniform(self.seed, keys.to(ctx.stale.device), ctx.t, NUM_SLOTS).float()
        if self.skip_dead:
            scores = scores - 10.0 * ctx.dead.float()
        return self.top_k(scores, ctx.budget)


class RoundRobin(Policy):
    """Least-recently-queried order. ``skip_dead`` drops slots that have answered UNAVAILABLE.

    With one camera per query step, least-recently-viewed and round robin coincide; the
    informative distinction is whether the cycle keeps paying for cameras known to be gone.
    """

    def __init__(self, skip_dead: bool = False):
        self.skip_dead = skip_dead
        self.name = "round_robin_alive" if skip_dead else "round_robin"

    def select(self, ctx):
        if not self.is_query_step(ctx):
            return self.empty(ctx)
        # Break ties by slot index so the cycle is deterministic.
        scores = ctx.since_query.float() - 1e-3 * torch.arange(NUM_SLOTS, device=ctx.stale.device).float()[None, :]
        if self.skip_dead:
            scores = scores - 1e6 * ctx.dead.float()
        return self.top_k(scores, ctx.budget)


class SalienceLastFrame(Policy):
    """Prefer the slot whose most recently purchased frame was most salient, refreshed by staleness.

    ``salience_fn(last_payload [B,5,D]) -> [B,5]`` scores a previously purchased frame (for
    example: how many opponents it showed). Score = salience * exp(-stale / tau) + bonus * stale,
    so a salient camera is revisited while every camera is eventually re-polled.
    """

    def __init__(self, salience_fn, tau_steps: float = 8.0, stale_bonus: float = 0.02, skip_dead: bool = True, name: str = "last_frame_salience"):
        self.salience_fn, self.tau, self.bonus, self.skip_dead, self.name = salience_fn, tau_steps, stale_bonus, skip_dead, name

    def select(self, ctx):
        if not self.is_query_step(ctx):
            return self.empty(ctx)
        salience = self.salience_fn(ctx.last_payload) * ctx.seen.float()
        scores = salience * torch.exp(-ctx.stale.float() / self.tau) + self.bonus * ctx.since_query.float().clamp(max=400)
        scores = scores - 1e-4 * torch.arange(NUM_SLOTS, device=scores.device).float()[None, :]
        if self.skip_dead:
            scores = scores - 1e6 * ctx.dead.float()
        return self.top_k(scores, ctx.budget)
