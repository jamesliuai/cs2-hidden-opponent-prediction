"""Development diagnostic (validation split of the development map only): why does the gain selector fail the positive control?

Trains variants of the gain selector against a stored frozen observer and prints the validation Brier score of each round next
to the rotation, the follow-the-last-sighting rule and all five feeds.

    python selector_scorer_diagnostic.py --track ctrl_beacon --suffix _quick --variants mlp slot
    python selector_scorer_diagnostic.py --track priv_full --suffix "" --variants slot mlp

This is the script as it was run before the protocol was frozen, kept as the record behind two numbers in the review
(``selector_scorer_ctrl_beacon_quick.out`` and ``selector_scorer_priv_full.out`` beside it are its outputs; the second run
was stopped after the first round of the flat scorer). It is not part of the pipeline. The slot-shared scorer it
prototypes became the gain selector of the package (``cs2ab/models/selector.py``), so the script needs the package as
it was on that day and is not maintained.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cs2ab import experiments as X  # noqa: E402
from cs2ab.baselines import schedules as S  # noqa: E402
from cs2ab.evaluation.rollout import NEVER, candidate_sets, rollout  # noqa: E402
from cs2ab.models.observer import time_features  # noqa: E402
from cs2ab.models.selector import (EpisodeMixture, EpsilonGreedy, ScoredPolicy, Scorer, Thinned, collect_gains, fit_scorer,  # noqa: E402
                                   memory_features)

NUM_SLOTS = 5


def make_slot_features(observer):
    """Flat feature vector [global | 5 x per-slot]: the per-slot block holds everything that belongs to one camera."""
    n_tr = observer.n_traces
    slot_dim = 7 + n_tr

    def features(ctx):
        B = ctx.stale.shape[0]
        step = torch.full((B,), ctx.t, device=ctx.stale.device, dtype=torch.long)
        side = torch.nn.functional.one_hot(ctx.side, 2).float()
        memory = ctx.memory.float()
        if n_tr:
            slot_trace = memory[:, -NUM_SLOTS * n_tr:].view(B, NUM_SLOTS, n_tr)
            core = memory[:, : -NUM_SLOTS * n_tr]
        else:
            slot_trace = memory.new_zeros(B, NUM_SLOTS, 0)
            core = memory
        slots = torch.cat([
            (torch.log1p(ctx.stale.float()) / 5.0)[..., None], ctx.seen.float()[..., None], ctx.dead.float()[..., None],
            (torch.log1p(ctx.since_query.clamp(max=NEVER).float()) / 8.0)[..., None], (ctx.since_query >= NEVER).float()[..., None],
            (torch.log1p(ctx.since_det.clamp(max=NEVER).float()) / 8.0)[..., None], (ctx.since_det >= NEVER).float()[..., None],
            slot_trace], -1)                                                         # [B, 5, slot_dim]
        return torch.cat([core, time_features(step), side, slots.flatten(1)], -1)

    features.slot_dim = slot_dim
    features.global_dim = observer.memory_dim - NUM_SLOTS * n_tr + 12 + 2
    return features


class SlotScorer(nn.Module):
    """Permutation-equivariant scorer: one shared network scores every camera from its own history and a pooled context."""

    def __init__(self, global_dim: int, slot_dim: int, budget: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.global_dim, self.slot_dim = global_dim, slot_dim
        self.g = nn.Sequential(nn.LayerNorm(global_dim), nn.Linear(global_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.s = nn.Sequential(nn.Linear(slot_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("members", candidate_sets(budget).float())             # [C, 5]

    def net(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        g = self.g(x[:, : self.global_dim])
        s = self.s(x[:, self.global_dim:].view(B, NUM_SLOTS, self.slot_dim))
        cand = torch.einsum("cj,bjh->bch", self.members, s)
        context = torch.cat([g, s.mean(1), s.max(1).values], -1)[:, None].expand(-1, cand.shape[1], -1)
        return self.out(torch.cat([cand, context], -1)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) * self.scale


def evaluate(observer, policy, store, episodes, budget):
    m = rollout(observer, policy, store, episodes, budget).metrics()
    return m["brier_now"], m["brier_fut"], m["cost_valid_per_step"]


def train(observer, store, table, features, make_scorer, *, budget, rounds, horizon, epochs, sample_prob, eps, seed, name, mix):
    train_eps, val_eps = table.episodes_of("train"), table.episodes_of("val")
    base = S.RoundRobin(skip_dead=True)
    current = base
    xs, ys = [], []
    for it in range(rounds):
        started = time.time()
        if mix == "default":
            behaviour = EpisodeMixture([EpsilonGreedy(current, eps, seed=seed + 10 * it), EpsilonGreedy(base, 0.5, seed=seed + 10 * it + 1),
                                        Thinned(EpsilonGreedy(current, eps, seed=seed + 10 * it + 2), seed=seed + 10 * it + 3)], [0.5, 0.2, 0.3], seed=seed + it)
        else:                                                      # no thinned episodes: every decision step is a query step, as at deployment
            behaviour = EpisodeMixture([EpsilonGreedy(current, eps, seed=seed + 10 * it), EpsilonGreedy(base, 0.5, seed=seed + 10 * it + 1)], [0.7, 0.3], seed=seed + it)
        x, y, _ = collect_gains(observer, behaviour, features, store, train_eps, budget, horizon=horizon, continuation=current, sample_prob=sample_prob,
                                seed=seed + 100 * it)
        xs.append(x); ys.append(y)
        X_all, Y_all = torch.cat(xs), torch.cat(ys)
        scorer = fit_scorer(X_all, Y_all, epochs=epochs, seed=seed + it, device=store.device, init=make_scorer(X_all.shape[1], Y_all.shape[1]))
        policy = ScoredPolicy(scorer, features, budget, name=name)
        now, fut, valid = evaluate(observer, policy, store, val_eps, budget)
        best_c = Y_all.argmax(1)
        with torch.no_grad():
            pred = scorer(X_all[:200000].to(store.device)).cpu()
        agree = float((pred.argmax(1) == Y_all[:200000].argmax(1)).float().mean())
        print(f"  [{name}] round {it}: {len(X_all)} samples | gain mean {float(y.mean()):.4f} sd {float(y.std()):.4f} best-candidate share "
              f"{[round(float((best_c == c).float().mean()), 2) for c in range(Y_all.shape[1])]} | fit argmax agreement {agree:.2f} | "
              f"val brier now {now:.5f} fut {fut:.5f} valid/step {valid:.3f} [{time.time() - started:.0f}s]", flush=True)
        current = policy
    return current


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="ctrl_beacon")
    parser.add_argument("--suffix", default="_quick")
    parser.add_argument("--variants", nargs="+", default=["mlp", "slot"])
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--sample-prob", type=float, default=0.25)
    parser.add_argument("--eps", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    track = X.load_track(args.map, args.track)
    track.suffix = args.suffix
    observer = X.load_observer(track, f"s{args.seed}__evgru")
    assert observer is not None, "no stored observer"
    table, store = track.table, track.store
    val_eps = table.episodes_of("val")
    print(f"{track.experiment}: {len(table.episodes_of('train'))} train / {len(val_eps)} val episodes, memory dim {observer.memory_dim}, traces {observer.n_traces}", flush=True)
    for label, policy, budget in (("rotation", S.RoundRobin(skip_dead=True), args.budget), ("random living", S.RandomCamera(seed=11, skip_dead=True), args.budget),
                                  ("follow last sighting", S.SalienceLastFrame(track.detect_fn), args.budget), ("all five", S.AllCameras(), 5)):
        now, fut, valid = evaluate(observer, policy, store, val_eps, budget)
        print(f"  {label:22s} val brier now {now:.5f} fut {fut:.5f} valid/step {valid:.3f}", flush=True)

    slot_features = make_slot_features(observer)
    common = dict(budget=args.budget, rounds=args.rounds, horizon=args.horizon, epochs=args.epochs, sample_prob=args.sample_prob, eps=args.eps, seed=args.seed)
    for variant in args.variants:
        print(f"variant {variant}", flush=True)
        if variant == "mlp":                                        # the selector as built
            train(observer, store, table, memory_features, lambda i, o: Scorer(i, o, hidden=256), name="mlp", mix="default", **common)
        elif variant == "mlp_nothin":
            train(observer, store, table, memory_features, lambda i, o: Scorer(i, o, hidden=256), name="mlp_nothin", mix="nothin", **common)
        elif variant == "slot":
            train(observer, store, table, slot_features, lambda i, o: SlotScorer(slot_features.global_dim, slot_features.slot_dim, args.budget), name="slot",
                  mix="default", **common)
        elif variant == "slot_nothin":
            train(observer, store, table, slot_features, lambda i, o: SlotScorer(slot_features.global_dim, slot_features.slot_dim, args.budget), name="slot_nothin",
                  mix="nothin", **common)
        else:
            raise SystemExit(f"unknown variant {variant}")


if __name__ == "__main__":
    main()
