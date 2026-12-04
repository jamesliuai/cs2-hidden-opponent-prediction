"""Audit of the counterfactual gain labels: what is one more frame worth to the frozen observer, and can it be predicted?

python scripts/gain_audit.py --map de_dust2 --track priv_full --seed 0

Round robin (one camera per step) drives the history. At sampled decision steps every single-camera query is
branched against the empty query, exactly as in selector training, for horizons of 1 and 8 steps. Each candidate
frame is put in one category using PRIVATE labels (analysis only):

  known_gone         the camera already answered "no frame" earlier (a query teaches nothing)
  gone_unknown       the player is gone but the policy has not found out yet
  no_sighting        a frame that shows no living opponent
  resighting         a frame that shows only opponents the belief already places (region probability >= 0.5)
  new_sighting       a frame that shows an opponent the belief does not place (region probability < 0.5)

The audit is run on TRAINING episodes (the selector's label source; the observer was fitted on them) and on
VALIDATION episodes (held out from the observer) to expose any in-sample bias of the labels. When the trained
gain selector is available its predicted gains are compared with the realised ones on validation.
Gains are in the units of the training loss: squared error summed over regions, current plus one-second head.
Output: ``reports/results/gain_audit_<track>_<map>.json``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from cs2ab import experiments as X
from cs2ab.baselines import schedules as S
from cs2ab.evaluation.rollout import branch_losses, candidate_sets, rollout
from cs2ab.models.selector import SightingLabels
from cs2ab.paths import RESULTS, ensure

CATEGORIES = ("known_gone", "gone_unknown", "no_sighting", "resighting", "new_sighting")


class AuditCollector:
    def __init__(self, labels: SightingLabels, horizons, continuation, selector=None, sample_prob: float = 0.2, seed: int = 0):
        self.labels, self.horizons, self.continuation, self.selector, self.sample_prob = labels, horizons, continuation, selector, sample_prob
        self.gen = torch.Generator().manual_seed(seed)
        self.rows = {"category": [], "pred": [], "choice": [], "null": {h: [] for h in horizons}, "gain": {h: [] for h in horizons}}

    def before_query(self, ctx, env, observer, state, tracker, side, targets):
        if ctx.t >= targets.m_now.shape[1] or float(torch.rand((), generator=self.gen)) >= self.sample_prob:
            return
        live = targets.m_now[:, ctx.t]
        if not live.any():
            return
        candidates = candidate_sets(1, device=live.device, include_null=True)
        for h in self.horizons:
            losses = branch_losses(observer, env, state, tracker, side, targets, candidates, budget=1, every=1, horizon=h, continuation=self.continuation)
            self.rows["gain"][h].append((losses[:, :1] - losses[:, 1:])[live].float().cpu())
            self.rows["null"][h].append(losses[live, 0].float().cpu())
        seen, region = self.labels.current(env)
        belief = ctx.belief_now.gather(1, region.clamp(min=0))
        new = (seen & (belief < 0.5)[:, None, :]).any(-1)
        shows = seen.any(-1)
        _, response = env.peek_all()
        frame = response == 1
        category = torch.full(frame.shape, 2, dtype=torch.long, device=frame.device)
        category[frame & shows & ~new] = 3
        category[frame & new] = 4
        category[~frame] = 1
        category[ctx.dead] = 0
        self.rows["category"].append(category[live].cpu())
        self.rows["choice"].append(self.continuation.select(ctx)[live].cpu())
        if self.selector is not None:
            self.rows["pred"].append(self.selector.scores(ctx)[live].float().cpu())

    def after_step(self, *args):
        pass


def describe(values: torch.Tensor) -> dict:
    v = values.double().numpy()
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, "median": float(np.median(v)),
            "share_negative": float((v < 0).mean()), "p05": float(np.quantile(v, 0.05)), "p95": float(np.quantile(v, 0.95))}


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--observer", default="evgru")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--sample-prob", type=float, default=0.2)
    args = parser.parse_args()

    track = X.load_track(args.map, args.track)
    track.suffix = args.suffix
    table, store = track.table, track.store
    observer = X.load_observer(track, f"s{args.seed}__{args.observer}")
    if observer is None:
        raise SystemExit("train the observer first")
    selector = X.load_selector(track, observer, args.seed, args.observer, "gain_h8", 1)
    labels = SightingLabels(table)
    horizons = (1, 8)
    out = {"experiment": track.experiment, "seed": args.seed, "horizons": list(horizons), "categories": list(CATEGORIES), "splits": {}}
    for split, mode in (("train", "label_generation"), ("val", "oracle_diagnostic")):
        behaviour = S.RoundRobin(skip_dead=True)
        collector = AuditCollector(labels, horizons, behaviour, selector, args.sample_prob, seed=args.seed)
        rollout(observer, behaviour, store, table.episodes_of(split), 1, mode=mode, collector=collector, batch_size=256)
        category = torch.cat(collector.rows["category"])                # [N, 5]
        choice = torch.cat(collector.rows["choice"])                    # [N, 5] round robin's own pick
        block = {"decision_steps": int(len(category)), "category_share": {name: float((category == i).float().mean()) for i, name in enumerate(CATEGORIES)}}
        for h in horizons:
            gain, null = torch.cat(collector.rows["gain"][h]), torch.cat(collector.rows["null"][h])
            entry = {"mean_loss_without_query": float(null.mean()), "by_category": {name: describe(gain[category == i]) for i, name in enumerate(CATEGORIES)},
                     "all_candidates": describe(gain.flatten()), "round_robin_choice": describe(gain[choice]), "best_candidate_in_hindsight": describe(gain.max(1).values),
                     "uniform_random_candidate": describe(gain.mean(1))}
            live_cam = category >= 2
            entry["best_live_candidate_in_hindsight"] = describe(torch.where(live_cam, gain, torch.full_like(gain, -1e9)).max(1).values[live_cam.any(1)])
            if collector.rows["pred"]:
                pred = torch.cat(collector.rows["pred"])
                top = pred.argmax(1, keepdim=True)
                entry["selector"] = {"choice": describe(gain.gather(1, top).squeeze(1)),
                                     "choice_category_share": {name: float((category.gather(1, top) == i).float().mean()) for i, name in enumerate(CATEGORIES)},
                                     "pearson_predicted_vs_realised": float(torch.corrcoef(torch.stack([pred.flatten().double(), gain.flatten().double()]))[0, 1]),
                                     "spearman_predicted_vs_realised": spearman(pred.flatten(), gain.flatten()),
                                     "mean_predicted_by_category": {name: float(pred[category == i].mean()) if (category == i).any() else None for i, name in enumerate(CATEGORIES)}}
            block[f"horizon_{h}"] = entry
            parts = "  ".join(f"{name} {entry['by_category'][name].get('mean', float('nan')):+.4f} (neg {entry['by_category'][name].get('share_negative', float('nan')):.2f})" for name in CATEGORIES)
            print(f"{split:5s} h={h}: null loss {entry['mean_loss_without_query']:.4f} | {parts} | rr pick {entry['round_robin_choice']['mean']:+.4f} "
                  f"best {entry['best_candidate_in_hindsight']['mean']:+.4f}" + (f" selector {entry['selector']['choice']['mean']:+.4f} r {entry['selector']['pearson_predicted_vs_realised']:.3f}"
                                                                                  if "selector" in entry else ""), flush=True)
        out["splits"][split] = block
    path = ensure(RESULTS) / f"gain_audit_{args.track}{args.suffix}_{args.map}.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main()
