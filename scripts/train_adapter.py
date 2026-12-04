"""Train cross-fitted evidence adapters for one map.

Training matches are split into folds; adapter ``f`` is trained on every training match NOT in fold
``f`` and later produces the features of fold ``f``. Validation and test matches are served by
adapter 0. No adapter ever produces features for a match it was trained on.

Each fold trains two heads on the same frozen-encoder pass: one reading the full patch grid and one
reading 16 spatially pooled tokens (the low-budget representation).

Outputs: ``RUNS/perception/<map>/<name>_fold<f>.pt`` and ``reports/results/adapter_<map>_<name>.json``
(out-of-fold read-out quality on training matches and on validation matches, plus the in-sample
figure for comparison).
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from cs2ab.data_adapter.episodes import EpisodeTable
from cs2ab.evaluation.registry import log_event
from cs2ab.models.perception import evaluate_adapter, fold_assignment, train_adapter
from cs2ab.paths import FRAMES, RESULTS, RUNS, ensure

KEYS = ("any_auroc", "any_ap", "any_recall_at_fpr1", "own_region_top1", "det_region_top1_hit", "det_region_top5_hit")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--tag", default="448x252_q85")
    parser.add_argument("--size", type=int, nargs=2, default=[672, 378])
    parser.add_argument("--name", default="dino672")
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="smoke test: use only the first N training matches")
    args = parser.parse_args()

    table = EpisodeTable.load(args.map)
    ids = [str(m) for m in table.match_ids]
    split = {m: int(s) for m, s in zip(ids, table.match_split)}
    have = {m for m in ids if (FRAMES / args.tag / m).exists()}
    train = sorted(m for m in ids if split[m] == 0 and m in have)
    val = sorted(m for m in ids if split[m] == 1 and m in have)
    missing = sorted(m for m in ids if m not in have)
    if args.limit:
        train, val = train[: args.limit], val[:1]
    print(f"{args.map}: {len(train)} train / {len(val)} val matches with frames; missing frames for {len(missing)} matches", flush=True)
    folds = fold_assignment(train, args.folds, seed=args.seed)
    out_dir = ensure(RUNS / "perception" / args.map)
    size = tuple(args.size)
    report = {"map": args.map, "name": args.name, "frame_tag": args.tag, "encoder_size": list(size), "folds": folds, "missing_matches": missing, "adapters": {}}
    for fold in range(args.folds):
        own = [m for m in train if folds[m] != fold]           # this adapter's training matches
        held = [m for m in train if folds[m] == fold]          # training matches it will serve
        started = time.time()
        heads, info = train_adapter(args.map, args.tag, size, own, epochs=args.epochs, workers=args.workers, seed=args.seed + fold,
                                    log=lambda s: print(s, flush=True))
        quality = {"held_out_train_fold": evaluate_adapter(heads, args.map, args.tag, size, held, workers=args.workers),
                   "validation": evaluate_adapter(heads, args.map, args.tag, size, val, workers=args.workers),
                   "in_sample": evaluate_adapter(heads, args.map, args.tag, size, own, workers=args.workers)}
        torch.save({"heads": {g: h.state_dict() for g, h in heads.items()}, "config": next(iter(heads.values())).describe(), "fold": fold,
                    "trained_on": own, "serves": held, "info": info, "quality": quality}, out_dir / f"{args.name}_fold{fold}.pt")
        report["adapters"][str(fold)] = {"info": info, "quality": quality}
        (ensure(RESULTS) / f"adapter_{args.map}_{args.name}.json").write_text(json.dumps(report, indent=1))
        for where, per_grid in quality.items():
            for grid, m in per_grid.items():
                print(f"fold {fold} {where:20s} {grid:7s} " + " ".join(f"{k}={m[k]:.3f}" for k in KEYS), flush=True)
        print(f"fold {fold}: trained on {len(own)} matches in {time.time() - started:.0f}s", flush=True)
        log_event("train_adapter", map=args.map, name=args.name, fold=fold, info=info, quality=quality)
        del heads
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
