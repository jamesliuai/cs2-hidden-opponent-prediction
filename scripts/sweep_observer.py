"""Validation sweep over observer capacity and regularisation (privileged tokens).

Writes one JSON line per configuration to ``RUNS/sweeps/<name>.jsonl``. Selection uses the
validation split only.
"""

from __future__ import annotations

import argparse
import json
import time

from cs2ab.baselines.priors import TimePrior
from cs2ab.data_adapter.episodes import EpisodeTable
from cs2ab.models.observer import ObserverConfig
from cs2ab.models.train import TrainConfig, train_observer
from cs2ab.paths import RUNS, ensure
from cs2ab.replay.env import ReplayStore
from cs2ab.replay.sensors import privileged_tokens

GRID = {
    "h384_d10": dict(model=dict(hidden=384, slot_dim=128, dropout=0.1), train=dict()),
    "h256_d30": dict(model=dict(hidden=256, slot_dim=64, dropout=0.3), train=dict()),
    "h128_d30": dict(model=dict(hidden=128, slot_dim=64, dropout=0.3), train=dict()),
    "h256_d50": dict(model=dict(hidden=256, slot_dim=64, dropout=0.5), train=dict()),
    "h128_d50": dict(model=dict(hidden=128, slot_dim=32, dropout=0.5), train=dict()),
    "h64_d20": dict(model=dict(hidden=64, slot_dim=32, dropout=0.2), train=dict()),
    "h256_d30_wd": dict(model=dict(hidden=256, slot_dim=64, dropout=0.3), train=dict(weight_decay=1e-2)),
    "h256_d30_lr1e3": dict(model=dict(hidden=256, slot_dim=64, dropout=0.3), train=dict(lr=1e-3)),
    "h256_d30_pd20": dict(model=dict(hidden=256, slot_dim=64, dropout=0.3, payload_dropout=0.2), train=dict()),
    "h256_d30_noperm": dict(model=dict(hidden=256, slot_dim=64, dropout=0.3), train=dict(permute_slots=False)),
    "h256_d30_all": dict(model=dict(hidden=256, slot_dim=64, dropout=0.3), train=dict(schedule="all")),
    "h256_d30_noprior": dict(model=dict(hidden=256, slot_dim=64, dropout=0.3, prior_bins=0), train=dict()),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--variant", default="full")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--name", default="priv_sweep")
    args = parser.parse_args()

    table = EpisodeTable.load(args.map)
    store = ReplayStore(table, privileged_tokens(table, args.variant), f"priv_{args.variant}", device="cuda")
    prior = TimePrior(table, device="cuda")
    out = ensure(RUNS / "sweeps") / f"{args.name}_{args.map}_{args.variant}.jsonl"
    for name, spec in GRID.items():
        if args.only and name not in args.only:
            continue
        model = dict(prior_bins=prior.logit_now.shape[1])
        model.update(spec["model"])
        cfg = ObserverConfig(obs_dim=store.dim, **model)
        tc = TrainConfig(steps=args.steps, eval_every=250, **spec["train"])
        started = time.time()
        _, hist = train_observer(store, cfg, tc, prior=prior if cfg.prior_bins else None, verbose=False)
        best = min(hist["history"], key=lambda r: r["val_score"])
        row = {"name": name, "map": args.map, "variant": args.variant, "parameters": hist["parameters"], "best_step": best["step"],
               "val_score": best["val_score"], "val": best["val"], "final_val_score": hist["history"][-1]["val_score"],
               "final_train": [hist["history"][-1]["train_now"], hist["history"][-1]["train_fut"]], "seconds": time.time() - started}
        with out.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        brief = " ".join(f"{k}:{v['brier_now']:.5f}" for k, v in best["val"].items())
        print(f"{name:18s} params {hist['parameters']:8d} best@{best['step']:5d} val {best['val_score']:.5f} | {brief} | {row['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
