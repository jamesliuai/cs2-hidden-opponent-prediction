"""Reliability of the reported forecasts on the test split: raw and validation-calibrated, both heads.

python scripts/reliability.py --map de_dust2 --track priv_full --seed 0

The registry keeps per-episode sufficient statistics only, so this script re-runs the stored models
on the test matches and keeps per-cell probabilities. Calibration (two-parameter logistic scaling per
head) is fitted on validation matches, exactly as for the reported tables.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from cs2ab import experiments as X
from cs2ab.baselines import schedules as S
from cs2ab.evaluation.metrics import episode_targets, reliability
from cs2ab.evaluation.rollout import evaluate
from cs2ab.paths import RESULTS, ensure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--observer", default="evgru")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    track = X.load_track(args.map, args.track)
    track.suffix = args.suffix
    table, store = track.table, track.store
    prior = X.TimePrior(table, device=store.device)
    observer = X.load_observer(track, f"s{args.seed}__{args.observer}")
    if observer is None:
        raise SystemExit("train the observer first")
    configs = [("prior__no_observation__k0", prior, S.NoQuery(), 1),
               (f"{args.observer}__round_robin_alive__k1", observer, S.RoundRobin(skip_dead=True), 1),
               (f"{args.observer}__round_robin_alive__k2", observer, S.RoundRobin(skip_dead=True), 2),
               (f"{args.observer}__all_five__k5", observer, S.AllCameras(), 5)]
    for budget in (1, 2):
        selector = X.load_selector(track, observer, args.seed, args.observer, "gain_h8", budget)
        if selector is not None:
            configs.append((f"{args.observer}__gain_h8__k{budget}", observer, selector, budget))

    test = table.episodes_of("test")
    out = {"experiment": track.experiment, "seed": args.seed, "test_episodes": int(len(test)), "configs": {}}
    for name, model, policy, budget in configs:
        result, calibrator = evaluate(model, policy, store, table, budget, keep_logits=True, with_strata=False)
        targets = episode_targets(table, test, device="cpu", max_len=result.logit_now.shape[1])
        entry = {"calibrator": calibrator.to_dict()}
        for head, logits, y, mask, a, b in (("now", result.logit_now, targets.y_now, targets.m_now, calibrator.a_now, calibrator.b_now),
                                            ("fut", result.logit_fut, targets.y_fut, targets.m_fut, calibrator.a_fut, calibrator.b_fut)):
            z = torch.as_tensor(logits.astype(np.float32))[mask].flatten().double()
            labels = y[mask].flatten().numpy().astype(np.float64)
            for kind, scaled in (("raw", z), ("calibrated", a * z + b)):
                p = torch.sigmoid(scaled).numpy()
                table_ = reliability(p, labels)
                clipped = np.clip(p, 1e-7, 1 - 1e-7)
                table_["brier"] = float(((p - labels) ** 2).mean())
                table_["logloss"] = float(-(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped)).mean())
                entry[f"{head}_{kind}"] = table_
        out["configs"][name] = entry
        print(f"{name:40s} now: ECE raw {entry['now_raw']['ece_equal_mass']:.5f} -> calibrated {entry['now_calibrated']['ece_equal_mass']:.5f}   "
              f"+1 s: {entry['fut_raw']['ece_equal_mass']:.5f} -> {entry['fut_calibrated']['ece_equal_mass']:.5f}", flush=True)
    path = ensure(RESULTS) / f"reliability_{args.track}{args.suffix}_{args.map}.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
