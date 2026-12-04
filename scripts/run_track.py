"""Run the experiment stages for one map and one observation track.

Examples
--------
python scripts/run_track.py --map de_dust2 --track priv_full --seeds 0 1 2
python scripts/run_track.py --map de_dust2 --track priv_full --seeds 0 --stages selectors adaptive --quick

Stages (each one is resumable; stored evaluations and checkpoints are reused unless --force):
  classical    side/time prior, tuned persistence rule, tuned transition filter
  observers    train the main observer
  policies     fixed / heuristic schedules, hindsight diagnostics, acquisition-rate sweep (main observer)
  panel        the main observer under the six reference schedules only (used for the token-ablation tracks; not in the default list)
  memory       memory ablation: other observers under identical schedules
  selectors    learned selectors and adapted prior-work selectors on the frozen main observer
  adaptive     adaptive-rate frontier of the gain selector
  sparse       heuristics and thinned-history selectors at lower fixed query rates
  validation   raw validation scores of every deployable policy (the only basis for choosing a reference policy)
  removal      matched evidence removal on fixed acquisition traces
  joint        joint adaptation of observer and selector
  permutation  camera-slot re-labelling check
"""

from __future__ import annotations

import argparse
import time

import torch

from cs2ab import experiments as X
from cs2ab.evaluation.registry import log_event
from cs2ab.models.train import TrainConfig

STAGES = ("classical", "observers", "policies", "panel", "memory", "selectors", "validation", "adaptive", "sparse", "removal", "joint", "permutation")
DEFAULT_STAGES = tuple(stage for stage in STAGES if stage != "panel")
PANEL = (("round_robin_alive", 1, 1), ("random_alive", 1, 1), ("round_robin_alive", 2, 1), ("all_five", 5, 1), ("round_robin_alive", 1, 8), ("no_observation", 1, 1))


def panel_policy(name: str):
    return {"round_robin_alive": X.S.RoundRobin(skip_dead=True), "random_alive": X.S.RandomCamera(seed=11, skip_dead=True),
            "all_five": X.S.AllCameras(), "no_observation": X.S.NoQuery()}[name]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--stages", nargs="+", default=list(DEFAULT_STAGES), choices=STAGES)
    parser.add_argument("--observer", default="evgru", choices=list(X.OBSERVERS))
    parser.add_argument("--ablations", nargs="*", default=["evgru_noinit", "gru", "evframe", "window8", "frame"])
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--patience", type=int, default=0, help="stop observer training after this many steps without validation improvement (0: never)")
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--selectors", nargs="+", default=list(X.SELECTORS))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="smoke configuration: short training, one selector round")
    parser.add_argument("--force", action="store_true", help="recompute stored evaluations and retrain checkpoints")
    parser.add_argument("--reeval", action="store_true", help="recompute stored evaluations, reuse trained checkpoints")
    parser.add_argument("--suffix", default="", help="registry suffix for ablation runs")
    args = parser.parse_args()

    started = time.time()
    X.RESUME = not args.force
    X.REEVAL = bool(args.reeval)
    X.EVAL_SPLIT = "val" if args.quick else "test"          # a smoke configuration never scores the test split
    track = X.load_track(args.map, args.track)
    track.suffix = args.suffix or ("_smoke" if args.quick else "")
    log_event("run_start", experiment=track.experiment, args=vars(args))
    classical = X.stage_classical(track) if "classical" in args.stages else {"prior": X.TimePrior(track.table, device=track.store.device)}
    prior = classical["prior"]
    steps = 400 if args.quick else args.steps
    main_name = args.observer

    def observer_for(name: str, seed: int):
        overrides, _ = X.OBSERVERS[name]
        slow = overrides.get("memory") == "window"
        schedule = X.TRAIN_SCHEDULE.get(name, "mixture")
        if name in X.FINE_TUNE:                                    # a specialist fine-tuned from an observer that is trained first
            base = X.FINE_TUNE[name]
            start = X.load_observer(track, f"s{seed}__{base}") or observer_for(base, seed)
            tc = TrainConfig(seed=seed, schedule=schedule, **X.FINE_TUNE_TRAIN)
            return X.get_observer(track, prior, f"s{seed}__{name}", start.cfg, tc, force=args.force, val_panel=(schedule,), init=start)
        tc = TrainConfig(steps=max(steps // 3, 300) if slow else steps, eval_every=min(500, steps), seed=seed, batch=32 if slow else 64,
                         patience=0 if slow else args.patience, schedule=schedule)
        return X.get_observer(track, prior, f"s{seed}__{name}", X.observer_config(track, prior, **overrides), tc, force=args.force,
                              val_panel=None if schedule == "mixture" else (schedule,))

    def stored_observer(name: str, seed: int):
        return X.load_observer(track, f"s{seed}__{name}")

    for seed in args.seeds:
        torch.manual_seed(seed)
        observer = observer_for(main_name, seed)
        if "policies" in args.stages:
            X.stage_policies(track, observer, seed, name=main_name)
        if "panel" in args.stages:
            for policy_name, budget, every in PANEL:
                tag = X.tag_of(seed, main_name, policy_name, 0 if policy_name == "no_observation" else budget, every)
                X.run_eval(track, tag, observer, panel_policy(policy_name), budget, every=every)
        if "memory" in args.stages:
            for name in args.ablations:
                other = observer_for(name, seed)
                for policy_name, budget, every in PANEL:
                    tag = X.tag_of(seed, name, policy_name, 0 if policy_name == "no_observation" else budget, every)
                    X.run_eval(track, tag, other, panel_policy(policy_name), budget, every=every)
        learned = {}
        if "selectors" in args.stages:
            learned = X.stage_selectors(track, observer, seed, name=main_name, budgets=tuple(args.budgets), which=tuple(args.selectors),
                                        rounds=args.rounds, quick=args.quick)

        def selector(kind: str, budget: int):
            return learned.get((kind, budget)) or X.load_selector(track, observer, seed, main_name, kind, budget)

        gain_k1 = selector("gain_h8", 1)
        if "validation" in args.stages:
            candidates = []
            for budget in args.budgets:
                for policy in (X.S.RoundRobin(skip_dead=True), X.S.RoundRobin(), X.S.RandomCamera(seed=11, skip_dead=True), X.S.SalienceLastFrame(track.detect_fn)):
                    candidates.append((policy.name, policy, budget))
                for kind in X.SELECTORS:
                    if selector(kind, budget) is not None:
                        candidates.append((kind, selector(kind, budget), budget))
            X.stage_validation(track, observer, seed, candidates, name=main_name)
        if "adaptive" in args.stages and gain_k1 is not None:
            X.stage_adaptive(track, observer, gain_k1, seed, name=main_name)
        if "sparse" in args.stages:
            policies = {"last_frame_salience": (X.S.SalienceLastFrame(track.detect_fn), 1)}
            for kind in ("gain_h8", "sight_new"):
                if selector(kind, 1) is not None:
                    policies[kind] = (selector(kind, 1), 1)
            X.stage_sparse(track, observer, policies, seed, name=main_name)
        if "removal" in args.stages:
            policies = {"round_robin_alive": (X.S.RoundRobin(skip_dead=True), 1), "all_five": (X.S.AllCameras(), 5)}
            if 2 in args.budgets:
                policies["round_robin_alive_k2"] = (X.S.RoundRobin(skip_dead=True), 2)
            if gain_k1 is not None:
                policies["gain_h8"] = (gain_k1, 1)
            X.stage_removal(track, observer, policies, seed, name=main_name)
            if "gru" in args.ablations and stored_observer("gru", seed) is not None:
                X.stage_removal(track, stored_observer("gru", seed), {"round_robin_alive": (X.S.RoundRobin(skip_dead=True), 1), "all_five": (X.S.AllCameras(), 5)},
                                seed, name="gru")
        if "joint" in args.stages:
            for budget in args.budgets:
                policy = selector("gain_h8", budget)
                if policy is not None:
                    X.stage_joint(track, observer, policy, budget, seed, prior, name=main_name, steps=300 if args.quick else 1500)
        if "permutation" in args.stages:
            policies = {"round_robin_alive": (X.S.RoundRobin(skip_dead=True), 1)}
            if gain_k1 is not None:
                policies["gain_h8"] = (gain_k1, 1)
            X.stage_permutation(track, observer, policies, seed, name=main_name)
    log_event("run_end", experiment=track.experiment, seconds=time.time() - started)
    print(f"done in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
