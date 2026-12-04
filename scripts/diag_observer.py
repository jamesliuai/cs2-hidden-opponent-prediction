"""Observer design study on VALIDATION episodes: does the observer use the evidence it pays for?

Each variant is trained with the same data, schedule mixture and seed, then scored closed-loop under
round-robin (k = 1, 2) and all-five acquisition, with the fixed-reference strata. The stratum of cells
whose opponent is currently visible to a team camera is the direct test: a rule that copies a purchased
sighting into the belief scores close to zero there.

Results are appended to ``RUNS/sweeps/observer_design_<map>_<track>.jsonl`` and the ledger.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from cs2ab import experiments as X
from cs2ab.baselines import schedules as S
from cs2ab.evaluation.registry import log_event
from cs2ab.evaluation.rollout import rollout
from cs2ab.models.train import TrainConfig, train_observer
from cs2ab.paths import RUNS, ensure

TAUS = (0.25, 4.0, 16.0, 64.0, 256.0)
VARIANTS = {
    "gru": dict(),
    "gru_evmem": dict(trace_taus=TAUS),
    "evmem_in2_out2": dict(trace_taus=TAUS, evidence_gain=2.0, readout_gain=2.0),
    "evmem_in4_out4": dict(trace_taus=TAUS, evidence_gain=4.0, readout_gain=4.0),
    "evmem_in8_out1": dict(trace_taus=TAUS, evidence_gain=8.0, readout_gain=1.0),
    "evmem_in1_out8": dict(trace_taus=TAUS, evidence_gain=1.0, readout_gain=8.0),
    "evmem_in4_out4_td30": dict(trace_taus=TAUS, evidence_gain=4.0, readout_gain=4.0, trace_dropout=0.3),
    "evmem_in8_out8_td30": dict(trace_taus=TAUS, evidence_gain=8.0, readout_gain=8.0, trace_dropout=0.3),
    "evmem_in1_out1_td30": dict(trace_taus=TAUS, trace_dropout=0.3),
    "evmem_in3_out3": dict(trace_taus=TAUS, evidence_gain=3.0, readout_gain=3.0),
    "evmem_noinit": dict(trace_taus=TAUS, det_start=-1),
    "evmem_pinit": dict(trace_taus=TAUS, det_start=73),
    "evmem_pinit_td30": dict(trace_taus=TAUS, det_start=73, trace_dropout=0.3),
    "evmem_pinit_td50": dict(trace_taus=TAUS, det_start=73, trace_dropout=0.5),
    "evmem_pinit_td30_d30": dict(trace_taus=TAUS, det_start=73, trace_dropout=0.3, dropout=0.3),
    "evmem_pinit_td30_h256": dict(trace_taus=TAUS, det_start=73, trace_dropout=0.3, hidden=256),
    "evmem_pinit_td30_h512": dict(trace_taus=TAUS, det_start=73, trace_dropout=0.3, hidden=512),
    "evmem_pinit_td30_e32": dict(trace_taus=TAUS, det_start=73, trace_dropout=0.3, evidence_dim=96),
    "evframe_pinit_td30": dict(memory="frame", trace_taus=TAUS, det_start=73, trace_dropout=0.3),
    "evframe_pinit": dict(memory="frame", trace_taus=TAUS, det_start=73),
    "evmem_pinit_h512": dict(trace_taus=TAUS, det_start=73, hidden=512),
    "frame_evmem": dict(memory="frame", trace_taus=TAUS),
    "gru_evmem_short": dict(trace_taus=(0.25, 4.0, 16.0)),
    "gru_evmem_h512": dict(trace_taus=TAUS, hidden=512),
    "gru_evmem_d30": dict(trace_taus=TAUS, dropout=0.3),
    "gru_evmem_h256": dict(trace_taus=TAUS, hidden=256),
}
STRATA = ("visible_now", "hidden_0_2s", "hidden_2_8s", "hidden_8s_plus", "never_seen", "empty")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--variants", nargs="+", default=["gru", "gru_evmem"])
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--split", default="val")
    args = parser.parse_args()

    track = X.load_track(args.map, args.track)
    table, store = track.table, track.store
    prior = X.TimePrior(table, device=store.device)
    out_path = ensure(RUNS / "sweeps") / f"observer_design_{args.map}_{args.track}.jsonl"
    episodes = table.episodes_of(args.split)
    panel = (("no_observation", S.NoQuery(), 1), ("rr_alive_k1", S.RoundRobin(skip_dead=True), 1), ("rr_alive_k2", S.RoundRobin(skip_dead=True), 2),
             ("all_five", S.AllCameras(), 5))

    def score(observer, label: str, extra: dict) -> None:
        row = {"variant": label, "map": args.map, "track": args.track, "split": args.split, "steps": args.steps, "seed": args.seed, **extra}
        for name, policy, budget in panel:
            m = rollout(observer, policy, store, episodes, budget, with_strata=True).metrics()
            row[name] = {"brier_now": m["brier_now"], "brier_fut": m["brier_fut"], "logloss_now": m["logloss_now"], "logloss_fut": m["logloss_fut"],
                         **{s: m.get(f"{s}_brier") for s in STRATA}}
            print(f"{label:18s} {name:14s} brier {m['brier_now']:.5f}/{m['brier_fut']:.5f} ll {m['logloss_now']:.5f} | "
                  + " ".join(f"{s}:{m.get(f'{s}_brier', float('nan')):.3f}" for s in STRATA), flush=True)
        with out_path.open("a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
        log_event("observer_design", **row)

    if "classical" in args.variants:
        score(prior, "prior", {})
        score(X.Persistence(prior, tau_now=6.0, tau_fut=6.0), "persistence_tau6", {})
    for name in args.variants:
        if name == "classical":
            continue
        cfg = X.observer_config(track, prior, **{"memory": "gru", **VARIANTS[name]})
        tc = TrainConfig(steps=args.steps, eval_every=min(500, args.steps), seed=args.seed, lr=args.lr)
        started = time.time()
        observer, history = train_observer(store, cfg, tc, prior=prior, verbose=False)
        best = min(history["history"], key=lambda r: r["val_score"])
        print(f"trained {name}: {history['parameters']} params, best@{best['step']} val {best['val_score']:.5f} in {time.time() - started:.0f}s", flush=True)
        score(observer, name, {"parameters": history["parameters"], "best_step": best["step"], "val_score": best["val_score"],
                               "train_seconds": time.time() - started, "curve": [(r["step"], r["val_score"]) for r in history["history"]]})
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
