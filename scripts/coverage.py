"""What do the acquisition policies look at? Sighting coverage and switching statistics on the test split.

python scripts/coverage.py --map de_dust2 --track priv_full --seed 0

The registry stores scores, not acquisition traces, so this script re-runs the stored models on the test matches
with the trace recorder on and compares what was purchased with the PRIVATE visibility labels (analysis only; no
policy sees them, except the two hindsight diagnostics, which are marked).

Per policy and budget:
  coverage        share of decision steps at which some living teammate camera shows a living opponent, where at
                  least one purchased frame shows one ("the policy was looking when there was something to see")
  hit_rate        share of purchased frames that show an opponent
  enemy_coverage  share of (opponent, step) pairs visible to some camera that a purchased frame shows
  no_frame        share of paid queries answered with "no frame" (the player is gone)
  switch_rate     k = 1 only: share of consecutive decisions that change camera
  stay_after_hit  k = 1 only: probability of buying the same camera again right after it showed an opponent
  event_coverage  a sighting event is a maximal run of steps during which one opponent is visible to at least one
                  living teammate camera; share of events in which a purchased frame shows that opponent at least once
  long_event_coverage  the same for events that last at least one second (four steps)
  event_delay_steps    for caught events, decision steps from the start of the event to the first purchased sighting
  enemy_recent_1s      share of (opponent, step) pairs visible to some camera for which a purchased frame showed that
                       opponent at this step or during the previous second
Intervals: hierarchical match -> round bootstrap. Output: ``reports/results/coverage_<track>_<map>.json``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from cs2ab import experiments as X
from cs2ab.baselines import schedules as S
from cs2ab.evaluation.analysis import bootstrap_sums, summarize
from cs2ab.evaluation.rollout import rollout
from cs2ab.evaluation.sightings import RATIOS, episode_stats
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
    observer = X.load_observer(track, f"s{args.seed}__{args.observer}")
    if observer is None:
        raise SystemExit("train the observer first")
    test = table.episodes_of("test")
    match_of, round_of = table.ep_match[test], table.ep_round_idx[test]

    policies = []
    for budget in (1, 2):
        policies += [(S.RoundRobin(skip_dead=True), budget), (S.RandomCamera(seed=11, skip_dead=True), budget), (S.SalienceLastFrame(track.detect_fn), budget),
                     (X.Clairvoyant(), budget), (X.VisibilityOracle(table), budget)]
        for kind in X.SELECTORS:
            selector = X.load_selector(track, observer, args.seed, args.observer, kind, budget)
            if selector is not None:
                policies.append((selector, budget))
    policies += [(S.FixedCamera(switch_on_death=True), 1), (S.AllCameras(), 5)]

    out = {"experiment": track.experiment, "seed": args.seed, "test_episodes": int(len(test)), "policies": {}}
    stats_of = {}
    for policy, budget in policies:
        privileged = bool(getattr(policy, "privileged", False))
        result = rollout(observer, policy, store, test, budget, mode="oracle_diagnostic" if privileged else "deploy", keep_trace=True)
        per_episode = [episode_stats(table, int(e), result.trace[i]) for i, e in enumerate(test)]
        sums = {k: np.array([row[k] for row in per_episode]) for k in per_episode[0]}
        key = f"{policy.name}__k{budget}"
        stats_of[key] = sums
        boot = bootstrap_sums(match_of, round_of, sums, n_boot=2000, seed=0)
        entry = {"policy": policy.name, "budget": budget, "hindsight": privileged, "totals": {k: float(v.sum()) for k, v in sums.items()}}
        for name, (num, den) in RATIOS.items():
            if sums[den].sum() > 0:
                entry[name] = summarize(boot[num] / np.maximum(boot[den], 1e-9))
        out["policies"][key] = entry
        print(f"{key:34s} coverage {entry['coverage']['point']:.3f} hit rate {entry['hit_rate']['point']:.4f} enemy coverage {entry['enemy_coverage']['point']:.3f} "
              f"events {entry['event_coverage']['point']:.3f} long events {entry['long_event_coverage']['point']:.3f} recent {entry['enemy_recent_1s']['point']:.3f} "
              f"no-frame {entry['no_frame']['point']:.3f}" + (f" switch {entry['switch_rate']['point']:.3f} stay-after-hit {entry['stay_after_hit']['point']:.3f}"
                                                               if "switch_rate" in entry and "stay_after_hit" in entry else ""), flush=True)
    # paired differences of coverage against round robin at the same budget
    for key, sums in stats_of.items():
        budget = out["policies"][key]["budget"]
        ref = stats_of.get(f"round_robin_alive__k{budget}")
        if ref is None or key.startswith("round_robin_alive"):
            continue
        boot = bootstrap_sums(match_of, round_of, {"a": sums["covered_steps"], "b": ref["covered_steps"], "d": sums["sighting_steps"]}, n_boot=2000, seed=0)
        out["policies"][key]["coverage_minus_round_robin"] = summarize((boot["a"] - boot["b"]) / np.maximum(boot["d"], 1e-9))
    path = ensure(RESULTS) / f"coverage_{args.track}{args.suffix}_{args.map}.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main()
