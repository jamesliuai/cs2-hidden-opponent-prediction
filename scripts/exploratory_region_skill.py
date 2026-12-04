"""Where on the map the observer knows more than the prior: Brier score per region on the test matches of one map.

python scripts/exploratory_region_skill.py --map de_dust2 --track priv_full

Exploratory and descriptive; added after the freeze; no hypothesis refers to it. The registry keeps sums over all
regions, so this script re-runs the stored observer on the test matches (as ``scripts/reliability.py`` does), calibrates
on validation matches exactly as for the reported tables, and sums the squared error per region and per side of the
observing team. The *skill* of a configuration in a region is the relative reduction of the Brier score against the
side-and-time prior, ``1 - Brier / Brier of the prior``; its interval comes from the hierarchical bootstrap used
everywhere else (matches, then rounds within a match). It writes aggregates only and nothing into the run registry.
Next to the overall score of every configuration it records the score the registry holds for the same training seed
(``stored_brier``); the report shows the figure only if the two agree.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cs2ab import experiments as X  # noqa: E402
from cs2ab.baselines import schedules as S  # noqa: E402
from cs2ab.data_adapter.regions import region_path  # noqa: E402
from cs2ab.evaluation.analysis import bootstrap_sums, load_runs, summarize  # noqa: E402
from cs2ab.evaluation.metrics import aggregate, episode_targets  # noqa: E402
from cs2ab.evaluation.rollout import evaluate  # noqa: E402
from cs2ab.paths import RESULTS, ensure  # noqa: E402

SIDES = {2: "T", 3: "CT"}                       # the side of the observing team, as coded in the episode table


def skills(match_of, round_of, numerator: np.ndarray, denominator: np.ndarray, n_boot: int) -> list:
    """``1 - sum(numerator) / sum(denominator)`` for every column, with the percentile interval over matches and rounds."""
    columns = numerator.shape[1]
    quantities = {**{("n", j): numerator[:, j] for j in range(columns)}, **{("d", j): denominator[:, j] for j in range(columns)}}
    boot = bootstrap_sums(match_of, round_of, quantities, n_boot=n_boot, seed=0)
    out = []
    for j in range(columns):
        with np.errstate(divide="ignore", invalid="ignore"):
            stat = summarize(1.0 - boot[("n", j)] / boot[("d", j)])
        out.append({"skill": stat["point"], "ci95": stat["ci95"]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--observer", default="evgru")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boot", type=int, default=2000)
    args = parser.parse_args()

    track = X.load_track(args.map, args.track)
    table, store = track.table, track.store
    prior = X.TimePrior(table, device=store.device)
    observer = X.load_observer(track, f"s{args.seed}__{args.observer}")
    if observer is None:
        raise SystemExit("train the observer first")
    configs = [("prior", "Side-and-time prior, no frame", prior, S.NoQuery(), 1),
               ("none", "Observer, no frame", observer, S.NoQuery(), 1),
               ("rotation_k1", "Observer, one frame per step in rotation", observer, S.RoundRobin(skip_dead=True), 1),
               ("all_five", "Observer, all five feeds", observer, S.AllCameras(), 5)]

    stored_key = {"prior": ("prior", "no_observation", 0, 1), "none": (args.observer, "no_observation", 0, 1),
                  "rotation_k1": (args.observer, "round_robin_alive", 1, 1), "all_five": (args.observer, "all_five", 5, 1)}
    stored = {run.key: float(aggregate(run.sums)["brier_now"]) for run in load_runs(track.experiment) if run.seed in (str(args.seed), "x")}

    regions = json.loads(region_path(args.map).read_text())
    places = sorted(set(regions["place_name"]))
    member = np.asarray([[name == place for name in regions["place_name"]] for place in places], dtype=np.float64)        # [places, regions]

    test = table.episodes_of("test")
    side = np.asarray([int(table.ep_side[e]) for e in test])
    match_of, round_of = np.asarray(table.ep_match[test]), np.asarray(table.ep_round_idx[test])
    out = {"experiment": track.experiment, "map": args.map, "track": args.track, "observer": f"s{args.seed}__{args.observer}", "split": "test",
           "test_matches": int(len(np.unique(match_of))), "test_episodes": int(len(test)), "bootstrap_replicates": args.boot,
           "calibration": "two parameters per head, fitted on validation matches",
           "definition": "skill = 1 - Brier / Brier of the side-and-time prior, current-occupancy head, per region (or per named place: sums over its regions), "
                         "over the live steps of the episodes observed by one side; intervals: percentile bootstrap over matches and rounds within a match",
           "places": places, "configs": {}}
    squared, steps = {}, None
    for key, label, model, policy, budget in configs:
        result, calibrator = evaluate(model, policy, store, table, budget, keep_logits=True, with_strata=False)
        targets = episode_targets(table, test, device="cpu", max_len=result.logit_now.shape[1])
        z = torch.as_tensor(result.logit_now.astype(np.float32)).double()
        p = torch.sigmoid(float(calibrator.a_now) * z + float(calibrator.b_now))
        y, mask = targets.y_now.double(), targets.m_now[..., None].double()
        squared[key] = (((p - y) ** 2) * mask).sum(1).numpy()                                # [episodes, regions]
        steps = mask.sum((1, 2)).numpy()                                                     # [episodes]
        occupied = (y * mask).sum(1).numpy()
        entry = {"label": label, "frames_per_step": 0 if isinstance(policy, S.NoQuery) else budget,
                 "overall_brier": float(squared[key].sum() / (steps.sum() * squared[key].shape[1])), "stored_brier": stored.get(stored_key[key]), "by_side": {}}
        for code, name in SIDES.items():
            rows = side == code
            block = {"episodes": int(rows.sum()), "live_steps": int(steps[rows].sum()),
                     "brier": [float(v) for v in squared[key][rows].sum(0) / steps[rows].sum()],
                     "base_rate": [float(v) for v in occupied[rows].sum(0) / steps[rows].sum()]}
            if key != "prior":
                per_region = skills(match_of[rows], round_of[rows], squared[key][rows], squared["prior"][rows], args.boot)
                per_place = skills(match_of[rows], round_of[rows], squared[key][rows] @ member.T, squared["prior"][rows] @ member.T, args.boot)
                pooled = skills(match_of[rows], round_of[rows], squared[key][rows].sum(1, keepdims=True), squared["prior"][rows].sum(1, keepdims=True), args.boot)[0]
                block.update(skill=[r["skill"] for r in per_region], skill_ci95=[r["ci95"] for r in per_region],
                             place_skill=[r["skill"] for r in per_place], place_skill_ci95=[r["ci95"] for r in per_place],
                             pooled_skill=pooled["skill"], pooled_skill_ci95=pooled["ci95"])
            entry["by_side"][name] = block
        out["configs"][key] = entry
        line = f"{label:44s} overall Brier {entry['overall_brier']:.7f} (stored {entry['stored_brier']})"
        if key != "prior":
            for name in SIDES.values():
                block = entry["by_side"][name]
                clear = sum(1 for lo, hi in block["skill_ci95"] if lo is not None and lo > 0)
                line += f"   observing {name}: pooled skill {100 * block['pooled_skill']:+.2f} % [{100 * block['pooled_skill_ci95'][0]:+.2f}, {100 * block['pooled_skill_ci95'][1]:+.2f}], {clear} regions clear of zero"
        print(line, flush=True)
    path = ensure(RESULTS) / f"exploratory_region_skill_{args.track}_{args.map}.json"
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
