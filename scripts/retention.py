"""Retention curves: the probability an observer puts on an opponent's true region, against the time since that
opponent last appeared on a purchased frame.

python scripts/retention.py --track priv_full                   # the confirmatory maps of the protocol, pooled
python scripts/retention.py --track priv_full --maps de_dust2   # the development map

The evidence-removal stage stores, per test episode, the summed probability on the true region and the number of
(opponent, step) pairs in each age bin, for every removal condition. This script only adds those arrays up; it runs
no model. The result is descriptive: no hypothesis of the protocol refers to it. Intervals resample matches and
rounds (all maps pooled), like the confirmatory analysis.

Output: ``reports/results/retention_<track>[_<map>].json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs2ab import protocol as P                                        # noqa: E402
from cs2ab.data_adapter.episodes import build_episodes                 # noqa: E402
from cs2ab.evaluation.analysis import bootstrap_sums                   # noqa: E402
from cs2ab.paths import RESULTS, RUNS, ensure                          # noqa: E402

STEP_SECONDS = 0.25
CONDITIONS = ("intact", "remove_sightings", "remove_matched", "remove_random", "shuffle_order", "reset_8", "reset_32")
TRACES = (("round_robin_alive", 1), ("round_robin_alive_k2", 2), ("all_five", 5), ("gain_h8", 1))


def bin_labels(edges: list) -> list:
    """Readable names of the age bins (seconds), plus the final bin of opponents never sighted on a purchased frame."""
    names = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        a, b = lo * STEP_SECONDS, (hi - 1) * STEP_SECONDS
        if hi >= 4000:
            names.append(f"{a:g} s or more")
        elif hi - lo == 1:
            names.append("in view now" if lo == 0 else f"{a:g} s")
        else:
            names.append(f"{a:g}–{b:g} s")
    return names + ["never seen"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--maps", nargs="*", default=list(P.CONFIRMATORY_MAPS))
    parser.add_argument("--observers", nargs="*", default=[P.MAIN, "gru", "evframe", "frame"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boot", type=int, default=2000)
    args = parser.parse_args()

    out = {"track": args.track + args.suffix, "maps": [], "seed": args.seed, "bootstrap_replicates": args.boot, "curves": {},
           "note": "Mean probability on an opponent's true region by time since that opponent last appeared on a purchased frame of the intact trace. Descriptive."}
    tables = {}
    for observer in args.observers:
        for label, budget in TRACES:
            parts, edges = [], None
            for map_name in args.maps:
                path = RUNS / f"{args.track}{args.suffix}" / map_name / "removal" / f"s{args.seed}__{observer}__{label}__k{budget}.npz"
                if not path.exists():
                    continue
                if map_name not in tables:                              # two small arrays; the full table is not needed
                    with np.load(build_episodes(map_name), allow_pickle=False) as table:
                        tables[map_name] = (table["ep_match"], table["ep_round_idx"])
                ep_match, ep_round = tables[map_name]
                with np.load(path, allow_pickle=False) as data:
                    episodes = data["episodes"]
                    edges = data["age_edges"].tolist()
                    arrays = {c: (data[f"{c}__ret_sum"], data[f"{c}__ret_count"]) for c in CONDITIONS if f"{c}__ret_sum" in data.files}
                parts.append((map_name, ep_match[episodes], ep_round[episodes], arrays))
            if not parts:
                continue
            maps = [p[0] for p in parts]
            match_of = np.concatenate([np.array([f"{name}:{m}" for m in matches]) for name, matches, _, _ in parts])
            round_of = np.concatenate([p[2] for p in parts])
            conditions = [c for c in CONDITIONS if all(c in p[3] for p in parts)]
            n_bins = parts[0][3][conditions[0]][0].shape[1]
            quantities = {}
            for c in conditions:
                total = np.concatenate([p[3][c][0] for p in parts])
                count = np.concatenate([p[3][c][1] for p in parts])
                for a in range(n_bins):
                    quantities[f"{c}|{a}|s"], quantities[f"{c}|{a}|n"] = total[:, a], count[:, a]
            boot = bootstrap_sums(match_of, round_of, quantities, n_boot=args.boot, seed=0)
            block = {"maps": maps, "episodes": int(len(match_of)), "matches": int(len(np.unique(match_of))), "age_edges_steps": edges, "bins": bin_labels(edges), "conditions": {}}
            for c in conditions:
                mean, lo, hi, cells = [], [], [], []
                for a in range(n_bins):
                    s, n = boot[f"{c}|{a}|s"], boot[f"{c}|{a}|n"]
                    ratio = s / np.maximum(n, 1e-9)
                    mean.append(float(ratio[0]) if n[0] > 0 else None)
                    reps = ratio[1:][n[1:] > 0]
                    lo.append(float(np.quantile(reps, 0.025)) if len(reps) else None)
                    hi.append(float(np.quantile(reps, 0.975)) if len(reps) else None)
                    cells.append(float(n[0]))
                per_map = {name: [float(arrays[c][0][:, a].sum() / max(arrays[c][1][:, a].sum(), 1e-9)) if arrays[c][1][:, a].sum() > 0 else None for a in range(n_bins)]
                           for name, _, _, arrays in parts}
                block["conditions"][c] = {"mean_probability": mean, "ci95_lo": lo, "ci95_hi": hi, "pairs": cells, "per_map": per_map}
            out["curves"][f"{observer}__{label}__k{budget}"] = block
            for name in maps:
                if name not in out["maps"]:
                    out["maps"].append(name)
            intact = block["conditions"]["intact"]["mean_probability"]
            print(f"{observer:8s} {label:22s} k{budget} maps {len(maps)}: " + "  ".join(f"{b} {v:.3f}" if v is not None else f"{b} n/a" for b, v in zip(block["bins"], intact)), flush=True)
    if not out["curves"]:
        raise SystemExit("no removal arrays found for these maps")
    single = f"_{args.maps[0]}" if len(args.maps) == 1 else ""
    path = ensure(RESULTS) / f"retention_{args.track}{args.suffix}{single}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
