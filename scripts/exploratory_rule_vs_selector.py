"""Exploratory: the learned gain selector against the hand-written rule that follows the last sighting.

python scripts/exploratory_rule_vs_selector.py      # writes reports/results/exploratory_rule_vs_selector.json

The frozen analysis compares every one-frame policy with the rotation over living teammates. On the seven confirmatory
maps the only deployable policy whose interval against the rotation lay below zero was a hand-written rule (prefer the
feed whose last purchased frame showed an opponent), while the learned selector's interval included zero. Two intervals
against a common reference do not say how the two policies compare with each other, so this script computes that paired
contrast directly: same stored rows, same test matches, same pooled bootstrap as the frozen analysis.

This analysis was added after the freeze and after the pooled confirmatory results had been read. It is exploratory and
carries no verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cs2ab import protocol as P  # noqa: E402
from cs2ab.evaluation.registry import list_results  # noqa: E402
from cs2ab.paths import RESULTS, ensure  # noqa: E402

CONTRASTS = (("gain_vs_rule", "gain_h8", "last_frame_salience"), ("rule_vs_rotation", "last_frame_salience", None), ("gain_vs_rotation", "gain_h8", None),
             ("rule_vs_scheduler_port", "last_frame_salience", "sharma_reacquire"))
METRICS = ("brier_now", "logloss_now", "brier_fut", "logloss_fut")


def main() -> None:
    import confirm as C

    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="*", default=list(P.CONFIRMATORY_MAPS))
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--boot", type=int, default=2000)
    args = parser.parse_args()

    maps = [m for m in args.maps if list_results(f"{args.track}/{m}")]
    if not maps:
        raise SystemExit("no stored run")
    pooled = C.Pooled({m: C.Results(f"{args.track}/{m}") for m in maps})
    out = {"exploratory": True, "added_after_the_freeze": True, "computed_after_the_pooled_results_were_read": True, "track": args.track, "maps": maps,
           "bootstrap_replicates": args.boot, "note": "relative difference (a - b) / b of the pooled score, one frame per step, same observer; negative: a is better",
           "contrasts": {}}
    for name, a, b in CONTRASTS:
        key_a, key_b = P.K(a, 1), (P.RR1 if b is None else P.K(b, 1))
        block = {"a": a, "b": b or "round_robin_alive"}
        for metric in METRICS:
            block[metric] = C.brief(pooled.compare(key_a, key_b, metric, args.boot, n_boot_map=200))
        out["contrasts"][name] = block
        c = block["brier_now"]
        print(f"{name:24s} Brier now {100 * c['relative']:+.2f}% [{100 * c['relative_ci95'][0]:+.2f}, {100 * c['relative_ci95'][1]:+.2f}] "
              f"maps negative {c['maps_negative']}/{len(c['maps'])}", flush=True)
    ensure(RESULTS)
    path = RESULTS / "exploratory_rule_vs_selector.json"
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
