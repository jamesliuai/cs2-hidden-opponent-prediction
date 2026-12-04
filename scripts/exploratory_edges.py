"""Exploratory: do the classical trackers' picks on the edge of their search grid matter?

python scripts/exploratory_edges.py --tune --maps de_mirage de_nuke      # re-tune both trackers with a wider grid (GPU)
python scripts/exploratory_edges.py --analyze                           # compare, write reports/results/exploratory_wide_grid.json

The frozen protocol tunes the persistence rule and the transition filter on a fixed grid and reports every pick that lies
on an edge of it. This script answers the question such a pick raises. It runs the frozen tuning code unchanged, with the
search ranges extended on both sides, and stores the re-tuned trackers under a separate experiment name
(``priv_full_widegrid/<map>``), so no row of the protocol is touched. The analysis then repeats the protocol's comparisons
of the learned observer with the two trackers, once against the trackers as frozen and once against the re-tuned ones,
pooled over the same test matches with the same bootstrap.

This analysis was added after the freeze. It is exploratory and carries no verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cs2ab import experiments as X  # noqa: E402
from cs2ab import protocol as P  # noqa: E402
from cs2ab.evaluation.registry import list_results, log_event  # noqa: E402
from cs2ab.paths import RESULTS, ensure  # noqa: E402

SUFFIX = "_widegrid"
WIDE = {"tau": (1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0, 192.0), "hit": (0.5, 0.65, 0.8, 0.9, 0.97, 0.995),
        "miss_power": (0.03, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0), "det_gain": (0.03, 0.05, 0.1, 0.25, 0.5, 1.0, 2.3, 3.5, 5.0, 8.0)}
SETTINGS = (("round_robin_alive", 1, "one frame per step"), ("round_robin_alive", 2, "two frames per step"), ("all_five", 5, "all five feeds"))
TRACKERS = ("persistence", "filter")


def tune(maps: list, track_name: str) -> None:
    frozen = dict(X.CLASSICAL_GRID)
    X.CLASSICAL_GRID = {**frozen, **WIDE}
    for map_name in maps:
        if not list_results(f"{track_name}/{map_name}"):
            print(f"{map_name}: no stored run of the protocol yet, skipped", flush=True)
            continue
        started = time.time()
        track = X.load_track(map_name, track_name)
        track.suffix = SUFFIX
        log_event("exploratory_wide_grid", experiment=track.experiment, frozen_grid={k: list(frozen[k]) for k in WIDE}, wide_grid={k: list(v) for k, v in WIDE.items()},
                  note="frozen tuning code, search ranges extended on both sides; exploratory, added after the freeze")
        X.stage_classical(track)
        print(f"{map_name}: re-tuned with the wide grid in {time.time() - started:.0f}s", flush=True)
        del track
        X.release_memory()


def tuning_events(experiment: str) -> dict:
    """The last stored tuning record of every setting of one experiment, from the ledger."""
    from cs2ab.paths import REPORTS

    found = {}
    with (REPORTS / "ledger.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if '"tune_classical"' not in line or experiment not in line:
                continue
            event = json.loads(line)
            if event.get("kind") == "tune_classical" and event.get("experiment") == experiment and "setting" in event:
                found[event["setting"]] = event
    return found


def analyze(maps: list, track_name: str, n_boot: int) -> None:
    import confirm as C

    wide_track = track_name + SUFFIX
    maps = [m for m in maps if list_results(f"{track_name}/{m}") and list_results(f"{wide_track}/{m}")]
    if not maps:
        raise SystemExit("no map has both the protocol's run and the re-tuned trackers")
    results = {m: C.Results(f"{track_name}/{m}") for m in maps}
    C.attach(results, [wide_track])
    pooled = C.Pooled(results)
    out = {"exploratory": True, "added_after_the_freeze": True, "track": track_name, "maps": maps, "bootstrap_replicates": n_boot,
           "frozen_grid": {k: list(X.CLASSICAL_GRID[k]) for k in WIDE}, "wide_grid": {k: list(v) for k, v in WIDE.items()}, "comparisons": [], "picks": {}}
    for m in maps:
        frozen_events, wide_events = tuning_events(f"{track_name}/{m}"), tuning_events(f"{wide_track}/{m}")
        out["picks"][m] = {setting: {"frozen": {k: v for k, v in e.items() if k.startswith(("persistence_", "filter_")) or k == "pick_on_grid_edge"},
                                     "wide": {k: v for k, v in wide_events.get(setting, {}).items() if k.startswith(("persistence_", "filter_")) or k == "pick_on_grid_edge"}}
                           for setting, e in frozen_events.items()}
    for policy, budget, title in SETTINGS:
        main = (P.MAIN, policy, budget, 1)
        for tracker in TRACKERS:
            frozen_key, wide_key = (tracker, policy, budget, 1), (f"{wide_track}:{tracker}", policy, budget, 1)
            entry = {"setting": title, "policy": policy, "budget": budget, "tracker": tracker,
                     "observer_vs_frozen": C.brief(pooled.compare(main, frozen_key, P.PRIMARY_METRIC, n_boot, n_boot_map=200)),
                     "observer_vs_wide": C.brief(pooled.compare(main, wide_key, P.PRIMARY_METRIC, n_boot, n_boot_map=200)),
                     "wide_vs_frozen": C.brief(pooled.compare(wide_key, frozen_key, P.PRIMARY_METRIC, n_boot, n_boot_map=200))}
            out["comparisons"].append(entry)

            def show(c):
                return "n/a" if not c else f"{100 * c['relative']:+.2f}% [{100 * c['relative_ci95'][0]:+.2f}, {100 * c['relative_ci95'][1]:+.2f}]"

            print(f"{title:20s} {tracker:12s} observer vs frozen {show(entry['observer_vs_frozen'])} | observer vs re-tuned {show(entry['observer_vs_wide'])} | "
                  f"re-tuned vs frozen {show(entry['wide_vs_frozen'])}", flush=True)
    ensure(RESULTS)
    path = RESULTS / "exploratory_wide_grid.json"
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--maps", nargs="*", default=list(P.CONFIRMATORY_MAPS))
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--boot", type=int, default=2000)
    args = parser.parse_args()
    if args.tune:
        tune(args.maps, args.track)
    if args.analyze:
        analyze(args.maps, args.track, args.boot)


if __name__ == "__main__":
    main()
