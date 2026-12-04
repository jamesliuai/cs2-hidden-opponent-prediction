"""Exploratory: the registered hypotheses recomputed with further training seeds on the confirmatory maps.

python scripts/exploratory_seed_replication.py                           # writes reports/results/exploratory_seed_replication.json
python scripts/exploratory_seed_replication.py --selftest --out <file>   # development map (three stored seeds): exercises the script only

The protocol gave every confirmatory map one training run (seed 0). After the registered results had been read, the
registered command was run again on every confirmatory map with seeds 1 and 2 (``--suffix _seedrep``: the rows live in
``priv_full_seedrep/<map>``, the registered rows are not touched). This script reads both sets and answers one
question: how much do the registered results depend on the training run?

The specification was written to ``reports/ledger_notes.md`` before the first of these runs started:

1. Each new seed alone. Every hypothesis and manipulation check of the protocol is evaluated with the functions of the
   frozen analysis (``evaluate`` and ``judge`` of ``scripts/confirm.py``) on the rows of that seed and the seedless
   references. A registered verdict is *replicated* if both new seeds give the same verdict.
   The analysis starts only if every new run holds exactly the registered set of rows, on the registered episodes and
   with its validation scores, all written by the frozen code.
2. Three seeds together. The same statistics on per-episode sums averaged over the seeds. For hypotheses that compare
   two pooled scores the interval also resamples the training seeds (``paired_difference`` with one entry per seed, one
   draw of seeds per replicate, shared by all maps); matched frame rates and strata statistics use seed averages, so
   their intervals hold the trained models fixed.
3. The descriptive contrasts of the hand-written rule and the plan's continuation target, in both forms.

Nothing here changes a registered verdict. The script trains and evaluates nothing; its output holds aggregates only.
Results are printed after the output file has been written, and an existing output file is not replaced unless asked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cs2ab import protocol as P  # noqa: E402
from cs2ab.evaluation.analysis import Pooled, Results, paired_difference, t_interval  # noqa: E402
from cs2ab.evaluation.metrics import aggregate  # noqa: E402
from cs2ab.evaluation.registry import list_results  # noqa: E402
from cs2ab.paths import RESULTS, RUNS, ensure  # noqa: E402

SEEDLESS = "x"                    # seed tag of rows without a trained model (prior, persistence rule, transition filter)
COMPARES = ("less", "greater", "above", "within")
RULE, GAIN = P.K("last_frame_salience", 1), P.K("gain_h8", 1)
CONTRASTS = (("rule_vs_rotation", RULE, P.RR1), ("gain_vs_rule", GAIN, RULE), ("gain_vs_rotation", GAIN, P.RR1),
             ("rule_vs_scheduler_port", RULE, P.K("sharma_reacquire", 1)))
METRICS = (P.PRIMARY_METRIC,) + tuple(P.SECONDARY_METRICS)
SUM_FIELDS = ("cells_now", "cells_fut", "brier_now", "logloss_now", "brier_fut", "logloss_fut")
TUNED = ("tau_now", "tau_fut", "hit", "det_threshold", "miss_power", "det_gain")


class View(Results):
    """The stored rows of chosen training seeds of one map, plus the seedless references. Nothing is loaded here."""

    def __init__(self, map_name: str, table, runs: list, sources: dict):
        self.experiment, self.map_name, self.table = f"seeds {'+'.join(sorted(sources))}/{map_name}", map_name, table
        self.runs = sorted(runs, key=lambda run: (run.seed, run.tag))
        self.sources = dict(sources)                 # training seed -> experiment that holds its rows
        self.groups = {}
        for run in self.runs:
            self.groups.setdefault(run.key, []).append(run)

    def validation_scores(self, observer: str = P.MAIN, metric: str = "brier_now") -> dict:
        """As the frozen function: raw validation scores, averaged over the seeds of the view that stored one."""
        collected: dict = {}
        for seed, experiment in sorted(self.sources.items()):
            path = RUNS / experiment / "validation" / f"s{seed}__{observer}.json"
            if not path.exists():
                continue
            for entry in json.loads(path.read_text()).values():
                collected.setdefault((entry["policy"], int(entry["budget"])), []).append(float(entry[metric]))
        return {key: float(np.mean(values)) for key, values in collected.items()}


def spread(points: list) -> dict:
    """Standard deviation and Student interval of one pooled estimate per training seed (empty where an estimate is missing)."""
    if len(points) < 2 or any(v is None for v in points):
        return {"seed_points": points, "seed_mean": None, "seed_sd": None, "seed_t_ci95": [None, None], "seeds_agree_in_sign": None}
    t = t_interval(points)
    return {"seed_points": [float(v) for v in points], "seed_mean": float(np.mean(points)), "seed_sd": float(np.std(points, ddof=1)), "seed_t_ci95": t["ci95"],
            "seeds_agree_in_sign": bool(all(v < 0 for v in points) or all(v > 0 for v in points))}


def stored_by_all(pooled: Pooled, maps: list, key, seeds: list) -> str | None:
    """``"shared"`` for a seedless reference, ``"seeds"`` when every map stores the configuration with every seed, else ``None``.

    ``key`` is a configuration or, as in the frozen ``Pooled``, a function map name -> configuration."""
    groups = [pooled.results[m].groups.get(key(m) if callable(key) else key, []) for m in maps]
    if all(len(runs) == 1 and runs[0].seed == SEEDLESS for runs in groups):
        return "shared"
    if all(sorted(run.seed for run in runs) == sorted(seeds) for runs in groups):
        return "seeds"
    return None


def with_seeds(views: dict, merged: Pooled, seeds: list, a, b, metric: str, n_boot: int) -> dict | None:
    """Pooled relative difference (a - b) / b of seed-averaged scores; the interval resamples matches, rounds and training seeds.

    ``a`` and ``b`` are configurations or functions map name -> configuration (a choice made per map)."""
    maps = merged.maps_with(a, b)
    if not maps:
        return None
    kinds = stored_by_all(merged, maps, a, seeds), stored_by_all(merged, maps, b, seeds)
    if None in kinds:
        return None
    match_of, round_of = merged._index(maps, a)

    def side(key, kind: str):
        if kind == "shared":
            return merged.sums(maps, key)
        return [Pooled({m: views[seed][m] for m in maps}).sums(maps, key) for seed in seeds]

    c = paired_difference(match_of, round_of, side(a, kinds[0]), side(b, kinds[1]), metric, n_boot)
    return {"relative": c["relative"], "relative_ci95": c["relative_ci95"], "a": c["a"], "b": c["b"], "seed_level_resampled": c["seed_level_resampled"], "maps": maps}


def assess(C, h: dict, pooled: Pooled, n_maps: int, min_maps: int, n_boot: int) -> dict | None:
    """One hypothesis on one view, by the registered rule."""
    stat = C.evaluate(h, pooled, P.PRIMARY_METRIC, n_boot)
    if stat is None:
        return None
    verdict = C.judge(h, stat, n_maps, min_maps)
    out = {"point": stat["point"], "ci95": stat["ci95"], "per_map": {m: v["point"] for m, v in stat["per_map"].items()},
           "verdict": verdict["verdict"], "maps_agreeing": verdict["maps_agreeing"], "maps": verdict["maps"]}
    for name in ("never_reached", "censored_at_lowest_cost"):
        if name in stat:
            out[name] = stat[name]
    return out


def three_seeds(C, h: dict, views: dict, merged: Pooled, seeds: list, n_maps: int, min_maps: int, n_boot: int) -> dict | None:
    """One hypothesis on the seed averages. Score comparisons: interval with the seeds resampled; other statistics: trained models fixed."""
    keys = [tuple(h[name]) for name in ("a", "b", "x", "lo", "hi", "target") if name in h] + (list(P.RATE_FAMILY) if h["kind"] == "matched" else [])
    maps = merged.maps_with(*keys)
    if not maps or any(stored_by_all(merged, maps, key, seeds) is None for key in keys):
        return None
    fixed = C.evaluate(h, merged, P.PRIMARY_METRIC, n_boot, light=True)
    if fixed is None:
        return None
    per_map = {m: v["point"] for m, v in fixed["per_map"].items()}
    if h["kind"] in COMPARES:
        c = with_seeds(views, merged, seeds, tuple(h["a"]), tuple(h["b"]), P.PRIMARY_METRIC, n_boot)
        verdict = P.verdict(h, tuple(c["relative_ci95"]), list(per_map.values()), n_maps, min_maps)
        return {"point": c["relative"], "ci95": c["relative_ci95"], "seed_level_resampled": c["seed_level_resampled"], "ci95_trained_models_fixed": fixed["ci95"],
                "per_map": per_map, "verdict": verdict["verdict"], "maps_agreeing": verdict["maps_agreeing"], "maps": verdict["maps"]}
    verdict = C.judge(h, fixed, n_maps, min_maps)
    out = {"point": fixed["point"], "ci95": fixed["ci95"], "seed_level_resampled": False, "ci95_trained_models_fixed": fixed["ci95"], "per_map": per_map,
           "verdict": verdict["verdict"], "maps_agreeing": verdict["maps_agreeing"], "maps": verdict["maps"]}
    for name in ("never_reached", "censored_at_lowest_cost"):
        if name in fixed:
            out[name] = fixed[name]
    return out


def contrast(C, views: dict, by_seed: dict, merged: Pooled, seeds: list, a: tuple, b: tuple, metrics: tuple, n_boot: int) -> dict | None:
    """A descriptive pooled contrast: every seed alone (trained models fixed) and the seed averages (seeds resampled)."""
    block = {"a": list(a), "b": list(b)}
    for metric in metrics:
        per_seed = {seed: C.brief(by_seed[seed].compare(a, b, metric, n_boot, n_boot_map=200)) for seed in seeds}
        if any(v is None for v in per_seed.values()):
            return None
        entry = {"per_seed": per_seed, **spread([per_seed[seed]["relative"] for seed in seeds])}
        entry["same_side_in_every_seed"] = bool(all(v["relative_ci95"][1] < 0 for v in per_seed.values()) or all(v["relative_ci95"][0] > 0 for v in per_seed.values()))
        together = with_seeds(views, merged, seeds, a, b, metric, n_boot)
        if together is not None:
            fixed = C.brief(merged.compare(a, b, metric, n_boot, n_boot_map=200))
            entry["three_seeds"] = {**together, "relative_ci95_trained_models_fixed": fixed["relative_ci95"], "per_map": fixed["per_map"],
                                    "maps_negative": fixed["maps_negative"], "maps_positive": fixed["maps_positive"]}
        block[metric] = entry
    return block


def reference_check(base: Results, other: Results) -> dict:
    """Are the seedless rows recomputed by the replication runs the registered ones?"""
    mine = {run.tag: run for run in base.runs if run.seed == SEEDLESS}
    theirs = {run.tag: run for run in other.runs if run.seed == SEEDLESS}
    common = sorted(set(mine) & set(theirs))
    largest, score = 0.0, 0.0
    for tag in common:
        a, b = mine[tag].sums, theirs[tag].sums
        if not np.array_equal(a.episodes, b.episodes):
            return {"rows_registered": len(mine), "rows_recomputed": len(theirs), "same_episodes": False}
        largest = max([largest] + [float(np.max(np.abs(getattr(a, name) - getattr(b, name)))) for name in SUM_FIELDS])
        score = max(score, abs(aggregate(a)[P.PRIMARY_METRIC] - aggregate(b)[P.PRIMARY_METRIC]))
    return {"rows_registered": len(mine), "rows_recomputed": len(theirs), "missing": sorted(set(mine) - set(theirs)), "same_episodes": True,
            "largest_absolute_difference_of_a_per_episode_sum": largest, "largest_absolute_difference_of_a_test_brier_score": score,
            "tuned_parameters_equal": bool(all({k: mine[t].meta.get(k) for k in TUNED} == {k: theirs[t].meta.get(k) for k in TUNED} for t in common))}


def continuation_together(C, views: dict, merged_results: dict, seeds: list, n_boot: int) -> dict:
    """The plan's continuation target on the seed averages.

    The frozen function chooses the strongest adapted learned selector per map (here by the validation score averaged over the seeds) and gives
    the two comparisons with pooled intervals that hold the trained models fixed. ``seeds_resampled`` adds the interval of form (2) of the
    specification for the same two comparisons: matches, rounds and training seeds resampled, the choice per map kept."""
    block = C.continuation(dict(merged_results), n_boot)
    chosen = block.get("strongest_learned_baseline") or {}
    if "met" not in block or not chosen:
        return block
    T = P.CONTINUATION
    keys = {m: next(k for k in T["candidates"] if k[1] == name) for m, name in chosen.items()}
    sub = Pooled({m: merged_results[m] for m in keys})
    block["seeds_resampled"] = {}
    for name, ref in (("vs_strongest_learned", lambda m: keys[m]), ("vs_round_robin", T["also_against"])):
        c = with_seeds(views, sub, seeds, T["ours"], ref, P.PRIMARY_METRIC, n_boot)
        if c is not None:
            block["seeds_resampled"][name] = {"relative_brier": c["relative"], "relative_brier_ci95": c["relative_ci95"], "seed_level_resampled": c["seed_level_resampled"],
                                               "maps": c["maps"]}
    block["note"] = ("vs_strongest_learned and vs_round_robin: output of the frozen function on the seed averages; their pooled intervals hold the trained models fixed "
                     "(the per-map intervals inside them come from the frozen per-map comparison, which resamples the seeds of that map). seeds_resampled: the pooled "
                     "intervals with matches, rounds and training seeds resampled.")
    return block


def differs(pairs: list) -> tuple:
    """(largest absolute difference, is a value missing on one side only) over pairs (registered, recomputed)."""
    one_sided = any((x is None) != (y is None) for x, y in pairs)
    return max([0.0] + [abs(x - y) for x, y in pairs if x is not None and y is not None]), one_sided


def main() -> None:
    import confirm as C

    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="*", default=list(P.CONFIRMATORY_MAPS))
    parser.add_argument("--registered", default="priv_full", help="experiment prefix of the registered rows (first seed and the seedless references)")
    parser.add_argument("--replication", default="priv_full_seedrep", help="experiment prefix of the rows of the further seeds")
    parser.add_argument("--seeds", nargs="+", default=["0", "1", "2"], help="training seeds; the first is the registered one")
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--selftest", action="store_true", help="development map, every seed from one experiment: exercises the script, never a result")
    parser.add_argument("--out", default="")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file (the study ran this analysis once)")
    args = parser.parse_args()
    if args.selftest:
        if not args.out:
            raise SystemExit("--selftest needs --out: it must not write into reports/results")
        args.maps, args.replication = [P.DEVELOPMENT_MAP], args.registered
    path = Path(args.out) if args.out else ensure(RESULTS) / "exploratory_seed_replication.json"
    if path.exists() and not args.overwrite:
        raise SystemExit(f"{path} exists: the analysis was specified to run once (--overwrite replaces the file)")
    seeds, first = list(args.seeds), args.seeds[0]
    n_maps, min_maps = (1, 1) if args.selftest else (len(P.CONFIRMATORY_MAPS), P.MIN_MAPS)
    missing_maps = [m for m in args.maps if not list_results(f"{args.registered}/{m}") or not list_results(f"{args.replication}/{m}")]
    if missing_maps:
        raise SystemExit(f"no stored rows for {missing_maps}")

    freeze = json.loads(C.FREEZE.read_text(encoding="utf-8"))
    allowed = {freeze["code_identity"]} | {a["code_identity"] for a in freeze.get("amendments", [])}
    views = {seed: {} for seed in seeds}
    merged_results, checks = {}, {"rows_of_the_registered_seed": {}, "completeness": {}, "integrity": {}, "seedless_rows_reproduced": {}}
    problems: dict = {}
    for m in args.maps:
        base = Results(f"{args.registered}/{m}")
        other = base if args.replication == args.registered else Results(f"{args.replication}/{m}", table=base.table)
        reference = [run for run in base.runs if run.seed == SEEDLESS]
        registered_rows = {run.tag[len(f"s{first}__"):]: run for run in base.runs if run.seed == first}
        need = set(registered_rows)
        checks["rows_of_the_registered_seed"][m] = len(need)
        everything, sources = list(reference), {}
        for seed in seeds:
            source = base if seed == first else other
            runs = [run for run in source.runs if run.seed == seed]
            sources[seed] = source.experiment
            views[seed][m] = View(m, base.table, runs + reference, {seed: source.experiment})
            everything += runs
            found = {}
            if not (RUNS / source.experiment / "validation" / f"s{seed}__{P.MAIN}.json").exists():
                found["validation_scores_stored"] = False
            if seed != first:
                have = {run.tag[len(f"s{seed}__"):]: run for run in runs}
                times = sorted(run.meta.get("evaluated_at", "") for run in runs)
                identities = sorted({run.meta.get("code", "unrecorded") for run in runs})
                elsewhere = sorted(tag for tag in set(have) & need if not np.array_equal(have[tag].sums.episodes, registered_rows[tag].sums.episodes))
                record = {"rows": len(have), "missing": sorted(need - set(have)), "not_in_the_registered_run": sorted(set(have) - need),
                          "other_episodes_than_the_registered_row": elsewhere, "validation_scores_stored": "validation_scores_stored" not in found}
                checks["completeness"].setdefault(m, {})[seed] = record
                checks["integrity"].setdefault(m, {})[seed] = {"code_identities": identities, "frozen_code": bool(identities and all(i in allowed for i in identities)),
                                                                "first_row": times[0] if times else None, "last_row": times[-1] if times else None}
                found.update({k: record[k][:5] for k in ("missing", "not_in_the_registered_run", "other_episodes_than_the_registered_row") if record[k]})
            if found:
                problems.setdefault(m, {})[seed] = found
        merged_results[m] = View(m, base.table, everything, sources)
        if other is not base:
            checks["seedless_rows_reproduced"][m] = reference_check(base, other)
    checks["complete"] = not problems
    checks["frozen_code_everywhere"] = bool(all(v["frozen_code"] for per in checks["integrity"].values() for v in per.values()))
    if not args.selftest:
        if problems:
            raise SystemExit(f"the runs do not hold the registered set of rows (first five per kind): {json.dumps(problems)}")
        if not checks["frozen_code_everywhere"]:
            raise SystemExit("rows that the frozen code did not write: "
                             + json.dumps({m: {s: v["code_identities"] for s, v in per.items() if not v["frozen_code"]} for m, per in checks["integrity"].items()}))

    by_seed = {seed: Pooled(views[seed]) for seed in seeds}
    merged = Pooled(merged_results)
    registered, stored_file = None, None
    stored = RESULTS / f"confirmatory_{args.registered}.json"
    if not args.selftest and stored.exists():
        stored_file = json.loads(stored.read_text(encoding="utf-8"))
        registered = {h["id"]: h for h in stored_file["hypotheses"]}

    out = {"exploratory": True, "added_after_the_freeze": True, "decided_after_the_registered_results_were_read": True, "selftest": bool(args.selftest),
           "specification": "reports/ledger_notes.md: 'Replication with two more training seeds on the confirmatory maps', written before the first run",
           "registered_experiment": args.registered, "replication_experiment": args.replication, "seeds": seeds, "registered_seed": first, "maps": list(args.maps),
           "bootstrap_replicates": args.boot, "primary_metric": P.PRIMARY_METRIC, "min_maps": min_maps, "frozen_code_identity": freeze["code_identity"],
           "note": "per_seed: one training seed alone, statistic and verdict by the registered rule, trained models fixed. three_seeds: per-episode sums averaged "
                   "over the seeds; where seed_level_resampled is true the interval resamples matches, rounds and training seeds (one draw of seeds per "
                   "replicate, shared by all maps), otherwise it holds the trained models fixed. Score comparisons are relative differences (a - b) / b.",
           "not_in_the_specification": ["contrasts.gain_vs_rotation and contrasts.rule_vs_scheduler_port (context for the two contrasts that were specified)",
                                        "selectors_vs_rotation_k1 (every one-frame policy against the rotation)",
                                        "three_seeds.verdict (the specification fixed the statistics of the form with all seeds, not a verdict for it)",
                                        "seed_t_ci95 (a Student interval of the per-seed estimates)"],
           "checks": checks}

    lines, hypotheses, deviation, one_sided = [], [], 0.0, False
    for h in P.HYPOTHESES:
        print(h["id"], end=" ", flush=True)                          # progress only: no result is shown before the output file exists
        entry = {"id": h["id"], "label": h["label"], "group": h["group"], "kind": h["kind"], "bound": h.get("bound", 0.0), "per_seed": {}}
        for seed in seeds:
            entry["per_seed"][seed] = assess(C, h, by_seed[seed], n_maps, min_maps, args.boot)
        entry["three_seeds"] = three_seeds(C, h, views, merged, seeds, n_maps, min_maps, args.boot)
        present = [seed for seed in seeds if entry["per_seed"][seed] is not None]
        entry.update(spread([entry["per_seed"][seed]["point"] for seed in present]) if present == seeds else spread([]))
        mine = entry["per_seed"][first]
        if registered is not None and mine is not None and h["id"] in registered:
            reg = registered[h["id"]]
            entry["registered"] = {"point": reg.get("point"), "ci95": reg.get("ci95"), "verdict": reg.get("verdict"), "maps_agreeing": reg.get("maps_agreeing")}
            gap, lopsided = differs([(reg.get("point"), mine["point"]), (reg["ci95"][0], mine["ci95"][0]), (reg["ci95"][1], mine["ci95"][1])])
            deviation, one_sided = max(deviation, gap), one_sided or lopsided
            entry["registered_verdict_reproduced"] = bool(reg.get("verdict") == mine["verdict"] and reg.get("maps_agreeing") == mine["maps_agreeing"] and not lopsided)
        reference = (entry.get("registered") or mine or {}).get("verdict")
        others = [entry["per_seed"][seed] for seed in seeds[1:]]
        entry["reference_verdict"] = reference
        entry["replicated"] = bool(reference is not None and others and all(o is not None and o["verdict"] == reference for o in others))
        hypotheses.append(entry)

        def show(block, kind=h["kind"]):
            if block is None or block["point"] is None:
                return "      --      "
            unit = (lambda v: f"{v:6.2f}") if kind == "matched" else (lambda v: f"{100 * v:+6.2f}%")
            return f"{unit(block['point'])} {block['verdict'][:4]} {block['maps_agreeing']}/{block['maps']}"

        t = entry["three_seeds"]
        tail = "" if t is None or None in t["ci95"] else (f" [{t['ci95'][0]:.2f}, {t['ci95'][1]:.2f}]" if h["kind"] == "matched" else f" [{100 * t['ci95'][0]:+.2f}, {100 * t['ci95'][1]:+.2f}]")
        lines.append(f"{h['id']:6s} " + " | ".join(show(entry["per_seed"][seed]) for seed in seeds) + f" || all {show(t)}{tail} | replicated {entry['replicated']}")
    out["hypotheses"] = hypotheses

    judged = [e for e in hypotheses if e["reference_verdict"] is not None and all(e["per_seed"][seed] is not None for seed in seeds)]
    findings = [e for e in judged if e["group"] != "Manipulation checks"]
    relative = [e for e in judged if e["kind"] != "matched" and e["seed_sd"] is not None]
    out["summary"] = {
        "statements": len(judged), "replicated": sum(e["replicated"] for e in judged), "hypotheses": len(findings), "hypotheses_replicated": sum(e["replicated"] for e in findings),
        "not_replicated": [{"id": e["id"], "label": e["label"], "reference_verdict": e["reference_verdict"],
                            "per_seed": {seed: {k: e["per_seed"][seed][k] for k in ("point", "ci95", "verdict", "maps_agreeing")} for seed in seeds}} for e in judged if not e["replicated"]],
        "three_seed_verdicts": {v: sum((e["three_seeds"] or {}).get("verdict") == v for e in judged) for v in ("CONFIRMED", "INCONCLUSIVE", "REFUTED")},
        "three_seed_verdict_differs_from_reference": [e["id"] for e in judged if e["three_seeds"] is not None and e["three_seeds"]["verdict"] != e["reference_verdict"]],
        "seed_sd_of_relative_statistics": {"statements": len(relative), "median": float(np.median([e["seed_sd"] for e in relative])) if relative else None,
                                           "largest": max(((e["seed_sd"], e["id"]) for e in relative), default=None)},
        "sign_differs_between_seeds": [e["id"] for e in relative if e["seeds_agree_in_sign"] is False]}

    print("contrasts", end=" ", flush=True)
    out["contrasts"] = {name: contrast(C, views, by_seed, merged, seeds, a, b, METRICS, args.boot) for name, a, b in CONTRASTS}
    out["selectors_vs_rotation_k1"] = {name: contrast(C, views, by_seed, merged, seeds, P.K(name, 1), P.RR1, (P.PRIMARY_METRIC,), args.boot) for name in C.SELECTOR_ROWS}
    out["selectors_vs_rotation_k1"] = {k: v for k, v in out["selectors_vs_rotation_k1"].items() if v is not None}
    print("continuation", flush=True)
    out["continuation"] = {"per_seed": {seed: C.continuation(dict(views[seed]), args.boot) for seed in seeds},
                           "three_seeds": continuation_together(C, views, merged_results, seeds, args.boot)}

    if registered is not None:
        compared = ["hypotheses"]
        mine = out["continuation"]["per_seed"][first]
        reg = stored_file.get("continuation") or {}
        if "met" in mine and "met" in reg:
            pairs = []
            for name in ("vs_strongest_learned", "vs_round_robin"):
                pairs += [(reg[name]["relative_brier"], mine[name]["relative_brier"]), (reg[name]["relative_brier_ci95"][0], mine[name]["relative_brier_ci95"][0]),
                          (reg[name]["relative_brier_ci95"][1], mine[name]["relative_brier_ci95"][1])]
            gap, lopsided = differs(pairs)
            deviation, one_sided = max(deviation, gap), one_sided or lopsided or reg["met"] != mine["met"] or reg["strongest_learned_baseline"] != mine["strongest_learned_baseline"]
            compared.append("continuation target")
        references = {"rule_vs_rotation": ((stored_file.get("descriptive") or {}).get("selectors_vs_rotation_k1") or {}).get("last_frame_salience")}
        rule_file = RESULTS / "exploratory_rule_vs_selector.json"
        if rule_file.exists():
            references["gain_vs_rule"] = ((json.loads(rule_file.read_text(encoding="utf-8")).get("contrasts") or {}).get("gain_vs_rule") or {}).get(P.PRIMARY_METRIC)
        for name, reg in references.items():
            mine = ((out["contrasts"].get(name) or {}).get(P.PRIMARY_METRIC) or {}).get("per_seed", {}).get(first)
            if reg and mine:
                gap, lopsided = differs([(reg["relative"], mine["relative"]), (reg["relative_ci95"][0], mine["relative_ci95"][0]), (reg["relative_ci95"][1], mine["relative_ci95"][1])])
                deviation, one_sided = max(deviation, gap), one_sided or lopsided
                compared.append(name)
        checks["registered_results_reproduced_from_the_registered_seed"] = {
            "compared": compared, "largest_absolute_deviation_of_a_point_or_interval_end": deviation, "value_missing_on_one_side": bool(one_sided),
            "every_verdict_reproduced": bool(not one_sided and all(e.get("registered_verdict_reproduced") is True for e in hypotheses))}

    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"wrote {path}")

    for line in lines:
        print(line)
    for name, block in out["contrasts"].items():
        if block is None:
            continue
        c = block[P.PRIMARY_METRIC]
        each = " | ".join(f"{100 * c['per_seed'][seed]['relative']:+.2f}% [{100 * c['per_seed'][seed]['relative_ci95'][0]:+.2f}, {100 * c['per_seed'][seed]['relative_ci95'][1]:+.2f}]" for seed in seeds)
        t = c.get("three_seeds")
        tail = f" || all {100 * t['relative']:+.2f}% [{100 * t['relative_ci95'][0]:+.2f}, {100 * t['relative_ci95'][1]:+.2f}]" if t else ""
        print(f"{name:24s} {each}{tail} | same side in every seed {c['same_side_in_every_seed']}")
    for seed, block in out["continuation"]["per_seed"].items():
        print(f"T seed {seed}: met {block.get('met')} | strongest learned baseline {block.get('strongest_learned_baseline')}")
    together = out["continuation"]["three_seeds"]
    print(f"T all seeds: met {together.get('met')} | seeds resampled " + " | ".join(
        f"{name} {100 * v['relative_brier']:+.2f}% [{100 * v['relative_brier_ci95'][0]:+.2f}, {100 * v['relative_brier_ci95'][1]:+.2f}]" for name, v in (together.get("seeds_resampled") or {}).items()))
    s = out["summary"]
    print(f"== replicated {s['replicated']}/{s['statements']} statements ({s['hypotheses_replicated']}/{s['hypotheses']} hypotheses); not replicated: {[e['id'] for e in s['not_replicated']]}")
    print(f"checks: complete {checks['complete']} | frozen code everywhere {checks['frozen_code_everywhere']} | registered reproduced {checks.get('registered_results_reproduced_from_the_registered_seed')}")


if __name__ == "__main__":
    main()
