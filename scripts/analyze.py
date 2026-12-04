"""Rebuild every table of the report for one experiment from the run registry.

python scripts/analyze.py --map de_dust2 --track priv_full
python scripts/analyze.py --map de_dust2 --track vis_dino672_full --reference priv_full priv_det

Nothing here trains or evaluates a model: the script only reads the per-episode sufficient statistics
stored by the experiment stages, so every number, interval and verdict can be regenerated at any time.
Output: ``reports/results/analysis_<track>_<map>.json`` and ``reports/results/table_<track>_<map>.csv``.

Training seeds. Every table is computed from the runs of ONE training seed (``--seed``, default 0) together with the
rule-based references, which have no seed. Where further seeds are stored they enter two blocks only: ``seed_rows``
(mean and standard deviation of each configuration over its seeds) and ``protocol_contrasts`` (the protocol's paired
statements with every seed). Averaging a configuration that has three seeds and comparing it with one that has a
single seed would mix the difference between configurations with the difference between training runs.
"""

from __future__ import annotations

import argparse
import copy
import json

import numpy as np

from cs2ab import protocol as PR
from cs2ab.evaluation.analysis import METRICS, Results, cross_compare
from cs2ab.evaluation.metrics import aggregate
from cs2ab.paths import RESULTS, RUNS, ensure

STRATA_SHOWN = ("visible_now", "hidden_0_2s", "hidden_2_8s", "hidden_8s_plus", "never_seen", "occupied", "empty")
LEARNED_BASELINES = ("mvselect_stale", "mvselect_seq", "sharma_reacquire", "sharma_belief")
HEURISTICS = ("round_robin_alive", "round_robin", "random_alive", "random", "last_frame_salience", "fixed_switch_on_death", "fixed_camera")
ABLATIONS = ("gain_h1", "gain_h8_nomem", "gain_h8_mlp")
FORECASTERS = ("sight_new", "sight_any")      # post-hoc sighting forecasters (added after the first selector results)
HINDSIGHT = ("clairvoyant_1step", "visibility_oracle")
CONDITIONS = ("intact", "remove_sightings", "remove_matched", "remove_random", "shuffle_order", "reset_8", "reset_32", "intact_late", "shuffle_early")
LATE = {"shuffle_early": "intact_late"}        # conditions scored on the later steps of an episode only, and the intact trace scored on the same steps
CLASSICAL_SETTINGS = (("round_robin_alive", 1), ("round_robin_alive", 2), ("all_five", 5))
TARGET = 0.05          # continuation target: relative Brier reduction against the strongest adapted learned selector and the rotation


RULE_BASED = "x"       # seed tag of stored evaluations that involve no trained model (prior, persistence rule, transition filter)


def seed_view(res: Results, seed: str) -> Results:
    """The stored evaluations of one training seed, plus the rule-based references."""
    view = copy.copy(res)
    view.runs = [run for run in res.runs if run.seed in (seed, RULE_BASED)]
    view.groups = {}
    for run in view.runs:
        view.groups.setdefault(run.key, []).append(run)
    return view


def common_seeds(res: Results, a: tuple, b: tuple) -> Results | None:
    """A view in which two trained configurations keep only the training seeds both have (``None`` if they share none)."""
    seeds_a, seeds_b = {run.seed for run in res.groups[a]}, {run.seed for run in res.groups[b]}
    if RULE_BASED in seeds_a | seeds_b or seeds_a == seeds_b:
        return res
    keep = seeds_a & seeds_b
    if not keep:
        return None
    view = copy.copy(res)
    view.groups = dict(res.groups)
    for key in (a, b):
        view.groups[key] = [run for run in res.groups[key] if run.seed in keep]
    return view


def validation_of_seed(experiment: str, observer: str, seed: str, metric: str = "brier_now") -> dict:
    """``{(policy, budget): raw VALIDATION score}`` stored by ``stage_validation`` for one training seed."""
    path = RUNS / experiment / "validation" / f"s{seed}__{observer}.json"
    if not path.exists():
        return {}
    return {(entry["policy"], int(entry["budget"])): float(entry[metric]) for entry in json.loads(path.read_text()).values()}


def slim(result: dict) -> dict:
    """Comparison record without the long per-match list (kept separately where it matters)."""
    return {k: v for k, v in result.items() if k != "per_match"}


def multi(res: Results, a: tuple, b: tuple, metrics=METRICS + ("visible_now_brier", "hidden_0_2s_brier", "hidden_2_8s_brier", "occupied_brier", "empty_brier"),
          keep_matches: bool = True) -> dict | None:
    """Paired comparison of two configurations on several metrics (``None`` when either is missing)."""
    if a not in res.groups or b not in res.groups:
        return None
    out = {"a": list(a), "b": list(b)}
    for metric in metrics:
        try:
            result = res.compare(a, b, metric)
        except KeyError:
            continue
        out[metric] = result if (keep_matches and metric == "brier_now") else slim(result)
    return out


def analyse(experiment: str, main: str, seed: str = "0") -> dict:
    full = Results(experiment)
    res = seed_view(full, seed)
    table = res.table
    test = table.episodes_of("test")
    out = {"experiment": experiment, "map": res.map_name, "main_observer": main, "main_seed": seed, "test_matches": int(len(np.unique(table.ep_match[test]))),
           "test_episodes": int(len(test)), "stored_runs": len(res.runs), "code_identities": res.code_identities(),
           "stored_runs_all_seeds": len(full.runs), "code_identities_all_seeds": full.code_identities(),
           "rows_evaluated": [min((r.meta.get("evaluated_at", "") for r in res.runs), default=""), max((r.meta.get("evaluated_at", "") for r in res.runs), default="")]}
    frame = res.frame()
    prior_key = ("prior", "no_observation", 0, 1)
    prior = res.row(*prior_key) if prior_key in res.groups else None
    if prior:
        for metric in METRICS:
            frame[f"{metric}_vs_prior"] = frame[metric] / prior[metric] - 1.0
    out["rows"] = json.loads(frame.to_json(orient="records"))
    out["seeds"] = sorted({r.seed for r in full.runs if r.observer == main})
    several = full.frame()
    out["seed_rows"] = json.loads(several[several["seeds"] > 1].to_json(orient="records"))

    def P(policy: str, budget: int, every: int = 1, observer: str = main) -> tuple:
        return (observer, policy, budget, every)

    rr1, all5 = P("round_robin_alive", 1), P("all_five", 5)
    no_obs = P("no_observation", 0)

    # ----------------------------------------------------------------- headroom gates
    gates = {}
    gates["all_five_vs_fixed_camera"] = multi(res, all5, P("fixed_camera", 1))
    gates["all_five_vs_round_robin_k1"] = multi(res, all5, rr1)
    gates["all_five_vs_round_robin_k2"] = multi(res, all5, P("round_robin_alive", 2))
    gates["all_five_vs_prior"] = multi(res, all5, prior_key)
    gates["round_robin_k1_vs_prior"] = multi(res, rr1, prior_key)
    gates["no_observation_vs_prior"] = multi(res, no_obs, prior_key)
    for budget in (1, 2):
        gates[f"clairvoyant_vs_round_robin_k{budget}"] = multi(res, P("clairvoyant_1step", budget), P("round_robin_alive", budget))
        gates[f"visibility_oracle_vs_round_robin_k{budget}"] = multi(res, P("visibility_oracle", budget), P("round_robin_alive", budget))
    gates["memory_vs_frame_round_robin_k1"] = multi(res, rr1, P("round_robin_alive", 1, observer="frame"))
    gates["memory_vs_frame_all_five"] = multi(res, all5, P("all_five", 5, observer="frame"))
    out["gates"] = {k: v for k, v in gates.items() if v}

    # ----------------------------------------------------------------- where the differences come from (fixed-reference strata)
    pairs = {"all_five_vs_round_robin_k1": (all5, rr1), "all_five_vs_prior": (all5, prior_key), "round_robin_k1_vs_prior": (rr1, prior_key),
             "all_five_vs_fixed_camera": (all5, P("fixed_camera", 1)), "round_robin_k1_vs_no_observation": (rr1, no_obs),
             "visibility_oracle_k1_vs_round_robin_k1": (P("visibility_oracle", 1), rr1), "clairvoyant_k1_vs_round_robin_k1": (P("clairvoyant_1step", 1), rr1),
             "gain_h8_k1_vs_round_robin_k1": (P("gain_h8", 1), rr1), "round_robin_k2_vs_round_robin_k1": (P("round_robin_alive", 2), rr1),
             "main_vs_gru__round_robin_k1": (rr1, P("round_robin_alive", 1, observer="gru")), "main_vs_gru__all_five": (all5, P("all_five", 5, observer="gru")),
             "main_vs_frame__all_five": (all5, P("all_five", 5, observer="frame")), "main_vs_persistence__all_five": (all5, ("persistence", "all_five", 5, 1)),
             "main_vs_persistence__round_robin_k1": (rr1, ("persistence", "round_robin_alive", 1, 1))}
    decomposition = {}
    for name, (a, b) in pairs.items():
        if a in res.groups and b in res.groups:
            try:
                decomposition[name] = res.decompose(a, b)
            except KeyError:
                continue
    out["decomposition"] = decomposition

    # ----------------------------------------------------------------- classical trackers against the learned observer
    classical = {}
    for name in ("persistence", "filter"):
        for policy, budget in CLASSICAL_SETTINGS:
            cmp = multi(res, P(policy, budget), (name, policy, budget, 1))
            if cmp:
                classical[f"{main}_vs_{name}__{policy}_k{budget}"] = cmp
    out["classical"] = classical

    # ----------------------------------------------------------------- selectors
    selectors = {}
    for budget in (1, 2):
        ours = P("gain_h8", budget)
        if ours not in res.groups:
            continue
        block = {"ours": list(ours), "comparisons": {}, "recovered": {}}
        # References are chosen on VALIDATION scores only (stage "validation"); the rotation is always a reference.
        validation = validation_of_seed(experiment, main, seed)
        block["validation_brier_now"] = {name: value for (name, b), value in sorted(validation.items()) if b == budget}
        scores = {name: validation[(name, budget)] for name in LEARNED_BASELINES if P(name, budget) in res.groups and (name, budget) in validation}
        deployable = {name: value for (name, b), value in validation.items() if b == budget and P(name, budget) in res.groups}
        if deployable:
            block["best_deployable_on_validation"] = min(deployable, key=deployable.get)
        strongest = None
        if scores:
            strongest = min(scores, key=scores.get)
            block["strongest_learned_baseline"] = strongest
            block["strongest_selection_rule"] = "lowest raw VALIDATION Brier (current occupancy) among the adapted learned selectors"
        for name in (*LEARNED_BASELINES, *HEURISTICS, *ABLATIONS, *FORECASTERS, *HINDSIGHT):
            cmp = multi(res, ours, P(name, budget))
            if cmp:
                block["comparisons"][name] = cmp
        block["vs_round_robin"] = {}
        for name in ("gain_h8", *LEARNED_BASELINES, *ABLATIONS, *FORECASTERS, *(h for h in HEURISTICS if h != "round_robin_alive"), *HINDSIGHT):
            cmp = multi(res, P(name, budget), P("round_robin_alive", budget), keep_matches=False)
            if cmp:
                block["vs_round_robin"][name] = cmp
        ref_lo, ref_hi = P("round_robin_alive", budget), all5
        if ref_lo in res.groups and ref_hi in res.groups:
            for name in ("gain_h8", *LEARNED_BASELINES, *ABLATIONS, *FORECASTERS, "last_frame_salience", "random_alive", *HINDSIGHT):
                if P(name, budget) in res.groups:
                    block["recovered"][name] = res.recovered(P(name, budget), ref_lo, ref_hi)
        references = {"round_robin_alive": block["comparisons"].get("round_robin_alive")}
        if strongest:
            references[strongest] = block["comparisons"].get(strongest)
        if all(references.values()):
            target = {"required_relative_brier_reduction": TARGET, "against": {}}
            for name, cmp in references.items():
                rel, ll = cmp["brier_now"]["relative"], cmp["logloss_now"]["point"]
                target["against"][name] = {"observed_relative_brier_change": rel, "relative_ci95": cmp["brier_now"]["relative_ci95"],
                                           "logloss_difference": ll, "logloss_ci95": cmp["logloss_now"]["ci95"], "met": bool(rel <= -TARGET and ll <= 0.0),
                                           "excluded_by_interval": bool(cmp["brier_now"]["relative_ci95"][0] > -TARGET)}
            target["met"] = bool(all(v["met"] for v in target["against"].values()))
            block["continuation_target"] = target
        selectors[f"k{budget}"] = block
    out["selectors"] = selectors

    # ----------------------------------------------------------------- cost / accuracy frontier
    frontier = []
    base = res.row(*prior_key) if prior else None
    top = res.row(*all5) if all5 in res.groups else None
    for key in sorted(res.groups):
        observer, policy, budget, every = key
        if observer != main or "+" in policy:
            continue
        row = res.row(*key)
        entry = {"policy": policy, "budget": budget, "every": every, "paid_per_step": row["paid_per_step"], "valid_per_step": row["valid_per_step"],
                 "privileged_policy": row["privileged_policy"], **{m: row[m] for m in METRICS}}
        if base and top:
            for metric in METRICS:
                gap = base[metric] - top[metric]
                entry[f"{metric}_share_of_all_five_gain"] = (base[metric] - row[metric]) / gap if abs(gap) > 1e-12 else float("nan")
        family = "other"
        if policy == "round_robin_alive":
            family = "periodic_round_robin"
        elif policy == "all_five":
            family = "periodic_all_five"
        elif policy.startswith("gain_h8_rate") or policy == "gain_h8":
            family = "gain_selector"
        elif policy == "no_observation":
            family = "none"
        entry["family"] = family
        frontier.append(entry)
    out["frontier"] = frontier

    # ----------------------------------------------------------------- frames needed for equal accuracy
    # How many frames per second does the main observer need (round robin at lower and lower rates, then 2 and 5
    # cameras per step) to match a reference that buys more? Costs are purchased frames per second.
    family = [P("round_robin_alive", 1, every) for every in (32, 16, 8, 4, 2, 1)] + [P("round_robin_alive", 2), all5]
    family = [key for key in family if key in res.groups]
    iso = {}
    if len(family) >= 3:
        targets = {f"{o}__{pol}_k{b}": (o, pol, b, 1) for o in ("frame", "window8", "gru", "evframe", "evgru_noinit", "persistence", "filter")
                   for pol, b in (("all_five", 5), ("round_robin_alive", 1), ("round_robin_alive", 2))}
        for name, key in targets.items():
            if key in res.groups:
                iso[name] = {metric: res.matched_cost(key, family, metric) for metric in ("brier_now", "logloss_now", "brier_fut")}
    gain_family = [key for key in sorted(res.groups) if key[0] == main and (key[1].startswith("gain_h8_rate") or key[1] == "gain_h8") and key[2] == 1 and key[3] == 1]
    if len(gain_family) >= 3:
        for every in (1, 2, 4, 8):
            key = P("round_robin_alive", 1, every)
            if key in res.groups:
                iso[f"gain_selector_matching__round_robin_k1e{every}"] = {metric: res.matched_cost(key, gain_family, metric) for metric in ("brier_now", "logloss_now")}
    out["matched_cost"] = iso

    # ----------------------------------------------------------------- memory ablation
    memory = {}
    observers = sorted({r.observer for r in res.runs if r.observer not in ("prior", "persistence", "filter") and not r.observer.endswith("_joint")})
    for policy, budget, every in (("round_robin_alive", 1, 1), ("random_alive", 1, 1), ("round_robin_alive", 2, 1), ("all_five", 5, 1),
                                  ("round_robin_alive", 1, 8), ("no_observation", 0, 1)):
        for observer in observers:
            if observer == main:
                continue
            cmp = multi(res, P(policy, budget, every), (observer, policy, budget, every))
            if cmp:
                memory[f"{main}_vs_{observer}__{policy}_k{budget}e{every}"] = cmp
    out["memory"] = memory

    # ----------------------------------------------------------------- matched evidence removal
    removal = {}
    removal_dir = RUNS / experiment / "removal"
    for observer in observers:
        for label, budget in (("round_robin_alive", 1), ("round_robin_alive_k2", 2), ("all_five", 5), ("gain_h8", 1)):
            intact = (observer, f"{label}+intact", budget, 1)
            if intact not in res.groups:
                continue
            block = {"conditions": {}, "contrasts": {}}
            for condition in CONDITIONS:
                key = (observer, f"{label}+{condition}", budget, 1)
                if key not in res.groups:
                    continue
                row = res.row(*key)
                removed = [r.meta.get("removed_frames") for r in res.groups[key]]
                block["conditions"][condition] = {**{m: row[m] for m in METRICS}, **{f"{s}_brier": row.get(f"{s}_brier") for s in STRATA_SHOWN},
                                                  "removed_frames_per_seed": removed, "seeds": row["seeds"]}
                if condition in LATE:
                    reference = (observer, f"{label}+{LATE[condition]}", budget, 1)
                    block["contrasts"][f"{condition}_vs_{LATE[condition]}"] = multi(res, key, reference, keep_matches=False)
                elif condition not in ("intact", *LATE.values()):
                    block["contrasts"][f"{condition}_vs_intact"] = multi(res, key, intact, keep_matches=False)
            a, b = (observer, f"{label}+remove_sightings", budget, 1), (observer, f"{label}+remove_matched", budget, 1)
            if a in res.groups and b in res.groups:
                block["contrasts"]["remove_sightings_vs_remove_matched"] = multi(res, a, b)
            curves = {}
            for path in sorted(removal_dir.glob(f"s{seed}__{observer}__{label}__k{budget}.npz")):
                with np.load(path, allow_pickle=False) as data:
                    for condition in CONDITIONS:
                        if f"{condition}__ret_sum" in data.files:
                            total, count = data[f"{condition}__ret_sum"].sum(0), data[f"{condition}__ret_count"].sum(0)
                            curves.setdefault(condition, []).append((total, count))
                    edges = data["age_edges"].tolist()
            if curves:
                block["retention"] = {"age_edges_steps": edges,
                                      "curves": {c: {"mean_probability": (sum(t for t, _ in v) / np.maximum(sum(n for _, n in v), 1)).tolist(),
                                                     "cells": (sum(n for _, n in v) / len(v)).tolist()} for c, v in curves.items()}}
            removal[f"{observer}__{label}_k{budget}"] = block
    out["removal"] = removal

    # ----------------------------------------------------------------- slot-permutation check
    permutation = {}
    for key in sorted(res.groups):
        observer, policy, budget, every = key
        if "+perm" in policy:
            label = policy.split("+perm")[0]
            cmp = multi(res, key, (observer, label, budget, every), metrics=METRICS, keep_matches=False)
            if cmp:
                permutation[f"{observer}__{policy}_k{budget}"] = cmp
    out["permutation"] = permutation

    # ----------------------------------------------------------------- joint adaptation
    joint = {}
    for budget in (1, 2):
        for policy in ("gain_h8", "gain_h8_joint", "round_robin_alive"):
            key = (f"{main}_joint", policy, budget, 1)
            ref = P("gain_h8" if policy.startswith("gain") else policy, budget)
            cmp = multi(res, key, ref, metrics=METRICS, keep_matches=False)
            if cmp:
                joint[f"joint_{policy}_vs_frozen_k{budget}"] = cmp
    out["joint"] = joint

    # ----------------------------------------------------------------- calibration effect (raw vs validation-fitted Platt scaling)
    calibration = {}
    for key in (rr1, all5, P("gain_h8", 1), P("round_robin_alive", 2), prior_key, ("persistence", "all_five", 5, 1)):
        if key in res.groups:
            runs = res.groups[key]
            calibration["__".join(str(x) for x in key)] = {
                "calibrated": {m: float(np.mean([r.meta[m] for r in runs])) for m in METRICS},
                "raw": {m: float(np.mean([r.meta.get(f"raw_{m}", np.nan) for r in runs])) for m in METRICS},
                "calibrator": runs[0].meta.get("calibrator")}
    out["calibration"] = calibration

    # ----------------------------------------------------------------- the protocol's paired statements on this map, per training seed
    # Descriptive: the confirmatory maps have one training seed each, so the seed-to-seed spread of every paired statement is measured here.
    contrasts = {}
    for h in PR.HYPOTHESES:
        if h["kind"] not in ("less", "greater", "above", "within"):
            continue
        a, b = tuple(h["a"]), tuple(h["b"])
        if a not in full.groups or b not in full.groups:
            continue
        both = common_seeds(full, a, b)                 # every stored seed; two trained configurations only with the seeds they share
        if both is None:
            continue
        cmp = both.compare(a, b, PR.PRIMARY_METRIC)
        entry = {k: cmp.get(k) for k in ("a", "b", "point", "ci95", "relative", "relative_ci95", "n_matches") if k in cmp}
        entry.update(id=h["id"], label=h["label"], kind=h["kind"], bound=h.get("bound", 0.0), seeds=sorted({r.seed for r in both.groups[a]} & {r.seed for r in both.groups[b]}))
        if "per_seed" in cmp and cmp.get("b"):
            entry["per_seed_relative"] = [v / cmp["b"] for v in cmp["per_seed"]]
            entry["seeds_agree_in_sign"] = cmp.get("seeds_agree_in_sign")
        elif len(both.groups[a]) > 1 and len(both.groups[b]) == 1 and cmp.get("b"):        # a rule-based reference: every seed against the same run
            per = [aggregate(r.sums)[PR.PRIMARY_METRIC] for r in sorted(both.groups[a], key=lambda r: r.seed)]
            entry["per_seed_relative"] = [(v - cmp["b"]) / cmp["b"] for v in per]
            entry["seeds_agree_in_sign"] = bool(all(v < 0 for v in entry["per_seed_relative"]) or all(v > 0 for v in entry["per_seed_relative"]))
        contrasts[h["id"]] = entry
    out["protocol_contrasts"] = contrasts
    return out, frame, res


def describe(out: dict) -> None:
    """Console digest (for the experimenter; the report reads the JSON)."""
    def line(name: str, cmp: dict | None, metric: str = "brier_now") -> None:
        if not cmp or metric not in cmp:
            return
        c = cmp[metric]
        extra = f" seeds {['%+.5f' % v for v in c['per_seed']]}" if "per_seed" in c else ""
        print(f"  {name:46s} {metric:18s} {c['a']:.5f} vs {c['b']:.5f}  diff {c['point']:+.5f} [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}] "
              f"rel {100 * c['relative']:+.2f}% [{100 * c['relative_ci95'][0]:+.2f}, {100 * c['relative_ci95'][1]:+.2f}] "
              f"matches {c.get('matches_favouring_a', '-')}/{c['n_matches']}{extra}")

    print(f"== {out['experiment']}: {out['stored_runs']} stored runs of seed {out['main_seed']} ({out['stored_runs_all_seeds']} with all seeds {out['seeds']}), "
          f"{out['test_matches']} test matches, {out['test_episodes']} test episodes")
    print("gates")
    for name, cmp in out["gates"].items():
        line(name, cmp)
        line(name, cmp, "visible_now_brier")
    print("classical")
    for name, cmp in out["classical"].items():
        line(name, cmp)
    print("decomposition of pooled Brier differences by stratum (share of the difference; cell share)")
    for name, block in out.get("decomposition", {}).items():
        parts = "  ".join(f"{s} {100 * v['share']['point']:+.0f}% ({100 * v['cell_share']:.1f}%)" for s, v in block["strata"].items())
        print(f"  {name:42s} total {100 * block['relative_total']['point']:+.2f}% | {parts}")
    for budget, block in out["selectors"].items():
        print(f"selectors {budget} (ours = gain_h8; strongest learned baseline on validation = {block.get('strongest_learned_baseline')}; "
              f"best deployable policy on validation = {block.get('best_deployable_on_validation')})")
        for name, cmp in block["comparisons"].items():
            line(f"gain_h8 vs {name}", cmp)
            line(f"gain_h8 vs {name}", cmp, "logloss_now")
        for name, rec in block["recovered"].items():
            print(f"  recovered share of RR->all-five gap  {name:22s} {rec['point']:+.3f} [{rec['ci95'][0]:+.3f}, {rec['ci95'][1]:+.3f}]")
        if "continuation_target" in block:
            print(f"  continuation target: {block['continuation_target']}")
    print("memory")
    for name, cmp in out["memory"].items():
        line(name, cmp)
    print("frames per second needed by the main observer to match a reference (Brier now)")
    for name, block in out.get("matched_cost", {}).items():
        c = block["brier_now"]
        cost = "never reached" if c["never_reached"] else "%.3f/s%s" % (c["matched_cost"], " (already met at the lowest rate)" if c["censored_at_lowest_cost"] else "")
        print(f"  {name:46s} target {c['target_score']:.5f} at {c['target_cost']:.2f}/s  ->  {cost}  ci {c['ci95']}  fold {c.get('fold_fewer_frames')}")
    for name, block in out["removal"].items():
        print(f"removal {name}")
        for condition, row in block["conditions"].items():
            print(f"  {condition:18s} brier {row['brier_now']:.5f} fut {row['brier_fut']:.5f} visible {row.get('visible_now_brier')} "
                  f"hid0-2 {row.get('hidden_0_2s_brier')} hid2-8 {row.get('hidden_2_8s_brier')} removed {row['removed_frames_per_seed']}")
        for contrast, cmp in block["contrasts"].items():
            line(contrast, cmp)
    print("permutation")
    for name, cmp in out["permutation"].items():
        line(name, cmp)
    print("joint")
    for name, cmp in out["joint"].items():
        line(name, cmp)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--observer", default="evgru")
    parser.add_argument("--seed", default="0", help="training seed of every table; further stored seeds enter the seed tables only")
    parser.add_argument("--reference", nargs="*", default=[], help="other tracks of the same map to compare against (same test episodes)")
    args = parser.parse_args()

    experiment = f"{args.track}{args.suffix}/{args.map}"
    out, frame, res = analyse(experiment, args.observer, args.seed)
    cross, matched = {}, {}
    for other in args.reference:
        try:
            ref = seed_view(Results(f"{other}/{args.map}", table=res.table), args.seed)
        except Exception as error:  # a reference track that has not been run is reported, not fatal
            cross[other] = {"error": str(error)}
            continue
        block = {}
        for policy, budget in (("round_robin_alive", 1), ("round_robin_alive", 2), ("all_five", 5), ("gain_h8", 1), ("gain_h8", 2), ("no_observation", 0)):
            a, b = (args.observer, policy, budget, 1), (args.observer, policy, budget, 1)
            if a in res.groups and b in ref.groups:
                block[f"{policy}_k{budget}"] = {m: slim(cross_compare(res, a, ref, b, m)) for m in (*METRICS, "visible_now_brier", "hidden_0_2s_brier", "hidden_2_8s_brier")}
        cross[other] = block
        # The learned observer fed the OTHER track's input against the classical trackers of this track, on the same frames. With a track
        # that carries the sightings and nothing else, the observer reads what the persistence rule reads (the transition filter also
        # reads the camera player's pose for its field-of-view model).
        block = {}
        for name in ("persistence", "filter"):
            for policy, budget in CLASSICAL_SETTINGS:
                a, b = (args.observer, policy, budget, 1), (name, policy, budget, 1)
                if a in ref.groups and b in res.groups:
                    block[f"{name}__{policy}_k{budget}"] = {m: slim(cross_compare(ref, a, res, b, m)) for m in METRICS}
        if block:
            matched[other] = block
    out["cross_track"] = cross
    out["input_matched"] = matched
    ensure(RESULTS)
    name = f"{args.track}{args.suffix}_{args.map}"
    (RESULTS / f"analysis_{name}.json").write_text(json.dumps(out, indent=1, default=float))
    frame.to_csv(RESULTS / f"table_{name}.csv", index=False)
    describe(out)
    for other, block in cross.items():
        print(f"cross-track: this track minus {other}")
        for config, metrics in block.items():
            if isinstance(metrics, dict) and "brier_now" in metrics:
                c = metrics["brier_now"]
                print(f"  {config:26s} {c['a']:.5f} vs {c['b']:.5f} diff {c['point']:+.5f} [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]")
    for other, block in matched.items():
        print(f"observer fed {other} minus the classical trackers of this track")
        for config, metrics in block.items():
            c = metrics["brier_now"]
            print(f"  {config:38s} {c['a']:.5f} vs {c['b']:.5f} rel {100 * c['relative']:+.2f}% [{100 * c['relative_ci95'][0]:+.2f}, {100 * c['relative_ci95'][1]:+.2f}]")


if __name__ == "__main__":
    main()
