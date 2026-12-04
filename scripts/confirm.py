"""Evaluate the frozen confirmatory protocol (``cs2ab/protocol.py``) on the confirmatory maps.

python scripts/confirm.py                                                        # privileged-token track, all confirmatory maps
python scripts/confirm.py --track vis_dino672_full --addendum configs/visual_addendum.json     # visual track (its own frozen addendum)

An addendum is a second frozen record with the same structure (hypotheses, maps, minimum number of agreeing maps). It
may name reference tracks: their stored rows on the same maps are attached under observer names prefixed with the
track ("priv_full:evgru"), so a hypothesis can compare a visual configuration with a label-token one on identical
test episodes. With ``"rule": "bootstrap_and_t"`` (used when there is a single map with a handful of test matches) a
verdict additionally requires the per-match Student-t interval to agree with the bootstrap interval.

The script trains and evaluates nothing: it reads the per-episode sufficient statistics in the run registry. For every
hypothesis of the protocol it reports the pooled statistic with its hierarchical bootstrap interval (matches of all
maps resampled together, rounds within a match), the estimate on every map, the exact sign test over maps, the
verdict by the protocol's rule, the same statistic on the secondary metrics and, for orientation only, on the
development map. It also checks that every stored row on a confirmatory map was written after the freeze by the
frozen code.

Output: ``reports/results/confirmatory_<track>.json``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from cs2ab import protocol as P
from cs2ab.evaluation.analysis import METRICS, Pooled, Results
from cs2ab.evaluation.registry import identity_of, list_results, source_hashes
from cs2ab.paths import CONFIGS, RESULTS, ensure

FREEZE = CONFIGS / "protocol_freeze.json"
STATISTIC = {"less": "relative difference of the pooled score, (a - b) / b", "greater": "relative difference of the pooled score, (a - b) / b",
             "above": "relative difference of the pooled score, (a - b) / b", "within": "relative difference of the pooled score, (a - b) / b",
             "recovered": "share of the gap lo -> hi that x closes, (lo - x) / (lo - hi)",
             "matched": "frames purchased per second at which the rate family reaches the target's score",
             "strata_less": "weighted sum of the strata contributions to the pooled Brier difference a - b, relative to b's pooled Brier score",
             "strata_greater": "weighted sum of the strata contributions to the pooled Brier difference a - b, relative to b's pooled Brier score"}
TABLE = (P.PRIOR, P.K("no_observation", 0), P.K("fixed_camera", 1), P.K("fixed_switch_on_death", 1), P.K("random_alive", 1), P.K("last_frame_salience", 1), P.RR1, P.RR2, P.ALL5,
         P.K("visibility_oracle", 1), P.K("clairvoyant_1step", 1), P.K("gain_h8", 1), P.K("gain_h8_mlp", 1), P.K("mvselect_stale", 1), P.K("sharma_reacquire", 1),
         P.K("all_five", 5, observer="evgru_all5_ft"), P.K("round_robin_alive", 1, observer="evgru_rr1_ft"),
         P.K("round_robin_alive", 1, observer="evframe"), P.K("all_five", 5, observer="evframe"),
         P.K("round_robin_alive", 1, observer="evgru_noinit"), P.K("all_five", 5, observer="evgru_noinit"),
         P.K("round_robin_alive", 1, observer="gru"), P.K("all_five", 5, observer="gru"), P.K("round_robin_alive", 1, observer="frame"),
         P.K("all_five", 5, observer="frame"), ("persistence", "round_robin_alive", 1, 1), ("persistence", "all_five", 5, 1),
         ("filter", "round_robin_alive", 1, 1), ("filter", "all_five", 5, 1), *P.RATE_FAMILY[:5])
PAIRS = {"all_five_vs_round_robin_k1": (P.ALL5, P.RR1), "round_robin_k1_vs_prior": (P.RR1, P.PRIOR), "all_five_vs_prior": (P.ALL5, P.PRIOR),
         "visibility_oracle_k1_vs_round_robin_k1": (P.K("visibility_oracle", 1), P.RR1), "clairvoyant_k1_vs_round_robin_k1": (P.K("clairvoyant_1step", 1), P.RR1),
         "gain_h8_k1_vs_round_robin_k1": (P.K("gain_h8", 1), P.RR1), "main_vs_gru__round_robin_k1": (P.RR1, P.K("round_robin_alive", 1, observer="gru")),
         "main_vs_frame__all_five": (P.ALL5, P.K("all_five", 5, observer="frame")), "main_vs_persistence__all_five": (P.ALL5, ("persistence", "all_five", 5, 1)),
         "all_five_specialist_vs_main__all_five": (P.K("all_five", 5, observer="evgru_all5_ft"), P.ALL5),
         "rotation_specialist_vs_main__round_robin_k1": (P.K("round_robin_alive", 1, observer="evgru_rr1_ft"), P.RR1),
         "all_five_specialist_vs_rotation_specialist": (P.K("all_five", 5, observer="evgru_all5_ft"), P.K("round_robin_alive", 1, observer="evgru_rr1_ft"))}


SELECTOR_ROWS = ("gain_h8", "gain_h8_mlp", "mvselect_stale", "sharma_reacquire", "last_frame_salience", "random_alive", "round_robin", "fixed_camera",
                 "fixed_switch_on_death", "visibility_oracle", "clairvoyant_1step")
OBSERVER_ROWS = ("evframe", "evgru_noinit", "gru", "frame", "persistence", "filter")
SETTINGS = (("round_robin_alive", 1, 1), ("round_robin_alive", 2, 1), ("all_five", 5, 1), ("round_robin_alive", 1, 8), ("no_observation", 0, 1))
CONDITIONS = ("remove_sightings", "remove_matched", "remove_random", "shuffle_order", "shuffle_early", "reset_8", "reset_32")
LATE_SCORED = ("shuffle_early",)                 # scored on the second half of a round: compared with the intact replay scored the same way


def brief(c: dict | None) -> dict | None:
    """Compact record of a pooled comparison."""
    if c is None:
        return None
    return {"relative": c["relative"], "relative_ci95": c["relative_ci95"], "a": c["a"], "b": c["b"], "maps": c["maps"], "maps_negative": c["maps_negative"],
            "maps_positive": c["maps_positive"], "per_map": {m: v["relative"] for m, v in c["per_map"].items()}}


def descriptive(pooled: Pooled, n_boot: int) -> dict:
    """Pooled contrasts that fill the report's tables and figures. They are not hypotheses and get no verdict."""
    out = {"note": "Descriptive pooled contrasts: relative difference of the Brier score, (a - b) / b, with the pooled bootstrap interval."}
    selectors = {}
    for name in SELECTOR_ROWS:
        c = brief(pooled.compare(P.K(name, 1), P.RR1, "brier_now", n_boot, n_boot_map=200))
        if c is None:
            continue
        rec = pooled.recovered(P.K(name, 1), P.RR1, P.ALL5, "brier_now", n_boot)
        c["recovered_share_of_rotation_to_all_five_gap"] = {"point": rec["point"], "ci95": rec["ci95"]} if rec else None
        ll = pooled.compare(P.K(name, 1), P.RR1, "logloss_now", n_boot, n_boot_map=50)
        c["logloss_now"] = {"relative": ll["relative"], "relative_ci95": ll["relative_ci95"]}
        row = pooled.row(P.K(name, 1))
        c["valid_per_step"] = row["valid_per_step"]
        selectors[name] = c
    out["selectors_vs_rotation_k1"] = selectors
    memory = {}
    for observer in OBSERVER_ROWS:
        for policy, budget, every in SETTINGS:
            c = brief(pooled.compare((P.MAIN, policy, budget, every), (observer, policy, budget, every), "brier_now", n_boot, n_boot_map=200))
            if c is not None:
                memory[f"{P.MAIN}_vs_{observer}__{policy}_k{budget}e{every}"] = c
    out["memory"] = memory
    removal = {}
    for observer in (P.MAIN, "gru"):
        for label, budget in (("round_robin_alive", 1), ("all_five", 5), ("gain_h8", 1)):
            for condition in CONDITIONS:
                key = (observer, f"{label}+{condition}", budget, 1)
                intact = (observer, f"{label}+intact_late" if condition in LATE_SCORED else f"{label}+intact", budget, 1)
                c = brief(pooled.compare(key, intact, "brier_now", n_boot, n_boot_map=200))
                if c is None:
                    continue
                c["removed_frames"] = {m: pooled.results[m].groups[key][0].meta.get("removed_frames") for m in c["maps"]}
                removal[f"{observer}__{label}_k{budget}__{condition}_vs_intact"] = c
    out["removal"] = removal
    cost = {}
    for observer in ("persistence", "filter", "frame", "gru", "evframe"):
        for policy, budget in (("all_five", 5), ("round_robin_alive", 1)):
            c = pooled.matched_cost((observer, policy, budget, 1), list(P.RATE_FAMILY), "brier_now", n_boot)
            if c is not None:
                cost[f"{observer}__{policy}_k{budget}"] = {**{k: v for k, v in c.items() if k != "per_map"}, "per_map": {m: v["matched_cost"] for m, v in c["per_map"].items()}}
    out["matched_cost"] = cost
    return out


def evaluate(h: dict, pooled: Pooled, metric: str, n_boot: int, light: bool = False) -> dict | None:
    """Statistic of one hypothesis: pooled point and interval plus the value on every map (``None`` when no map has the data)."""
    kind = h["kind"]
    if kind in ("less", "greater", "above", "within"):
        c = pooled.compare(h["a"], h["b"], metric, n_boot, n_boot_map=200 if light else None)
        if c is None:
            return None
        out = {"point": c["relative"], "ci95": c["relative_ci95"], "score_a": c["a"], "score_b": c["b"], "absolute": c["point"], "absolute_ci95": c["ci95"],
               "n_matches": c["n_matches"], "per_match_relative_t": c["per_match_relative_t"], "per_map_relative_t": c["per_map_relative_t"],
               "per_map": {m: {"point": v["relative"], "ci95": v["relative_ci95"], "score_a": v["a"], "score_b": v["b"], "n_matches": v["n_matches"],
                               "matches_favouring_a": v["matches_favouring_a"]} for m, v in c["per_map"].items()}}
    elif kind == "recovered":
        c = pooled.recovered(h["x"], h["lo"], h["hi"], metric, n_boot)
        if c is None:
            return None
        out = {"point": c["point"], "ci95": c["ci95"], "per_map": {m: {"point": v["point"], "ci95": v["ci95"]} for m, v in c["per_map"].items()}}
    elif kind == "matched":
        c = pooled.matched_cost(h["target"], list(P.RATE_FAMILY), metric, n_boot)
        if c is None:
            return None
        keep = ("ci95", "never_reached", "censored_at_lowest_cost", "replicates_never_reached", "replicates_censored_low", "target_score", "target_cost", "fold_fewer_frames")
        out = {"point": c["matched_cost"], **{k: c.get(k) for k in keep}, "frontier": c["frontier"],
               "per_map": {m: {"point": v["matched_cost"], **{k: v.get(k) for k in keep}} for m, v in c["per_map"].items()}}
    elif kind in ("strata_less", "strata_greater"):
        if metric != "brier_now":
            return None
        c = pooled.decompose(h["a"], h["b"], n_boot, contrasts={"stat": h["weights"]})
        if c is None:
            return None

        def share(block: dict) -> float | None:
            """Descriptive: the positively weighted strata as a share of the difference on cells that hold an opponent (point estimate)."""
            parts = {s: block["strata"][s]["contribution"]["point"] for s in P.OCCUPIED}
            total = sum(parts.values())
            return float(sum(parts[s] for s, w in h["weights"].items() if w > 0) / total) if abs(total) > 1e-15 else None

        out = {"point": c["contrasts"]["stat"]["point"], "ci95": c["contrasts"]["stat"]["ci95"], "relative_total": c["relative_total"]["point"],
               "share_of_occupied": share(c), "strata_contribution": {s: v["contribution"]["point"] for s, v in c["strata"].items()},
               "strata_share": {s: v["share"]["point"] for s, v in c["strata"].items()},
               "per_map": {m: {"point": v["contrasts"]["stat"]["point"], "ci95": v["contrasts"]["stat"]["ci95"], "share_of_occupied": share(v)}
                           for m, v in c["per_map"].items()}}
    else:
        raise ValueError(kind)
    out["maps"] = list(out["per_map"])
    return out


def judge(h: dict, stat: dict, n_maps: int, min_maps: int = P.MIN_MAPS, also_t: bool = False) -> dict:
    values = [v["point"] for v in stat["per_map"].values()]
    out = P.verdict(h, stat["ci95"], values, n_maps, min_maps)
    n = len(values)
    out["sign_test_p_one_sided"] = float(stats.binom.sf(out["maps_agreeing"] - 1, n, 0.5)) if n else None
    if also_t:
        # Few clusters: the percentile bootstrap is too narrow (reports/results/interval_coverage_simulation.json), so the
        # per-match Student-t interval of the same relative difference must reach the same conclusion.
        t = (stat.get("per_match_relative_t") or {}).get("ci95")
        out["t_interval_available"] = bool(t and t[0] is not None)
        if out["t_interval_available"]:
            second = P.verdict(h, tuple(t), values, n_maps, min_maps)
            out["t_ci95"], out["t_interval_satisfies_rule"], out["t_interval_excludes_direction"] = list(t), second["interval_satisfies_rule"], second["interval_excludes_direction"]
            if (out["verdict"] == "CONFIRMED" and not second["interval_satisfies_rule"]) or (out["verdict"] == "REFUTED" and not second["interval_excludes_direction"]):
                out["verdict_bootstrap_only"], out["verdict"] = out["verdict"], "INCONCLUSIVE"
    return out


def load_addendum(path: str) -> dict:
    """A frozen addendum: hypothesis keys come back as tuples."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    for h in record["hypotheses"]:
        for name in ("a", "b", "x", "lo", "hi", "target"):
            if name in h:
                h[name] = tuple(h[name])
    return record


def attach(results: dict, tracks: list) -> dict:
    """Attach the stored rows of other tracks on the same maps under observer names prefixed with the track name."""
    attached = {}
    for m, r in results.items():
        for track in tracks:
            if not list_results(f"{track}/{m}"):
                continue
            other = Results(f"{track}/{m}", table=r.table)
            for key, runs in other.groups.items():
                r.groups[(f"{track}:{key[0]}",) + tuple(key[1:])] = runs
            attached.setdefault(track, {})[m] = {"rows": len(other.runs), "code_identities": other.code_identities()}
    return attached


def continuation(results: dict, n_boot: int) -> dict:
    """The plan's continuation target: gain selector against the strongest adapted learned selector (chosen per map on VALIDATION) and against the rotation."""
    T = P.CONTINUATION
    choice, scores = {}, {}
    for m, r in results.items():
        val = r.validation_scores(P.MAIN)
        scores[m] = {f"{policy}__k{budget}": value for (policy, budget), value in sorted(val.items())}
        candidates = [(val[(k[1], k[2])], k) for k in T["candidates"] if k in r.groups and (k[1], k[2]) in val]
        if candidates and T["ours"] in r.groups:
            choice[m] = min(candidates)[1]
    out = {"id": T["id"], "text": T["text"], "required_relative_brier_reduction": P.TARGET, "validation_scores": scores,
           "strongest_learned_baseline": {m: k[1] for m, k in choice.items()},
           "selection_rule": "lowest raw validation Brier (current occupancy) among the adapted learned selectors, per map"}
    if not choice:
        return out
    sub = Pooled({m: results[m] for m in choice})
    blocks = {"strongest_learned": lambda m: choice[m], "round_robin": T["also_against"]}
    met = True
    for name, ref in blocks.items():
        brier = sub.compare(T["ours"], ref, "brier_now", n_boot)
        logloss = sub.compare(T["ours"], ref, "logloss_now", n_boot)
        ok = bool(brier["relative"] <= -P.TARGET and logloss["point"] <= 0.0)
        met = met and ok
        out[f"vs_{name}"] = {"relative_brier": brier["relative"], "relative_brier_ci95": brier["relative_ci95"], "logloss_difference": logloss["point"],
                             "logloss_ci95": logloss["ci95"], "maps_negative": brier["maps_negative"], "maps_positive": brier["maps_positive"],
                             "per_map": {m: {"relative_brier": v["relative"], "ci95": v["relative_ci95"]} for m, v in brier["per_map"].items()},
                             "target_met": ok, "target_excluded_by_interval": bool(brier["relative_ci95"][0] > -P.TARGET)}
    out["met"] = bool(met)
    out["maps"] = list(choice)
    return out


def control(n_boot: int) -> dict:
    """The positive control of the selection machinery (``P.CONTROL``), evaluated on the test split of each control map."""
    C = P.CONTROL
    out = {"id": C["id"], "text": C["text"], "track": C["track"], "bound": C["bound"], "maps_requested": list(C["maps"]), "maps": {}}
    freeze = json.loads(FREEZE.read_text(encoding="utf-8")) if FREEZE.exists() else None
    for m in C["maps"]:
        experiment = f"{C['track']}/{m}"
        if not list_results(experiment):
            continue
        r = Results(experiment)
        if not all(key in r.groups for key in (C["x"], C["lo"], C["hi"])):
            continue
        rec = r.recovered(C["x"], C["lo"], C["hi"], "brier_now", n_boot)
        versus = r.compare(C["x"], C["lo"], "brier_now", n_boot)
        scores = {key[1]: r.row(*key)["brier_now"] for key in sorted(r.groups) if key[0] == P.MAIN and key[3] == 1 and key[2] in (1, 5) and "+" not in key[1]}
        times = sorted(run.meta.get("evaluated_at", "") for run in r.runs)
        out["maps"][m] = {"recovered": rec["point"], "ci95": rec["ci95"], "passed": bool(rec["ci95"][0] is not None and rec["ci95"][0] > C["bound"]),
                          "relative_vs_rotation": versus["relative"], "relative_vs_rotation_ci95": versus["relative_ci95"], "brier_now": scores,
                          "test_matches": int(len(np.unique(r.table.ep_match[r.table.episodes_of("test")]))),
                          "code_identities": r.code_identities(), "first_row": times[0] if times else None,
                          "after_the_freeze": bool(freeze and times and times[0] >= freeze["frozen_at"])}
    out["complete"] = len(out["maps"]) == len(C["maps"])
    out["passed"] = bool(out["complete"] and all(v["passed"] for v in out["maps"].values()))
    return out


RUN_SCRIPTS = ("scripts/run_track.py", "scripts/confirm.py")      # the scripts that produce and analyse confirmatory rows


def integrity(results: dict, track: str, addendum: dict | None = None) -> dict:
    """Were the confirmatory rows written after the freeze (of the protocol, or of the addendum), by recorded code?"""
    out = {"freeze_file": str(FREEZE.name), "frozen": FREEZE.exists()}
    if not FREEZE.exists():
        out["ok"] = False
        return out
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    allowed = {freeze["code_identity"]: "frozen"} | {a["code_identity"]: f"amendment {i + 1}" for i, a in enumerate(freeze.get("amendments", []))}
    since = freeze["frozen_at"]
    if addendum is not None:
        allowed[addendum["code_identity"]] = allowed.get(addendum["code_identity"], "addendum")
        since = addendum["frozen_at"]
        out["addendum_frozen_at"], out["addendum_code_identity"] = addendum["frozen_at"], addendum["code_identity"]
    now = source_hashes()
    changed = sorted(name for name in set(now) | set(freeze["source_hashes"]) if now.get(name) != freeze["source_hashes"].get(name))
    out.update({"frozen_at": freeze["frozen_at"], "frozen_code_identity": freeze["code_identity"],
                "amendments": [{k: v for k, v in a.items() if k != "source_hashes"} for a in freeze.get("amendments", [])],
                "current_code_identity": identity_of(now),
                # three groups: files that can change a stored number, the two scripts that produce and analyse the rows, everything else
                "package_files_changed_since_freeze": [n for n in changed if n.startswith("cs2ab/") and identity_of({n: "x"}) != identity_of({})],
                "run_scripts_changed_since_freeze": [n for n in changed if n in RUN_SCRIPTS],
                "other_files_changed_or_added_since_freeze": [n for n in changed if n not in RUN_SCRIPTS and not (n.startswith("cs2ab/") and identity_of({n: "x"}) != identity_of({}))]})
    per_map, ok = {}, True
    for m, r in results.items():
        times = sorted(run.meta.get("evaluated_at", "") for run in r.runs)
        identities = r.code_identities()
        row = {"rows": len(r.runs), "first_row": times[0] if times else None, "last_row": times[-1] if times else None,
               "code_identities": {f"{k} ({allowed.get(k, 'NOT IN THE FREEZE RECORD')})": v for k, v in identities.items()}}
        row["ok"] = bool(times and times[0] >= since and all(k in allowed for k in identities))
        ok = ok and row["ok"]
        per_map[m] = row
    out["per_map"], out["ok"] = per_map, bool(ok)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", default="priv_full")
    parser.add_argument("--maps", nargs="*", default=None)
    parser.add_argument("--addendum", default="", help="frozen addendum (json) whose hypotheses, maps and rule replace the protocol's")
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--no-development", action="store_true", help="skip the development-map column")
    parser.add_argument("--selftest", action="store_true", help="run the same analysis on the development map alone, to exercise the script "
                                                                "(written to confirm_selftest_<track>.json; never a confirmatory result)")
    args = parser.parse_args()

    addendum = load_addendum(args.addendum) if args.addendum else None
    protocol_maps = list(addendum["maps"]) if addendum else list(P.CONFIRMATORY_MAPS)
    all_hypotheses = addendum["hypotheses"] if addendum else P.HYPOTHESES
    min_maps = int(addendum["min_maps"]) if addendum else P.MIN_MAPS
    also_t = bool(addendum and addendum.get("rule") == "bootstrap_and_t")
    references = list(addendum.get("reference_tracks", [])) if addendum else []
    if args.maps is None:
        args.maps = protocol_maps
    if args.selftest:
        args.maps, args.no_development = [P.DEVELOPMENT_MAP], True
    unknown = [m for m in args.maps if m not in protocol_maps and not args.selftest]
    if unknown:
        raise SystemExit(f"not confirmatory maps: {unknown}")
    results = {m: Results(f"{args.track}/{m}") for m in args.maps if list_results(f"{args.track}/{m}")}
    missing = [m for m in args.maps if m not in results]
    attached = attach(results, references)
    pooled = Pooled(results)
    development = None
    if not args.no_development and list_results(f"{args.track}/{P.DEVELOPMENT_MAP}"):
        development = {P.DEVELOPMENT_MAP: Results(f"{args.track}/{P.DEVELOPMENT_MAP}")}
        attach(development, references)
        development = Pooled(development)

    out = {"track": args.track, "addendum": args.addendum or None, "rule": "bootstrap_and_t" if also_t else "bootstrap", "reference_tracks": attached,
           "maps_requested": args.maps, "maps_with_results": list(results), "maps_missing": missing,
           "complete": not missing, "primary_metric": P.PRIMARY_METRIC, "min_maps": min_maps, "target": P.TARGET, "bootstrap_replicates": args.boot,
           "test_matches": {m: int(len(np.unique(r.table.ep_match[r.table.episodes_of('test')]))) for m, r in results.items()},
           "test_episodes": {m: int(len(r.table.episodes_of('test'))) for m, r in results.items()},
           "integrity": integrity(results, args.track, addendum)}
    hypotheses = []
    for h in all_hypotheses:
        entry = {k: (list(v) if isinstance(v, tuple) else v) for k, v in h.items()}
        entry["statistic"] = STATISTIC[h["kind"]]
        entry["comparison"] = P.describe(h)
        stat = evaluate(h, pooled, P.PRIMARY_METRIC, args.boot) if results else None
        if stat is None:
            entry["verdict"] = "NO DATA"
        else:
            entry.update(stat)
            entry.update(judge(h, stat, len(protocol_maps), min_maps, also_t))
            entry["secondary"] = {}
            for metric in P.SECONDARY_METRICS:
                other = evaluate(h, pooled, metric, args.boot, light=True)
                if other is not None:
                    entry["secondary"][metric] = {"point": other["point"], "ci95": other["ci95"], "per_map": {m: v["point"] for m, v in other["per_map"].items()}}
        if development is not None:
            dev = evaluate(h, development, P.PRIMARY_METRIC, args.boot)
            if dev is not None:
                entry["development"] = {"map": P.DEVELOPMENT_MAP, "point": dev["point"], "ci95": dev["ci95"]}
        hypotheses.append(entry)
    out["hypotheses"] = hypotheses
    out["continuation"] = continuation(results, args.boot) if results else None
    if addendum is None:
        out["control"] = control(args.boot)
    if development is not None:
        out["continuation_development"] = continuation(development.results, args.boot)

    table = {"pooled": [], "per_map": {m: [] for m in results}}
    for key in TABLE:
        row = pooled.row(key) if results else None
        if row is not None:
            table["pooled"].append({"key": list(key), **{metric: row[metric] for metric in METRICS}, "paid_per_step": row["paid_per_step"],
                                    "valid_per_step": row["valid_per_step"], "maps": row["maps"],
                                    **{name: row[name] for name in row if name.endswith("_brier") and name.split("_brier")[0] in ("visible_now", "hidden_0_2s", "hidden_2_8s", "hidden_8s_plus", "never_seen", "empty")}})
        for m, r in results.items():
            if key in r.groups:
                one = r.row(*key)
                table["per_map"][m].append({"key": list(key), **{metric: one[metric] for metric in METRICS}, "paid_per_step": one["paid_per_step"], "valid_per_step": one["valid_per_step"]})
    out["table"] = table
    out["decomposition"] = {name: pooled.decompose(a, b, args.boot) for name, (a, b) in PAIRS.items()} if results else {}
    out["decomposition"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_map"} for k, v in out["decomposition"].items() if v}
    out["descriptive"] = descriptive(pooled, args.boot) if results else {}

    ensure(RESULTS)
    out["selftest"] = bool(args.selftest)
    path = RESULTS / (f"confirm_selftest_{args.track}.json" if args.selftest else f"confirmatory_{args.track}.json")
    if references:
        # the ladder against the reference tracks: the same observer and schedule fed frames (this track) or label tokens (reference)
        ladder = {}
        for track in references:
            for policy, budget, every in SETTINGS:
                mine, other = (P.MAIN, policy, budget, every), (f"{track}:{P.MAIN}", policy, budget, every)
                c = brief(pooled.compare(mine, other, "brier_now", args.boot, n_boot_map=200))
                if c is not None:
                    gap = pooled.recovered(mine, P.PRIOR, other, "brier_now", args.boot)
                    c["share_of_reference_improvement_over_prior"] = {"point": gap["point"], "ci95": gap["ci95"]} if gap else None
                    ladder[f"{track}__{policy}_k{budget}e{every}"] = c
        out["descriptive"]["against_reference_tracks"] = ladder
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    print(f"== confirmatory analysis, track {args.track}: {len(results)}/{len(args.maps)} maps, {sum(out['test_matches'].values())} test matches"
          + (f" | MISSING {missing}" if missing else ""))
    ok = out["integrity"]
    print(f"integrity: frozen {ok.get('frozen')} at {ok.get('frozen_at')} code {ok.get('frozen_code_identity')} | all rows after the freeze by frozen code: {ok.get('ok')}")
    for group in ("package_files_changed_since_freeze", "run_scripts_changed_since_freeze"):
        if ok.get(group):
            print(f"  {group.replace('_', ' ')}: {ok[group]}")

    def show(value, kind):
        if value is None:
            return "   never"
        return f"{value:8.3f}" if kind in ("recovered", "matched") else f"{100 * value:+7.2f}%"

    for entry in hypotheses:
        if "point" not in entry:
            print(f"{entry['id']:6s} NO DATA       {entry['text']}")
            continue
        kind = entry["kind"]
        lo, hi = entry["ci95"]
        dev = f" | dev {show(entry['development']['point'], kind).strip()}" if "development" in entry else ""
        print(f"{entry['id']:6s} {entry['verdict']:12s} {show(entry['point'], kind)} [{show(lo, kind).strip()}, {show(hi, kind).strip()}] "
              f"maps {entry['maps_agreeing']}/{entry['maps']} p {entry['sign_test_p_one_sided']:.3f}{dev} | {entry['text']}")
    c = out["continuation"]
    if c and "met" in c:
        for name in ("strongest_learned", "round_robin"):
            b = c[f"vs_{name}"]
            print(f"T      vs {name:18s} Brier {100 * b['relative_brier']:+.2f}% [{100 * b['relative_brier_ci95'][0]:+.2f}, {100 * b['relative_brier_ci95'][1]:+.2f}] "
                  f"log loss {b['logloss_difference']:+.5f} | target met {b['target_met']} | excluded by the interval {b['target_excluded_by_interval']}")
        print(f"T      continuation target met: {c['met']} (strongest learned baseline per map: {c['strongest_learned_baseline']})")
    for m, v in (out.get("control") or {}).get("maps", {}).items():
        print(f"P1     control on {m}: recovered {v['recovered']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] passed {v['passed']} | after the freeze {v['after_the_freeze']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
