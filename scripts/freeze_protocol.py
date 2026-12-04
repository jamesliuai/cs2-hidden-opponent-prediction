"""Freeze the confirmatory protocol: record the time and the hash of every source file before any confirmatory run.

python scripts/freeze_protocol.py                               # first freeze (refuses to overwrite an existing one)
python scripts/freeze_protocol.py --amend "reason for the change"

The freeze file (``configs/protocol_freeze.json``) holds the time of the freeze, the identity of the package sources
(the same identity that every registry row and ledger line carries), the SHA-256 of every source file, the protocol
itself (hypotheses, maps, commands, decision rule constants) and a statement of what had been computed on the
confirmatory maps before the freeze. A later change to a hashed file is recorded as an amendment with its reason;
``scripts/confirm.py`` lists the code identities of all confirmatory rows against this record.
"""

from __future__ import annotations

import argparse
import json
import time

from cs2ab import protocol as P
from cs2ab.evaluation.registry import identity_of, list_results, log_event, source_hashes
from cs2ab.paths import CONFIGS, REPORTS, ensure

FREEZE = CONFIGS / "protocol_freeze.json"
KNOWN_BEFORE = (
    "Label-table statistics that involve no model, policy or prediction had been computed on every map before the freeze: "
    "the derived-table audit (scripts/audit_derived.py) and the sighting statistics (scripts/headroom.py: how often and how long "
    "opponents are in view, and what a fixed rotation over cameras catches). No observer, selector, baseline, calibration or "
    "diagnostic of the study's task had been trained or evaluated on any split of a confirmatory map (the one exception, a perception "
    "adapter, is described below).",
    "One more label-table statistic was computed on every map before the freeze, because a rule that all deployable policies follow "
    "depends on it: whether a camera that has stopped delivering frames ever delivers one again within the same round. It never does "
    "(tests/test_data_integrity.py), so skipping a camera known to be dead discards nothing.",
    "One model had touched a confirmatory map: the perception adapter of the visual track for de_mirage (a frozen image encoder with a "
    "small read-out head, trained on the labels of that map's training matches with settings fixed on de_dust2) was trained before the "
    "freeze, its detection metrics on de_mirage's validation matches were printed to a log, and it was applied to every frame of that "
    "map to store its read-outs, which uses no label. It plays no part in the privileged-token track this protocol tests, no read-out on "
    "a test-split frame of de_mirage had been compared with a label, and the visual track's own hypotheses are frozen separately before "
    "any occupancy model is evaluated on that map.",
    "All development (design choices, diagnostics, smoke runs, post-hoc additions) used de_dust2, including its test split; "
    "numbers from that map are development results.",
    "Before the freeze the hypothesis list was reviewed for fairness by a reviewer who had not written it. Statements that followed from "
    "another statement were removed, comparisons against a handicapped reference and statistics that divide by a small difference were "
    "replaced, one evidence-removal condition was redesigned, the classical baselines got a wider search tuned on the reported score, and "
    "the selector's network was replaced by one that treats the five anonymous cameras alike after a positive control had shown the first "
    "design to learn slowly. Statements were added for the memory gain without its hand-written start (C2b-3, C2b-4), for the headroom "
    "between observers fine-tuned for one setting each (C4-1b) and for old evidence in a shuffled order (C7-5a, C7-5b). The directions of "
    "the selection hypotheses (C5) were set from the development map after these changes. All of it is listed in "
    "reports/review/FAIRNESS_REVIEW.md and in the experiment ledger (reports/ledger_notes.md).",
    "Every command of this protocol, the control command and the pipeline of the visual track were rehearsed on de_dust2 before the freeze "
    "with a short training budget and scored on the validation split only, to find defects in the code before it was fixed. The rehearsal "
    "registries are not results and enter no table. After the rehearsal of the visual track the search ranges of the classical trackers "
    "for probabilistic read-outs were extended twice, because picks lay on the lower edge of a range, and the sighting threshold is "
    "searched a second time at the chosen parameters. The candidates searched on the privileged tokens of this protocol did not change.",
)


RULES = {
    "less": "the pooled 95 % interval of (a - b) / b lies below 0",
    "greater": "the pooled 95 % interval of (a - b) / b lies above 0",
    "above": "the pooled 95 % interval of (a - b) / b lies above {bound:+.0%}",
    "within": "the pooled 95 % interval of (a - b) / b lies inside ±{bound:.0%}",
    "recovered": "the pooled 95 % interval of (lo - x) / (lo - hi) lies above {bound:g}",
    "matched": "the pooled 95 % interval of the matched rate lies at or below {bound:g} frames per second",
    "strata_less": "the pooled 95 % interval of the weighted sum of strata contributions, relative to b's score, lies below 0",
    "strata_greater": "the pooled 95 % interval of the weighted sum of strata contributions, relative to b's score, lies above 0",
}


def coverage_sentence(record: dict) -> str:
    rows = (record.get("interval_coverage_simulation") or {}).get("rows") or []
    if not rows:
        return ""
    parts = []
    for matches in sorted({r["matches"] for r in rows}):
        cover = [r["coverage"] for r in rows if r["matches"] == matches]
        parts.append(f"{100 * min(cover):.0f} to {100 * max(cover):.0f} % of trials with {matches} matches")
    return (" In a simulation with the structure of this study (`reports/results/interval_coverage_simulation.json`) the nominal 95 % interval "
            "covered a true zero difference in " + " and in ".join(parts) + ", depending on how the variance splits between matches and rounds.")


def render(record: dict) -> str:
    """The protocol as a document, written from the frozen record so the two cannot disagree."""
    lines = ["# Confirmatory protocol", "",
             f"Frozen at **{record['frozen_at']}**, code identity `{record['code_identity']}` "
             f"({len(record['source_hashes'])} source files hashed in `configs/protocol_freeze.json`).", "",
             "This document is generated from `cs2ab/protocol.py` by `scripts/freeze_protocol.py`. It was written before any occupancy model, "
             "policy, baseline or diagnostic was run on a confirmatory map; what had been computed on those maps is listed below.", "",
             "## Design", "",
             f"* **Development map:** `{record['development_map']}`. Every design decision, diagnostic and post-hoc addition was made on this map, "
             "and its test split was scored during development. Its numbers are development results.",
             f"* **Confirmatory maps ({len(record['confirmatory_maps'])}):** " + ", ".join(f"`{m}`" for m in record["confirmatory_maps"]) + ". "
             "One run per map with the command below, whole-match splits, regions fitted on that map's training matches.",
             f"* **Visual track:** confirmed on `{record['visual_confirmatory_map']}`, the only confirmatory map with extracted video frames; "
             "its hypotheses are fixed in a separate addendum (`scripts/freeze_addendum.py`), frozen after the visual track has been developed on the "
             "development map and before any visual model is evaluated on that map.",
             f"* **Main observer:** `{record['main_observer']}`. **Primary metric:** `{record['primary_metric']}` (Brier score of current occupancy, per region and tick). "
             f"Secondary metrics, reported for every hypothesis without a verdict: {', '.join('`' + m + '`' for m in record['secondary_metrics'])}.", "",
             "## What was known before the freeze", ""]
    lines += [f"* {text}" for text in record["known_before_the_freeze"]]
    lines += ["", "## The run each confirmatory map gets", ""] + [f"```\n{c}\n```" for c in record["commands"]]
    lines += ["", "Privileged-token track, seed 0. The stages tune the classical trackers on validation, train the main observer and the "
              "listed ablations (two of them copies of the main observer fine-tuned for a single setting), train the selectors at one frame per "
              "step (the gain selector, its first network design `gain_h8_mlp` as a descriptive row, and the two adapted selectors), store raw "
              "validation scores of every deployable policy, and run the evidence-removal conditions on fixed traces.", "",
              "## Decision rule", "",
              "Primary: the 95 % interval of the statistic pooled over the confirmatory maps, from a hierarchical bootstrap that resamples the test "
              "matches of all maps together and rounds within a match (2,000 replicates). Secondary, reported next to it: the number of maps on which "
              "the point estimate has the stated direction, with the exact one-sided sign-test probability.", "",
              f"* **CONFIRMED**: the pooled interval satisfies the rule and at least {record['min_maps']} of {len(record['confirmatory_maps'])} maps agree in direction.",
              "* **REFUTED**: the pooled interval lies entirely on the other side of the bound (for an equivalence statement: entirely outside the margin).",
              "* **INCONCLUSIVE**: anything else.", "",
              "No hypothesis is added, dropped or re-specified after the freeze. Analyses added later are labelled exploratory.", "",
              "## How the intervals are to be read", "",
              f"* **No adjustment for multiplicity.** Each of the {len(record['hypotheses'])} hypotheses gets its own 95 % interval. The hypotheses are grouped by "
              "claim and the report reads a group as a pattern; a conclusion that rests on one interval that barely clears its bound is said to do so.",
              "* **One training run per map.** The bootstrap resamples test matches and rounds and holds the trained models fixed. Every confirmatory map "
              "gets one training run (seed 0), so the intervals describe sampling variation of the test data given these models and not variation over "
              "training seeds. Seed sensitivity, where measured, is measured on the development map, reported separately, and enters no verdict.",
              "* **Per-map intervals are descriptive.** With five or six test matches per map a percentile bootstrap is too narrow; the verdicts use the "
              "pooled interval and the count of agreeing maps." + coverage_sentence(record), "",
              "## Hypotheses", "",
              "Configurations are written observer/policy/frames per step/decision interval. The hypotheses of the group *Manipulation checks* "
              "state outcomes that follow from how a condition is built; they show that a manipulation took effect and are not counted as findings.", "",
              "| ID | Group | Statement | Compared | Rule for CONFIRMED |", "|---|---|---|---|---|"]
    for h in record["hypotheses"]:
        if h["kind"] in ("less", "greater", "above", "within", "strata_less", "strata_greater"):
            compared = f"a = `{'/'.join(map(str, h['a']))}`<br>b = `{'/'.join(map(str, h['b']))}`"
            if h["kind"].startswith("strata"):
                compared += "<br>weights " + ", ".join(f"{k} {v:+g}" for k, v in h["weights"].items())
        elif h["kind"] == "recovered":
            compared = f"x = `{'/'.join(map(str, h['x']))}`<br>lo = `{'/'.join(map(str, h['lo']))}`<br>hi = `{'/'.join(map(str, h['hi']))}`"
        else:
            compared = f"target = `{'/'.join(map(str, h['target']))}`<br>family = main observer, rotation at 0.125 to 4 frames/s, 8 frames/s, all five"
        lines.append(f"| {h['id']} | {h['group']} | {h['text']} | {compared} | {RULES[h['kind']].format(bound=h.get('bound', 0.0))} |")
    c = record["continuation"]
    lines += ["", "## The plan's continuation target", "",
              f"{c['text']} The strongest adapted learned selector is chosen per map by raw validation Brier among "
              + ", ".join(f"`{k[1]}`" for k in c["candidates"]) + f". The target is **met** when the pooled relative Brier difference is at most "
              f"{-record['target']:+.0%} against that selector and against the rotation, with a pooled log-loss difference that is not positive. "
              "It is reported as **excluded** when the pooled interval lies entirely above the target.", "",
              "Given hypothesis C4-1 the target cannot be met by any selector that feeds this observer one frame per step; it is the plan's own "
              "criterion and is reported as such, not counted as a finding. At two frames per step the selectors are trained and compared on the "
              "development map only.", ""]
    control = record.get("control")
    if control:
        lines += ["## Positive control of the selection machinery", "",
                  f"`{control['id']}`: {control['text']} Control track `{control['track']}`: one feed at a time reports every living opponent and the "
                  "reporting feed changes every few seconds, so which camera is asked matters a great deal. The control is not a statement about the "
                  "game. If the gain selector failed it, its results on the real task would say nothing about selection. Maps: "
                  + ", ".join(f"`{m}`" for m in control["maps"]) + ", each with its own control observer, run after the freeze and scored on the "
                  "test split:", "", f"```\n{control['command']}\n```", "",
                  "Before the freeze the control had been run on the development map with a short training budget and scored on the validation split only. "
                  "In the first such run the gain selector of that time, trained for one round, was worse than the rotation. Trained for three rounds it "
                  "recovered about 64 % of the gap; the redesigned selector that is tested here about 70 %; a hand-written rule that follows the last "
                  "sighting about 75 %. The threshold of one half was chosen with these numbers known (reports/review/diagnostics/). In a last "
                  "rehearsal of the control command itself (short budget, one training round, validation split) the selector tested here recovered "
                  "55 % of the gap and the rule that follows the last sighting 71 %.", ""]
    if record.get("amendments"):
        lines += ["## Amendments after the freeze", ""]
        for a in record["amendments"]:
            lines.append(f"* **{a['time']}**, code identity `{a['code_identity']}`: {a['reason']} Files: {', '.join('`' + f + '`' for f in a['files'])}.")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amend", default="", help="record a change to hashed files made after the freeze, with its reason")
    args = parser.parse_args()
    hashes = source_hashes()
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    if FREEZE.exists():
        record = json.loads(FREEZE.read_text(encoding="utf-8"))
        if not args.amend:
            raise SystemExit(f"already frozen at {record['frozen_at']} (use --amend \"reason\" to record a later change)")
        latest = record["amendments"][-1]["source_hashes"] if record["amendments"] else record["source_hashes"]
        changed = sorted(name for name in set(hashes) | set(latest) if hashes.get(name) != latest.get(name))
        if not changed:
            raise SystemExit("no hashed file changed since the last record")
        record["amendments"].append({"time": now, "reason": args.amend, "files": changed, "code_identity": identity_of(hashes), "source_hashes": hashes})
        FREEZE.write_text(json.dumps(record, indent=1), encoding="utf-8")
        (REPORTS / "PROTOCOL.md").write_text(render(record), encoding="utf-8")
        log_event("protocol_amendment", reason=args.amend, files=changed, code_identity=identity_of(hashes))
        print(f"amendment recorded at {now}: {changed} -> identity {identity_of(hashes)}")
        return
    touched = {m: len(list_results(f"priv_full/{m}")) for m in P.CONFIRMATORY_MAPS}
    touched.update({f"{P.CONTROL['track']}/{m}": len(list_results(f"{P.CONTROL['track']}/{m}")) for m in P.CONTROL["maps"]})
    if any(touched.values()):
        raise SystemExit(f"confirmatory maps or the control already have stored results, refusing to freeze: {touched}")
    record = {
        "frozen_at": now, "code_identity": identity_of(hashes), "source_hashes": hashes, "amendments": [],
        "development_map": P.DEVELOPMENT_MAP, "confirmatory_maps": list(P.CONFIRMATORY_MAPS), "visual_confirmatory_map": P.VISUAL_CONFIRMATORY_MAP,
        "main_observer": P.MAIN, "primary_metric": P.PRIMARY_METRIC, "secondary_metrics": list(P.SECONDARY_METRICS), "target": P.TARGET, "min_maps": P.MIN_MAPS,
        "commands": list(P.CONFIRMATORY_COMMANDS), "rate_family": [list(k) for k in P.RATE_FAMILY],
        "hypotheses": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in h.items()} for h in P.HYPOTHESES],
        "continuation": {k: (list(v) if isinstance(v, tuple) else v) for k, v in P.CONTINUATION.items()},
        "control": {k: (list(v) if isinstance(v, tuple) else v) for k, v in P.CONTROL.items()},
        "known_before_the_freeze": list(KNOWN_BEFORE),
        "stored_results_on_confirmatory_maps_at_freeze": touched,
    }
    simulation = REPORTS / "results" / "interval_coverage_simulation.json"
    if simulation.exists():
        record["interval_coverage_simulation"] = json.loads(simulation.read_text(encoding="utf-8"))
    ensure(CONFIGS)
    FREEZE.write_text(json.dumps(record, indent=1), encoding="utf-8")
    (REPORTS / "PROTOCOL.md").write_text(render(record), encoding="utf-8")
    log_event("protocol_freeze", code_identity=record["code_identity"], hypotheses=len(P.HYPOTHESES))
    print(f"frozen at {now}: code identity {record['code_identity']}, {len(hashes)} source files, {len(P.HYPOTHESES)} hypotheses")


if __name__ == "__main__":
    main()
