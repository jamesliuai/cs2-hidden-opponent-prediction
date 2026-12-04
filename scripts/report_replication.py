"""Report: the registered statements recomputed with further training runs on every confirmatory map.

Everything is read from ``reports/results/exploratory_seed_replication.json`` (``scripts/exploratory_seed_replication.py``).
Without that file the section and every sentence that refers to it are left out. The replication is exploratory: it was
decided after the registered results had been read, and nothing written here changes a registered verdict. Every
statement about a direction, about agreement between runs or about what is repeated is read from the stored numbers.
"""

from __future__ import annotations

import report_charts as C
import report_doc as D
from report_sections import PERCENT, ci_num, ci_pct, pct, plural

FILE = "exploratory_seed_replication.json"
TITLE = "Two more training runs on every map"
WORD = {"CONFIRMED": "confirmed", "INCONCLUSIVE": "inconclusive", "REFUTED": "refuted", "PENDING": "pending", "NO DATA": "no data"}
COUNT = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
CHECKS = "Manipulation checks"
CONTRASTS = (("rule_vs_rotation", "Hand-written rule against the rotation"), ("gain_vs_rule", "Gain selector against the hand-written rule"),
             ("gain_vs_rotation", "Gain selector against the rotation (the comparison of `C5-1`)"), ("rule_vs_scheduler_port", "Hand-written rule against the scheduler port"))
SCORES = (("logloss_now", "log loss"), ("brier_fut", "Brier score one second ahead"), ("logloss_fut", "log loss one second ahead"))
POLICIES = (("gain_h8", "Gain selector"), ("gain_h8_mlp", "Gain selector, first scorer design"), ("mvselect_stale", "MVSelect port"),
            ("sharma_reacquire", "Scheduler port (Sharma et al.)"), ("last_frame_salience", "Follow the last sighting (hand-written)"),
            ("random_alive", "Random living teammate"), ("round_robin", "Rotation over all five slots, dead ones included"),
            ("fixed_switch_on_death", "One feed, next teammate when its player dies"), ("fixed_camera", "One fixed feed"),
            ("visibility_oracle", "Visibility oracle (hindsight)"), ("clairvoyant_1step", "Clairvoyant one-step query (hindsight)"))
DEPLOYABLE = tuple(name for name, _ in POLICIES[:9])


def load(data):
    """The stored replication, or ``None`` when it is absent, incomplete or a self-test of its script."""
    rep = data.result(FILE) if data is not None else None
    if not rep or rep.get("selftest") or not (rep.get("checks") or {}).get("complete") or len(rep.get("seeds") or []) < 2:
        return None
    whole = bool(rep.get("hypotheses")) and all(all(e["per_seed"].get(s) for s in rep["seeds"]) and e.get("three_seeds") for e in rep["hypotheses"])
    rule = all((((rep.get("contrasts") or {}).get(name) or {}).get("brier_now") or {}).get("three_seeds") for name in ("rule_vs_rotation", "gain_vs_rule"))
    return rep if whole and rule else None                   # the analysis script refuses to write a file that lacks one of these blocks


def runs(rep: dict) -> tuple:
    """(registered seed, further seeds)."""
    return rep["seeds"][0], list(rep["seeds"][1:])


def count(n: int) -> str:
    return COUNT.get(n, str(n))


def both(items: list) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def side(ci) -> str | None:
    """Where an interval lies relative to zero."""
    if not ci or ci[0] is None or ci[1] is None:
        return None
    return "below" if ci[1] < 0 else "above" if ci[0] > 0 else "across"


def stat(kind: str, block: dict | None, interval: bool = True) -> str:
    """A statistic in the unit of its hypothesis, with or without its interval."""
    if not block or block.get("point") is None:
        return "not reached" if kind == "matched" else "n/a"
    if kind == "matched":                                    # a rate that was already enough at the lowest rate tested is an upper bound
        return (("≤ " if block.get("censored_at_lowest_cost") else "") + f"{block['point']:.2f} frames/s"
                + (" " + ci_num(block.get("ci95")).replace("n/a]", "not reached]") if interval else ""))
    return pct(block["point"]) + (" " + ci_pct(block.get("ci95")) if interval else "")


def rel(block: dict, interval: bool = True) -> str:
    return pct(block["relative"]) + (" " + ci_pct(block["relative_ci95"]) if interval else "")


def size(block: dict) -> str:
    """Magnitude of a relative difference whose interval lies on one side of zero, the interval turned to match."""
    lo, hi = sorted(abs(v) for v in block["relative_ci95"])
    return f"{pct(abs(block['relative']), 2, False)} {ci_pct([lo, hi], 2, False)}"


def tally(rep: dict) -> dict:
    """The statements every run decided, split by whether each further run alone gave the registered verdict."""
    judged = [e for e in rep["hypotheses"] if e.get("reference_verdict") and all(e["per_seed"].get(s) for s in rep["seeds"])]
    return {"judged": judged, "repeated": [e for e in judged if e["replicated"]], "open": [e for e in judged if not e["replicated"]]}


def exception_long(entry: dict, rep: dict) -> str:
    """A statement that a further seed did not decide as the registered one did, with the numbers of every seed."""
    first, new = runs(rep)
    kind = entry["kind"]
    parts = [f"seed {first} (registered) {stat(kind, entry['per_seed'][first])}, {WORD[entry['reference_verdict']]}"]
    for seed in new:
        block = entry["per_seed"][seed]
        parts.append(f"seed {seed} {stat(kind, block)}, {block['maps_agreeing']} of {block['maps']} maps, {WORD[block['verdict']]}")
    return f"`{entry['id']}` ({entry['label']}): " + "; ".join(parts)


def exception_short(entry: dict, rep: dict) -> str:
    """The same in one clause: the seeds that decided otherwise, each with its numbers."""
    _, new = runs(rep)
    parts = []
    for seed in new:
        block = entry["per_seed"][seed]
        if block["verdict"] != entry["reference_verdict"]:
            parts.append(f"{WORD[block['verdict']]} with seed {seed} ({stat(entry['kind'], block)}, {block['maps_agreeing']} of {block['maps']} maps)")
    return f"`{entry['id']}` ({entry['label'][0].lower() + entry['label'][1:]}) was {both(parts)}"


def headline(rep: dict, long: bool = True) -> str:
    """What the further seeds, each analysed alone by the registered rule, did to the registered verdicts."""
    _, new = runs(rep)
    t = tally(rep)
    n, k = len(t["judged"]), len(t["repeated"])
    if n and k == n:
        lead = "The new seed" if len(new) == 1 else f"Each of the {count(len(new))} new seeds"
        return f"{lead}, analysed alone by the registered rule, gave the registered verdict for all {n} statements."
    who = "the new seed" if len(new) == 1 else f"{'both' if len(new) == 2 else 'all'} new seeds"
    listed = "; ".join((exception_long if long else exception_short)(e, rep) for e in t["open"])
    return (f"Analysed alone by the registered rule, {who} gave the registered verdict for {k} of the {n} statements. "
            f"The {'other' if n - k == 1 else 'others'}: {listed}.")


def spread_facts(rep: dict) -> dict:
    """Standard deviation between the runs' pooled estimates, over the statements measured as relative differences."""
    rows = [e for e in tally(rep)["judged"] if e["kind"] in PERCENT and e.get("seed_sd") is not None]
    ordered = sorted(rows, key=lambda e: e["seed_sd"])
    if not ordered:
        return {}
    middle = ordered[len(ordered) // 2]["seed_sd"] if len(ordered) % 2 else 0.5 * (ordered[len(ordered) // 2 - 1]["seed_sd"] + ordered[len(ordered) // 2]["seed_sd"])
    return {"rows": rows, "median": middle, "largest": ordered[::-1][:2], "flips": [e for e in rows if e.get("seeds_agree_in_sign") is False]}


def spread_sentence(rep: dict) -> str:
    facts = spread_facts(rep)
    if not facts:
        return ""
    top = facts["largest"]
    most = both([f"`{e['id']}` ({100 * e['seed_sd']:.2f})" for e in top])
    return (f"Between the {count(len(rep['seeds']))} seeds, the pooled estimates of the {len(facts['rows'])} statements that are relative differences vary with a standard "
            f"deviation of {100 * facts['median']:.2f} percentage points in the median; the seed matters most for {most}.")


def summary_item(rep: dict) -> str:
    """The item of the report's summary."""
    _, new = runs(rep)
    t = tally(rep)
    n, k = len(t["judged"]), len(t["repeated"])
    times = {1: "once", 2: "twice"}.get(len(new), f"{count(len(new))} times")
    title = (f"**The verdicts repeat in {count(len(new))} more training runs per map.**" if n and k == n else
             f"**{count(len(new)).capitalize()} more training runs per map: {k} of {n} verdicts repeat.**")
    return (f"{title} The registered analysis rests on one training run per map. Afterwards every held-out map was trained {times} more with other random seeds, an "
            f"exploratory addition whose analysis was written down before those runs started. {headline(rep, long=False)} {spread_sentence(rep)}").strip()


# ----------------------------------------------------------------------------------------------------------------------
# the hand-written rule
# ----------------------------------------------------------------------------------------------------------------------
def contrast(rep: dict | None, name: str, metric: str = "brier_now") -> dict | None:
    return (((rep or {}).get("contrasts") or {}).get(name) or {}).get(metric)


def repeats(entry: dict | None, rep: dict, wanted: str) -> bool:
    """The reading fixed before the runs: the interval of every run, the trained models held fixed, lies on the stated side of zero."""
    if not entry:
        return False
    return all(side(entry["per_seed"][seed]["relative_ci95"]) == wanted for seed in rep["seeds"])


def rule_state(rep: dict | None) -> str:
    """``"repeated"``: the rule beat the rotation in every run; ``"registered_only"``: in the registered run and not in every further one; else empty."""
    entry = contrast(rep, "rule_vs_rotation")
    if not entry:
        return ""
    first, _ = runs(rep)
    if side(entry["per_seed"][first]["relative_ci95"]) != "below":
        return ""
    return "repeated" if repeats(entry, rep, "below") else "registered_only"


def lead_state(rep: dict | None) -> str:
    """The same for the rule's lead over the learned selector (gain selector minus rule above zero)."""
    entry = contrast(rep, "gain_vs_rule")
    if not entry:
        return ""
    first, _ = runs(rep)
    if side(entry["per_seed"][first]["relative_ci95"]) != "above":
        return ""
    return "repeated" if repeats(entry, rep, "above") else "registered_only"


def only_rule_below(rep: dict) -> bool:
    """Is the rule, in every run, the only deployable one-frame policy whose interval against the rotation lies below zero?"""
    sel = rep.get("selectors_vs_rotation_k1") or {}
    if not sel.get("last_frame_salience"):
        return False
    for seed in rep["seeds"]:
        below = [name for name in DEPLOYABLE if name in sel and side(sel[name]["brier_now"]["per_seed"][seed]["relative_ci95"]) == "below"]
        if below != ["last_frame_salience"]:
            return False
    return True


def together(entry: dict) -> str:
    t = entry.get("three_seeds")
    return f"{rel(t)}" if t else ""


def rule_summary(rep: dict) -> str:
    """The sentences of the summary on the hand-written rule, with every training seed; empty where the registered run shows no advantage of the rule."""
    first, new = runs(rep)
    rot, lead = contrast(rep, "rule_vs_rotation"), contrast(rep, "gain_vs_rule")
    state = rule_state(rep)
    if not state:
        return ""
    reg = rot["per_seed"][first]
    times = {1: "once", 2: "twice"}.get(len(new), f"{count(len(new))} times")
    again = f"when every map was trained {times} more with other seeds"
    everything = "both seeds together" if len(new) == 1 else f"all {count(len(rep['seeds']))} seeds together"
    if state == "repeated":
        opening = ("One deployable policy did beat taking turns: a hand-written rule called *follow the last sighting*,"
                   if only_rule_below(rep) else "A hand-written rule called *follow the last sighting* did beat taking turns,")
        text = (f" {opening} by {size(reg)} (descriptive; no registered statement), and did so again {again} "
                f"(by {both([pct(abs(rot['per_seed'][s]['relative']), 2, False) for s in new])})")
    else:
        text = (f" A hand-written rule called *follow the last sighting* beat taking turns in the registered analysis, by {size(reg)} (descriptive; no registered "
                f"statement); {again}, that did not repeat "
                f"throughout ({both([rel(rot['per_seed'][s]) for s in new])}, negative: the rule is better; {everything} {together(rot)})")
    ahead = lead_state(rep)
    if ahead == "repeated":
        text += (f". In an exploratory comparison it was also ahead of the learned selector, by {size(lead['per_seed'][first])}, and again with "
                 f"{'the further seed' if len(new) == 1 else 'every further seed'} (by {both([pct(abs(lead['per_seed'][s]['relative']), 2, False) for s in new])})")
    elif ahead == "registered_only":
        text += (f". In an exploratory comparison it was ahead of the learned selector in the registered analysis, by {size(lead['per_seed'][first])}; the further "
                 f"{'seed does' if len(new) == 1 else 'seeds do'} not repeat that lead throughout ({both([rel(lead['per_seed'][s]) for s in new])}, positive: the rule "
                 f"is better; {everything} {together(lead)})")
    return text + "."


def rule_reading(rep: dict, prefix: str = "By the reading fixed before these runs, ") -> str:
    """What the reading rule fixed before the runs says about the two statements on the hand-written rule."""
    a, b = rule_state(rep), lead_state(rep)
    if not a and not b:
        return ""
    if a == "repeated" and b == "repeated":
        rest = "both statements are repeated: with every training seed the rule beats the rotation and is ahead of the learned selector."
    elif a == "repeated" and b == "registered_only":
        rest = "the rule's advantage over the rotation is repeated with every training seed; its lead over the learned selector is not, and depends on the training run."
    elif a == "repeated":
        rest = "the rule's advantage over the rotation is repeated with every training seed."
    elif b == "repeated":
        rest = "the rule's lead over the learned selector is repeated with every training seed; its advantage over the rotation is not, and depends on the training run."
    elif a and b:
        rest = "neither statement is repeated: what the registered run showed for the rule depends on the training run."
    elif a:
        rest = "the rule's advantage over the rotation is not repeated: it depends on the training run."
    else:
        rest = "the rule's lead over the learned selector is not repeated: it depends on the training run."
    return prefix + rest


def selection_note(rep: dict) -> str:
    """Sentences for the selection section: the two contrasts of the rule with the further training seeds."""
    first, new = runs(rep)
    rot, lead = contrast(rep, "rule_vs_rotation"), contrast(rep, "gain_vs_rule")
    if not rot or not lead:
        return ""
    reading = rule_reading(rep)
    times = {1: "once", 2: "twice"}.get(len(new), f"{count(len(new))} times")
    return (f" Each map was later trained {times} more with other seeds (section *{TITLE}*, exploratory). Against the rotation the rule stands at "
            f"{both([rel(rot['per_seed'][s]) for s in new])} with {'that seed' if len(new) == 1 else 'those seeds'}, and the gain selector at "
            f"{both([rel(lead['per_seed'][s]) for s in new])} relative to the rule. With all seeds together and the training seeds resampled, the two contrasts are "
            f"{together(rot)} and {together(lead)}." + (f" {reading}" if reading else ""))


def claim_sentence(rep: dict) -> str:
    """The sentence on the hand-written rule in the table of the plan's claim, written from every training seed."""
    a, b = rule_state(rep), lead_state(rep)
    if not a:
        return ""
    first, _ = runs(rep)
    rot, lead = contrast(rep, "rule_vs_rotation"), contrast(rep, "gain_vs_rule")
    by = size(rot["per_seed"][first])
    ahead = size(lead["per_seed"][first]) if b else ""
    if a == "repeated":
        text = (" One history-based baseline, the hand-written rule that follows the last sighting, does beat the rotation with every training seed "
                f"(by {by} in the registered run; descriptive)")
        if b == "repeated":
            return text + f", and is ahead of the learned selector with every seed (by {ahead} in the registered run; exploratory)."
        if b:
            return text + f". Its lead over the learned selector in the registered run ({ahead}, exploratory) is not repeated with every further seed."
        return text + "."
    text = f" In the registered run one history-based baseline, the hand-written rule that follows the last sighting, beat the rotation by {by} (descriptive)"
    if b == "repeated":
        return text + (f"; the further training seeds do not repeat that throughout. It is ahead of the learned selector with every seed (by {ahead} in the registered "
                       "run; exploratory).")
    if b:
        return text + f" and was ahead of the learned selector by {ahead} (exploratory); the further training seeds repeat neither throughout."
    return text + "; the further training seeds do not repeat that throughout."


# ----------------------------------------------------------------------------------------------------------------------
# text for other sections
# ----------------------------------------------------------------------------------------------------------------------
def control_clause(rep: dict) -> str:
    """The sentences of the summary's item on the positive control that speak about the real task, written from every training seed."""
    state, lead = rule_state(rep), lead_state(rep)
    if not state:
        return "The null result on the real task is therefore not a failure of the training procedure."
    opening = "The training can therefore find a gain that is large. On the real task, where little is to be gained, "
    if state == "registered_only":
        return opening + ("a hand-written rule found a small gain in the registered run that the training did not find; the further training seeds do not repeat that gain "
                          "throughout.")
    gain = contrast(rep, "gain_vs_rotation")
    beats = [s for s in rep["seeds"] if gain and side(gain["per_seed"][s]["relative_ci95"]) == "below"]
    if len(beats) == len(rep["seeds"]):
        return opening + "a hand-written rule gained a little over taking turns with every training seed, and so did the learned selector."
    if beats:
        which = ("seed " if len(beats) == 1 else "seeds ") + both([str(s) for s in beats])
        return opening + ("a hand-written rule gained a little over taking turns with every training seed; the learned selector did so with "
                          f"{count(len(beats))} of the {count(len(rep['seeds']))} ({which}).")
    if lead == "repeated":
        return opening + "it did not find the small part that a hand-written rule found, with any training seed."
    return opening + ("a hand-written rule gained a little over taking turns with every training seed and the learned selector with none; compared directly, the two are "
                      "not told apart with every seed.")


def limitation(rep: dict) -> str:
    """The first limitation of the report, once further training runs exist."""
    _, new = runs(rep)
    return (f"**One registered training run per confirmatory map; {count(len(new))} more were added afterwards.** The verdicts of this report come from one run per map "
            "with seed 0. Their intervals resample test matches and rounds with the trained models held fixed, so they describe the test data and not the variation "
            f"between training runs. The plan asks for three training seeds for the final comparison. {count(len(new)).capitalize()} further runs per map were made, "
            "but only after the registered results had been read: they are an exploratory replication, analysed by a specification written before they started, and "
            f"they change no verdict (section *{TITLE}*). {headline(rep, long=False)} {count(len(rep['seeds'])).capitalize()} seeds are few: an interval that resamples "
            "them is coarse at that level, which is why every seed's own estimate is shown next to it. The control task and the visual track rest on one training run "
            "each.")


def methods_note(rep: dict) -> str:
    _, new = runs(rep)
    return (f" {count(len(new)).capitalize()} further training runs per map were added after the registered analysis and are reported as an exploratory replication "
            f"(section *{TITLE}*); they enter no verdict.")


# ----------------------------------------------------------------------------------------------------------------------
# the section
# ----------------------------------------------------------------------------------------------------------------------
def verdict_cell(entry: dict, rep: dict) -> str:
    verdicts = [entry["per_seed"][seed]["verdict"] for seed in rep["seeds"]]
    if len(set(verdicts)) == 1:
        return "{" + verdicts[0] + "} with every seed"
    return " · ".join(f"seed {seed} {WORD[v]}" for seed, v in zip(rep["seeds"], verdicts))


def sd_cell(entry: dict) -> str:
    if entry.get("seed_sd") is None:
        return ""
    return f"{entry['seed_sd']:.2f} frames/s" if entry["kind"] == "matched" else pct(entry["seed_sd"], 2, False)


def statement_table(doc: D.Doc, rep: dict) -> None:
    first, new = runs(rep)
    rows, fixed = [], False
    for e in tally(rep)["judged"]:
        t = e.get("three_seeds") or {}
        mark = ""
        if t and not t.get("seed_level_resampled"):
            mark, fixed = " †", True
        rows.append([f"`{e['id']}`", e["label"], *[stat(e["kind"], e["per_seed"][seed], interval=False) for seed in rep["seeds"]],
                     stat(e["kind"], t, interval=False) if t else "", ((ci_num(t["ci95"]).replace("n/a]", "not reached]") if e["kind"] == "matched" else ci_pct(t["ci95"])) + mark) if t else "",
                     sd_cell(e), verdict_cell(e, rep)])
    caption = (f"Every registered statement with {count(len(rep['seeds']))} training runs per confirmatory map. Seed {first} is the registered one; each seed's column holds "
               "its estimate pooled over the maps, and the last column the verdict the registered rule gives each seed alone. *All seeds*: per-episode scores averaged "
               "over the seeds, with an interval that resamples matches, rounds and training seeds"
               + (" († matched frame rates and strata statistics: the trained models are held fixed)" if fixed else "")
               + ". *SD*: standard deviation of the seeds' pooled estimates. Exploratory; the registered verdicts are those of the confirmatory section.")
    doc.table(["ID", "Comparison", f"Seed {first} (registered)", *[f"Seed {seed}" for seed in new], "All seeds", "95 % interval", "SD", "Verdict of each seed alone"], rows,
              caption=caption, align="ll" + "r" * (len(rep["seeds"]) + 3) + "l", compact=True)


def statement_figure(doc: D.Doc, rep: dict) -> None:
    rows, table = [], []
    n = count(len(rep["seeds"]))
    for e in tally(rep)["judged"]:
        t = e.get("three_seeds")
        if e["kind"] not in PERCENT or e["group"] == CHECKS or not t or t.get("point") is None:
            continue
        same = sum(e["per_seed"][seed]["verdict"] == e["reference_verdict"] for seed in rep["seeds"])
        rows.append({"label": e["label"], "tag": e["id"], "group": e["group"], "point": t["point"], "lo": t["ci95"][0], "hi": t["ci95"][1],
                     "per_map": {f"seed {seed}": e["per_seed"][seed]["point"] for seed in rep["seeds"]}, "verdict": t["verdict"],
                     "agree": f"{same}/{len(rep['seeds'])} seeds alone"})
        table.append([f"{e['id']} {e['label']}", pct(t["point"]), ci_pct(t["ci95"]), ", ".join(pct(e["per_seed"][seed]["point"]) for seed in rep["seeds"]), sd_cell(e)])
    if not rows:
        return
    shown = {row["tag"] for row in rows}
    strata = [e["id"] for e in tally(rep)["judged"] if e["kind"].startswith("strata") and e["id"] in shown]
    note = (f" For {both([f'`{i}`' for i in strata])} the value is the weighted sum of strata contributions that the statement registers, with the sign the statement "
            "defines." if strata else "")
    svg = C.forest(rows, x_label="Relative difference (comparisons: negative means the first-named is better)",
                   aria=f"Forest plot of the registered statements with {n} training seeds: estimate of the seeds together with its interval, and each seed alone",
                   bounds=((-0.05, "−5 %"), (-0.01, "−1 %"), (0.01, "+1 %")))
    doc.figure(f"{n.capitalize()} training runs per map: each statement with all seeds together and with every seed alone",
               f"Large marker and bar: the estimate from the {n} seeds together with its 95 % interval, which resamples matches, rounds and training seeds "
               "(strata statistics: trained models fixed). Small grey dots: the pooled estimate of each seed alone. The mark at the right is the verdict the registered rule "
               "would give the seeds together, followed by the number of seeds that alone give the registered verdict. The dashed lines are the bounds the registered "
               "statements use (−5 % for the headroom, ±1 % for equivalence). Manipulation checks and the two matched frame rates are in the table only." + note
               + " Exploratory.",
               svg=svg, png="forest_seed_replication_priv_full", table=(["Statement", "All seeds", "95 % interval", "Each seed alone", "SD"], table))


def checks_text(rep: dict) -> str:
    checks = rep.get("checks") or {}
    _, new = runs(rep)
    maps = rep["maps"]
    counts = sorted(set((checks.get("rows_of_the_registered_seed") or {}).values()))
    rows = f"the same {counts[0]} rows" if len(counts) == 1 else "the same rows"
    times = sorted(v[k] for per in (checks.get("integrity") or {}).values() for v in per.values() for k in ("first_row", "last_row") if v.get(k))
    extra = sum(len(v.get("not_in_the_registered_run") or []) for per in (checks.get("completeness") or {}).values() for v in per.values())
    text = (f"**Checks.** Each of the {len(maps) * len(new)} new runs stores, for its seed, {rows} as the registered run of its map"
            + (f" ({extra} further rows in all)" if extra else "")
            + (f", all written by the frozen code (identity `{rep.get('frozen_code_identity')}`)" if checks.get("frozen_code_everywhere") else
               ", **not all of them written by the frozen code**")
            + (f", between {times[0].replace('T', ' ')} and {times[-1].replace('T', ' ')}." if times else "."))
    ref = list((checks.get("seedless_rows_reproduced") or {}).values())
    if ref:
        worst = max(v.get("largest_absolute_difference_of_a_test_brier_score") or 0.0 for v in ref)
        sums = max(v.get("largest_absolute_difference_of_a_per_episode_sum") or 0.0 for v in ref)
        same = all(v.get("tuned_parameters_equal") and v.get("same_episodes") and not v.get("missing") for v in ref)
        how = ("reproduced the registered rows exactly" if same and worst == 0 and sums == 0 else
               f"chose the registered parameters; their test Brier scores agree with the registered ones to within {worst:.1e}" if same else
               "did not reproduce every registered row")
        text += f" The prior and the tuned classical trackers have no seed. The new runs recomputed them, tuning included, and {how}. The analysis uses the registered rows."
    back = checks.get("registered_results_reproduced_from_the_registered_seed") or {}
    if back:
        deviation = back.get("largest_absolute_deviation_of_a_point_or_interval_end") or 0.0
        compared = set(back.get("compared") or [])
        scope = (" (the statements, the continuation target and the two contrasts of the hand-written rule)"
                 if {"continuation target", "rule_vs_rotation", "gain_vs_rule"} <= compared else "")
        text += (f" Recomputed by the replication script, seed {rep['seeds'][0]} gives the registered estimates and interval ends{scope} "
                 + ("exactly" if deviation == 0 else f"to within {deviation:.1e} (in the unit of each statistic)")
                 + (" and every registered verdict." if back.get("every_verdict_reproduced") else
                                                                                       ", **but not every registered verdict**."))
    return text


def continuation_text(rep: dict) -> str:
    stored = rep.get("continuation") or {}
    per = stored.get("per_seed") or {}
    blocks = [(seed, per[seed]) for seed in rep["seeds"] if per.get(seed) and "met" in per[seed]]
    if len(blocks) != len(rep["seeds"]):
        return ""
    met = [seed for seed, b in blocks if b["met"]]
    lead = ("The plan's continuation target (5 % better than the strongest adapted learned selector and than the rotation, log loss not worse) was not met with any seed"
            if not met else f"The plan's continuation target was met with {count(len(met))} of the {count(len(blocks))} seeds (seed{'s' if len(met) != 1 else ''} {both(met)})")

    def cell(seed: str, block: dict, name: str) -> str:
        maps = len(block.get("maps") or [])
        partial = "" if maps == len(rep["maps"]) else f", {maps} of {len(rep['maps'])} maps"
        return f"seed {seed} {pct(block[name]['relative_brier'])} {ci_pct(block[name]['relative_brier_ci95'])}{partial}"

    strongest = "; ".join(cell(seed, b, "vs_strongest_learned") for seed, b in blocks)
    rotation = "; ".join(cell(seed, b, "vs_round_robin") for seed, b in blocks)
    text = f"**The continuation target.** {lead}. Gain selector against the strongest adapted learned selector: {strongest}. Against the rotation: {rotation}."
    whole = stored.get("three_seeds") or {}
    again = whole.get("seeds_resampled") or {}
    if "met" in whole and again.get("vs_strongest_learned") and again.get("vs_round_robin"):
        a, b = again["vs_strongest_learned"], again["vs_round_robin"]
        text += (" With all seeds together (the strongest baseline chosen per map by its validation score averaged over the seeds; training seeds resampled): "
                 f"{pct(a['relative_brier'])} {ci_pct(a['relative_brier_ci95'])} against the strongest adapted learned selector and {pct(b['relative_brier'])} "
                 f"{ci_pct(b['relative_brier_ci95'])} against the rotation; in this form the target is {'met' if whole['met'] else 'not met'}.")
    return text


def equivalence_text(rep: dict) -> str:
    """The statements that claim equivalence within a margin: every seed's estimate and whether each seed alone confirms them."""
    rows = [e for e in tally(rep)["judged"] if e["kind"] == "within"]
    if not rows:
        return ""
    parts = []
    for e in rows:
        values = both([pct(e["per_seed"][seed]["point"]) for seed in rep["seeds"]])
        inside = all(e["per_seed"][seed]["verdict"] == "CONFIRMED" for seed in rep["seeds"])
        parts.append(f"`{e['id']}` {values}" + ("" if inside else " (not confirmed with every seed)"))
    every = all(e["per_seed"][seed]["verdict"] == "CONFIRMED" for e in rows for seed in rep["seeds"])
    margins = sorted({abs(e.get("bound") or 0.0) for e in rows})
    margin = f"within ±{pct(margins[0], 0, False)}" if len(margins) == 1 and margins[0] else "within a margin"
    return (f"{count(len(rows)).capitalize()} of the statements claim equivalence {margin}, a margin that a shift between training runs could have crossed. Their estimates "
            f"with seeds {both([str(s) for s in rep['seeds']])}: " + "; ".join(parts) + ". "
            + ("The registered rule confirms each of them with every seed alone." if every else "The registered rule does not confirm each of them with every seed alone."))


def section(doc: D.Doc, data) -> bool:
    rep = load(data)
    if rep is None:
        return False
    first, new = runs(rep)
    seeds_new = both([str(s) for s in new])
    n_seeds = count(len(rep["seeds"]))
    t = tally(rep)
    doc.h2(TITLE, "replication")
    frozen = " with the frozen code" if (rep.get("checks") or {}).get("frozen_code_everywhere") else ""
    stand = (f"*seed {new[0]}* stands for {count(len(rep['maps']))} runs, one per map" if len(new) == 1 else
             f"{both([f'*seed {s}*' for s in new])} each stand for {count(len(rep['maps']))} runs, one per map")
    doc.p("{EXPLORATORY} The protocol gave every confirmatory map one training run, with seed " + str(first) + ". The intervals of the registered analysis resample matches "
          "and rounds while the trained models stay fixed: they say how far the test data carry, and nothing about what another training run would have produced. The "
          f"plan asks for three training seeds for the final comparison. After the registered results had been read, the registered command was therefore run again on "
          f"every confirmatory map with {count(len(new))} other seed{'s' if len(new) != 1 else ''} ({seeds_new}): {len(rep['maps']) * len(new)} runs{frozen}, their rows stored apart "
          "from the registered ones. A seed changes the initialisation and the batch order of every trained network (the observer, its six variants and the four learned "
          "selectors) and the random draws of the evidence-removal conditions. The prior and the classical trackers have no seed. The hand-written policies (rotation, "
          "random choice, fixed feed, follow the last sighting) choose the same frames with every seed; only the observer that reads those frames was trained again. "
          f"Below, {stand}; *seed {first}* is the registered set.")
    doc.p("How these runs would be analysed and read was written to the ledger before the first of them started (`reports/ledger_notes.md`), and the analysis was run "
          "once, when all of them were stored (`scripts/exploratory_seed_replication.py`). Because the runs were decided with the registered results in view, they are "
          "an exploratory replication: no registered verdict changes, whatever they show.")
    gives = "the new seed gives it" if len(new) == 1 else f"{'both' if len(new) == 2 else 'all'} new seeds give it"
    doc.p(f"**Each new seed alone.** Every statement was evaluated again on the rows of one new seed with the functions of the frozen analysis: the pooled interval "
          f"over the {count(len(rep['maps']))} maps, and at least {count(rep['min_maps'])} of them agreeing. A registered verdict counts as repeated when "
          f"{gives}. {headline(rep)}")
    differs = [e for e in t["judged"] if e.get("three_seeds") and e["three_seeds"]["verdict"] != e["reference_verdict"]]
    whole = ("The specification fixed the statistics of this form and no verdict for it. Read by the registered rule all the same, these intervals give the "
             f"registered verdict for all {len(t['judged'])} statements." if not differs else
             "The specification fixed the statistics of this form and no verdict for it. Read by the registered rule all the same, these intervals would give another "
             "verdict than the registered one for "
             + "; ".join(f"`{e['id']}` ({stat(e['kind'], e['three_seeds'])}, {e['three_seeds']['maps_agreeing']} of {e['three_seeds']['maps']} maps, "
                         f"{WORD[e['three_seeds']['verdict']]})" for e in differs) + ".")
    facts = spread_facts(rep)
    flips = ""
    if facts.get("flips"):
        flips = " The sign of the estimate differs between seeds for " + both([f"`{e['id']}`" for e in facts["flips"]]) + "."
    doc.p(f"**All seeds together.** For the figure and the table below, the per-episode scores of the {n_seeds} training runs of every map were averaged, and the "
          "bootstrap resamples the training seeds along with matches and rounds; for the matched frame rates and the strata statistics it holds the trained models "
          f"fixed. {whole} {spread_sentence(rep)}{flips}")
    equivalence = equivalence_text(rep)
    if equivalence:
        doc.p(equivalence)
    statement_figure(doc, rep)
    statement_table(doc, rep)

    rows = []
    for name, label in CONTRASTS:
        entry = contrast(rep, name)
        if entry:
            rows.append([label, *[rel(entry["per_seed"][seed]) for seed in rep["seeds"]], together(entry), pct(entry["seed_sd"], 2, False) if entry.get("seed_sd") is not None else ""])
    rot, lead = contrast(rep, "rule_vs_rotation"), contrast(rep, "gain_vs_rule")
    beyond = " The last two rows were not named in the specification and are shown for context." if len(rows) == len(CONTRASTS) else ""
    if rows and rot and lead:
        others = []
        for metric, label in SCORES:
            entry = contrast(rep, "gain_vs_rule", metric)
            if entry and entry.get("three_seeds"):
                others.append(f"{together(entry)} ({label})")
        scores = (" Under the other scores the gain selector stands, with all seeds together, at " + ", ".join(others) + " relative to the rule." if others else "")
        reading = rule_reading(rep)
        if reading:
            claims = ("the rule that follows the last sighting beat the rotation, and an exploratory contrast put it ahead of the learned selector. Both statements"
                      if rule_state(rep) and lead_state(rep) else "the rule that follows the last sighting beat the rotation. That statement" if rule_state(rep) else
                      "an exploratory contrast put the rule that follows the last sighting ahead of the learned selector. That statement")
            several = bool(rule_state(rep) and lead_state(rep))
            doc.p(f"**The hand-written rule.** In the registered run {claims} rested on one training run per map and on {'small differences' if several else 'a small difference'}. "
                  f"Before the new runs started it was fixed that {'each statement' if several else 'it'} counts as repeated only "
                  f"if the interval of every seed alone lies on the same side of zero. {reading}{scores}")
        else:
            doc.p("**The hand-written rule.** The contrasts of the rule that follows the last sighting, with every training seed." + scores)
        doc.table(["Contrast (Brier score, one frame per step)", f"Seed {first} (registered)", *[f"Seed {seed}" for seed in new], "All seeds, seeds resampled", "SD"], rows,
                  caption="The contrasts of the hand-written rule with every training seed: relative difference of the pooled Brier score with its 95 % interval, the trained "
                          "models held fixed within a seed. Negative: the first-named policy is better. Descriptive and exploratory; the protocol registers no statement "
                          "on the rule." + beyond, align="l" + "r" * (len(rep["seeds"]) + 2), compact=True)
    sel = rep.get("selectors_vs_rotation_k1") or {}
    rows = []
    for name, label in POLICIES:
        entry = (sel.get(name) or {}).get("brier_now")
        if entry:
            rows.append([label, *[pct(entry["per_seed"][seed]["relative"]) for seed in rep["seeds"]], pct(entry["three_seeds"]["relative"]) if entry.get("three_seeds") else "",
                         ci_pct(entry["three_seeds"]["relative_ci95"]) if entry.get("three_seeds") else "", pct(entry["seed_sd"], 2, False) if entry.get("seed_sd") is not None else ""])
    if rows:
        doc.details("Every one-frame policy against the rotation, with every training seed (table; not named in the specification, shown for context)",
                    ["Policy", f"Seed {first} (registered)", *[f"Seed {seed}" for seed in new], "All seeds", "95 % interval, seeds resampled", "SD"], rows,
                    align="l" + "r" * (len(rep["seeds"]) + 3))
    target = continuation_text(rep)
    if target:
        doc.p(target)
    doc.p(checks_text(rep))
    doc.p("**What this does not cover.** The positive control and the visual track were not trained again and rest on one run each. The new runs share the training data, "
          "the test matches and every design choice with the registered ones, so they measure the luck of initialisation and batch order and nothing else. "
          f"{n_seeds.capitalize()} seeds are few: the seed level of the intervals above rests on {n_seeds} draws, and a standard deviation of {n_seeds} values is itself "
          "uncertain.")
    return True
