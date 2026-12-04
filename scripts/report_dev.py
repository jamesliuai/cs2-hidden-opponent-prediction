"""The report's development-map section: everything that was run on ``de_dust2`` only.

None of this is confirmatory. The test split of this map was scored many times while the method was designed, so the
numbers describe that map and those design decisions; they carry no verdict.
"""

from __future__ import annotations

import math

import report_charts as C
import report_doc as D
import report_extras as E
import report_replication as R
import report_text as T
from report_sections import OBSERVER, POLICY, ci_pct, pct, score

STEPS = 4                                                 # decision steps per second
SELECTOR_GROUPS = (
    ("Learned from permitted history", "aqua", False,
     (("gain_h8", "Gain selector (ours)"), ("gain_h8_mlp", "Gain selector, first scorer design"), ("gain_h1", "Gain selector, one-step labels"),
      ("gain_h8_nomem", "Gain selector without the observer's memory as input"),
      ("sight_new", "Sighting forecaster: new sightings"), ("sight_any", "Sighting forecaster: any sighting"),
      ("mvselect_stale", "MVSelect port, stale views"), ("mvselect_seq", "MVSelect port, sequential"),
      ("sharma_reacquire", "Scheduler port, re-acquisition reward"), ("sharma_belief", "Scheduler port, belief reward"))),
    ("Hand-written rules", "grey", False,
     (("last_frame_salience", "Follow the last sighting"), ("random_alive", "Random living teammate"), ("round_robin", "Rotation over all five slots"),
      ("random", "Random slot"), ("fixed_switch_on_death", "One feed, switch when its player dies"), ("fixed_camera", "One fixed feed"))),
    ("Hindsight diagnostics (use hidden state)", "orange", True,
     (("visibility_oracle", "Visibility oracle"), ("clairvoyant_1step", "Clairvoyant one-step query"))),
)
PANEL = (("round_robin_alive_k1e1", "Rotation, 4 frames/s"), ("round_robin_alive_k2e1", "Rotation, 8 frames/s"), ("all_five_k5e1", "All five, 20 frames/s"),
         ("round_robin_alive_k1e8", "Rotation, 0.5 frames/s"), ("no_observation_k0e1", "No frames"))
ABLATIONS = (("gru", "Recurrent state only"), ("evframe", "Evidence memory only"), ("frame", "No memory"), ("window8", "Recurrent over the last 2 s only"),
             ("evgru_noinit", "Main observer, memory learned from a random start"))
SPECIALISTS = (("evgru_rr1_ft", "round_robin_alive_k1e1", "Fine-tuned for the one-frame rotation", "Rotation, 4 frames/s"),
               ("evgru_all5_ft", "all_five_k5e1", "Fine-tuned for all five feeds", "All five, 20 frames/s"),
               ("evgru_rr1", "round_robin_alive_k1e1", "Trained from scratch for the one-frame rotation", "Rotation, 4 frames/s"),
               ("evgru_all5", "all_five_k5e1", "Trained from scratch for all five feeds", "All five, 20 frames/s"))
NUMBER_WORDS = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
SELECTOR_FAMILIES = (
    (("gain_h8", "gain_h8_mlp", "gain_h1", "gain_h8_nomem"),
     "predictors of the counterfactual gain (variants with one-step and eight-step labels, with and without the observer's memory as input, and with two designs "
     "of the scoring network)"),
    (("sight_new", "sight_any"), "forecasters of the next sighting"),
    (("mvselect_stale", "mvselect_seq", "sharma_reacquire", "sharma_belief"), "ports of two published selection methods"),
)


def rel(entry: dict | None, metric: str = "brier_now"):
    """(relative difference, interval) of a stored paired comparison, or (None, None)."""
    if not entry or metric not in entry:
        return None, None
    return entry[metric].get("relative"), entry[metric].get("relative_ci95")


def cell(entry: dict | None, metric: str = "brier_now") -> str:
    point, ci = rel(entry, metric)
    return "" if point is None else f"{pct(point)} {ci_pct(ci)}"


def find_row(a: dict, observer: str, policy: str, budget: int, every: int = 1):
    for row in a["rows"]:
        if (row["observer"], row["policy"], row["budget"], row["every"]) == (observer, policy, budget, every):
            return row
    return None


# ----------------------------------------------------------------------------------------------------------------------
def selectors_figure(doc: D.Doc, a: dict, budget: int) -> bool:
    block = (a.get("selectors") or {}).get(f"k{budget}") or {}
    versus = block.get("vs_round_robin") or {}
    gate = (a.get("gates") or {}).get(f"all_five_vs_round_robin_k{budget}")
    rows, table = [], []
    point, ci = rel(gate)
    if point is not None:
        rows.append({"label": "All five feeds (20 frames/s)", "group": "Complete information", "point": point, "lo": ci[0], "hi": ci[1], "role": "orange"})
        table.append(["All five feeds (20 frames/s)", pct(point), ci_pct(ci), cell(gate, "logloss_now")])
    for group, role, hollow, members in SELECTOR_GROUPS:
        for name, label in members:
            point, ci = rel(versus.get(name))
            if point is None:
                continue
            rows.append({"label": label, "group": group, "point": point, "lo": ci[0], "hi": ci[1], "role": role, "hollow": hollow})
            table.append([label, pct(point), ci_pct(ci), cell(versus.get(name), "logloss_now")])
    if len(rows) < 2:
        return False
    frames = "one frame" if budget == 1 else "two frames"
    rate = 4 * budget
    svg = C.forest(rows, x_label=f"Relative difference in Brier score against the rotation at {frames} per step (negative: better than the rotation)",
                   aria=f"Forest plot, development map: every way of choosing {frames} per step, relative to the rotation over living teammates",
                   bounds=((-0.05, "target −5 %"),))
    doc.figure(f"Development map, {frames} per step: every selector that was built, against the rotation",
               f"`de_dust2` test split, relative difference in Brier score against the rotation over living teammates ({rate} frames/s), same observer. Intervals resample "
               "matches and rounds of this one map. Hollow markers read hidden state.", svg=svg, png=f"dev_selectors_k{budget}",
               table=(["Policy", "Brier vs rotation", "95 % interval", "Log loss vs rotation"], table))
    return True


def memory_table(doc: D.Doc, a: dict) -> bool:
    mem = a.get("memory") or {}
    rows = []
    for name, label in ABLATIONS:
        cells = [cell(mem.get(f"evgru_vs_{name}__{config}")) for config, _ in PANEL]
        if any(cells):
            rows.append([label] + cells)
    if not rows:
        return False
    doc.table(["Main observer against"] + [title for _, title in PANEL], rows, align="l" + "r" * len(PANEL), compact=True,
              caption="Development map: relative difference in Brier score of the main observer against each alternative memory, fed the same frames "
                      "(negative: main observer better). Brackets are 95 % intervals over matches and rounds of this map.")
    if any(row[0] == dict(ABLATIONS)["window8"] for row in rows):
        doc.p("The observer that is recurrent over the last two seconds only trains more than ten times slower per step than the others. It received a third of "
              "the training steps at half the batch size, and its best validation step was its last one, so its row may overstate its error. It was run on this "
              "map only and no hypothesis refers to it.")
    return True


def specialists_table(doc: D.Doc, a: dict) -> bool:
    """The main observer, trained for a mixture of schedules, against observers that saw one schedule only and are scored on it."""
    mem = a.get("memory") or {}
    rows = []
    for name, config, label, schedule in SPECIALISTS:
        e = (mem.get(f"evgru_vs_{name}__{config}") or {}).get("brier_now")
        if e:
            rows.append([label, schedule, score(e.get("b")), score(e.get("a")), pct(e.get("relative")), ci_pct(e.get("relative_ci95"))])
    if not rows:
        return False
    doc.table(["Specialist", "Scored on", "Specialist, Brier", "Main observer, Brier", "Main observer against specialist", "95 % interval"], rows, align="llrrrr",
              caption="Development map: the main observer was trained on a mixture of acquisition schedules; each specialist saw one schedule and is scored on that "
                      "schedule. Positive: the specialist is better. The fine-tuned specialists start from the main observer's weights and are kept only if they beat "
                      "them on validation; the others were trained from scratch on their schedule.")
    return True


def confirmatory_selectors(data) -> list:
    """The names after ``--selectors`` in the frozen confirmatory command."""
    for command in (data.freeze or {}).get("commands") or []:
        parts = command.split()
        if "--selectors" in parts:
            names = []
            for part in parts[parts.index("--selectors") + 1:]:
                if part.startswith("--"):
                    break
                names.append(part)
            return names
    return []


def control_story(doc: D.Doc, data) -> bool:
    """The positive control as it went: the first quick run, the diagnosis of the scorer, and the run under the frozen protocol."""
    quick = data.result("analysis_ctrl_beacon_quick_de_dust2.json")
    diag = data.result("selector_diagnostic_ctrl_beacon_quick_de_dust2.json")
    frozen = data.result("analysis_ctrl_beacon_de_dust2.json")
    if not (quick or diag or frozen):
        return False
    doc.p("On the real task no selector beats the rotation by much. That could mean selection has little to offer there, or that the selector training does not work. "
          "The control separates the two. It keeps the replays and changes what the frames report: at every step one teammate feed reports every living opponent and "
          "the other feeds report none, and the informative feed changes every three seconds on average. A policy that finds that feed and stays on it does far better "
          "than a rotation.")
    shown = False
    if quick:
        shown |= E.control(doc, quick, "first quick run, before the freeze (validation matches, observer trained for 400 steps, selectors for one round)",
                           labels={"gain_h8": "Gain selector as first built (one network over all slots)"})
        rec = ((quick.get("selectors") or {}).get("k1") or {}).get("recovered") or {}
        ours, rule = rec.get("gain_h8"), rec.get("last_frame_salience")
        versus = (((quick.get("selectors") or {}).get("k1") or {}).get("vs_round_robin") or {}).get("gain_h8") or {}
        worse = (versus.get("brier_now") or {}).get("relative")
        if ours and rule:
            followed = f"the hand-written rule that follows the last sighting recovered {pct(rule['point'], 0, False)} of the gap between the rotation and all five feeds"
            if ours["point"] < 0 and worse is not None:
                text = (f"In that first run the gain selector scored {pct(worse, 0, False)} worse than the rotation, while {followed}. A learned selector that loses to "
                        "a blind rotation on a task this plain has a defect, and finding such defects is what the control is for. The run was short (an observer trained "
                        "for 400 steps, selectors for one round of gain collection) and predates the rule against asking a dead camera again, so it shows that "
                        "something was wrong and not how much.")
            else:
                text = f"In that first run the gain selector recovered {pct(ours['point'], 0, False)} of the gap, and {followed}."
            doc.p(text)
    if diag:
        b, rounds, rec = diag["brier_now"], diag["brier_now_by_round"], diag["recovered_share_after_last_round"]
        if "mlp" in rounds and "slot" in rounds:
            doc.p(f"A diagnostic on the same stored observer trained two designs of the scoring network for three rounds each (validation matches, scores before "
                  f"recalibration: rotation {score(b['round_robin_alive'])}, all five feeds {score(b['all_five'])}). The first design, one network over the "
                  f"concatenated slots, went from {score(rounds['mlp'][0])} after one round to {score(rounds['mlp'][-1])} after three, {pct(rec['mlp'], 1, False)} of the "
                  f"gap. A network that scores every camera slot with the same weights reached {score(rounds['slot'][0])} after one round and "
                  f"{score(rounds['slot'][-1])} after three, {pct(rec['slot'], 1, False)} of the gap, and became the gain selector of the study. The hand-written rule "
                  f"recovered {pct(rec['last_frame_salience'], 1, False)}. These shares are point estimates on validation matches; no interval was computed for them. "
                  "The threshold of the frozen control, one half of the gap, was set with these numbers known. "
                  f"The script and its output are in `reports/review/diagnostics/`.")
            shown = True
    if frozen:
        if E.control(doc, frozen, "run under the frozen protocol (test matches, full training)"):
            doc.p("The verdict of the control, on this map and on a second one, is given with the confirmatory results.")
            shown = True
    return shown


def seeds_table(doc: D.Doc, a: dict, replicated: bool = False) -> bool:
    seeds = a.get("seeds") or []
    if len(seeds) < 2:
        return False
    wanted = (("evgru", "round_robin_alive", 1, 1), ("evgru", "round_robin_alive", 2, 1), ("evgru", "all_five", 5, 1), ("evgru", "gain_h8", 1, 1), ("gru", "round_robin_alive", 1, 1),
              ("gru", "all_five", 5, 1), ("evframe", "round_robin_alive", 1, 1), ("evframe", "all_five", 5, 1), ("evgru_noinit", "round_robin_alive", 1, 1),
              ("evgru_noinit", "all_five", 5, 1), ("evgru_rr1_ft", "round_robin_alive", 1, 1), ("evgru_all5_ft", "all_five", 5, 1))
    several = {(row["observer"], row["policy"], row["budget"], row["every"]): row for row in a.get("seed_rows") or []}
    rows = []
    for key in wanted:
        row = several.get(key)
        if not row or row.get("seeds", 1) < 2:
            continue
        rows.append([f"{OBSERVER.get(key[0], key[0])}, {POLICY.get(key[1], key[1])}" + (", two frames per step" if key[2] == 2 else ""), str(row["seeds"]),
                     score(row["brier_now"]), f"{row['brier_now_seed_sd']:.5f}", score(row["logloss_now"]), f"{row['logloss_now_seed_sd']:.5f}"])
    if not rows:
        return False
    doc.table(["Configuration", "Seeds", "Brier now, mean", "SD over seeds", "Log loss now, mean", "SD over seeds"], rows, align="lrrrrr",
              caption=f"Development map, training seeds {', '.join(map(str, seeds))}: the spread of the test score over independently trained observers (and selectors).")
    rows, margins, spreads = [], [], []
    for hid, e in (a.get("protocol_contrasts") or {}).items():
        per_seed = e.get("per_seed_relative")
        if not per_seed or len(per_seed) < 2:
            continue
        mean = sum(per_seed) / len(per_seed)
        sd = (sum((v - mean) ** 2 for v in per_seed) / (len(per_seed) - 1)) ** 0.5
        rows.append([f"`{hid}`", e.get("label", ""), pct(e.get("relative")), ci_pct(e.get("relative_ci95")), ", ".join(pct(v) for v in per_seed), pct(sd, 2, False),
                     "yes" if e.get("seeds_agree_in_sign") else "no"])
        if e.get("kind") == "within":
            margins.append((hid, e.get("bound") or 0.0, sd, max(abs(v) for v in per_seed)))
        spreads.append((hid, sd, min(per_seed), max(per_seed), bool(e.get("seeds_agree_in_sign"))))
    if rows:
        doc.table(["Statement", "Comparison", "All seeds", "95 % interval", "Per seed", "SD over seeds", "Same sign in every seed"], rows, align="llrrlrl", compact=True,
                  caption="Development map: the paired statements of the protocol, recomputed with every training seed. Relative difference in Brier score; the interval "
                          "resamples matches, rounds and seeds. " + (f"The same measurement on the confirmatory maps is in the section *{R.TITLE}*." if replicated else
                                                                    "Each confirmatory map has one training seed, so this table is the study's only measure of "
                                                                    "seed-to-seed spread."))
    if margins:
        parts = [f"`{hid}` (margin ±{pct(bound, 0, False)}): standard deviation over seeds {pct(sd, 2, False)}, largest difference of a single seed {pct(worst, 2, False)}"
                 for hid, bound, sd, worst in margins]
        doc.p("The equivalence statements are the ones that a single training seed could decide by chance. On this map: " + "; ".join(parts) + ".")
    unsteady = [s for s in spreads if s[1] > 0.01]
    steady = [s for s in spreads if s[1] <= 0.01]
    if unsteady and steady:
        shifted = all(hid in ("C7-5a", "C7-5b", "M2", "M3") for hid, *_ in unsteady)
        same_sign = all(agree for *_, agree in unsteady)
        why = ""
        if shifted:
            why = (" These conditions feed the observer a replay it never met in training (old frames in a shuffled order, a memory that is cleared every two seconds), "
                   "and how badly a trained observer takes that differs from run to run" + (", although the direction does not." if same_sign else "."))
        doc.p(f"For {len(steady)} of the {len(spreads)} statements the standard deviation over seeds is at most {pct(max(s[1] for s in steady), 2, False)}. The size of "
              + " and of ".join(f"`{hid}` ({pct(lo)} to {pct(hi)})" for hid, _, lo, hi, _ in unsteady) + " depends on the training run." + why)
    elif steady:
        doc.p(f"For every statement the standard deviation over seeds is at most {pct(max(s[1] for s in steady), 2, False)}.")
    return True


def calibration_table(doc: D.Doc, a: dict) -> bool:
    cal = a.get("calibration") or {}
    names = (("evgru__round_robin_alive__1__1", "Main observer, rotation"), ("evgru__all_five__5__1", "Main observer, all five feeds"),
             ("evgru__gain_h8__1__1", "Main observer, gain selector"), ("persistence__all_five__5__1", "Persistence rule, all five feeds"),
             ("prior__no_observation__0__1", "Side-and-time prior"))
    rows = []
    for key, label in names:
        e = cal.get(key)
        if not e:
            continue
        raw, fit, par = e["raw"], e["calibrated"], e.get("calibrator") or {}
        rows.append([label, score(raw["brier_now"]), score(fit["brier_now"]), score(raw["logloss_now"]), score(fit["logloss_now"]),
                     f"{par['a_now']:.2f}" if "a_now" in par else "", f"{par['b_now']:+.2f}".replace("-", "−") if "b_now" in par else ""])
    if not rows:
        return False
    doc.table(["Configuration", "Brier raw", "Brier calibrated", "Log loss raw", "Log loss calibrated", "Slope", "Offset"], rows, align="lrrrrrr",
              caption="Development map: test scores before and after the two-parameter logistic calibration fitted on validation matches (slope and offset on the logit). "
                      "A slope below 1 means the raw forecasts were over-confident.")
    return True


def removal_table(doc: D.Doc, a: dict) -> bool:
    rem = a.get("removal") or {}
    traces = (("evgru__round_robin_alive_k1", "Main observer, rotation"), ("evgru__all_five_k5", "Main observer, all five"), ("evgru__gain_h8_k1", "Main observer, gain selector"),
              ("gru__round_robin_alive_k1", "Recurrent state only, rotation"), ("gru__all_five_k5", "Recurrent state only, all five"))
    conditions = (("remove_sightings_vs_intact", "Sightings withheld"), ("remove_matched_vs_intact", "Matched frames withheld"), ("reset_8_vs_intact", "Memory cleared every 2 s"),
                  ("shuffle_order_vs_intact", "Every frame at another frame's time"), ("shuffle_early_vs_intact_late", "Old frames in shuffled order"))
    rows = []
    for key, label in traces:
        e = rem.get(key)
        if not e:
            continue
        contrasts = e.get("contrasts") or {}
        cells = [cell(contrasts.get(cond)) for cond, _ in conditions]
        if any(cells):
            rows.append([label] + cells)
    if not rows:
        return False
    doc.table(["Trace"] + [title for _, title in conditions], rows, align="l" + "r" * len(conditions), compact=True,
              caption="Development map: change in Brier score against the intact trace when evidence is removed from the frames a policy bought. In the last column "
                      "the frames of the first half of a round are permuted among themselves and only the second half is scored, against the intact trace scored on the "
                      "same steps.")
    return True


def interpolate(curve: list, rate: float):
    """Score of a rate family at ``rate`` frames per second, linear in the logarithm of the rate; None outside the family's range."""
    curve = sorted(curve)
    for (r0, v0), (r1, v1) in zip(curve, curve[1:]):
        if r0 <= rate <= r1:
            w = (math.log(rate) - math.log(r0)) / (math.log(r1) - math.log(r0))
            return v0 + w * (v1 - v0)
    return None


def timing_figure(doc: D.Doc, a: dict) -> bool:
    """When to look: the rotation at fixed lower rates against gated and thinned alternatives at their realised cost."""
    front = a.get("frontier") or []
    rate = lambda e: STEPS * e["paid_per_step"]                                        # noqa: E731
    rotation = sorted((rate(e), e["brier_now"], f"every {e['every']} steps" if e["every"] > 1 else f"{e['budget']} per step")
                      for e in front if e["policy"] == "round_robin_alive" and (e["every"] > 1 or e["budget"] in (1, 2)))
    groups = (("Gain selector, queries only when its predicted gain is high", "aqua", False, lambda e: e["policy"].startswith("gain_h8_rate")),
              ("Gain selector at a fixed lower rate", "aqua", True, lambda e: e["policy"] == "gain_h8" and e["every"] > 1),
              ("Follow the last sighting at a fixed lower rate", "grey", False, lambda e: e["policy"] == "last_frame_salience" and e["every"] > 1),
              ("All five feeds at once, less often", "orange", False, lambda e: e["policy"] == "all_five" and e["every"] > 1))
    series, table, gaps, outside = [], [[f"Rotation, {title}", f"{r:.2f}", score(v), ""] for r, v, title in rotation], {}, {}
    curve = [(r, v) for r, v, _ in rotation]
    for name, role, hollow, member in groups:
        points = sorted((rate(e), e["brier_now"], f"{rate(e):.2f} frames/s") for e in front if member(e))
        if not points:
            continue
        series.append({"name": name, "role": role, "hollow": hollow, "points": points})
        for r, v, _ in points:
            base = interpolate(curve, r)
            gap = None if base is None else (v - base) / base
            if gap is not None:
                gaps.setdefault(name, []).append(gap)
            else:
                outside[name] = outside.get(name, 0) + 1
            table.append([name, f"{r:.2f}", score(v), "" if gap is None else pct(gap)])
    if len(rotation) < 3 or not series:
        return False
    refs = []
    prior = find_row(a, "prior", "no_observation", 0, 1)
    if prior:
        refs.append({"label": "Side-and-time prior, no frames", "score": prior["brier_now"], "role": "grey"})
    full = find_row(a, "evgru", "all_five", 5, 1)
    if full:
        refs.append({"label": "All five feeds, every step", "score": full["brier_now"], "cost": 20.0, "role": "orange"})
    svg = C.frontier(rotation, refs, aria="Development map: Brier score against frames purchased per second for the rotation at fixed rates and for alternatives that "
                     "choose when to look", series=tuple(series), main_name="Rotation at a fixed rate")
    doc.figure("Development map: choosing when to look, against looking at a fixed rate",
               "`de_dust2` test split, same observer. Blue: the rotation over living teammates at fixed rates. The other lines are placed at the frame rate they actually "
               "used. A point below the blue line at the same rate would mean that timing or selection saved frames.", svg=svg, png="dev_timing",
               table=(["Policy", "Frames/s bought", "Brier now", "vs rotation at the same rate"], table))
    sentences = []
    for name, values in gaps.items():
        lo, hi = min(values), max(values)
        n = len(values)
        where = "at its one rate" if n == 1 else f"at each of its {NUMBER_WORDS[n] if n < len(NUMBER_WORDS) else n} rates"
        where += " inside the range of the rotation's rates" + (f" ({outside[name]} further {'point lies' if outside[name] == 1 else 'points lie'} outside it)" if outside.get(name) else "")
        span = pct(lo) if n == 1 else f"{pct(lo)} to {pct(hi)}"
        if lo > 0:
            verdict = f"worse than the rotation at the same frame rate, {where}: {span}"
        elif hi < 0:
            verdict = f"better than the rotation at the same frame rate, {where}: {span}"
        else:
            verdict = f"on both sides of the rotation at the same frame rate, {where}: {span}"
        sentences.append(f"{name}: {verdict}.")
    if sentences:
        doc.p("Reading the figure against the blue line, with each alternative compared at the frame rate it actually used (log-linear interpolation of the rotation's "
              "scores): " + " ".join(sentences) + " These comparisons are descriptive; they have no interval and were run on the development map only.")
    return True


def rerun_agrees(a: dict, skill: dict | None) -> str:
    """A sentence saying that the per-region run reproduces the stored scores of its training seed; empty when it does not (its figure is then left out)."""
    if not skill or skill.get("observer") != f"s{a.get('main_seed', '0')}__{a.get('main_observer')}":
        return ""
    found = []
    for key, words in (("rotation_k1", "one frame per step"), ("all_five", "all five feeds")):
        entry = (skill.get("configs") or {}).get(key) or {}
        stored, again = entry.get("stored_brier"), entry.get("overall_brier")
        if stored is None or again is None or abs(stored - again) > 1e-6:
            return ""
        found.append(f"{score(again)} with {words}")
    return f"The Brier scores of that run equal the stored ones ({' and '.join(found)})."


def seeds_note(a: dict) -> str:
    """Which training seed the tables of an analysis use (empty when the map has one seed only)."""
    seeds, main = a.get("seeds") or [], a.get("main_seed")
    others = [s for s in seeds if s != main]
    if main is None or not others:
        return ""
    count = NUMBER_WORDS[len(others)].capitalize() if len(others) < len(NUMBER_WORDS) else str(len(others))
    return (f" All tables here use the models of training seed {main}, the seed of the registered run of every confirmatory map. {count} further "
            f"{'seed was' if len(others) == 1 else 'seeds were'} trained for the configurations of the confirmatory command; {'it enters' if len(others) == 1 else 'they enter'} "
            "the subsection on training seeds and nothing else.")


def frozen_identity(data) -> str | None:
    """Identity of the code the protocol currently stands on: the last amendment's, or the freeze's."""
    freeze = data.freeze or {}
    amendments = freeze.get("amendments") or []
    return (amendments[-1] if amendments else freeze).get("code_identity")


def section(doc: D.Doc, data) -> bool:
    a = data.result("analysis_priv_full_de_dust2.json")
    if a is None:
        return False
    doc.h2("Development map in detail", "development")
    doc.p(f"Everything in this section was run on `de_dust2` only ({a.get('test_matches', '?')} test matches, {a.get('test_episodes', '?')} episodes). The method was designed on "
          "this map and its test split was scored repeatedly along the way, so these numbers describe design decisions and carry no verdict. They are here because they "
          "cover what one run per confirmatory map could not: more selectors, a second frame budget, further memory variants, training seeds and the diagnostics that "
          "explain the results. " + E.provenance({"code_identities": a.get("code_identities_all_seeds") or a.get("code_identities")}, frozen_identity(data))
          + seeds_note(a))
    doc.h3("Every selector that was built")
    if selectors_figure(doc, a, 1):
        stored = {budget: ((a.get("selectors") or {}).get(f"k{budget}") or {}).get("vs_round_robin") or {} for budget in (1, 2)}
        trained = [name for name, _ in SELECTOR_GROUPS[0][3] if name in stored[1]]
        two_only = [name for name, _ in SELECTOR_GROUPS[0][3] if name in stored[2] and name not in stored[1]]
        carried = [name for name in confirmatory_selectors(data) if name in trained]
        tail = f" The confirmatory runs carried {NUMBER_WORDS[len(carried)] if len(carried) < len(NUMBER_WORDS) else len(carried)} of them." if carried else ""
        families = [text for members, text in SELECTOR_FAMILIES if any(name in trained + two_only for name in members)]
        if families:
            listed = "; ".join(families[:-1]) + {1: "", 2: " and "}.get(len(families), "; and ") + families[-1]
            kinds = f"{NUMBER_WORDS[len(families)]} families" if len(families) > 1 else "one family"
            split = (f" ({len(trained)} at one frame per step, {NUMBER_WORDS[len(two_only)] if len(two_only) < len(NUMBER_WORDS) else len(two_only)} more at two frames per "
                     "step only)" if two_only else "")
            doc.p(f"{len(trained) + len(two_only)} learned selectors of {kinds} were trained on this map{split}: {listed}.{tail}")
    selectors_figure(doc, a, 2)
    before = data.result("selectors_before_mask_de_dust2.json")
    if E.mask_table(doc, a, before):
        changes = E.mask_changes(a, before)
        closer = [c for c in changes if abs(c["after"]["relative"]) < abs(c["before"]["relative"])]
        away = [c for c in changes if c not in closer]
        word = lambda n: NUMBER_WORDS[n] if n < len(NUMBER_WORDS) else str(n)                  # noqa: E731
        moved = f"Retrained with it, {word(len(closer))} of the {word(len(changes))} selectors moved towards the rotation"
        if away:
            moved += (f" and {word(len(away))} moved away from it ("
                      + "; ".join(f"{c['label']}: {pct(c['before']['relative'])} to {pct(c['after']['relative'])}" for c in away) + ")")
        doc.p(f"The first selectors were built without the rule. {moved}. Every row is also a new training run, so a change mixes the effect of the rule with the "
              "variation between runs. The rule was added to every learned and adapted selector before the protocol was frozen; the confirmatory maps only ever saw "
              "the masked versions.")
    doc.h3("What one more frame is worth")
    if not E.gain_audit(doc, data.result("gain_audit_priv_full_de_dust2.json")):
        doc.p("The audit of the gain labels is not part of this build.")
    doc.h3("What the policies look at")
    if not E.coverage(doc, data.result("coverage_priv_full_de_dust2.json"), a, 1):
        doc.p("The acquisition traces were not analysed in this build.")
    skill = data.result(f"exploratory_region_skill_priv_full_{T.DEVELOPMENT_MAP}.json")
    agreement = rerun_agrees(a, skill)
    if agreement:
        regions = len(skill["configs"]["rotation_k1"]["by_side"]["T"]["brier"])
        T.region_skill_figure(doc, data, heading="Where on the map the frames help",
                              lead=f"The registry keeps each score as a sum over the {regions} regions. To see where on the map the frames help, the stored observer was run "
                                   "once more on the test matches and its squared error kept region by region (`scripts/exploratory_region_skill.py`). " + agreement
                                   + " The analysis was added after the freeze; no registered statement refers to it.")
    doc.h3("A control task where selection must matter")
    if not control_story(doc, data):
        doc.p("The positive control is not part of this build.")
    doc.h3("When to look")
    if not timing_figure(doc, a):
        doc.p("The adaptive-rate and thinned-rate runs are not part of this build.")
    doc.h3("Memory variants")
    memory_table(doc, a)
    specialists_table(doc, a)
    if data.result("retention_priv_full.json") is None:                       # the pooled figure sits with the confirmatory results when it exists
        ret = data.result("retention_priv_full_de_dust2.json")
        if E.retention_figure(doc, ret, where="Development map", png="dev_retention"):
            doc.p(E.retention_sentence(ret))
    doc.h3("What the observer is given")
    if a.get("cross_track") or a.get("input_matched"):
        doc.p("The privileged token of a purchased frame holds two kinds of information: where the camera player stands and looks, with that player's health and flash "
              "state, and the regions of the opponents visible in the frame. The main observer was retrained with each kind alone, and with a perfect sensor that "
              "returns the true current occupancy in every purchased frame. A second comparison sets the observer that reads the sightings alone against the classical "
              "trackers on the same purchased frames; for the persistence rule, which reads nothing else, this is the like-for-like comparison.")
    shown = E.ladder(doc, a, "Development map: Brier score of observers of the main design, each trained and tested with another input, on the same test episodes and "
                             "acquisition (in brackets: relative to the observer that reads the privileged token; positive means the other input is worse).")
    shown = E.input_matched(doc, a) or shown
    reading = E.input_reading(a)
    if reading:
        doc.p(reading)
    if not shown:
        doc.p("The runs with a reduced or replaced input are not part of this build.")
    doc.h3("Training seeds")
    if not seeds_table(doc, a, R.load(data) is not None):
        doc.p("Only one training seed is available in this build.")
    doc.h3("Evidence removal, including the plain recurrent observer")
    removal_table(doc, a)
    doc.h3("Adapting observer and selector together")
    if not E.joint(doc, a):
        doc.p("The joint-adaptation run is not part of this build.")
    doc.h3("Calibration")
    calibration_table(doc, a)
    E.reliability(doc, data.result("reliability_priv_full_de_dust2.json"))
    E.permutation(doc, a)
    return True
