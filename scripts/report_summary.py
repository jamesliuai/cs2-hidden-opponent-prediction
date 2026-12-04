"""The report's summary, the assessment of the plan's claim and gates, and the limitations.

Every sentence that states an outcome is chosen by the stored verdicts, so the summary cannot say more than the
hypothesis table does. Where the verdicts of a group are mixed the summary lists them and makes no general statement.
"""

from __future__ import annotations

import hashlib

import report_doc as D
import report_replication as R
from report_sections import (CHECKS, H, PROJECT_TITLE, RELATIVE, agreement, ci_num, ci_pct, est, findings, headline_kept, narrow, never_seen_facts, num, outcome, pct, plural,
                             profile, profile_text, recurrent_reference, say, score, scored_count, scored_maps, sightings_kept, stat_text, table_row,
                             tracker_sentence)
from report_text import DEVELOPMENT_MAP

DONE = ("CONFIRMED", "REFUTED", "INCONCLUSIVE")


def verdicts(conf: dict, ids: tuple) -> list:
    return [H(conf, i)["verdict"] for i in ids]


def all_confirmed(conf: dict, ids: tuple) -> bool:
    return all(v == "CONFIRMED" for v in verdicts(conf, ids))


def tally(conf: dict, ids: tuple) -> str:
    """"C2b-1 confirmed, C2b-2 inconclusive": the fallback wording for a group with mixed verdicts."""
    return ", ".join(f"`{i}` {D.VERDICTS[H(conf, i)['verdict']][2].lower()}" for i in ids)


def span(conf: dict, ids: tuple) -> str:
    """Range of the pooled point estimates of several relative-difference hypotheses."""
    points = [H(conf, i).get("point") for i in ids]
    points = [p for p in points if p is not None]
    if not points:
        return "n/a"
    lo, hi = min(points), max(points)
    return pct(lo) if abs(hi - lo) < 5e-5 else f"{pct(lo)} to {pct(hi)}"


def span_size(conf: dict, ids: tuple) -> str:
    """Range of the magnitudes of several relative differences that share a sign, for sentences that name the direction in words."""
    points = [H(conf, i).get("point") for i in ids]
    points = sorted(abs(p) for p in points if p is not None)
    if not points:
        return "n/a"
    return pct(points[0], 2, False) if points[-1] - points[0] < 5e-5 else f"{pct(points[0], 2, False).replace(' %', '')} to {pct(points[-1], 2, False)}"


def size(h: dict) -> str:
    """Magnitude of a relative difference with its interval, for sentences that name the direction in words: "2.1 % [1.7, 2.5]"."""
    if h.get("point") is None or h["kind"] not in RELATIVE:
        return est(h)
    ci = h.get("ci95")
    flip = h["point"] < 0
    text = pct(abs(h["point"]), 2, False)
    if ci:
        lo, hi = (-ci[1], -ci[0]) if flip else (ci[0], ci[1])
        text += " " + ci_pct([lo, hi], 2, False)
    return text


def verb(h: dict, down: str, up: str) -> str:
    """The word for the direction of a relative difference, so that a sentence never names a direction the estimate does not have."""
    return down if (h.get("point") or 0.0) <= 0 else up


def finding(conf: dict, ids: tuple, confirmed: str, title: str, topic: str) -> str:
    """A summary item: the affirmative sentence when every hypothesis behind it was confirmed; otherwise the neutral topic and the tally of verdicts."""
    if all_confirmed(conf, ids):
        return f"**{title}** {confirmed}"
    if any(v not in DONE for v in verdicts(conf, ids)):
        return f"**{topic}:** no verdict yet ({tally(conf, ids)})."
    return f"**{topic}:** the hypotheses did not all come out as stated ({tally(conf, ids)}). The results section gives each estimate."


def side(ci) -> str | None:
    """Where a 95 % interval of a relative difference lies: "better" (below zero), "worse" (above zero) or "level" (it includes zero)."""
    if not ci or ci[0] is None or ci[1] is None:
        return None
    return "better" if ci[1] < 0 else "worse" if ci[0] > 0 else "level"


def flipped(entry: dict) -> str:
    """Magnitude of a stored relative difference whose interval lies on one side of zero, with the interval turned to match: "0.23 % [0.12, 0.33]"."""
    a, b = sorted(abs(v) for v in entry["relative_ci95"])
    return f"{pct(abs(entry['relative']), 2, False)} {ci_pct([a, b], 2, False)}"


ONE_FRAME_POLICIES = ("gain_h8", "gain_h8_mlp", "mvselect_stale", "sharma_reacquire", "last_frame_salience", "random_alive", "round_robin", "fixed_camera",
                      "fixed_switch_on_death")


def rule_beats_rotation(conf: dict) -> bool:
    rule = ((conf.get("descriptive") or {}).get("selectors_vs_rotation_k1") or {}).get("last_frame_salience") or {}
    return side(rule.get("relative_ci95")) == "better"


def rule_sentence(conf: dict, data=None) -> str:
    """What the hand-written rule that follows the last sighting did, where its interval against the rotation lies below zero; empty otherwise.

    Once further training runs are stored the sentence is written from every run (``report_replication.rule_summary``)."""
    rep = R.load(data)
    if rep is not None:
        return R.rule_summary(rep)
    if not rule_beats_rotation(conf):
        return ""
    sel = conf["descriptive"]["selectors_vs_rotation_k1"]
    rule = sel["last_frame_salience"]
    below = [k for k in ONE_FRAME_POLICIES if side((sel.get(k) or {}).get("relative_ci95")) == "better"]
    lead = ("One deployable policy did beat taking turns, a hand-written rule called *follow the last sighting*," if below == ["last_frame_salience"] else
            "A hand-written rule, *follow the last sighting*, did beat taking turns,")
    text = f" {lead} by {flipped(rule)} (descriptive; no registered statement)"
    result = data.result("exploratory_rule_vs_selector.json") if data is not None else None
    direct = ((((result or {}).get("contrasts") or {}).get("gain_vs_rule") or {}).get("brier_now")) or {}
    if direct.get("relative_ci95") and direct["relative_ci95"][0] > 0:
        text += f"; in an exploratory comparison made after these results were known it was also ahead of the learned selector, by {flipped(direct)}"
    return text + "."


def selection_item(conf: dict, data=None) -> str:
    """Summary item on the learned selector. What it says about beating the rotation, about the two ports and about the plan's target is read from the stored
    contrasts, so that the sentence cannot claim a direction the intervals do not have."""
    ids = ("C5-1", "C5-2", "C5-3", "C5-4")
    c51 = H(conf, "C5-1")
    sel = (conf.get("descriptive") or {}).get("selectors_vs_rotation_k1") or {}
    gain = side(c51.get("ci95"))
    if gain == "better":
        title = "Learned selection beat taking turns by a fraction of a per cent."
        text = f"The gain selector was better than taking turns by {size(c51)}, inside the 1 % band registered as equivalence,"
    elif gain == "worse":
        title = "Learned selection stayed within 1 % of taking turns, on the worse side."
        text = f"The gain selector was worse than taking turns by {size(c51)}, inside the 1 % band registered as equivalence,"
    else:
        title = "Learned selection matched taking turns and did not beat it."
        text = f"The gain selector matched taking turns to within 1 % ({est(c51)})"
    text += f" and was better than the ports of two published selection methods by {span_size(conf, ('C5-2', 'C5-3'))}."
    ports = [(label, sel.get(key) or {}) for key, label in (("mvselect_stale", "MVSelect"), ("sharma_reacquire", "scheduler"))]
    if all(e.get("relative") is not None and e.get("relative_ci95") for _, e in ports):
        sides = [side(e["relative_ci95"]) for _, e in ports]
        shown = " and ".join(f"{pct(e['relative'])} {ci_pct(e['relative_ci95'])} ({label})" for label, e in ports)
        if sides == ["worse", "worse"]:
            text += f" Both ports were worse than taking turns (descriptive; no registered statement): {shown}."
        elif "better" not in sides:
            text += f" Neither port improved on taking turns (descriptive; no registered statement): {shown}."
        else:
            text += f" Against taking turns the ports stood at {shown}, descriptive contrasts with no registered statement."
    text += " A random choice of camera was worse than taking turns."
    text += rule_sentence(conf, data)
    met = (conf.get("continuation") or {}).get("met")
    if met is not None and conf.get("complete", True):
        text += " The plan's continuation target, registered for its first branch at one frame per step, was " + ("met." if met else "not met.")
    return finding(conf, ids, text, title, "Learned selection")


def control_rule(maps: dict) -> str:
    """Where policies that were not trained on the control recovered more of its gap than the trained selector: the hand-written rule (written only where it did on
    every control map) and the two ports, naming the development map; empty otherwise."""
    rows = []
    for m, v in maps.items():
        scores = v.get("brier_now") or {}
        lo, hi = scores.get("round_robin_alive"), scores.get("all_five")
        if None in (lo, hi) or abs(lo - hi) <= 1e-12 or v.get("recovered") is None:
            return ""
        shares = {k: (lo - scores[k]) / (lo - hi) for k in ("last_frame_salience", "sharma_reacquire", "mvselect_stale") if scores.get(k) is not None}
        rows.append((m, shares, v["recovered"]))
    if not rows or not all(s.get("last_frame_salience", -1.0) > g for _, s, g in rows):
        return ""
    share = lambda x: f"{100 * x:.0f}"                                     # noqa: E731
    rules = [share(s["last_frame_salience"]) for _, s, _ in rows]
    shown = rules[0] if len(set(rules)) == 1 else " and ".join(rules)
    where = {1: "on the control map", 2: "on both control maps"}.get(len(rows), f"on all {len(rows)} control maps")
    text = (f"The hand-written rule that follows the last sighting recovered more {where} ({shown} % against {' and '.join(share(g) for _, _, g in rows)} %, "
            "point estimates)")
    for key, label in (("sharma_reacquire", "the scheduler port"), ("mvselect_stale", "the MVSelect port")):
        ahead = [(m, s[key]) for m, s, g in rows if s.get(key) is not None and s[key] > g]
        if ahead:
            text += f", and so did {label} on " + " and ".join(f"`{m}` ({share(x)} %)" for m, x in ahead)
    if any(m == DEVELOPMENT_MAP for m, _, _ in rows):
        text += f"; `{DEVELOPMENT_MAP}` is the development map"
    return text + ". "


def control_item(control: dict | None, rule_better: bool = False, registered_only: bool = False, real: str = "") -> str | None:
    """Summary sentence on the positive control of the selector training; ``None`` while its runs are missing."""
    maps = (control or {}).get("maps") or {}
    if not control or not control.get("complete") or not maps:
        return None
    shares = [v["recovered"] for v in maps.values()]
    found = f"{100 * min(shares):.0f} to {100 * max(shares):.0f} %" if max(shares) - min(shares) > 0.005 else f"{100 * shares[0]:.0f} %"
    if control.get("passed"):
        return ("**The selector training finds a gain where one exists.** On a control task built on the same replays, in which one feed at a time reports every living "
                f"opponent, the same training recovered {found} of the gap between taking turns and reading all five feeds. " + control_rule(maps)
                + (real or (                                             # with further training seeds stored, the sentence comes from every seed
                    "The training can therefore find a gain that is large. On the real task, where little is to be gained, a hand-written rule found a small gain in "
                    "the registered run that the training did not find; the further training runs do not repeat that gain throughout." if registered_only else
                    "The training can therefore find a gain that is large. On the real task, where little is to be gained, it did not find the small part that a "
                    "hand-written rule found." if rule_better else "The null result on the real task is therefore not a failure of the training procedure.")))
    return ("**The positive control of the selector training failed.** On a control task in which the choice of camera matters by construction, the same training "
            f"recovered {found} of the available gain, below the registered half on at least one map. The selection results on the real task cannot be read as evidence "
            "about selection itself.")


def count_words(hs: list) -> str:
    """"26 were confirmed, none refuted and 6 stayed inconclusive", for a list of hypotheses."""
    word = lambda n: "none" if n == 0 else str(n)                                              # noqa: E731
    vs = [h["verdict"] for h in hs]
    return f"{word(vs.count('CONFIRMED'))} were confirmed, {word(vs.count('REFUTED'))} refuted and {word(vs.count('INCONCLUSIVE'))} stayed inconclusive"


def video_counts(hs: list) -> str:
    """The tally of the addendum's verdicts in one sentence; hypotheses and manipulation checks are counted apart, as in the main protocol."""
    main, checks = [h for h in hs if h["group"] != CHECKS], [h for h in hs if h["group"] == CHECKS]
    text = f"Of the {len(main)} hypotheses registered for video, {count_words(main)}"
    if checks:
        text += f"; of the {plural(len(checks), 'manipulation check')}, {count_words(checks)}"
    return text + "."


def kept_entry(visual: dict, config: str) -> dict:
    """Stored share of the label tokens' improvement over the prior that video keeps in one acquisition setting (``{}`` if absent)."""
    block = ((visual.get("descriptive") or {}).get("against_reference_tracks") or {}).get(f"priv_full__{config}") or {}
    return block.get("share_of_reference_improvement_over_prior") or {}


def kept_share(visual: dict, config: str) -> str:
    share = kept_entry(visual, config)
    return "" if share.get("point") is None else f"{pct(share['point'], 1, False)} {ci_pct(share.get('ci95'), 1, False)}"


def v5_caveats(v5: dict) -> str:
    """What weakens the verdict on the share that video keeps, read from the stored result."""
    notes = []
    if narrow(v5):
        notes.append("its interval clears one half narrowly")
    if v5.get("t_interval_available") is False:
        notes.append("the statistic has no per-match interval, so the verdict rests on the bootstrap interval alone")
    dev = (v5.get("development") or {}).get("point")
    if dev is not None:
        notes.append(f"the bound of one half was set after the development map had shown {pct(dev, 0, False)}")
    return "; ".join(notes)


def perception_cost(v3: dict, v4: dict) -> str:
    """Video against label tokens of the same frames, in words chosen by the estimates."""
    if v3.get("point") is None:
        return ""
    text = f"It scores {size(v3)} {verb(v3, 'better', 'worse')} than the same design fed label tokens at one frame per step"
    if v4.get("point") is not None:
        text += f" and {size(v4)} {verb(v4, 'better', 'worse')} with all five feeds"
    return text + f" (`V3`{outcome(v3)}{'; ' if outcome(v3) or outcome(v4) else ', '}`V4`{outcome(v4)})"


VERDICT_WORDS = {"CONFIRMED": "confirmed", "REFUTED": "refuted", "INCONCLUSIVE": "inconclusive"}


def lower_label(h: dict) -> str:
    return h["label"][:1].lower() + h["label"][1:]


def open_video(hs: list) -> str:
    """The addendum's statements that were not confirmed, named with their labels, hypotheses before manipulation checks; empty if all were confirmed."""
    parts = []
    for verdict, word in (("INCONCLUSIVE", "Inconclusive"), ("REFUTED", "Refuted")):
        main = [h for h in hs if h["verdict"] == verdict and h["group"] != CHECKS]
        checks = [h for h in hs if h["verdict"] == verdict and h["group"] == CHECKS]
        named = lambda items: ", ".join(f"`{h['id']}` ({lower_label(h)})" for h in items)       # noqa: E731
        if main and checks:
            parts.append(f"{word} on video: {named(main)}; among the manipulation checks, {named(checks)}.")
        elif main or checks:
            parts.append(f"{word} on video: {named(main or checks)}.")
    return (" " + " ".join(parts)) if parts else ""


def video_part(visual: dict | None, ids: tuple) -> str:
    """"on video `V18` confirmed; `V19` inconclusive": the verdicts of the addendum's counterparts, grouped by verdict; empty without the addendum."""
    if not visual or not visual.get("hypotheses"):
        return ""
    groups = {}
    for i in ids:
        groups.setdefault(VERDICT_WORDS.get(H(visual, i)["verdict"], "no verdict"), []).append(f"`{i}`")
    return "on video " + "; ".join(f"{', '.join(v)} {k}" for k, v in groups.items())


def video_statements(visual: dict, ids: tuple) -> str:
    """The addendum's statements with estimate, the Student-t interval where its rule uses one, and verdict."""
    out = []
    for i in ids:
        h = H(visual, i)
        t_ci = f", Student-t {ci_pct(h['t_ci95'])}" if h.get("t_interval_available") and h.get("t_ci95") else ""
        out.append(f"`{i}` {lower_label(h)}: {est(h)}{t_ci}, {VERDICT_WORDS.get(h['verdict'], 'no verdict')}")
    return "; ".join(out)


def video_frames(visual: dict | None) -> str:
    """The addendum's two frame-saving statements in words; `V18` is qualified where the persistence rule on video scores no better than the prior."""
    if not visual or not visual.get("hypotheses"):
        return ""
    v18, v19 = H(visual, "V18"), H(visual, "V19")
    if v18.get("point") is None and v19.get("point") is None:
        return ""
    text = f"On video, matching the memoryless observer fed all five feeds (`V19`) came out {VERDICT_WORDS.get(v19['verdict'], 'without a verdict')} ({est(v19)})"
    rule, prior = table_row(visual, ("persistence", "all_five", 5, 1)), table_row(visual, ("prior", "no_observation", 0, 1))
    if v18["verdict"] == "CONFIRMED" and v18.get("censored_at_lowest_cost") and rule and prior and rule["brier_now"] >= prior["brier_now"]:
        text += ("; matching the persistence rule (`V18`) was confirmed at the lowest rate tested only because on video that rule, fed all five feeds, scores no better "
                 f"than the prior ({score(rule['brier_now'])} against {score(prior['brier_now'])})")
    else:
        text += f"; matching the persistence rule (`V18`) came out {VERDICT_WORDS.get(v18['verdict'], 'without a verdict')} ({est(v18)})"
    return text + "."


def perception_case(visual: dict) -> str:
    """The plan's day-14 sentence for a visual system behind the visible-token diagnostic, quoted in full, and how this report answers it."""
    v2 = H(visual, "V2")
    open_memory = [h["id"] for h in visual["hypotheses"] if h["group"] in ("Memory", "Frame efficiency") and h["verdict"] != "CONFIRMED"]
    text = ("The plan's text for day 14 names this case: \"If the visual system fails while the visible-token diagnostic succeeds, the bottleneck is perception. "
            "Increase effective resolution, retain patch tokens, or train a small detection/region head from audited labels. Describe that work as the new focus instead "
            "of claiming memory gains.\" " + ("Here the visual system does not fail (it beats the prior, `V2`) but falls behind the label tokens. "
                                              if v2["verdict"] == "CONFIRMED" else "Here the visual system falls behind the label tokens. ")
            + "This report states its memory results for label tokens and names perception as what limits the system on video")
    if open_memory:
        text += ", where the memory statements " + R.both([f"`{i}`" for i in open_memory]) + " were not confirmed"
    return text + "."


def visual_item(visual: dict | None) -> str | None:
    """Summary sentence on the visual track, worded by the verdicts of its addendum; ``None`` while it has not been run."""
    if not visual or not visual.get("hypotheses"):
        return None
    hs = visual["hypotheses"]
    if any(h["verdict"] not in DONE for h in hs):
        return "**From pixels:** no verdict yet."
    v2, v3, v4, v5 = (H(visual, i) for i in ("V2", "V3", "V4", "V5"))
    matches = sum((visual.get("test_matches") or {}).values())
    counts = f"{video_counts(hs)[:-1]} (one confirmatory map, {matches} held-out matches, no correction for the number of statements).{open_video(hs)}"
    if v2.get("point") is None or v5.get("point") is None:
        return f"**From pixels:** {counts}"
    cost = perception_cost(v3, v4)
    if cost:
        limited = v3["verdict"] == v4["verdict"] == "CONFIRMED" and v3["point"] > 0
        cost = " " + cost + (": with this encoder and frame size, perception is what limits the system." if limited else ".")
    five = kept_share(visual, "all_five_k5e1")
    also = f"; with all five feeds it kept {five}" if five else ""
    notes = v5_caveats(v5)
    if v2["verdict"] == v5["verdict"] == "CONFIRMED":
        point5 = kept_entry(visual, "all_five_k5e1").get("point")
        firm = not narrow(v5) and (point5 is None or point5 > (v5.get("bound") or 0.5))
        title = "From pixels, more than half of the improvement survives." if firm else "From pixels, about half of the improvement survives."
        return (f"**{title}** On the one confirmatory map with frames, an observer that reads the purchased frames through a frozen encoder "
                f"{verb(v2, 'lowered', 'raised')} the Brier score of the prior by {size(v2)} at one frame per step (`V2`) and kept {est(v5)} of the improvement that label "
                f"tokens of the same frames give (`V5`{': ' + notes if notes else ''}){also}.{cost} {counts}")
    return ("**From pixels:** on the one confirmatory map with frames, an observer that reads the purchased frames through a frozen encoder differs from the prior by "
            f"{est(v2)} at one frame per step (`V2` {D.VERDICTS[v2['verdict']][2].lower()}) and keeps {est(v5)} of the improvement that label tokens give "
            f"(`V5` {D.VERDICTS[v5['verdict']][2].lower()}; registered: more than half{'; ' + notes if notes else ''}){also}.{cost} {counts}")


# ----------------------------------------------------------------------------------------------------------------------
def tiles(doc: D.Doc, conf: dict, visual: dict | None) -> None:
    items = []
    h, other = H(conf, "C3-2"), H(conf, "C3-1")
    if h.get("point") is not None:
        value, interval = stat_text(h)
        fold = f"{h['fold_fewer_frames']:.0f}× fewer than the 20 frames/s it replaces · " if h.get("fold_fewer_frames") else ""
        also = f" · to match a persistence tracker, a different system: {' '.join(stat_text(other))}" if other.get("point") is not None else ""
        items.append({"value": value, "label": "enough for the observer with memory to match the same network without memory fed all five feeds",
                      "sub": f"{fold}interval {interval} · {agreement(h)} maps{also}"})
    h, a2 = H(conf, "C2b-2"), H(conf, "C2a-2")
    if h.get("point") is not None:
        sub = f"95 % interval {ci_pct(h.get('ci95'), 1)} · {agreement(h)} maps"
        ref = recurrent_reference(conf)
        if ref and ref["rows"]["gru5"]["brier_now"] > ref["rows"]["frame5"]["brier_now"]:
            sub += (f" · a weak reference: the recurrent state alone scores worse than the same network without memory ({score(ref['rows']['gru5']['brier_now'])} "
                    f"against {score(ref['rows']['frame5']['brier_now'])})")
            if a2.get("point") is not None:
                sub += f"; the evidence memory against that network: {pct(a2['point'], 1)} {ci_pct(a2.get('ci95'), 1)}"
        items.append({"value": pct(h["point"], 1), "label": "Brier score with the evidence memory, against a recurrent state alone, both fed all five feeds", "sub": sub})
    h = H(conf, "C4-1")
    if h.get("point") is not None:
        target = (conf.get("continuation") or {}).get("required_relative_brier_reduction") or 0.05
        items.append({"value": pct(h["point"], 1), "label": "all that complete information gains over taking turns at one frame per step",
                      "sub": f"registered target for a learned selector: −{100 * target:.0f} % against the rotation and the strongest adapted learned selector · "
                             f"interval {ci_pct(h.get('ci95'), 1)}"})
    h = H(conf, "C5-1")
    if h.get("point") is not None:
        items.append({"value": pct(h["point"], 2), "label": "learned gain selector against taking turns (negative: better)",
                      "sub": f"registered as an equivalence within ±1 % · interval {ci_pct(h.get('ci95'), 2)}"})
    if items:
        doc.tiles(items)


VIDEO_VERDICT = {"CONFIRMED": "was confirmed as well", "REFUTED": "was refuted", "INCONCLUSIVE": "stayed inconclusive"}


def frames_item(conf: dict, visual: dict | None) -> str:
    """The summary item on frames saved: like for like first, the persistence tracker as a comparison between systems, the error profiles at the matched rates,
    and the verdict of the corresponding statement on video."""
    e1, e2 = H(conf, "C3-1"), H(conf, "C3-2")
    text = ""
    if e2.get("point") is not None:
        fold = f", {e2['fold_fewer_frames']:.0f} times fewer frames" if e2.get("fold_fewer_frames") else ""
        text = (f"With label tokens, the observer with memory matched the same network without memory fed all five feeds (20 frames per second) at {est(e2)}{fold} "
                f"({agreement(h=e2).replace('/', ' of ')} maps agree).")
    if e1.get("point") is not None:
        text += f" It matched a persistence tracker fed all five feeds, a different system that reads less of each frame, at {est(e1)}."
    said = [f"against {what} it is {profile_text(p)}" for what, p in (("the memoryless network", profile(conf, e2)), ("the tracker", profile(conf, e1)))
            if p and profile_text(p)]
    if said:
        text += " Equal scores hide different errors (at the tested rates on either side of each match): " + "; ".join(said) + "."
    if visual and visual.get("hypotheses"):
        text += f" On video the corresponding statement (`V19`) {VIDEO_VERDICT.get(H(visual, 'V19')['verdict'], 'has no verdict yet')}."
    return finding(conf, ("C3-1", "C3-2"), text.strip(), "Memory saves frames.", "Frames saved by memory")


def weak_clause(conf: dict) -> str:
    """The summary's caveat on the recurrent-only reference, written only where, with all five feeds, it scores worse than the network without memory."""
    ref = recurrent_reference(conf)
    if not ref or ref["rows"]["gru5"]["brier_now"] <= ref["rows"]["frame5"]["brier_now"]:
        return ""
    a2 = H(conf, "C2a-2")
    text = (" The recurrent state alone is a weak reference as trained: with all five feeds it scores worse than the same network without memory "
            f"(on {ref['worse_maps']} of {ref['maps']} maps)")
    if a2["verdict"] == "CONFIRMED" and (a2.get("point") or 0) < 0:
        text += f", which the main observer in turn beats by {size(a2)} (`C2a-2`)"
    return text + "."


def source_item(conf: dict) -> str:
    """The summary item on where the skill comes from: what remains with every sighting withheld (descriptive), what `C6-1` sums, and `C6-2`."""
    kept = sightings_kept(conf)
    text, much = "", False
    if set(kept) == {"rotation", "all_five"}:
        much = min(v["kept"] for v in kept.values()) >= 0.25
        text = (f"With every purchased frame that showed an opponent withheld, the observer keeps {pct(kept['rotation']['kept'], 0, False)} of its improvement over the "
                f"prior at one frame per step and {pct(kept['all_five']['kept'], 0, False)} with all five feeds (point estimates, descriptive)")
        blind = [kept[t]["blind"] for t in ("rotation", "all_five")]
        if all(b is not None and b > 0 for b in blind):
            text += f"; with no frame at all it reaches {pct(blind[0], 0, False)} and {pct(blind[1], 0, False)} of those improvements"
        text += ". "
    facts = never_seen_facts(conf)
    if facts:
        text += (f"Summed over the map, the observer fed one frame per step by taking turns improves on the prior more on opponents nobody has seen in the round, who make up {pct(facts['cells'], 0, False)} "
                 f"of the region-steps that hold an opponent, than on opponents in view or seen within the last two seconds (`C6-1`); per opponent the gain is "
                 f"{facts['larger']} in view (Brier score {facts['in_view'][0]:.2f} to {facts['in_view'][1]:.2f}) than never seen ({facts['never'][0]:.2f} to "
                 f"{facts['never'][1]:.2f}). One reading, examined on the development map only, is that the teammates' own positions serve as context. ")
    text += "The additional frames of complete information help mostly for opponents in view now or within the last two seconds (`C6-2`)."
    title = "Much of the skill does not depend on sightings." if much else "Where the skill comes from."
    return finding(conf, ("C6-1", "C6-2"), text, title, "Source of the skill")


def kinds_note(conf: dict) -> str:
    """Which hypotheses state an equivalence or a limit rather than a gain, and the plan's continuation target, which is not one of them."""
    eq = [h for h in findings(conf) if h["kind"] == "within"]
    lim = [h for h in findings(conf) if h["kind"] == "above"]
    named = lambda hs: R.both([f"`{h['id']}`" for h in hs])        # noqa: E731
    groups = []
    if eq:
        groups.append(named(eq) + f" an equivalence to within ±{pct(eq[0].get('bound') or 0.01, 0, False)}")
    if lim:
        groups.append(named(lim) + f" a gain smaller than {pct(abs(lim[0].get('bound') or 0.05), 0, False)}")
    text = ""
    if groups:
        text = f" {R.count(len(eq) + len(lim)).capitalize()} of them state an equivalence or a limit, not a gain (" + "; ".join(groups) + ")."
    cont = conf.get("continuation") or {}
    if "met" in cont and conf.get("complete", True):
        text += (" The plan's continuation target, which is not one of the hypotheses, was "
                 + ("met." if cont["met"] else "not met, so the parts of the plan's gates and claim that rest on selection are not met."))
    return text


def section_summary(doc: D.Doc, data) -> bool:
    conf = data.confirm
    if conf is None:
        return False
    doc.h2("Summary", "summary")
    rep = R.load(data)
    per_map = "one registered training run per map" if rep is not None else "one run per map"
    maps = scored_maps(conf)
    matches = scored_count(conf, "test_matches")
    done = [h["verdict"] for h in findings(conf)]
    pending = any(v not in DONE for v in done)
    doc.p("The method of the research plan (a planning document that is not part of the repository) was developed on one map. Its code, its hypotheses and the rule that decides each of "
          f"them were then frozen, and the claims below were tested on {len(maps)} other map{'s' if len(maps) != 1 else ''} ({matches} held-out matches), {per_map}, with "
          "privileged label tokens standing in for perception. The verdicts come from one analysis of the complete set; the results of the first finished map had been "
          "read on their own before that, as the limitations of the report describe. "
          + ("**This build is incomplete: some hypotheses have no verdict yet.**" if pending else
             f"All {len(done)} hypotheses came out as stated; none was refuted and none stayed inconclusive." if done and all(v == "CONFIRMED" for v in done) else
             f"Of the {len(done)} hypotheses, {sum(v == 'CONFIRMED' for v in done)} came out as stated, "
             + {0: "none was refuted", 1: "1 was refuted"}.get(done.count("REFUTED"), f"{done.count('REFUTED')} were refuted") + " and "
             + ("none" if not done.count("INCONCLUSIVE") else str(done.count("INCONCLUSIVE"))) + " stayed inconclusive.")
          + ("" if pending else kinds_note(conf)))
    tiles(doc, conf, data.visual)
    selection = selection_item(conf, data)
    trackers = tracker_sentence(conf)
    items = [
        frames_item(conf, data.visual),
        finding(conf, ("C2b-1", "C2b-2", "C2b-3", "C2b-4"),
                f"An explicit record of what was seen, where and how long ago lowered the Brier score by {span_size(conf, ('C2b-1', 'C2b-2'))} against a recurrent state "
                f"alone ({span_size(conf, ('C2b-3', 'C2b-4'))} when the record is learned from a random start)." + weak_clause(conf),
                "The kind of memory matters.", "Kind of memory"),
        finding(conf, ("C2c-1", "C2c-2", "C2c-3", "C2c-4"),
                f"The learned observer as a whole scored {span_size(conf, ('C2c-1', 'C2c-2', 'C2c-3', 'C2c-4'))} better than two tuned classical trackers, which read "
                "less of each frame (a comparison between systems)." + (" " + trackers if trackers else ""),
                "The learned observer beats two classical trackers, as a system.", "Classical trackers"),
        finding(conf, ("C4-1", "C4-1b"),
                f"Reading all five feeds {verb(H(conf, 'C4-1'), 'lowered', 'raised')} the Brier score of taking turns by {size(H(conf, 'C4-1'))}, and "
                f"{verb(H(conf, 'C4-1b'), 'lowered', 'raised')} it by {size(H(conf, 'C4-1b'))} when each side had an observer fine-tuned for it. A selector that chooses "
                "before it sees cannot be expected to gain more than complete information does. So, with the observer held fixed, the registered form of the plan's "
                "target (a Brier score 5 % below that of the strongest adapted learned selector and of the rotation) was not to be expected of any such selector.",
                "Which camera is read hardly matters.", "Room for selection"),
        selection,
        source_item(conf),
        finding(conf, ("C7-2", "C7-3", "C7-5a", "C7-5b", "C7-6", "C7-7"),
                f"Withholding the purchased frames that showed an opponent cost {size(H(conf, 'C7-2'))} more than withholding the same number of time-matched frames without "
                "a sighting; more than a quarter of that damage fell on opponents that were out of view at that moment but had been seen earlier; and delivering old "
                f"frames in a shuffled order made later predictions worse ({est(H(conf, 'C7-5a'))} with all five feeds).",
                "What was seen is retained and used.", "Retained evidence"),
    ]
    state = R.rule_state(rep) if rep is not None else ("repeated" if rule_beats_rotation(conf) else "")
    control = control_item(conf.get("control"), state == "repeated", state == "registered_only", R.control_clause(rep) if rep is not None else "")
    if control:
        items.insert(items.index(selection) + 1, control)
    pixels = visual_item(data.visual)
    if pixels:
        items.append(pixels)
    if rep is not None:
        items.append(R.summary_item(rep))
    doc.ul(items)
    refuted = [h for h in findings(conf) if h["verdict"] == "REFUTED"]
    open_ = [h for h in findings(conf) if h["verdict"] == "INCONCLUSIVE"]
    tight = [h for h in findings(conf) if narrow(h)]
    if refuted or open_ or tight:
        parts = []
        if refuted:
            parts.append("Refuted: " + "; ".join(f"`{h['id']}` ({h['label']}: {' '.join(stat_text(h))})" for h in refuted) + ".")
        if open_:
            parts.append("Inconclusive: " + "; ".join(f"`{h['id']}` ({h['label']}: {' '.join(stat_text(h))}, {agreement(h)} maps)" for h in open_) + ".")
        if tight:
            parts.append("Decided narrowly (the interval end that decides the verdict lies closer to the bound than a tenth of the interval's width): "
                         + "; ".join(f"`{h['id']}` ({h['label']}: {' '.join(stat_text(h))}, {D.VERDICTS[h['verdict']][2].lower()})" for h in tight) + ".")
        title = "Hypotheses that did not come out as stated" if refuted or open_ else "Hypotheses decided narrowly"
        doc.callout(title + (", or only narrowly" if tight and (refuted or open_) else ""), " ".join(parts), kind="warn")
    return True


# ----------------------------------------------------------------------------------------------------------------------
def status(conf: dict, ids: tuple, yes: str = "MET", no: str = "NOT MET") -> str:
    vs = verdicts(conf, ids)
    if any(v not in DONE for v in vs):
        return "{PENDING}"
    return "{" + (yes if all(v == "CONFIRMED" for v in vs) else no) + "}"


def section_claim(doc: D.Doc, data) -> bool:
    conf = data.confirm
    if conf is None:
        return False
    doc.h2("The plan's gates and claim, part by part", "claim")
    doc.p("For the fourteenth day the plan names five conditions and what to do under each; this report groups the plan's day-14 conditions into four gates. The plan "
          "also wrote out the claim the work would have to earn. Both are answered here from the confirmatory results; the hypotheses named in the last column carry "
          "the numbers.")
    visual = data.visual
    vis_note, vis_status = "Visual track not evaluated in this build.", "{NO DATA}"
    if visual:
        hs = visual["hypotheses"]
        v2, v3, v4, v5 = (H(visual, i) for i in ("V2", "V3", "V4", "V5"))
        if any(h["verdict"] not in DONE for h in hs):
            vis_status, vis_note = "{PENDING}", "The hypotheses of the addendum have no verdict yet."
        elif None in (v2.get("point"), v3.get("point"), v5.get("point")):
            vis_status = f"{sum(h['verdict'] == 'CONFIRMED' for h in hs)} of {len(hs)} confirmed"
            vis_note = ("See the visual-track section: the hypotheses of the addendum compare frames read by a frozen encoder with the label tokens. " + video_counts(hs)
                        + open_video(hs))
        else:
            # the plan's gate has two parts: the temporal model beats suitable priors, and the visual representation preserves useful evidence
            notes, five = v5_caveats(v5), kept_share(visual, "all_five_k5e1")
            behind = v3["verdict"] == "CONFIRMED" and v3["point"] > 0
            vis_note = (f"On the one confirmatory map with frames, the temporal model beats the prior: one frame per step {verb(v2, 'lowers', 'raises')} its Brier score "
                        f"by {size(v2)} (`V2`{outcome(v2)}). The representation preserves part of the evidence: video keeps {est(v5)} of the improvement that label "
                        f"tokens of the same frames give (`V5`{': ' + notes if notes else ''})" + (f", and {five} with all five feeds" if five else "") + ". "
                        + perception_cost(v3, v4) + (". " + perception_case(visual) + " " if behind else ". ") + video_counts(hs) + open_video(hs))
            beats = {"CONFIRMED": "{MET}", "REFUTED": "{NOT MET}"}.get(v2["verdict"], "not settled")
            keeps = {"CONFIRMED": "about half, narrowly" if narrow(v5) else "more than half", "REFUTED": "less than half"}.get(v5["verdict"], "not settled")
            vis_status = f"beats the prior {beats} · evidence kept: {keeps}"
    cont = conf.get("continuation") or {}
    complete = bool(conf.get("complete", True))                 # every confirmatory map is in the result file
    cont_status = "{NO DATA}" if "met" not in cont else "{PENDING}" if not complete else ("{MET}" if cont["met"] else "{NOT MET}")
    c51, c41, c43 = H(conf, "C5-1"), H(conf, "C4-1"), H(conf, "C4-3")
    clair = ((conf.get("descriptive") or {}).get("selectors_vs_rotation_k1") or {}).get("clairvoyant_1step") or {}
    named = hindsight = ""
    if clair.get("relative") is not None and clair.get("relative_ci95"):
        named = (f"Buying one frame per step, the clairvoyant one-step query scores {pct(clair['relative'])} {ci_pct(clair['relative_ci95'])} against the rotation (a "
                 "descriptive contrast: the protocol registers no statement on it). ")
        hindsight = "in hindsight " + ("{MET}" if clair["relative_ci95"][1] < 0 else "{NOT MET}") + " · " if complete else ""
    audit = ((((data.result("gain_audit_priv_full_de_dust2.json") or {}).get("splits") or {}).get("val") or {}).get("horizon_8") or {}).get("selector") or {}
    inspected = predicted = ""
    if audit.get("pearson_predicted_vs_realised") is not None:
        value = audit["pearson_predicted_vs_realised"]
        r = f"{value:.2f}"
        r = "0.00" if r in ("-0.00", "0.00") else r.replace("-", "−")
        if abs(value) < 0.1:
            inspected = (" The plan asks for an inspection where an oracle improves and a learned selector does not: on validation matches of the development map the "
                         f"selector's predicted gains correlate with the realised ones at r = {r}, so this selector does not predict the gain from the permitted history "
                         "(the audit is in the development section).")
            predicted = f" · gain not predicted from the permitted history (r = {r}, development map)"
        else:
            inspected = (" The plan asks for an inspection where an oracle improves and a learned selector does not: on validation matches of the development map the "
                         f"selector's predicted gains correlate with the realised ones at r = {r} (the audit is in the development section).")
    if c41["verdict"] not in DONE:
        headroom = "{PENDING}"
    else:
        headroom = "causal headroom " + {"CONFIRMED": "below the plan's 5 %", "REFUTED": "above the plan's 5 %"}.get(c41["verdict"], "not settled")
    memsel = (f"Memory: {span(conf, ('C2b-1', 'C2b-2'))} against a recurrent state, {span(conf, ('C2c-1', 'C2c-2', 'C2c-3', 'C2c-4'))} against classical trackers. "
              f"Selection: gain selector against the rotation {est(c51)}.")
    if not headline_kept(conf):
        memsel += (" The plan's text for day 14 names this case: \"If memory helps but selection does not, the evidence-retention study can still become a useful "
                   "project. The honest revised contribution would be a measured account of when persistent memory saves observations and why adaptive camera choice "
                   "adds little. Do not keep the original headline after a failed test.\" The subtitle of this report states that contribution, and the plan's working "
                   "headline is not kept.")
    rows = [
        ["All five feeds against a single feed", f"All five feeds {verb(H(conf, 'C1'), 'lower', 'raise')} the Brier score of a single feed by {size(H(conf, 'C1'))}.",
         status(conf, ("C1",)), "`C1`"],
        ["Clairvoyant query against round robin; oracle against learned selector",
         f"{named}It scores {size(c43)} {verb(c43, 'better', 'worse')} than reading all five feeds (`C4-3`{outcome(c43)}). Its choice is conditioned on the label; where "
         "it beats complete information it shows that the choice of frame can carry label information, not that a causal selector has room. The causal headroom is "
         f"what all five feeds add over the rotation: {est(c41)} (`C4-1`{outcome(c41)}).{inspected}",
         hindsight + headroom + predicted, "`C4-3`, `C4-1`"],
        ["Visual against visible tokens", vis_note, vis_status, "`V2` to `V5` (addendum)"],
        ["Memory against selection", memsel,
         "memory " + status(conf, ("C2b-1", "C2b-2", "C2c-1", "C2c-2", "C2c-3", "C2c-4")) + " selection " + cont_status, "`C2`, `C5`, `T`"],
    ]
    caption = ("The plan's day-14 conditions, grouped into four gates. *Met* refers to the plan's criterion, not to the verdicts of the hypotheses behind a gate, several "
               "of which state that something does not help")
    if cont.get("met") is False and complete:
        caption += "; selection is *not met* because the plan's continuation target `T` was not met"
    doc.table(["Gate", "Result on the confirmatory maps", "Status", "Hypotheses"], rows, align="llll",
              caption=caption + ". Where a gate has several parts the status names each, in words where the result is mixed.")
    if c51.get("point") is None:
        survive = "The comparison of the learned selector with the rotation is not in this result file."
    else:
        beats = {"better": f"and is better by {size(c51)}, inside that margin", "worse": f"and is worse by {size(c51)}, inside that margin"}.get(
            side(c51.get("ci95")), "and does not beat it")
        survive = say(c51, f"The gains are gains of memory. The learned selector adds next to nothing to them: it matches the rotation to within 1 % {beats}.",
                      ("The learned selector beats the rotation by more than the 1 % margin." if c51["point"] < 0 else
                       "The gains are gains of memory. The learned selector is worse than the rotation by more than the 1 % margin."),
                      "The gains are gains of memory. Whether the learned selector matches the rotation to within 1 % is not settled; it does not beat it by the target.")
        rep = R.load(data)
        if rep is not None:
            survive += R.claim_sentence(rep)
        elif rule_beats_rotation(conf):
            rule = conf["descriptive"]["selectors_vs_rotation_k1"]["last_frame_salience"]
            direct = (((data.result("exploratory_rule_vs_selector.json") or {}).get("contrasts") or {}).get("gain_vs_rule") or {}).get("brier_now") or {}
            survive += (f" One history-based baseline, the hand-written rule that follows the last sighting, does beat the rotation, by {flipped(rule)} (descriptive)"
                        + (f", and is ahead of the learned selector by {flipped(direct)} (exploratory)"
                           if direct.get("relative_ci95") and direct["relative_ci95"][0] > 0 else "") + ".")
    e1, e2 = H(conf, "C3-1"), H(conf, "C3-2")
    frames_text = (f"With label tokens it matches its own memoryless version fed all five feeds at {est(e2)} (like for like) and the all-feeds persistence tracker, a "
                   f"different system, at {est(e1)}.")
    on_video = video_frames(visual)
    if on_video:
        frames_text += " " + on_video
    frames_status = status(conf, ("C3-1", "C3-2"), "CONFIRMED", "NOT MET") + " with label tokens" + (" · " + video_part(visual, ("V18", "V19")) if on_video else "")
    evidence_ids = ("C7-2", "C7-3", "C7-5a", "C7-5b", "C7-6", "C7-7")
    kept = sightings_kept(conf)
    evidence_text = (f"Withholding sightings against withholding matched frames: {est(H(conf, 'C7-2'))}. Damage on opponents out of view but seen earlier, minus a quarter "
                     f"of the damage on all occupied region-steps: {est(H(conf, 'C7-6'))}. Old frames in a shuffled order: {est(H(conf, 'C7-5a'))} on later predictions.")
    if set(kept) == {"rotation", "all_five"} and all_confirmed(conf, evidence_ids):
        evidence_text += (" Sightings are used and retained, and they explain part of the gain: with every one withheld the observer still keeps "
                          f"{pct(kept['rotation']['kept'], 0, False)} of its improvement over the prior at one frame per step (descriptive).")
    retained = ("V29", "V30", "V31", "V32")
    if visual and visual.get("hypotheses"):
        evidence_text += " On video: " + video_statements(visual, retained) + "."
    evidence_status = (status(conf, evidence_ids, "CONFIRMED", "NOT MET") + " with label tokens"
                       + (" · " + video_part(visual, retained) if visual and visual.get("hypotheses") else ""))
    priors = "Every score is compared with a side-and-time prior fitted on training matches; no registered statement of the main protocol tests this part of the claim."
    dec = ((conf.get("decomposition") or {}).get("round_robin_k1_vs_prior") or {}).get("relative_total") or {}
    if dec.get("point") is not None and dec.get("ci95"):
        priors += f" Descriptively, one frame per step in rotation scores {pct(dec['point'])} {ci_pct(dec['ci95'])} against the prior"
        if set(kept) == {"rotation", "all_five"}:
            priors += (f"; with every purchased frame that showed an opponent withheld the observer keeps {pct(kept['rotation']['kept'], 0, False)} of its improvement "
                       f"over the prior ({pct(kept['all_five']['kept'], 0, False)} with all five feeds)")
        priors += "."
    c61, facts = H(conf, "C6-1"), never_seen_facts(conf)
    if facts:
        priors += say(c61, " `C6-1` uses the prior only to split that improvement by strata: summed over the map, more of it falls on opponents never seen, who hold "
                           f"{pct(facts['cells'], 0, False)} of the region-steps with an opponent ({est(c61)}).",
                      f" `C6-1` uses the prior only to split that improvement by strata: summed over the map, less of it falls on opponents never seen ({est(c61)}).",
                      f" `C6-1` uses the prior only to split that improvement by strata and does not settle where more of it falls ({est(c61)}).")
    rows = [
        ["reduces the acquired visual information needed for reliable state estimation", frames_text, frames_status],
        ["under a strictly causal replay protocol",
         "The replay environment enforces the contract and the tests in the section on leakage pass; an independent adversarial review found no leak in the scored path.",
         "see checks"],
        ["its gains survive history-based selection baselines", survive, cont_status],
        ["explained by retained evidence", evidence_text, evidence_status],
        ["rather than static map priors", priors, "descriptive"],
        ["or unselected-view leakage", "Unselected frames never reach the policy or the observer; deleting, perturbing or permuting them leaves every output unchanged (tests).",
         "see checks"],
    ]
    doc.table(["Part of the claim", "What the confirmatory runs show", "Status"], rows, align="lll",
              caption="The claim the plan asked the work to earn, split into its parts.")
    return True


# ----------------------------------------------------------------------------------------------------------------------
FROZEN_SCRIPTS = ("scripts/run_track.py", "scripts/confirm.py")


def changed_since_freeze(data) -> tuple | None:
    """Source files that differ from the freeze record or were added after it, as they stand when the report is built: ``(frozen files, other files)``.

    The same set of files and the same hash as the registry's ``source_hashes``; ``None`` without a freeze record.
    """
    recorded = (data.freeze or {}).get("source_hashes")
    if not recorded:
        return None
    files = sorted((data.root / "cs2ab").rglob("*.py")) + sorted((data.root / "scripts").glob("*.py"))
    now = {str(p.relative_to(data.root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    changed = sorted(name for name in set(now) | set(recorded) if now.get(name) != recorded.get(name))
    frozen = [name for name in changed if name.startswith("cs2ab/") or name in FROZEN_SCRIPTS]
    return frozen, [name for name in changed if name not in frozen]


def section_limits(doc: D.Doc, data) -> None:
    doc.h2("Limitations and disclosures", "limits")
    rep = R.load(data)
    dev = data.result("analysis_priv_full_de_dust2.json") or {}
    seeds = dev.get("seeds") or []
    measured = (f"Seed-to-seed variation was measured on the development map only ({len(seeds)} training seeds; see the subsection on training seeds there)."
                if len(seeds) > 1 else "Seed-to-seed variation was not measured in this build.")
    three = ("this study has them on the development map only." if len(seeds) >= 3 else
             f"this build has {plural(max(len(seeds), 1), 'seed')} on the development map and one on every confirmatory map.")
    matched = ("A comparison in which the learned observer is given the sightings alone exists for the development map only." if dev.get("input_matched") else
               "A comparison in which the learned observer is given the sightings alone was planned for the development map and is not part of this build.")
    alone = (((dev.get("memory") or {}).get("evgru_vs_evframe__round_robin_alive_k1e1") or {}).get("brier_now")) or {}
    if alone.get("relative") is None or not alone.get("relative_ci95"):
        simpler = "The observer with the evidence memory alone was compared with the main observer on the development map"
    else:
        lo, hi = alone["relative_ci95"]
        gap = f"the main observer's Brier score is {pct(alone['relative'])} {ci_pct(alone['relative_ci95'])} relative to it at one frame per step"
        simpler = ("The observer with the evidence memory alone performed " + ("slightly better than" if lo > 0 else "worse than" if hi < 0 else "as well as")
                   + f" the main observer on the development map ({gap})")
    c2d = (dev.get("protocol_contrasts") or {}).get("C2d-1") or {}
    later = ""
    if alone.get("relative") is not None and len(c2d.get("per_seed_relative") or []) > 1 and c2d.get("relative") is not None:
        later = (f" That figure comes from the one training seed that existed when the choice was made; with {len(c2d['per_seed_relative'])} seeds the difference on "
                 f"the development map is {pct(c2d['relative'])} {ci_pct(c2d.get('relative_ci95'))}")
        conf_d = [h for h in ((data.confirm or {}).get("hypotheses") or []) if h["id"] in ("C2d-1", "C2d-2") and h.get("point") is not None]
        if len(conf_d) == 2 and all(h.get("ci95") and h["ci95"][1] < 0 for h in conf_d):
            later += (f", and on the confirmatory maps the main observer was the better of the two, by {pct(abs(conf_d[0]['point']), 2, False)} and "
                      f"{pct(abs(conf_d[1]['point']), 2, False)}")
        later += "."
    wide = ("reported as exploratory in the memory section" if data.result("exploratory_wide_grid.json") else "whose result is not part of this build")
    paired = (" A second analysis was added after the pooled results of the seven maps had been read: the paired contrast between the gain selector and the "
              "hand-written rule that follows the last sighting (`scripts/exploratory_rule_vs_selector.py`), reported as exploratory in the selection section."
              if data.result("exploratory_rule_vs_selector.json") else "")
    folder = getattr(data, "reports", None)
    reviewed = " (`reports/review/REPLICATION_REVIEW.md`)" if folder is not None and (folder / "review" / "REPLICATION_REVIEW.md").exists() else ""
    again = (f" Last, every confirmatory map was trained {R.count(len(rep['seeds']) - 1)} more times by the registered command with other seeds, after the registered "
             f"results had been read (`scripts/exploratory_seed_replication.py`; section *{R.TITLE}*): an exploratory replication whose analysis and reading were "
             "written to the ledger before the first of those runs started. The script of that analysis and the code that writes its section were completed while the "
             "runs were under way, tested on the development map and on placeholder numbers that never entered the result files, and reviewed independently"
             f"{reviewed}; the review led to corrections before the analysis was run, and the analysis ran once, when every run was stored. What the section shows "
             "beyond the written specification is marked there. During the runs, a look at their progress displayed the scores of one stored row on each of two maps "
             "(an ablated observer that is given no frames); nothing was compared with them and nothing was changed because of them. The frozen analysis was not run "
             "again." if rep is not None else "")
    rewritten = (" The sentences on the hand-written rule (summary, selection section, table of the claim) and on the positive control, and the limitation on "
                 "training runs, are written from all training seeds; the code that words them for each outcome the further runs could have was completed before "
                 "their results were read. The registered numbers and verdicts stayed as they were." if rep is not None else "")
    fifth = ""
    if folder is not None and (folder / "review" / "FINAL_TEXT_REVIEW.md").exists():
        fifth = (" A fifth independent review compared the final text with the result files (`reports/review/FINAL_TEXT_REVIEW.md`). It found no number, sign, interval, "
                 "count or verdict that differs from its result file, and 18 places where the wording or an attribution said more than the results or named a "
                 "comparison imprecisely. They were corrected" + (" before the analysis of the further training runs was run" if rep is not None else "")
                 + (", together with the subtitle, which had kept the plan's working headline" if not headline_kept(data.confirm) else "")
                 + "; none of these corrections changes a number, a rule or a verdict.")
    release = (" After the analysis of the further training runs had been read, the text was changed once more, on 2026-12-03, for the public release: the title "
               f"(now *{PROJECT_TITLE}*; the working name was *CS2 Active Belief*), a qualifier in the memory section on the direction of `C2d-1` and `C2d-2`, which "
               "the further runs do not repeat, the wording that describes the reviews, and the references to the research plan, a planning document that is not "
               "part of the public repository. None of these changes alters a number, a rule or a verdict." if rep is not None else "")
    fifth += release
    k2 = (((((dev.get("selectors") or {}).get("k2") or {}).get("vs_round_robin") or {}).get("gain_h8") or {}).get("brier_now")) or {}
    moved = (f"the row of the gain selector at two frames per step changed, and its comparison with the rotation moved from +0.87 % to {pct(k2['relative'])} "
             f"{ci_pct(k2.get('relative_ci95'))}" if k2.get("relative") is not None else "the row of the gain selector at two frames per step changed")
    files = changed_since_freeze(data)
    if files is None:
        edited = "The scripts that write this report were edited after the freeze."
    else:
        frozen_changed, others = files
        edited = ("The scripts that write this report were edited after the freeze. When this report was built, "
                  + (f"{plural(len(others), 'source file')} differed from the freeze record or had been added after it, none of them part of the frozen code: "
                     + ", ".join(f"`{name}`" for name in others) + "." if others else "no source file outside the frozen code differed from the freeze record.")
                  + (" **Files of the frozen code differ from the record: " + ", ".join(f"`{name}`" for name in frozen_changed) + ".**" if frozen_changed else ""))
    control = ((data.confirm or {}).get("control") or {}).get("maps") or {}
    below = []
    for m, v in control.items():
        scores = v.get("brier_now") or {}
        lo, hi, rule = scores.get("round_robin_alive"), scores.get("all_five"), scores.get("last_frame_salience")
        if None not in (lo, hi, rule) and abs(lo - hi) > 1e-12 and (lo - rule) / (lo - hi) > v["recovered"]:
            below.append(f"`{m}`: {num(v['recovered'])} against {num((lo - rule) / (lo - hi))}")
    figures = [script for script, file in (("`scripts/export_region_map.py`", "region_map_de_dust2.json"),
                                           ("`scripts/exploratory_region_skill.py`", "exploratory_region_skill_priv_full_de_dust2.json")) if data.result(file)]
    added = (" Two figures of the development map were added as well: its regions with how often each holds an opponent in training matches, and, from one more run "
             f"of the stored observer on the test matches, where the frames lower the Brier score ({' and '.join(figures)}); both are descriptive."
             if len(figures) == 2 else "")
    one_run = (
        "**One training run per confirmatory map.** Each map got one run with seed 0. The plan asks for three training seeds for the final comparison; " + three
        + " The intervals resample test matches and rounds with the trained models held fixed, so "
        "they describe the test data and not the variation between training runs. " + measured + " This matters most for "
        "the equivalence statements (`C2d-1`, `C2d-2`, `C5-1`), whose ±1 % margin is of the same order as differences between training runs can be.")
    items = [
        R.limitation(rep) if rep is not None else one_run,
        "**The development map is not evidence.** `de_dust2` was used to design the method and its test split was scored many times. Its numbers are shown for comparison "
        "and for analyses that were run nowhere else; none of them carries a verdict.",
        "**What was known about the confirmatory maps before the freeze.** Label-table statistics that involve no model (how often a frame shows an opponent, how long "
        "sightings last, what a rotation would catch, whether a camera that stopped delivering frames ever delivers again) had been computed on all eight maps. No "
        "occupancy model, policy or diagnostic had been run on the seven confirmatory maps. One model had touched one of them: the perception adapter of the visual "
        "track for `de_mirage` was trained on that map's training matches, its detection metrics on validation matches were printed, and it was applied to every frame "
        "of that map (which uses no label), before the freeze. It plays no part in the privileged-token track, and the visual hypotheses were frozen separately afterwards.",
        "**The hypothesis list was rewritten with development results in view.** A second independent review, before the freeze, found statements that followed from "
        "other statements, a comparison against a handicapped reference, statistics that divide by a small difference and an evidence-removal condition that did not test "
        "what its text said. The list was rewritten, the directions of the learned-selection statements were set from development-map numbers, the selector's network "
        "was replaced after a positive control, the search grid of the classical trackers was widened three times (and twice more for the read-outs of the visual track), and fine-tuned specialist observers were added. All of this "
        "preceded the freeze and none of it used a confirmatory map; it is listed in `reports/review/FAIRNESS_REVIEW.md` and in the ledger.",
        "**Other choices made after looking at development results.** The evidence memory, the early-stopping rule and the sighting-forecast selectors were added during "
        "development. " + simpler + "; the main observer was kept as designed and "
        "the comparison was registered as an equivalence hypothesis." + later + " The threshold of the positive control (half of the available gain) was chosen after a short control "
        "run on the development map had been seen.",
        "**Rehearsals before the freeze.** Every command the frozen code had to run later (the confirmatory run, the control, the visual pipeline, the analyses) was "
        "run once on the development map with a short training budget and scored on validation matches only, to find defects before the code was fixed. Those "
        "runs are not results. One of them led to a change: on video the search ranges of the classical trackers ended on a lower edge, and they were extended.",
        "**The visual hypotheses were fixed with more in view than the main ones.** The addendum for the visual track was frozen after the main protocol had been run "
        "with label tokens on the same confirmatory map, and after the complete visual run on the development map. Its record lists what was known "
        "(`reports/PROTOCOL_VIS_DINO672_FULL.md`): every result on the development map, the label-token scores of the confirmatory map, and the detection quality of "
        "that map's perception adapter on validation frames. No observer, tracker, selector or diagnostic had been run on that map's frames. It is one map with a "
        "handful of test matches, no correction for the number of statements is applied, and a verdict there is weaker evidence than a verdict of the main protocol.",
        "**What happened after the freeze.** No file of the frozen code changed. One run was interrupted: the visual run on the development map was stopped by hand "
        "when another development job exhausted the machine's memory, and resumed from its stored rows and trained observers; from then on two jobs ran at a time "
        "instead of three and the order of the remaining runs changed. One analysis was added: a re-tuning of the classical trackers with wider search ranges "
        "(`scripts/exploratory_edges.py`), " + wide + "." + paired + added + again + " On the development map, eight stored rows of the two-frame budget still "
        "dated from before the freeze, one of them from a selector that had since been retrained; they were found from the code identity every row carries and "
        "recomputed with the frozen command (seven came out identical; " + moved + "). No row of a confirmatory map was affected. The script that analyses the "
        "development map (`scripts/analyze.py`, not part of the frozen code) was changed once, before the further training seeds of that map were stored: its tables use "
        "one training seed, and the other seeds enter the seed tables only. " + edited,
        "**One confirmatory map was read before the others.** The frozen analysis was run on `de_mirage` alone when that map had finished, about an hour after the "
        "freeze, and its statistics were read: they are the label-token side of the visual addendum, whose record lists them, and the label-token column of the "
        "visual section. The development analysis was later run on the same rows for that column. Of the other six maps only row counts, code identities and exit "
        "codes were looked at until all seven were stored, apart from training and validation lines in the log of the run on `de_ancient`, which the addendum's "
        "record lists; then the frozen analysis was run on the complete set. The exploratory re-tuning ran on each map after that map's protocol run; its picks on "
        "`de_mirage` were read at once, everything else when all maps were stored. No code and no hypothesis of the main protocol changed in between.",
        "**The text was written and corrected with results in view.** The paragraphs that read the visual verdicts were completed after those verdicts were known, and "
        "an independent review of a draft of this report (`reports/review/REPORT_REVIEW.md`) led to changes in wording, in how verdicts are counted and in what is "
        "disclosed. The rule that marks a verdict as *narrowly* decided (the deciding interval end within a tenth of the interval's width of the bound) was also set "
        "after the freeze, with the visual results known and before the pooled results of the seven maps existed; the protocol promises the remark and gives no "
        "number. After the pooled results of the seven maps had been read, the text was corrected where it no longer matched them (the recurrent state does add a "
        "little to the evidence memory; both ports are worse than the rotation; what the positive control shows); the result of the hand-written rule was added "
        "to the summary, the selection section and the table of the claim, with the exploratory contrast named above; the labels of two reduced visual inputs "
        "were corrected; the sentences that read the tables of input variants and of training seeds were written; and the diagram of the decision step was "
        "given a rendered image for the Markdown report. None of this changes a number, a rule or a verdict." + rewritten + fifth,
        "**Selection was tested with the observer held fixed.** The selectors feed an observer that was trained on a mixture of schedules and never on a schedule that "
        "depends on what was seen. Joint adaptation of observer and selector was tried on the development map only.",
        "**Classical trackers read less than the learned observer.** The persistence rule uses the sightings in a purchased frame, the transition filter the sightings "
        "and the camera player's pose; the learned observer reads the whole token. Comparisons with them are comparisons between systems. " + matched,
        "**Privileged tokens are an upper reference for perception.** The label tokens carry the region of each opponent annotated visible in the frame, together with the "
        "camera player's own position, heading, health, flash state and alive flag. Health is not shown anywhere in the released frames, so the tokens contain something "
        "a frame does not. Results on that track say what memory and selection are worth when perception is perfect; the visual track says how much survives a frozen "
        "encoder on small frames.",
        "**Checkpoints of the development map.** Its seed-0 observers were trained before the fixes that followed the first review. The fixes concern evaluation, "
        "cost accounting, tuning and provenance, not the training objective, and the frozen early-stopping rule selects the same checkpoint of the main observer; all "
        "evaluations of these checkpoints were recomputed and all selectors retrained with the frozen code. Everything on the confirmatory maps was trained and scored "
        "with the frozen code.",
        "**Frames are small.** Video was reduced from 1280 × 720 to 448 × 252 and stored as JPEG before encoding. Opponents are often a few pixels wide at that size.",
        "**One data release.** All matches come from one public release of professional-level play on eight maps. Player identities are not part of the tables used here, so "
        "overlap of players between training and test matches cannot be measured; whole matches never cross a split.",
        "**Adapted baselines are ports.** The two published selection methods were re-implemented for this task from their papers, with the changes listed in the "
        "literature notes; they are not their authors' code and were not tuned by their authors.",
        "**The scored quantity is coarse.** Occupancy of 64 regions per map at four steps per second, now and one second ahead. Nothing here tests finer localisation, "
        "identity of individual opponents or longer forecasts.",
        "**A test file was rebuilt.** Before the freeze a failed patch emptied one test file. The project was not under version control; the file was rebuilt from the "
        "log of the edits, checked against earlier outputs, and is part of the frozen suite. The ledger notes describe the incident.",
    ]
    sel = ((data.confirm or {}).get("descriptive") or {}).get("selectors_vs_rotation_k1") or {}
    rule, gain = sel.get("last_frame_salience") or {}, sel.get("gain_h8") or {}
    real = ""
    if rule.get("relative_ci95") and rule["relative_ci95"][1] < 0 and gain.get("relative_ci95"):
        real = (f" On the real task the rule stands at {pct(rule['relative'])} {ci_pct(rule['relative_ci95'])} against the rotation and the gain selector at "
                f"{pct(gain['relative'])} {ci_pct(gain['relative_ci95'])}")
        direct = ((((data.result("exploratory_rule_vs_selector.json") or {}).get("contrasts") or {}).get("gain_vs_rule") or {}).get("brier_now")) or {}
        if direct.get("relative_ci95"):
            real += f"; compared directly (exploratory), the gain selector is {pct(direct['relative'])} {ci_pct(direct['relative_ci95'])} relative to the rule"
        real += "."
    if below or real:
        on_control = ("On the control task, the share of the gap between rotation and all five feeds recovered by the gain selector against *follow the last "
                      f"sighting*: {'; '.join(below)}." if below else "")
        title, runs_note = "**The learned selector is below a hand-written rule.** ", ""
        reading = R.rule_reading(rep, "With the further training runs and the reading fixed before they started, ") if rep is not None and real else ""
        if reading:
            runs_note = " Those are the numbers of the registered run. " + reading
            if R.lead_state(rep) != "repeated":
                title = ("**The learned selector is below a hand-written rule on the control task; on the real task that depends on the training run.** " if below else
                         "**Whether the learned selector is below a hand-written rule on the real task depends on the training run.** ")
        items.insert(6, title + on_control + real + runs_note + " A stronger selector might find gains on the real task that "
                        "this one does not; the measured headroom limits what can be expected with this observer.")
    doc.ul(items)
