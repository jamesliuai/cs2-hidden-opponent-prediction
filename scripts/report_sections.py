"""The report's content: reads result files, fills a :class:`report_doc.Doc`.

Prose lives here; numbers never do. Every figure has a table view with the plotted values.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import report_charts as C
import report_doc as D
import report_text as T

PROJECT_TITLE = "CS2 Predicting Hidden Opponents with a Limited Budget of Teammate Frames"   # release title since 2026-12-03 (working name: CS2 Active Belief)
KICKER = "Full report · budgeted perception in Counter-Strike 2 replays"
STRATA = (("visible_now", "In view now"), ("hidden_0_2s", "Seen within 2 s"), ("hidden_2_8s", "Seen 2 to 8 s ago"), ("hidden_8s_plus", "Seen over 8 s ago"),
          ("never_seen", "Never seen this round"), ("empty", "Empty regions"))
OBSERVER = {"evgru": "Main observer", "gru": "Recurrent state only", "evframe": "Evidence memory only", "frame": "No memory",
            "evgru_noinit": "Main observer without the hand-written memory start", "evgru_all5_ft": "Main observer fine-tuned for all five feeds",
            "evgru_rr1_ft": "Main observer fine-tuned for the rotation", "evgru_all5": "Observer trained on all five feeds only",
            "evgru_rr1": "Observer trained on the rotation only", "window8": "Recurrent over the last 2 s only", "persistence": "Persistence rule",
            "filter": "Transition filter", "prior": "Side-and-time prior"}
POLICY = {"round_robin_alive": "rotation over living teammates", "round_robin": "rotation over all five slots", "all_five": "all five feeds", "fixed_camera": "one fixed feed",
          "fixed_switch_on_death": "one feed, switch when its player dies", "random_alive": "random living teammate", "random": "random slot",
          "last_frame_salience": "follow the last sighting", "gain_h8": "gain selector", "gain_h8_mlp": "gain selector, first scorer design",
          "gain_h1": "gain selector, one-step labels", "gain_h8_nomem": "gain selector without observer memory",
          "mvselect_stale": "MVSelect port", "sharma_reacquire": "scheduler port (re-acquisition reward)", "sharma_belief": "scheduler port (belief reward)",
          "visibility_oracle": "visibility oracle (hindsight)", "clairvoyant_1step": "clairvoyant one-step query (hindsight)", "no_observation": "no frames",
          "sight_new": "sighting forecaster (new sightings)", "sight_any": "sighting forecaster (any sighting)"}
RELATIVE = ("less", "greater", "above", "within")
CONTRAST = ("strata_less", "strata_greater")                # a weighted sum of strata contributions, relative to the reference's score
PERCENT = RELATIVE + CONTRAST
STEPS_PER_SECOND = 4
TOOLTIP_SCRIPT = """
<div id="tip" class="tip" role="status" hidden></div>
<script>
(function () {
  var tip = document.getElementById('tip');
  document.querySelectorAll('svg.chart title').forEach(function (t) {
    var el = t.parentNode;
    el.setAttribute('data-tip', t.textContent);
    el.setAttribute('aria-label', t.textContent);
    el.removeChild(t);
  });
  function show(e) {
    var el = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!el) { tip.hidden = true; return; }
    tip.textContent = el.getAttribute('data-tip');
    tip.hidden = false;
    var x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8), y = e.clientY + 18;
    if (y + tip.offsetHeight > window.innerHeight - 8) { y = e.clientY - tip.offsetHeight - 12; }
    tip.style.left = Math.max(8, x) + 'px';
    tip.style.top = Math.max(8, y) + 'px';
  }
  document.addEventListener('pointermove', show);
  document.addEventListener('pointerdown', show);
  document.addEventListener('scroll', function () { tip.hidden = true; }, true);
})();
</script>
"""


@dataclass
class Data:
    root: Path
    confirm: dict | None
    visual: dict | None
    freeze: dict | None
    addendum: dict | None
    results: Path
    reports: Path

    def result(self, name: str):
        path = self.results / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def audit(self, name: str):
        path = self.reports / "audit" / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ----------------------------------------------------------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------------------------------------------------------
def pct(v, digits: int = 2, sign: bool = True) -> str:
    return C.number(v, "pct", digits, sign)


def ci_pct(ci, digits: int = 2, sign: bool = True) -> str:
    """An interval in per cent. An end that is not zero is never printed as zero: the interval gets more decimals instead."""
    if not ci:
        return "n/a"
    ends = [v for v in ci if v is not None]
    while digits < 5 and any(v != 0 and abs(100 * v) < 0.5 * 10 ** -digits for v in ends):
        digits += 1
    return C.interval(ci[0], ci[1], "pct", digits, sign)


def num(v, digits: int = 2, sign: bool = False) -> str:
    return C.number(v, "raw", digits, sign)


def ci_num(ci, digits: int = 2, sign: bool = False) -> str:
    return "n/a" if not ci else C.interval(ci[0], ci[1], "raw", digits, sign)


def score(v) -> str:
    return "n/a" if v is None else f"{v:.5f}"


def config_label(key) -> str:
    observer, policy, budget, every = key
    base, tail = policy.split("+")[0], (policy.split("+")[1] if "+" in policy else "")
    if observer == "prior":
        return "Side-and-time prior (no frames)"
    text = f"{OBSERVER.get(observer, observer)}, {POLICY.get(base, base)}"
    if base in ("round_robin_alive", "round_robin", "random_alive", "random") and budget == 2:
        text += ", two frames per step"
    if every > 1:
        text += f", every {every} steps"
    return text + (f" ({tail})" if tail else "")


def frames_per_second(row: dict) -> str:
    return f"{STEPS_PER_SECOND * row['paid_per_step']:.2f}".rstrip("0").rstrip(".")


def stat_text(h: dict) -> tuple:
    if h.get("point") is None:
        return "n/a", "n/a"
    if h["kind"] in PERCENT:
        return pct(h["point"]), ci_pct(h.get("ci95"))
    if h["kind"] == "matched":
        # a rate that was already enough at the lowest rate tested is an upper bound; an interval end that no tested rate reaches stays open
        return ("≤ " if h.get("censored_at_lowest_cost") else "") + f"{h['point']:.2f} frames/s", ci_num(h.get("ci95")).replace("n/a]", "not reached]")
    if h["kind"] == "recovered":
        return pct(h["point"], 1, False), ci_pct(h.get("ci95"), 1, False)
    return num(h["point"]), ci_num(h.get("ci95"))


def agreement(h: dict) -> str:
    return f"{h['maps_agreeing']}/{h['maps']}" if h.get("maps") else "n/a"


def rule_text(h: dict) -> str:
    bound = h.get("bound", 0.0) or 0.0
    text = {"less": "interval below 0", "greater": "interval above 0", "above": f"interval above {pct(bound, 0)}", "within": f"interval inside ±{pct(bound, 0, False)}",
            "recovered": f"interval above {pct(bound, 0, False)}", "matched": f"interval ≤ {bound:g} frames/s", "strata_less": "interval below 0",
            "strata_greater": "interval above 0"}[h["kind"]]
    return text.replace(" ", " ")                      # one line in a table cell


def table_row(conf: dict, key: tuple):
    for row in conf["table"]["pooled"]:
        if tuple(row["key"]) == tuple(key):
            return row
    return None


# ----------------------------------------------------------------------------------------------------------------------
# readings of the stored numbers that several sections share
# ----------------------------------------------------------------------------------------------------------------------
STRATUM_WORDS = {"visible_now": "in view", "hidden_0_2s": "seen within the last 2 s", "hidden_2_8s": "seen 2 to 8 s ago", "hidden_8s_plus": "seen over 8 s ago",
                 "never_seen": "never seen in the round"}
MARGIN = 0.01           # Brier score on one stratum: a smaller difference between the rate family and a reference is not called better or worse
TRACKER_PARAMS = {"persistence_tau_now": "persistence: forgetting time (now)", "persistence_tau_fut": "persistence: forgetting time (forecast)",
                  "persistence_hit": "persistence: probability of a fresh sighting", "persistence_det_threshold": "persistence: sighting threshold",
                  "filter_miss_power": "filter: weight of negative evidence", "filter_det_gain": "filter: strength of a sighting", "filter_det_threshold": "filter: sighting threshold"}
SETTING_NAMES = {"round_robin_alive_k1": "rotation, one frame per step", "round_robin_alive_k2": "rotation, two frames per step", "all_five_k5": "all five feeds"}
SCORE_WORDS = {"logloss_now": "log loss now", "brier_fut": "the Brier score one second ahead", "logloss_fut": "log loss one second ahead"}
PLAN_HEADLINE = "Learning where to look to maintain a changing world state."
REVISED_HEADLINE = "When persistent memory saves observations, and why adaptive camera choice adds little."


def headline_kept(conf: dict | None) -> bool:
    """The plan's working headline stays unless memory helped and selection did not: for that case the plan names a revised contribution and asks that the
    original headline not be kept after a failed test."""
    if not conf:
        return True
    verdict = {h["id"]: h.get("verdict") for h in conf.get("hypotheses", [])}
    memory = all(verdict.get(i) == "CONFIRMED" for i in ("C2b-1", "C2b-2", "C3-2"))
    return not (memory and conf.get("complete", True) and (conf.get("continuation") or {}).get("met") is False)


def matched_rows(conf: dict, h: dict) -> list:
    """Rows of the rate family (the main observer on the rotation, then all five feeds) at the tested rates on either side of a matched rate: one row where the
    match falls on a tested rate, none where it was not reached or lies below the lowest rate tested."""
    point, costs = h.get("point"), [c for c, _ in h.get("frontier") or []]
    if point is None or h.get("never_reached") or h.get("censored_at_lowest_cost"):
        return []
    below, above = [c for c in costs if c <= point], [c for c in costs if c >= point]
    if not below or not above:
        return []
    rows = []
    for cost in sorted({max(below), min(above)}):
        row = next((r for r in conf["table"]["pooled"] if r["key"][0] == "evgru" and r["key"][1] in ("round_robin_alive", "all_five")
                    and abs(STEPS_PER_SECOND * r["paid_per_step"] - cost) < 1e-6 * max(cost, 1.0)), None)
        if row is None:
            return []
        rows.append(row)
    return rows


def profile(conf: dict, h: dict) -> dict:
    """Stratum by stratum, where the rate family around a matched rate is better or worse than the reference whose pooled score it matches.

    A stratum is called better or worse only where every row around the match differs from the reference by more than ``MARGIN`` in the same direction.
    ``{"better": [...], "worse": [...], "level": [...], "values": {stratum: (lowest, highest, reference)}}``; ``{}`` without the rows."""
    rows, ref = matched_rows(conf, h), table_row(conf, tuple(h.get("target") or ()))
    if not rows or ref is None:
        return {}
    out = {"better": [], "worse": [], "level": [], "values": {}}
    for key, _ in STRATA[:5]:
        target, values = ref.get(f"{key}_brier"), [r.get(f"{key}_brier") for r in rows]
        if target is None or None in values:
            return {}
        out["values"][key] = (min(values), max(values), target)
        side = "better" if all(v < target - MARGIN for v in values) else "worse" if all(v > target + MARGIN for v in values) else "level"
        out[side].append(key)
    return out


def profile_text(p: dict, numbers: bool = False) -> str:
    """"worse on opponents in view, but better on opponents seen within the last 2 s", from :func:`profile`; with ``numbers`` every stratum carries the Brier
    scores of the rows around the match and of the reference. Empty where no stratum differs."""
    def words(key: str) -> str:
        lo, hi, ref = p["values"][key]
        span = f"{lo:.2f}" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f} to {hi:.2f}"
        return STRATUM_WORDS[key] + (f" ({span} against {ref:.2f})" if numbers else "")

    parts = []
    for side in ("worse", "better"):
        listed = [words(k) for k in p.get(side) or []]
        if listed:
            parts.append(f"{side} on opponents " + (listed[0] if len(listed) == 1 else ", ".join(listed[:-1]) + " or " + listed[-1]))
    return ", but ".join(parts)


def maps_beyond(h: dict) -> list:
    """Maps on which a matched rate lies above the registered bound or is not reached: ``[(map, point or None, ci95)]``."""
    bound = h.get("bound")
    if bound is None or h.get("kind") != "matched":
        return []
    out = []
    for m, v in sorted((h.get("per_map") or {}).items()):
        if v.get("never_reached"):
            out.append((m, None, None))
        elif v.get("point") is not None and v["point"] > bound:
            out.append((m, v["point"], v.get("ci95")))
    return out


def tracker_parts(conf: dict) -> dict | None:
    """The difference between the main observer and the persistence rule, both fed all five feeds, split by strata in units of the rule's pooled score:
    ``{stratum: (point, lo, hi)}``; ``None`` where a part is missing."""
    e = (conf.get("decomposition") or {}).get("main_vs_persistence__all_five")
    if not e or not (e.get("relative_total") or {}).get("point"):
        return None
    reference = e["total"]["point"] / e["relative_total"]["point"]
    parts = {}
    for key, _ in STRATA:
        part = ((e["strata"].get(key) or {}).get("contribution")) or {}
        if part.get("point") is None or not part.get("ci95") or None in part["ci95"]:
            return None
        parts[key] = tuple(v / reference for v in (part["point"], part["ci95"][0], part["ci95"][1]))
    return parts


def tracker_sentence(conf: dict) -> str:
    """Where the main observer's advantage over the persistence rule with all five feeds lies; written only where every interval has the sign the sentence names."""
    parts = tracker_parts(conf)
    if not parts:
        return ""
    away, near = ("never_seen", "hidden_8s_plus", "hidden_2_8s"), ("visible_now", "hidden_0_2s")
    if not (all(parts[k][2] < 0 for k in away) and all(parts[k][1] > 0 for k in near) and parts["empty"][1] > 0):
        return ""

    def show(key: str) -> str:
        return f"{pct(parts[key][0])} {ci_pct(parts[key][1:])}"

    return ("With all five feeds its whole advantage over the persistence rule lies on opponents unseen for more than 2 s or never seen, in units of the rule's "
            "score: "
            f"{show('never_seen')} on opponents never seen, {show('hidden_8s_plus')} on opponents seen over 8 s ago and {show('hidden_2_8s')} on opponents seen 2 to 8 s "
            f"ago. On opponents in view and on opponents seen within the last 2 s the rule is the better one ({show('visible_now')} and {show('hidden_0_2s')}), and on "
            f"empty regions too ({show('empty')}).")


def sightings_kept(conf: dict) -> dict:
    """Share of the main observer's improvement over the prior that remains when every purchased frame that showed an opponent is withheld, per trace, and the
    share it reaches with no frame at all (point estimates of descriptive contrasts): ``{"rotation" | "all_five": {"kept": .., "blind": ..}}``."""
    prior, blind = table_row(conf, ("prior", "no_observation", 0, 1)), table_row(conf, ("evgru", "no_observation", 0, 1))
    rem = (conf.get("descriptive") or {}).get("removal") or {}
    out = {}
    for trace, name in (("evgru__round_robin_alive_k1", "rotation"), ("evgru__all_five_k5", "all_five")):
        e = rem.get(f"{trace}__remove_sightings_vs_intact") or {}
        if prior is None or e.get("a") is None or e.get("b") is None or prior["brier_now"] - e["b"] <= 0:
            continue
        gain = prior["brier_now"] - e["b"]
        out[name] = {"kept": (prior["brier_now"] - e["a"]) / gain, "blind": None if blind is None else (prior["brier_now"] - blind["brier_now"]) / gain}
    return out


def never_seen_facts(conf: dict) -> dict:
    """What `C6-1` sums: the share of occupied region-steps that hold opponents no teammate has seen in the round, their share of the rotation's improvement over
    the prior on occupied region-steps, and the Brier scores of prior and rotation on opponents in view and on opponents never seen; ``{}`` where a piece is missing."""
    h = H(conf, "C6-1")
    strata = ((conf.get("decomposition") or {}).get("round_robin_k1_vs_prior") or {}).get("strata") or {}
    cells = [(strata.get(k) or {}).get("cell_share") for k, _ in STRATA[:5]]
    prior, rot = table_row(conf, ("prior", "no_observation", 0, 1)), table_row(conf, ("evgru", "round_robin_alive", 1, 1))
    if None in cells or not sum(cells) or h.get("share_of_occupied") is None or prior is None or rot is None:
        return {}
    pairs = {k: (prior.get(f"{k}_brier"), rot.get(f"{k}_brier")) for k in ("visible_now", "never_seen")}
    if None in pairs["visible_now"] + pairs["never_seen"]:
        return {}
    gain_view, gain_never = pairs["visible_now"][0] - pairs["visible_now"][1], pairs["never_seen"][0] - pairs["never_seen"][1]
    larger = ("far larger" if gain_view > 3 * gain_never else "larger") if gain_view > gain_never else "not larger"
    return {"cells": cells[4] / sum(cells), "improvement": h["share_of_occupied"], "in_view": pairs["visible_now"], "never": pairs["never_seen"], "larger": larger}


def recurrent_reference(conf: dict) -> dict:
    """How the recurrent-only observer compares as a reference: pooled rows of it, of the network without memory and of the main observer, and on how many maps,
    with all five feeds, it scores worse than the network without memory; ``{}`` where a row is missing."""
    keys = {"gru5": ("gru", "all_five", 5, 1), "gru1": ("gru", "round_robin_alive", 1, 1), "frame5": ("frame", "all_five", 5, 1), "main5": ("evgru", "all_five", 5, 1)}
    rows = {name: table_row(conf, key) for name, key in keys.items()}
    if None in rows.values():
        return {}
    worse = maps = 0
    for entries in ((conf.get("table") or {}).get("per_map") or {}).values():
        found = {tuple(r["key"]): r.get("brier_now") for r in entries}
        if found.get(keys["gru5"]) is not None and found.get(keys["frame5"]) is not None:
            maps += 1
            worse += found[keys["gru5"]] > found[keys["frame5"]]
    return {"rows": rows, "worse_maps": worse, "maps": maps}


def weak_reference(conf: dict) -> str:
    """Why the recurrent-only observer is a weak reference; empty unless, with all five feeds, it scores worse than the network without memory."""
    ref = recurrent_reference(conf)
    if not ref or ref["rows"]["gru5"]["brier_now"] <= ref["rows"]["frame5"]["brier_now"]:
        return ""
    r = ref["rows"]
    text = ("The recurrent state alone is a weak reference as trained: with all five feeds it scores worse than the same network without memory "
            f"({score(r['gru5']['brier_now'])} against {score(r['frame5']['brier_now'])}, on {ref['worse_maps']} of {ref['maps']} maps)")
    if r["gru5"]["brier_now"] >= r["gru1"]["brier_now"]:
        text += f", five times the frames do not improve it ({score(r['gru1']['brier_now'])} at one frame per step)"
    views = [r[k].get("visible_now_brier") for k in ("gru5", "frame5", "main5")]
    if None not in views:
        text += f", and on opponents in view its Brier score is {views[0]:.2f}, against {views[1]:.2f} without memory and {views[2]:.2f} for the main observer"
    return text + (". It was tuned before the freeze (see the methods), so these differences measure what the record adds to this recurrent state under this "
                   "training.")


def start_share(conf: dict) -> str:
    """The main observer against the same architecture trained from a random start (descriptive contrasts), with the share of its advantage over the recurrent
    state alone that this difference makes up; empty where a piece is missing."""
    mem = (conf.get("descriptive") or {}).get("memory") or {}
    parts, shares = [], []
    for key, gru, where in (("evgru_vs_evgru_noinit__round_robin_alive_k1e1", ("gru", "round_robin_alive", 1, 1), "at one frame per step"),
                            ("evgru_vs_evgru_noinit__all_five_k5e1", ("gru", "all_five", 5, 1), "with all five feeds")):
        e, row = mem.get(key) or {}, table_row(conf, gru)
        if e.get("relative") is None or not e.get("relative_ci95") or e.get("a") is None or e.get("b") is None or row is None or e["a"] == row["brier_now"]:
            return ""
        parts.append(f"{pct(e['relative'])} {ci_pct(e['relative_ci95'])} {where}")
        shares.append((e["a"] - e["b"]) / (e["a"] - row["brier_now"]))
    text = " and ".join(parts)
    if all(0 < s < 1 for s in shares):
        text += f", which is {pct(shares[0], 0, False)} and {pct(shares[1], 0, False)} of its advantage over the recurrent state alone"
    return text


def damage_parts(h: dict) -> tuple | None:
    """Damage of a removal on opponents in view, on opponents seen earlier and on opponents never seen, in units of the intact score (from a strata hypothesis)."""
    parts, total = h.get("strata_contribution") or {}, h.get("relative_total")
    if not total or any(parts.get(k) is None for k, _ in STRATA):
        return None
    reference = sum(parts[k] for k, _ in STRATA) / total
    if not reference:
        return None
    earlier = parts["hidden_0_2s"] + parts["hidden_2_8s"] + parts["hidden_8s_plus"]
    return parts["visible_now"] / reference, earlier / reference, parts["never_seen"] / reference


def below_zero_note(hs: tuple) -> str:
    """For relative differences whose Brier interval lies below zero: under which other scores the interval reaches zero or lies above it, and on how many maps the
    point lies above zero. Empty where every score and every map agree for every hypothesis."""
    notes, clean = [], []
    for h in hs:
        ends = {key: (h.get("secondary") or {}).get(key, {}).get("ci95") for key in SCORE_WORDS}
        reach = [SCORE_WORDS[k] for k, ci in ends.items() if ci and None not in ci and ci[0] <= 0 <= ci[1]]
        above = [SCORE_WORDS[k] for k, ci in ends.items() if ci and None not in ci and ci[0] > 0]
        points = [v.get("point") for v in (h.get("per_map") or {}).values() if v.get("point") is not None]
        other = sum(1 for p in points if p > 0)
        if not reach and not above and not other:
            clean.append(f"`{h['id']}`")
            continue
        parts = []
        for listed, words in ((reach, "the interval includes zero under "), (above, "the interval lies above zero under ")):
            if listed:
                parts.append(words + (listed[0] if len(listed) == 1 else ", ".join(listed[:-1]) + " and " + listed[-1]))
        if other:
            parts.append(f"{other} of {len(points)} maps point the other way")
        notes.append(f"for `{h['id']}` " + ", and ".join(parts))
    if not notes:
        return ""
    if clean:
        notes.append(" and ".join(clean) + (" lies" if len(clean) == 1 else " lie") + " below zero under every score and on every map")
    return " This holds for the Brier score and the pooled estimates: " + "; ".join(notes) + "."


def matched_input_range(data) -> str:
    """Range of the development map's comparison of the observer given the sightings alone with the classical trackers ("2.6 to 3.5 %"), where every interval
    lies below zero; empty otherwise."""
    dev = data.result("analysis_priv_full_de_dust2.json") if data is not None else None
    block = ((dev or {}).get("input_matched") or {}).get("priv_det") or {}
    values = [((e or {}).get("brier_now") or {}) for e in block.values()]
    values = [v for v in values if v.get("relative") is not None and v.get("relative_ci95")]
    if not values or not all(v["relative_ci95"][1] < 0 for v in values):
        return ""
    sizes = sorted(abs(v["relative"]) for v in values)
    return pct(sizes[0], 1, False) if sizes[-1] - sizes[0] < 5e-4 else f"{pct(sizes[0], 1, False).replace(' %', '')} to {pct(sizes[-1], 1, False)}"


def param_value(name: str, value) -> str:
    """A tuned tracker parameter as the tables show it: forgetting times in seconds."""
    return f"{value / STEPS_PER_SECOND:g} s" if name.startswith("persistence_tau") else f"{value:g}"


def param_words(name: str) -> str:
    """"the persistence rule's probability of a fresh sighting", for a sentence."""
    owner, _, what = TRACKER_PARAMS.get(name, name).partition(": ")
    return {"persistence": "the persistence rule's ", "filter": "the filter's "}.get(owner, "") + (what or owner)


# ----------------------------------------------------------------------------------------------------------------------
# confirmatory results
# ----------------------------------------------------------------------------------------------------------------------
def hypothesis_table(doc: D.Doc, conf: dict, groups: tuple | None = None, caption: str = "") -> None:
    rows = []
    for h in conf["hypotheses"]:
        if groups and h["group"] not in groups:
            continue
        point, interval = stat_text(h)
        dev = h.get("development")
        dev_text = ""
        if dev and dev.get("point") is not None:
            dev_text = pct(dev["point"]) if h["kind"] in PERCENT else num(dev["point"])
        rows.append([f"`{h['id']}`", h["text"], point, interval, rule_text(h), agreement(h), "{" + h["verdict"] + "}", dev_text])
    doc.table(["ID", "Statement fixed before the runs", "Pooled", "95 % interval", "Rule", "Maps", "Verdict", "Dev. map"], rows, caption=caption, align="llrrlcll")


def forest_rows(conf: dict, ids: tuple, roles: dict | None = None, hollow: tuple = ()) -> list:
    index = {h["id"]: h for h in conf["hypotheses"]}
    rows = []
    for hid in ids:
        h = index.get(hid)
        if h is None:
            continue
        ci = h.get("ci95") or [None, None]
        rows.append({"label": h["label"], "tag": h["id"], "group": h["group"], "point": h.get("point"), "lo": ci[0], "hi": ci[1],
                     "per_map": {m: v.get("point") for m, v in (h.get("per_map") or {}).items()} if len(h.get("per_map") or {}) > 1 else {},
                     "verdict": h["verdict"], "agree": f"{agreement(h)} maps" if h.get("maps", 0) > 1 else "", "role": (roles or {}).get(hid, "blue"), "hollow": hid in hollow})
    return rows


def forest_table(conf: dict, ids: tuple) -> tuple:
    index = {h["id"]: h for h in conf["hypotheses"]}
    rows = []
    for hid in ids:
        h = index.get(hid)
        if h is None:
            continue
        point, interval = stat_text(h)
        rows.append([f"{h['id']} {h['label']}", point, interval, agreement(h), D.VERDICTS[h["verdict"]][2] + (" (narrowly)" if narrow(h) else "")])
    return ["Hypothesis", "Pooled", "95 % interval", "Maps agreeing", "Verdict"], rows


def memory_figure(doc: D.Doc, conf: dict) -> None:
    ids = ("C2a-1", "C2a-2", "C2b-1", "C2b-2", "C2b-3", "C2b-4", "C2c-1", "C2c-2", "C2c-3", "C2c-4", "C2d-1", "C2d-2")
    groups = {"C2a": "Main observer against the same network without memory", "C2b-1": "Main observer against a recurrent state without the evidence memory",
              "C2b-2": "Main observer against a recurrent state without the evidence memory",
              "C2b-3": "Evidence memory learned from a random start, against the recurrent state alone",
              "C2b-4": "Evidence memory learned from a random start, against the recurrent state alone",
              "C2c": "Main observer against classical trackers (which read less of each frame's token)", "C2d": "Main observer against the evidence memory alone (equivalence, ±1 %)"}
    rows = forest_rows(conf, ids)
    for row in rows:
        row["group"] = groups.get(row["tag"]) or groups[row["tag"].split("-")[0]]
    svg = C.forest(rows, x_label="Relative difference in Brier score, first-named observer vs comparison (negative: first-named better)",
                   aria="Forest plot of the memory hypotheses: relative Brier difference of an observer against each comparison, with pooled intervals and per-map points",
                   bounds=((-0.01, "−1 %"), (0.01, "+1 %")))
    doc.figure("What the memory is worth: each comparison on the same frames",
               "Relative difference in Brier score (current occupancy), pooled over the confirmatory maps; bars are 95 % hierarchical-bootstrap intervals, small grey dots the "
               "individual maps. The dashed lines mark the ±1 % margin of the equivalence hypotheses C2d.", svg=svg, png="forest_memory_confirmatory_priv_full",
               table=forest_table(conf, ids))


def selection_figure(doc: D.Doc, conf: dict) -> None:
    sel = (conf.get("descriptive") or {}).get("selectors_vs_rotation_k1") or {}
    index = {h["id"]: h for h in conf["hypotheses"]}
    registered = {h["a"][1]: h["id"] for h in conf["hypotheses"]          # registered statements that compare a one-frame policy with the rotation
                  if h.get("b") == ["evgru", "round_robin_alive", 1, 1] and (h.get("a") or [None])[0] == "evgru" and list(h["a"][2:]) == [1, 1]}
    order = (("gain_h8", "Gain selector (ours)", "aqua", False, "Learned from permitted history"),
             ("gain_h8_mlp", "Gain selector, first scorer design", "aqua", False, "Learned from permitted history"),
             ("mvselect_stale", "MVSelect port", "aqua", False, "Learned from permitted history"),
             ("sharma_reacquire", "Scheduler port (Sharma et al.)", "aqua", False, "Learned from permitted history"),
             ("last_frame_salience", "Follow the last sighting", "grey", False, "Hand-written rules"), ("random_alive", "Random living teammate", "grey", False, "Hand-written rules"),
             ("round_robin", "Rotation over all five slots, dead ones included", "grey", False, "Hand-written rules"),
             ("fixed_switch_on_death", "One feed, next teammate when its player dies", "grey", False, "Hand-written rules"),
             ("fixed_camera", "One fixed feed", "grey", False, "Hand-written rules"),
             ("visibility_oracle", "Visibility oracle: the feed that shows most opponents", "orange", True, "Hindsight diagnostics (use hidden state)"),
             ("clairvoyant_1step", "Clairvoyant one-step query", "orange", True, "Hindsight diagnostics (use hidden state)"))
    rows, table = [], []
    for hid, label in (("C4-1", "All five feeds (20 frames/s), same observer"), ("C4-1b", "All five feeds against the rotation, each with its fine-tuned observer")):
        h = index.get(hid)
        if h and h.get("point") is not None:
            rows.append({"label": label, "group": "Complete information", "point": h["point"], "lo": h["ci95"][0], "hi": h["ci95"][1],
                         "per_map": {m: v.get("point") for m, v in h["per_map"].items()} if len(h["per_map"]) > 1 else {}, "role": "orange"})
            table.append([label, pct(h["point"]), ci_pct(h["ci95"]), "", f"`{hid}`"])
    for name, label, role, hollow, group in order:
        e = sel.get(name)
        if not e:
            continue
        rows.append({"label": label, "group": group, "point": e["relative"], "lo": e["relative_ci95"][0], "hi": e["relative_ci95"][1],
                     "per_map": e.get("per_map") if len(e.get("per_map") or {}) > 1 else {}, "role": role, "hollow": hollow})
        table.append([label, pct(e["relative"]), ci_pct(e["relative_ci95"]), f"{e['valid_per_step']:.2f}" if e.get("valid_per_step") is not None else "",
                      f"`{registered[name]}`" if name in registered else "descriptive"])
    if not rows:
        return
    svg = C.forest(rows, x_label="Relative difference in Brier score against the rotation at one frame per step (negative: better than the rotation)",
                   aria="Forest plot: every way of choosing one frame per step, relative to the rotation over living teammates", bounds=((-0.05, "target −5 %"),))
    doc.figure("Which camera to buy: every policy at one frame per step against the plain rotation",
               "Relative difference in Brier score against the rotation over living teammates (4 frames/s), same observer. The dashed line marks the −5 % of the plan's "
               "continuation target. Hollow markers are hindsight diagnostics that read hidden state and are not deployable. The last column of the table names the "
               "registered statement where a row is one; the other rows are descriptive contrasts of the frozen analysis.", svg=svg,
               png="forest_selection_confirmatory_priv_full",
               table=(["Policy", "vs rotation", "95 % interval", "Frames delivered per step", "Registered statement"], table))


def frontier_figure(doc: D.Doc, conf: dict) -> None:
    index = {h["id"]: h for h in conf["hypotheses"]}
    h = index.get("C3-1")
    if not h or not h.get("frontier"):
        return
    points = [(cost, value, f"{cost:.3g} frames/s") for cost, value in h["frontier"]]
    refs = []
    prior = table_row(conf, ("prior", "no_observation", 0, 1))
    if prior:
        refs.append({"label": "Side-and-time prior, no frames", "score": prior["brier_now"], "role": "grey"})
    refs.append({"label": "Persistence rule, all five feeds", "score": h["target_score"], "cost": h["target_cost"], "role": "orange"})
    for key, label in ((("gru", "all_five", 5, 1), "Recurrent state only, all five feeds"), (("frame", "all_five", 5, 1), "No memory, all five feeds")):
        row = table_row(conf, key)
        if row:
            refs.append({"label": label, "score": row["brier_now"], "cost": 20.0, "role": "orange"})
    matched, named = [], []
    for hid, what in (("C3-2", "its own memoryless version fed all five feeds (like for like)"),
                      ("C3-1", "the persistence rule that sees everything (a comparison between systems)")):
        m = index.get(hid) or {}
        if m.get("point") is not None and not m.get("never_reached") and m.get("target_score") is not None:
            matched.append((m["point"], m["target_score"], f"{m['point']:.2f} frames/s"))
            named.append(f"{what} at {m['point']:.2f} frames/s")
    svg = C.frontier(points, refs, aria="Brier score of the main observer against frames purchased per second, with reference levels of the alternatives fed all five feeds",
                     matched=tuple(sorted(matched)))
    table = [[f"{cost:.3g}", score(value)] for cost, value in h["frontier"]] + [[r["label"], score(r["score"])] for r in refs]
    marks = ("" if not named else "The drop line marks the frame rate at which the main observer matches " + named[0] + "." if len(named) == 1 else
             "The drop lines mark the frame rates at which the main observer matches " + " and ".join(named) + ".")
    doc.figure("Accuracy against frames purchased: the main observer on a rotation, from one frame every 8 s to all five feeds",
               "Blue line: the main observer fed a rotation at decreasing frame rates, then two frames per step (8 frames/s) and all five feeds (20 frames/s). "
               "Dashed levels: alternatives fed all five feeds. " + marks,
               svg=svg, png="frontier_confirmatory_priv_full", table=(["Frames per second / reference", "Brier score, current occupancy"], table))


def strata_figure(doc: D.Doc, conf: dict) -> None:
    series_def = ((("prior", "no_observation", 0, 1), "Prior, no frames", "grey", False), (("evgru", "round_robin_alive", 1, 1), "Rotation, 4 frames/s", "blue", False),
                  (("evgru", "all_five", 5, 1), "All five, 20 frames/s", "orange", False), (("evgru", "clairvoyant_1step", 1, 1), "Clairvoyant query, 4 frames/s", "orange", True))
    strata = STRATA[:5]
    series, table = [], []
    for key, name, role, hollow in series_def:
        row = table_row(conf, key)
        if not row:
            continue
        values = [row.get(f"{s}_brier") for s, _ in strata]
        series.append({"name": name, "role": role, "hollow": hollow, "values": values})
        table.append([name] + [f"{v:.3f}" if v is not None else "n/a" for v in values])
    if not series:
        return
    svg = C.strata_dots([label for _, label in strata], series, aria="Brier score on occupied regions by how recently any teammate saw the opponent, for four configurations",
                        y_label="Brier score on occupied regions")
    doc.figure("Where the error sits: occupied regions by how recently any teammate saw the opponent there",
               "Brier score restricted to region-steps that hold a living opponent, split by the time since any of the five teammates last had that opponent in view "
               "(a fixed reference that does not depend on the frames a policy bought). A score of 1 means the region was called empty with certainty.",
               svg=svg, png="strata_confirmatory_priv_full", table=(["Configuration"] + [label for _, label in strata], table))


def decomposition_figure(doc: D.Doc, conf: dict) -> None:
    dec = conf.get("decomposition") or {}
    wanted = (("round_robin_k1_vs_prior", "Rotation vs prior", "What 4 frames/s buy over no frames", "blue"),
              ("all_five_vs_round_robin_k1", "All five vs rotation", "What 16 more frames/s buy", "orange"),
              ("main_vs_persistence__all_five", "Main observer vs persistence rule", "Both fed all five feeds", "blue"))
    panels, table = [], []
    for name, title, subtitle, role in wanted:
        e = dec.get(name)
        if not e or not e["relative_total"]["point"]:
            continue
        reference = e["total"]["point"] / e["relative_total"]["point"]        # the pooled score of the configuration the difference is taken against
        bars = []
        for key, label in STRATA:
            s = e["strata"].get(key)
            part = s["contribution"] if s else None
            if not part or part.get("point") is None or not part.get("ci95") or part["ci95"][0] is None:
                bars.append((label, None, None, None))
                continue
            point, lo, hi = (v / reference for v in (part["point"], part["ci95"][0], part["ci95"][1]))
            bars.append((label, point, lo, hi))
            table.append([f"{title}{' (all five feeds)' if name.endswith('__all_five') else ''}: {label}", pct(point), ci_pct([lo, hi]),
                          pct(s["cell_share"], 2, False)])
        panels.append({"title": title, "subtitle": f"{subtitle} · total {pct(e['relative_total']['point'])}", "role": role, "bars": bars})
    if not panels:
        return
    svg = C.bar_panels(panels, aria="Part of each relative Brier difference that falls on each stratum of region-steps", unit="pct", digits=2, shared_scale=False)
    doc.figure("Where each difference comes from",
               "Each panel splits one relative difference in pooled Brier score into the strata of region-steps it falls on. The bars of a panel add up to its total; a "
               "negative bar is an improvement on that stratum, a positive bar a deterioration. Whiskers are 95 % bootstrap intervals.", svg=svg,
               png="decomposition_confirmatory_priv_full",
               table=(["Difference: stratum", "Part of the relative difference", "95 % interval", "Share of all region-steps"], table))


def removal_figure(doc: D.Doc, conf: dict) -> None:
    rem = (conf.get("descriptive") or {}).get("removal") or {}
    conditions = (("remove_sightings", "Sightings withheld"), ("remove_matched", "Same number of other frames withheld"), ("remove_random", "Random frames withheld"),
                  ("shuffle_early", "Old frames in shuffled order (later steps scored)"), ("reset_32", "Memory cleared every 8 s"), ("reset_8", "Memory cleared every 2 s"),
                  ("shuffle_order", "Every frame at another frame's time"))
    traces = (("evgru__round_robin_alive_k1", "Rotation, one frame per step", "blue"), ("evgru__all_five_k5", "All five feeds", "orange"))
    panels, table = [], []
    for prefix, title, role in traces:
        bars = []
        for cond, label in conditions:
            e = rem.get(f"{prefix}__{cond}_vs_intact")
            bars.append((label, e["relative"] if e else None, e["relative_ci95"][0] if e else None, e["relative_ci95"][1] if e else None))
            if e:
                removed = sum((e.get("removed_frames") or {}).values())
                table.append([f"{title}: {label}", pct(e["relative"]), ci_pct(e["relative_ci95"]), f"{removed:,}" if cond.startswith("remove") else ""])
        if any(b[1] is not None for b in bars):
            panels.append({"title": title, "subtitle": "Change in Brier score against the intact trace", "role": role, "bars": bars})
    if not panels:
        return
    svg = C.bar_panels(panels, aria="Change in Brier score when evidence is removed from fixed acquisition traces", unit="pct", digits=1)
    doc.figure("Evidence removal on fixed traces",
               "The frames each policy bought are replayed to the observer with one intervention. Withholding the frames that showed an opponent is compared with withholding "
               "the same number of frames that did not, drawn from the same episodes. *Old frames in shuffled order* permutes the frames of the first half of a round among "
               "themselves and scores the second half only, against the intact replay scored on the same steps. Clearing the memory and moving every frame to another "
               "frame's time also put the observer in states it never met in training, so those bars mix the loss of evidence with distribution shift.",
               svg=svg, png="removal_confirmatory_priv_full",
               table=(["Trace: intervention", "Change in Brier score", "95 % interval", "Frames withheld (test split, all maps)"], table))


def score_table(doc: D.Doc, conf: dict, caption: str) -> None:
    rows = []
    for row in conf["table"]["pooled"]:
        rows.append([config_label(row["key"]), frames_per_second(row), score(row["brier_now"]), score(row["logloss_now"]), score(row["brier_fut"]), score(row["logloss_fut"]),
                     f"{row['valid_per_step']:.2f}"])
    doc.details("All pooled scores (table)", ["Configuration", "Frames/s bought", "Brier now", "Log loss now", "Brier +1 s", "Log loss +1 s", "Frames delivered per step"],
                rows, align="lrrrrrr")
    doc.p(caption, cls="cap")


# ----------------------------------------------------------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------------------------------------------------------
def footer(data: Data) -> str:
    parts = ["Dataset: ArnieRamesh/CounterStrike-Dataset at a pinned revision, CC BY-NC 4.0; game assets remain the property of Valve. "
             "Frames shown on this page are excerpts from that dataset and carry its licence."]
    if data.freeze:
        parts.append(f"Protocol frozen {data.freeze['frozen_at'].replace('T', ' ')}, code identity <code>{data.freeze['code_identity']}</code>.")
    return " ".join(parts)


def scored_maps(conf: dict) -> list:
    """The confirmatory maps that enter at least one hypothesis: a map with a stray row is not counted as tested."""
    return [m for m in conf.get("maps_with_results") or [] if any(m in (h.get("per_map") or {}) for h in conf["hypotheses"])]


def scored_count(conf: dict, field: str) -> int:
    """Test matches or episodes (``field``) summed over the maps that enter a hypothesis."""
    values = conf.get(field) or {}
    return sum(values.get(m, 0) for m in scored_maps(conf))


def deck_meta(data: Data) -> list:
    """The chips under the title: what kind of build this is, read from the result files."""
    conf = data.confirm
    if conf is None:
        return ["Partial build: no confirmatory results yet"]
    if conf.get("selftest"):
        return ["Layout build: fixture numbers, not results"]
    maps = scored_maps(conf)
    matches = scored_count(conf, "test_matches")
    items = [] if conf.get("complete") else [f"Incomplete: {len(conf.get('maps_missing') or [])} confirmatory maps missing"]
    n_findings = len(findings(conf))
    n_checks = len(conf["hypotheses"]) - n_findings
    items += [f"{n_findings} hypotheses" + (f" and {plural(n_checks, 'manipulation check')}" if n_checks else "") + " fixed in advance",
              f"{plural(len(maps), 'held-out map')} · {matches} matches"]
    if data.freeze:
        items.append(f"Protocol frozen {data.freeze['frozen_at'][:10]}")
    import report_replication as R                      # imported here: that module uses this one's helpers
    rep = R.load(data)
    if rep is not None:
        items.append(f"{R.count(len(rep['seeds']) - 1).capitalize()} further training runs per map, added afterwards")
    return items


def H(conf: dict, hid: str) -> dict:
    for h in conf["hypotheses"]:
        if h["id"] == hid:
            return h
    return {"id": hid, "verdict": "NO DATA", "kind": "less", "point": None, "ci95": None, "maps": 0, "maps_agreeing": 0, "text": "", "label": hid, "group": ""}


def est(h: dict) -> str:
    """Point estimate with its interval, in the unit of the hypothesis."""
    point, interval = stat_text(h)
    return f"{point} {interval}" if h.get("point") is not None else "not available"


NARROW = 0.10        # share of an interval's width; a verdict whose deciding interval end is closer to the bound than this is called narrow


def deciding_intervals(h: dict) -> list:
    """The intervals a verdict rests on: the bootstrap interval and, where the rule of an addendum uses one, the Student-t interval over matches."""
    intervals = [h.get("ci95")]
    if h.get("t_interval_available"):
        intervals.append(h.get("t_ci95"))
    return [ci for ci in intervals if ci and ci[0] is not None and ci[1] is not None and ci[1] > ci[0]]


def clearance(h: dict, ci) -> float:
    """Distance between the bound of a decided hypothesis and the interval end that decides it, as a share of the interval's width."""
    lo, hi = ci
    bound = h.get("bound", 0.0) or 0.0
    kind, confirmed = h["kind"], h["verdict"] == "CONFIRMED"
    if kind == "within":
        gap = min(lo + bound, bound - hi) if confirmed else max(lo - bound, -bound - hi)
    elif kind in ("less", "strata_less", "matched"):
        gap = bound - hi if confirmed else lo - bound
    else:
        gap = lo - bound if confirmed else bound - hi
    return gap / (hi - lo)


def narrow(h: dict) -> bool:
    """A confirmed or refuted hypothesis whose verdict rests on an interval end that barely clears the bound.

    The protocol promises that such a conclusion "is said to do so" and gives no number. The number used here, a tenth of
    the interval's width, was chosen after the freeze (see the section on the decision rule).
    """
    if h.get("verdict") not in ("CONFIRMED", "REFUTED"):
        return False
    shares = [clearance(h, ci) for ci in deciding_intervals(h)]
    return bool(shares) and min(shares) < NARROW


def chip(h: dict) -> str:
    """The verdict of a hypothesis as a status token; a verdict that barely clears its bound says so."""
    return "{" + h["verdict"] + "}" + (" narrowly" if narrow(h) else "")


def outcome(h: dict) -> str:
    """Empty for a hypothesis confirmed with room to spare; otherwise its verdict in words, to be read as an exception."""
    if h["verdict"] == "CONFIRMED":
        return ", confirmed narrowly" if narrow(h) else ""
    return ", " + D.VERDICTS[h["verdict"]][2].lower() + (" narrowly" if narrow(h) else "")


def c2d_seed_qualifier(data) -> str:
    """A qualifier on the direction of `C2d-1` and `C2d-2`, read from the exploratory replication with further training seeds.

    Added on 2026-12-03, after the analysis of the further runs had been read; the limitations and ``reports/ledger_notes.md`` disclose it.
    Empty when the replication is absent or when every seed gives both estimates the sign of the registered run."""
    import report_replication as R                      # imported here: that module imports this one
    rep = R.load(data)
    if rep is None:
        return ""
    entries = [e for e in rep["hypotheses"] if e["id"] in ("C2d-1", "C2d-2")]
    if len(entries) != 2 or all(e.get("seeds_agree_in_sign") for e in entries):
        return ""
    registered, further = R.runs(rep)
    sign = lambda v: v > 0                                                                    # noqa: E731
    flipped = [s for s in further if any(sign(e["per_seed"][s]["point"]) != sign(e["per_seed"][registered]["point"]) for e in entries)]
    if not flipped:
        return ""
    one, five = entries
    est = lambda block: f"{pct(block['point'])} {ci_pct(block.get('ci95'))}"                 # noqa: E731
    seeds = " and ".join(f"seed {s}" for s in flipped)
    inside = all(abs(v) < e["bound"] for e in entries for s in rep["seeds"] for v in e["per_seed"][s]["ci95"])
    return (f" {R.count(len(further)).capitalize()} further training runs per map, added after these results had been read (exploratory; section *{R.TITLE}*), do not "
            f"repeat this direction. With {seeds} the full observer stands at {est(one['per_seed'][flipped[0]])} against the evidence memory alone at one frame per "
            f"step and at {est(five['per_seed'][flipped[0]])} with all five feeds (positive: the observer without the recurrent state is the better one); with "
            f"the {R.count(len(rep['seeds']))} seeds together the differences are {est(one['three_seeds'])} and {est(five['three_seeds'])}."
            + (" In every run both intervals lie inside the ±1 % margin; what changes between runs is the direction." if inside else "")
            + " Whether the recurrent state adds anything to the record depends on the training run. This qualifier was added after the analysis of the "
            "further runs had been read (see the limitations).")


def cited(h: dict, inside: bool = False) -> str:
    """Estimate with its hypothesis id, for use inside a sentence; ``inside``: the sentence already has the parentheses."""
    if h.get("point") is None:
        return f"not computed, `{h['id']}`" if inside else f"an amount that could not be computed from this result file (`{h['id']}`)"
    return f"{est(h)}, `{h['id']}`{outcome(h)}" if inside else f"{est(h)} (`{h['id']}`{outcome(h)})"


def say(h: dict, confirmed: str, refuted: str, other: str) -> str:
    """One of three sentences, by the verdict of a hypothesis; pending and missing results get the neutral one."""
    return {"CONFIRMED": confirmed, "REFUTED": refuted}.get(h["verdict"], other)


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def dev_column_note(data) -> str:
    """How the development-map column of the confirmatory tables is computed when that map has several training seeds."""
    analysis = data.result("analysis_priv_full_de_dust2.json") if data is not None else None
    seeds = (analysis or {}).get("seeds") or []
    if len(seeds) < 2:
        return ""
    return (f" The frozen analysis computes it from all {len(seeds)} training seeds stored for that map (seed means); the section on the development map shows one seed, "
            "so its numbers differ slightly.")


def group_table(doc: D.Doc, conf: dict, ids: tuple, caption: str = "") -> None:
    rows = []
    for hid in ids:
        h = H(conf, hid)
        point, interval = stat_text(h)
        dev = h.get("development") or {}
        dev_text = "" if dev.get("point") is None else (pct(dev["point"]) if h["kind"] in PERCENT else num(dev["point"]))
        rows.append([f"`{h['id']}`", h["text"], point, interval, rule_text(h), agreement(h), chip(h), dev_text])
    header, align = ["ID", "Statement fixed before the runs", "Pooled", "95 % interval", "Rule", "Maps", "Verdict", "Dev. map"], "llrrlclr"
    if not any(row[-1] for row in rows):                     # no development-map counterpart in this result file
        rows, header, align = [row[:-1] for row in rows], header[:-1], align[:-1]
    if any(" cells " in f" {row[1]} " for row in rows):       # the registered wording is printed unchanged
        caption = (caption + " " if caption else "") + "A *cell* in a registered statement is what the rest of this report calls a region-step."
    doc.table(header, rows, caption=caption, align=align)


CHECKS = "Manipulation checks"


def findings(conf: dict) -> list:
    """The hypotheses that count: everything except the manipulation checks."""
    return [h for h in conf["hypotheses"] if h["group"] != CHECKS]


def scorecard(doc: D.Doc, conf: dict) -> None:
    groups = []
    for h in conf["hypotheses"]:
        if h["group"] not in groups:
            groups.append(h["group"])

    def cells(name: str, hs: list, bold: bool = False) -> list:
        count = {v: sum(1 for h in hs if h["verdict"] == v) for v in ("CONFIRMED", "REFUTED", "INCONCLUSIVE", "PENDING", "NO DATA")}
        row = [name, str(len(hs))] + [str(count[v]) if count[v] else "" for v in ("CONFIRMED", "REFUTED", "INCONCLUSIVE")]
        if bold:
            row = [f"**{c}**" if c else "" for c in row[:2]] + [f"**{count[v]}**" for v in ("CONFIRMED", "REFUTED", "INCONCLUSIVE")]
        if count["PENDING"] or count["NO DATA"]:
            row[-1] = (row[-1] + f" ({count['PENDING'] + count['NO DATA']} pending)").strip()
        return row

    rows = [cells(group, [h for h in conf["hypotheses"] if h["group"] == group]) for group in groups if group != CHECKS]
    rows.append(cells("All findings", findings(conf), bold=True))
    checks = [h for h in conf["hypotheses"] if h["group"] == CHECKS]
    if checks:
        rows.append(cells("*Manipulation checks (not counted)*", checks))
    doc.table(["Claim", "Hypotheses", "Confirmed", "Refuted", "Inconclusive"], rows, align="lrrrr",
              caption="Verdicts of the hypotheses that were fixed before any model ran on the confirmatory maps. A hypothesis can be the statement that something does "
                      "*not* help; *confirmed* then means the absence of a benefit was established. Manipulation checks state outcomes that follow from how a condition is "
                      "built; they show that an intervention took effect and are not counted as findings. In the tables below a verdict is marked *narrowly* "
                      "when the end of the interval that decides it lies closer to the bound than a tenth of the interval's width.")


def results_gate(doc: D.Doc, conf: dict, data: Data | None = None) -> None:
    doc.h3("The gate: is one view enough?")
    h = H(conf, "C1")
    lead = say(h, "It does.", "On these maps it does not.", "The runs do not settle it.")
    tail = say(h, " The task is not solved by a single view, so the comparison between buying everything and buying little is worth making.", "", "")
    doc.p(f"Before asking how to choose a camera, the plan asks whether more than one view helps at all. {lead} Fed all five feeds, the main observer's Brier score differs "
          "from the same observer watching a single feed (one teammate's camera, replaced by the next living teammate's when that player dies) by "
          f"{cited(h)}.{tail}")
    group_table(doc, conf, ("C1",), "The gate hypothesis. *Dev. map* is the same statistic on the development map, for comparison only." + dev_column_note(data))


def classical_picks(data, maps: list) -> tuple:
    """Tuned parameters of the classical trackers per map and setting, from the ledger: ``(rows, settings, settings with a pick on a grid edge)``."""
    if data is None:
        return [], 0, 0
    latest = {}
    for event in T.ledger_events(data, "tune_classical"):
        track, _, map_name = str(event.get("experiment", "")).partition("/")
        if track == "priv_full" and map_name in maps and event.get("setting") and "persistence_hit" in event and "filter_det_gain" in event:
            latest[(map_name, event["setting"])] = event        # the last tuning of a setting is the one whose rows are stored
    rows, on_edge = [], 0
    for (map_name, setting), e in sorted(latest.items()):
        edges = [TRACKER_PARAMS.get(name, name) for name, flag in (e.get("pick_on_grid_edge") or {}).items() if flag]
        on_edge += bool(edges)
        rows.append([f"`{map_name}`", SETTING_NAMES.get(setting, setting),
                     f"{e['persistence_tau_now'] / STEPS_PER_SECOND:g} s / {e['persistence_tau_fut'] / STEPS_PER_SECOND:g} s",
                     f"{e['persistence_hit']:g}", f"{e['filter_miss_power']:g}", f"{e['filter_det_gain']:g}", "; ".join(edges) if edges else "none"])
    return rows, len(rows), on_edge


def wide_grid_note(data) -> str:
    """Exploratory re-tuning of the classical trackers with wider search ranges (``scripts/exploratory_edges.py``, added after the freeze)."""
    wide = data.result("exploratory_wide_grid.json") if data is not None else None
    if not wide or not wide.get("comparisons"):
        return ""
    names = ("persistence_tau_now", "persistence_tau_fut", "persistence_hit", "filter_miss_power", "filter_det_gain")
    total, changes = 0, []
    for map_name, by_setting in sorted(wide["picks"].items()):
        for setting, pair in sorted(by_setting.items()):
            if not pair.get("wide"):
                continue
            total += 1
            moved = [n for n in names if pair["frozen"].get(n) != pair["wide"].get(n)]
            if moved:
                edge = pair["wide"].get("pick_on_grid_edge") or {}
                shown = ", ".join(f"{param_words(n)} moved from {param_value(n, pair['frozen'][n])} to {param_value(n, pair['wide'][n])}" for n in moved)
                where = "again on the edge of the wider range" if any(edge.get(n) for n in moved) else "inside the wider range"
                changes.append(f"on `{map_name}` ({SETTING_NAMES.get(setting, setting)}) {shown}, {where}")
    maps = len(wide.get("maps") or [])
    text = ("**Exploratory check of the tuning (added after the freeze).** A pick on the edge of a search grid raises the question whether a wider grid would have made the "
            f"tracker stronger. The tuning of both trackers was therefore repeated on {maps} confirmatory map{'s' if maps != 1 else ''} with every search range extended on "
            "both sides, by a script added after the freeze that calls the frozen tuning routine (`scripts/exploratory_edges.py`). ")
    if not changes:
        return text + (f"None of the {total} tuned settings ended on a different pick: the edge picks were the best values of the wider ranges too, and the four "
                       "differences above are unchanged.")
    parts = []
    for c in wide["comparisons"]:
        w = c.get("observer_vs_wide")
        if c["budget"] != 2 and w:
            tracker = "persistence rule" if c["tracker"] == "persistence" else "transition filter"
            parts.append(f"{pct(w['relative'])} {ci_pct(w['relative_ci95'])} against the {tracker}, {c['setting']}")
    shifts = [abs(c["observer_vs_wide"]["relative"] - c["observer_vs_frozen"]["relative"]) for c in wide["comparisons"]
              if c["budget"] != 2 and c.get("observer_vs_wide") and c.get("observer_vs_frozen")]
    moved_text = ""
    if shifts:
        moved_text = (" None of the four differences moves by as much as 0.01 percentage points." if max(shifts) < 1e-4 else
                      f" The largest change among the four differences is {100 * max(shifts):.2f} percentage points.")
    return text + (f"{len(changes)} of the {total} tuned settings ended on a different pick: " + "; ".join(changes) + ". Against the re-tuned trackers the main observer "
                   "differs by " + "; ".join(parts) + f".{moved_text} This check carries no verdict.")


def results_memory(doc: D.Doc, conf: dict, data: Data | None = None) -> None:
    doc.h3("Memory: what remembering is worth")
    a1, a2 = H(conf, "C2a-1"), H(conf, "C2a-2")
    frame = (conf.get("decomposition") or {}).get("main_vs_frame__all_five") or {}
    share = (((frame.get("strata") or {}).get("visible_now") or {}).get("share")) or {}
    total = (frame.get("relative_total") or {}).get("point")
    view = ""
    if share.get("point") is not None and share.get("ci95") and total is not None and total < 0 < share["point"]:
        view = (f" Of the {pct(abs(total), 2, False)} with all five feeds, {100 * abs(total) * share['point']:.2f} percentage points ({pct(share['point'], 0, False)} "
                f"{ci_pct(share['ci95'], 0, False)} of the difference) fall on opponents in view at that step, where nothing has to be remembered.")
    doc.p("**Against no memory.** The same network without any memory sees only the frames of the current step. With one frame per step in rotation the main observer differs "
          f"from it by {cited(a1)}; with all five feeds, by {cited(a2)}.{view}")
    b1, b2, b3, b4 = (H(conf, f"C2b-{i}") for i in (1, 2, 3, 4))
    d1, d2 = H(conf, "C2d-1"), H(conf, "C2d-2")
    weak = weak_reference(conf)
    doc.p("**Which memory.** The main observer has two memories: a recurrent state, and an explicit record of what each camera last showed and how long ago. Removing the "
          f"record and keeping the recurrent state changes the score by {cited(b1)} at one frame per step and {cited(b2)} with all five feeds (negative: the full observer is "
          "better)." + (" " + weak if weak else ""))
    start = start_share(conf)
    if b3["verdict"] == b4["verdict"] == "CONFIRMED":
        attribution = "The record helps without the hand-written start."
        if start:
            attribution += (" The start is nevertheless part of the differences above: against the same architecture trained from a random start the main observer "
                            f"stands at {start} (descriptive).")
    elif "REFUTED" in (b3["verdict"], b4["verdict"]):
        attribution = "Without the hand-written start the record does not beat the recurrent state in at least one setting, so part of the gain above belongs to the start."
    else:
        attribution = "The intervals do not settle whether the record helps without the hand-written start in both settings."
    doc.p("The record is not learned from nothing: it starts out as the classical *last seen* rule and is trained from there. To separate the memory from that hand-written "
          f"start, the same architecture was also trained from a random initialisation. Against the recurrent state alone it differs by {cited(b3)} at one frame per step and "
          f"{cited(b4)} with all five feeds. {attribution}")
    if d1["verdict"] == d2["verdict"] == "CONFIRMED":
        ends = [h.get("ci95") or [None, None] for h in (d1, d2)]
        sizes = f"{pct(abs(d1['point']), 2, False)} at one frame per step and {pct(abs(d2['point']), 2, False)} with all five feeds"
        if all(ci[1] is not None and ci[1] < 0 for ci in ends):
            equivalence = ("Both lie inside the margin, and both intervals lie below zero: the recurrent state does add something to the evidence memory, "
                           f"{sizes}.{below_zero_note((d1, d2))} The protocol had declared a difference of less than 1 % too small to matter before the runs; by that "
                           "standard the simpler observer, which keeps only the record of what was seen, would have done as well.")
        elif all(ci[0] is not None and ci[0] > 0 for ci in ends):
            equivalence = ("Both lie inside the margin, and both intervals lie above zero: the recurrent state costs the evidence memory a little, "
                           f"{sizes}, less than the 1 % the protocol had declared too small to matter. The simpler observer, which keeps only the record of what was "
                           "seen, would have done as well.")
        elif all(None not in ci and ci[0] <= 0 <= ci[1] for ci in ends):
            equivalence = ("Both lie inside the margin. On these maps the recurrent state adds nothing measurable to the evidence memory: the simpler observer, which keeps "
                           "only the record of what was seen, would have done as well.")
        else:
            equivalence = ("Both lie inside the margin: whatever the recurrent state adds to the evidence memory is smaller than the 1 % the protocol had declared too "
                           "small to matter, and the simpler observer, which keeps only the record of what was seen, would have done as well.")
    elif "REFUTED" in (d1["verdict"], d2["verdict"]):
        equivalence = "At least one of the two lies outside the margin, so the two observers are not equivalent."
    else:
        equivalence = "The intervals do not settle whether the two observers are equivalent to within 1 %."
    doc.p("The converse was stated as an equivalence: adding the recurrent state to the record should change the score by less than 1 % in either direction. "
          f"Observed: {cited(d1)} and {cited(d2)}. {equivalence}{c2d_seed_qualifier(data)}")
    c1, c2, c3, c4 = (H(conf, f"C2c-{i}") for i in (1, 2, 3, 4))
    picks, settings, on_edge = classical_picks(data, conf.get("maps_with_results") or [])
    tuned = ""
    if settings:
        tuned = (f" In {on_edge} of the {settings} tuned settings at least one parameter was chosen at the edge of its search grid (table below)." if on_edge else
                 f" In none of the {settings} tuned settings was a parameter chosen at the edge of its search grid.")
    where = tracker_sentence(conf)
    like = matched_input_range(data)
    doc.p("**Against classical trackers.** Both classical trackers remember: the persistence rule keeps the last sighting, the transition filter propagates it. The rule "
          "reads the sightings in a purchased frame's token and nothing else; the filter also reads the camera player's position and view direction; the learned observer "
          "reads the whole token, which holds the player's health and flash state as well. These are comparisons between systems. Each tracker was tuned on validation, on the reported score, separately for every setting it is compared in."
          f"{tuned} Against the persistence rule the main observer differs by {cited(c1)} at one frame per step and {cited(c2)} with all five feeds; against the transition "
          f"filter by {cited(c3)} and {cited(c4)}." + (" " + where if where else "")
          + (" A like-for-like comparison, in which the learned observer is given the sightings alone, exists for the development map only (section *What the observer is "
             f"given*): there it scored {like} better than the trackers." if like else ""))
    note = wide_grid_note(data)
    if note:
        doc.p(note)
    memory_figure(doc, conf)
    e1, e2 = H(conf, "C3-1"), H(conf, "C3-2")
    text = ("**Frames saved.** The plan's central quantity is how much visual information can be left unprocessed. The main observer on a rotation was run at decreasing frame "
            "rates, down to one frame every eight seconds. ")
    if e2.get("point") is not None and not e2.get("never_reached"):
        fold2 = f": {e2['fold_fewer_frames']:.0f} times fewer frames for the same pooled score" if e2.get("fold_fewer_frames") else ""
        text += f"The like-for-like reference is its own memoryless version fed all five feeds (20 frames per second), whose score it reaches at {cited(e2)}{fold2}."
        if e2.get("censored_at_lowest_cost"):
            text += " That is the lowest rate tested, so the true figure may be lower still."
    elif e2.get("never_reached"):
        text += f"It does not reach the score of its own memoryless version fed all five feeds (20 frames per second) at any tested rate (`{e2['id']}`{outcome(e2)})."
    if e1.get("point") is None or e1.get("never_reached"):
        text += f" It does not reach the score of the persistence rule that receives all five feeds at any tested rate (`{e1['id']}`{outcome(e1)})."
    else:
        fold = f", {e1['fold_fewer_frames']:.0f} times fewer" if e1.get("fold_fewer_frames") else ""
        text += (f" It matches the persistence rule that receives all five feeds at {cited(e1)}{fold}. The two systems differ in more than their memory (the rule reads "
                 "sightings only), so this is a statement about the system and not about memory alone.")
        if e1.get("censored_at_lowest_cost"):
            text += " That is the lowest rate tested, so the true figure may be lower still."
    for h, what in ((e2, "its memoryless version"), (e1, "the persistence rule")):
        over = maps_beyond(h)
        if over and h.get("maps"):
            shown = "; ".join(f"on `{m}` " + ("it is not matched at any tested rate" if point is None else
                                               f"it needs {point:.2f} frames/s" + (" " + ci_num(ci).replace("n/a]", "not reached]") if ci else ""))
                              for m, point, ci in over)
            text += (f" Map by map, matching {what} holds on {h.get('maps_agreeing')} of {h['maps']} maps: {shown}, above the registered bound of "
                     f"{h['bound']:g} frames/s.")
    said = [(what, profile_text(p, numbers=True)) for what, p in (("its memoryless version", profile(conf, e2)), ("the persistence rule", profile(conf, e1))) if p]
    said = [(what, words) for what, words in said if words]
    if said:
        text += (" Equal pooled scores do not mean equal errors. Stratum by stratum, at the tested rates on either side of each match (a stratum counts as better or "
                 f"worse only where both rates differ from the reference by more than {MARGIN:g} in Brier score, in the same direction): "
                 + "; ".join(f"against {what} the observer is {words}" for what, words in said) + ".")
    doc.p(text)
    frontier_figure(doc, conf)
    group_table(doc, conf, ("C2a-1", "C2a-2", "C2b-1", "C2b-2", "C2b-3", "C2b-4", "C2d-1", "C2d-2", "C2c-1", "C2c-2", "C2c-3", "C2c-4", "C3-1", "C3-2"),
                "Memory and frame-efficiency hypotheses. *Dev. map* is the same statistic on the development map, for comparison only." + dev_column_note(data))
    if picks:
        doc.details("Tuned parameters of the classical trackers (table)",
                    ["Map", "Setting", "Persistence: forgetting time, now / forecast", "Persistence: fresh sighting", "Filter: weight of negative evidence",
                     "Filter: strength of a sighting", "Picks on the edge of the search grid"], picks, align="lllrrrl")


PLAN_TARGET = ("The plan names it a possible continuation target for the comparison with the strongest adapted learned selector at one and at two frames per step: "
               "\"at least a 5% reduction in Brier loss on validation, without worse log loss, or the same score with materially fewer observations\", and calls it "
               "an investigator-selected usefulness threshold, not a predicted result. The protocol registered the first branch at one frame per step and decides it "
               "on test matches. Two frames per step, and the second branch (the same score from materially fewer frames), were examined on the "
               "development map only; see *Every selector that was built* and *When to look* there. Registered: ")


def continuation_callout(doc: D.Doc, cont: dict, headroom: dict | None = None, clairvoyant: dict | None = None, complete: bool = True) -> None:
    """The plan's continuation target, stated with the comparison that decides it; undecided while confirmatory maps are missing."""
    if not cont:
        return
    text = PLAN_TARGET + cont.get("text", "")
    if "met" not in cont:
        doc.callout("The plan's continuation target", text + " The comparison needs the selectors' validation scores, which are not in this result file. {NO DATA}", kind="warn")
        return
    chosen = cont.get("strongest_learned_baseline") or {}
    counts = {}
    for name in chosen.values():
        counts[name] = counts.get(name, 0) + 1
    picked = ", ".join(f"{POLICY.get(name, name)} on {n} map{'s' if n != 1 else ''}" for name, n in sorted(counts.items(), key=lambda kv: -kv[1]))
    parts = [text, f"The strongest adapted learned selector was chosen per map by validation score ({picked})."]
    for key, label in (("vs_strongest_learned", "Against that selector"), ("vs_round_robin", "Against the rotation")):
        block = cont.get(key)
        if not block:
            continue
        excluded = " The interval excludes a 5 % reduction." if block.get("target_excluded_by_interval") else ""
        parts.append(f"{label} the gain selector's Brier score differs by {pct(block['relative_brier'])} {ci_pct(block['relative_brier_ci95'])}, "
                     f"log loss by {block['logloss_difference']:+.5f} (absolute)".replace("-", "−") + f".{excluded}")
    if headroom and headroom.get("verdict") == "CONFIRMED":
        hindsight = ""
        if clairvoyant and clairvoyant.get("relative_ci95") and clairvoyant["relative_ci95"][1] < -(cont.get("required_relative_brier_reduction") or 0.05):
            hindsight = (f" Only the clairvoyant query, which reads the labels, gains that much ({pct(clairvoyant['relative'])} {ci_pct(clairvoyant['relative_ci95'])} "
                         "against the rotation).")
        parts.append(f"Complete information itself gains less than 5 % over the rotation (`{headroom['id']}`), so no selector that chooses before it sees could be "
                     f"expected to meet the target with this observer.{hindsight} The target is the plan's own criterion and is reported as such.")
    else:
        parts.append("The target is the plan's own criterion and is reported as such.")
    if not complete:
        parts.append("Not every confirmatory map is in this result file, so the target is not decided yet. {PENDING}")
    else:
        parts.append("{MET}" if cont["met"] else "{NOT MET}")
    doc.callout("The plan's continuation target", " ".join(parts), kind="note" if cont["met"] and complete else "warn")


def control_callout(doc: D.Doc, control: dict | None) -> None:
    """The positive control: the same selector training on a task in which the choice of camera matters by construction."""
    if not control:
        return
    intro = ("A null result for selection is only informative if the selector training can find a gain where one exists. The control replaces the frames by a synthetic "
             "signal on the same replays: one feed at a time reports every living opponent, and the reporting feed moves every few seconds. Registered: ")
    maps = control.get("maps") or {}
    if not maps:
        doc.callout("Positive control of the selection machinery", intro + control.get("text", "") + " The control runs are not in this result file. {NO DATA}", kind="warn")
        return
    names = (("gain_h8_mlp", "first scorer design"), ("last_frame_salience", "follow the last sighting"), ("mvselect_stale", "MVSelect port"), ("sharma_reacquire", "scheduler port"))
    parts = [intro + control.get("text", "")]
    for m, v in maps.items():
        scores = v.get("brier_now") or {}
        lo, hi = scores.get("round_robin_alive"), scores.get("all_five")
        others = []
        if lo is not None and hi is not None and abs(lo - hi) > 1e-12:
            others = [f"{label} {num((lo - scores[name]) / (lo - hi))}" for name, label in names if scores.get(name) is not None]
        when = "" if v.get("after_the_freeze") else " (rows written before the freeze)"
        parts.append(f"`{m}`{when}: rotation {score(lo)}, all five feeds {score(hi)}; the gain selector recovers {num(v['recovered'])} {ci_num(v['ci95'])} of the gap"
                     + (f" (point estimates for comparison: {', '.join(others)})" if others else "") + ".")
    if not control.get("complete"):
        parts.append("{PENDING}")
    else:
        parts.append("{PASSED}" if control.get("passed") else "{FAILED}")
        if not control.get("passed"):
            parts.append("The selector training did not recover half of a gain that exists by construction on every control map, so the selection results on the real task "
                         "cannot be read as evidence about selection itself.")
    doc.callout("Positive control of the selection machinery", " ".join(parts), kind="note" if control.get("passed") else "warn")


DEPLOYABLE_K1 = ("gain_h8", "gain_h8_mlp", "mvselect_stale", "sharma_reacquire", "last_frame_salience", "random_alive", "round_robin", "fixed_camera",
                 "fixed_switch_on_death")


def rule_paragraph(conf: dict, data: Data | None = None) -> str:
    """The hand-written rule that follows the last sighting: against the rotation (a descriptive contrast of the frozen analysis) and against the learned selector
    (an exploratory paired contrast, ``scripts/exploratory_rule_vs_selector.py``). Every statement about a direction is read from the stored interval."""
    sel = (conf.get("descriptive") or {}).get("selectors_vs_rotation_k1") or {}
    rule = sel.get("last_frame_salience") or {}
    ci = rule.get("relative_ci95")
    if rule.get("relative") is None or not ci:
        return ""
    compared = [k for k in DEPLOYABLE_K1 if (sel.get(k) or {}).get("relative_ci95")]
    below = [k for k in compared if sel[k]["relative_ci95"][1] < 0]
    import report_replication as R                      # imported here: that module uses this one's helpers
    rep = R.load(data)
    where = " in the registered run" if rep is not None else ""      # with further training runs stored, the registered numbers are named as such
    text = ("**A hand-written rule.** *Follow the last sighting* prefers the feed whose last purchased frame showed an opponent, the more so the fresher that frame, "
            f"with a bonus for feeds that have waited long. Against the rotation it stands at {pct(rule['relative'])} {ci_pct(ci)}")
    if ci[1] < 0:
        only = (f", the only one of the {len(compared)} deployable one-frame policies compared with the rotation by the frozen analysis whose interval lies below zero"
                if below == ["last_frame_salience"] else "")
        head = H(conf, "C4-1")
        room = (f" The gain is small: reading all five feeds instead of one frame per step in rotation is worth {pct(abs(head['point']), 2, False)} on the same "
                "scale."
                if head.get("point") is not None else "")
        text += f": it is better than taking turns{where}{only}.{room}"
    elif ci[0] > 0:
        text += f": it is worse than taking turns{where}."
    else:
        text += f": it cannot be told apart from taking turns{where}."
    text += " The protocol registers no statement on this rule, so the contrast is descriptive."
    vs_rot = (((data.result("exploratory_rule_vs_selector.json") if data is not None else None) or {}).get("contrasts") or {}).get("rule_vs_rotation") or {}
    loose = []
    for key, label in (("logloss_now", "log loss"), ("brier_fut", "the Brier score one second ahead"), ("logloss_fut", "log loss one second ahead")):
        e = vs_rot.get(key) or {}
        if ci[1] < 0 and e.get("relative") is not None and e.get("relative_ci95") and e["relative_ci95"][1] >= 0:
            side = "includes zero" if e["relative_ci95"][0] <= 0 else "lies above zero"
            loose.append(f"{label} ({pct(e['relative'])} {ci_pct(e['relative_ci95'])}: the interval {side})")
    if loose:
        text += (" In the exploratory paired comparison described next, its advantage over the rotation is not established under " + R.both(loose) + ".")
    direct = (((data.result("exploratory_rule_vs_selector.json") if data is not None else None) or {}).get("contrasts") or {}).get("gain_vs_rule") or {}
    c = direct.get("brier_now") or {}
    if c.get("relative") is not None and c.get("relative_ci95"):
        lo, hi = c["relative_ci95"]
        verdict = ("the learned selector is worse than the hand-written rule" if lo > 0 else "the learned selector is better than the hand-written rule" if hi < 0
                   else "the two cannot be told apart")
        maps = len(c.get("maps") or [])
        agree = f" (the rule is the better one on {c.get('maps_positive')} of {maps} maps)" if lo > 0 and maps else ""
        others = [(label, direct[key]) for key, label in (("logloss_now", "log loss"), ("brier_fut", "Brier score one second ahead"),
                                                           ("logloss_fut", "log loss one second ahead"))
                  if (direct.get(key) or {}).get("relative") is not None and (direct.get(key) or {}).get("relative_ci95")]
        ahead = ""
        if others:
            same = sum(1 for _, e in others if (lo > 0 and e["relative_ci95"][0] > 0) or (hi < 0 and e["relative_ci95"][1] < 0))
            ahead = " Under the other scores the same contrast is " + "; ".join(f"{pct(e['relative'])} {ci_pct(e['relative_ci95'])} ({label})" for label, e in others) + "."
            if lo > 0 or hi < 0:
                ahead += (" All of these intervals lie on the same side of zero." if same == len(others) else
                          f" The interval lies on the same side of zero for {same} of these {len(others)} scores: the difference is small, and it is not established "
                          "under every score.")
        text += (" Two intervals against a common reference do not compare two policies with each other, so the paired contrast was computed after the pooled results "
                 f"had been read (`scripts/exploratory_rule_vs_selector.py`; exploratory, no verdict): the gain selector's Brier score is {pct(c['relative'])} "
                 f"{ci_pct(c['relative_ci95'])} relative to the rule's, so{where} {verdict}{agree}.{ahead}")
    if rep is not None:
        text += R.selection_note(rep)
    return text


def results_selection(doc: D.Doc, conf: dict, data: Data | None = None) -> None:
    doc.h3("Selection: how much is there to gain")
    g1, g1b, g2, g3 = H(conf, "C4-1"), H(conf, "C4-1b"), H(conf, "C4-2"), H(conf, "C4-3")
    room = say(g1, "The plan's target for a learned selector, as registered a Brier score 5 % below that of the strongest adapted learned selector and of the "
                   "rotation, is larger than what five times the frames deliver over the rotation.",
               "On these maps complete information is worth more than the 5 % the plan asked of a selector, so the target was within reach in principle.",
               "The interval does not settle whether complete information is worth the 5 % the plan asked of a selector.")
    doc.p("**Headroom.** A selector that buys one frame per step cannot be expected to know more than an observer that buys all five. With the same observer, the whole "
          f"benefit of complete information over a plain rotation is {cited(g1)}. {room}")
    stays = "stays" if g1.get("verdict") == "CONFIRMED" else "is"
    spec = say(g1b, f"The headroom {stays} below the target when each side gets its own observer",
               "With an observer fine-tuned for each side the headroom exceeds the target",
               f"With an observer fine-tuned for each side the interval does not settle whether the headroom {stays} below the target")
    doc.p("That comparison asks one observer, trained on a mixture of schedules, to serve both settings, which could understate what complete information is worth. Two "
          "copies of the observer were therefore fine-tuned, one for all five feeds and one for the rotation, each kept only where it beat its starting weights on "
          f"validation. {spec}: {cited(g1b)}.")
    clair = say(g3, " It beats complete information, which a selector that chooses before it sees is not expected to do: its choice is conditioned on the label "
                    "and passes label "
                    "information to the score. It is a diagnostic of that side channel and not a bound for a deployable selector.",
                " On these maps it does not beat complete information. Its choice is conditioned on the label, so it remains a diagnostic and not a bound for a selector "
                "that chooses before it sees.",
                " The interval does not settle whether it beats complete information. Its choice is conditioned on the label, so it is a diagnostic and not a bound for a "
                "selector that chooses before it sees.")
    doc.p(f"The visibility oracle, which always buys the frame that shows the most opponents, differs from the rotation by {cited(g2)}. The clairvoyant one-step query "
          "picks, among the five candidate frames, the one after which the realised loss is lowest. Buying one frame per step, it differs from the observer that reads "
          f"all five by {cited(g3)}.{clair}")
    doc.h3("Selection: what the learned selectors deliver")
    s1, s2, s3, s4 = H(conf, "C5-1"), H(conf, "C5-2"), H(conf, "C5-3"), H(conf, "C5-4")
    equivalent = say(s1, "On these maps the two are equivalent to within 1 %", "On these maps the two differ by more than 1 %",
                     "The interval does not settle whether the two are equivalent to within 1 %")
    doc.p("**The gain selector against the rotation.** With the observer held fixed, the gain selector chooses one camera per step from the observer's memory and the "
          f"bookkeeping of past queries. {equivalent}: {cited(s1)}; a negative value means the selector is better.")
    sel = (conf.get("descriptive") or {}).get("selectors_vs_rotation_k1") or {}
    ports = ""
    if sel.get("mvselect_stale") and sel.get("sharma_reacquire"):
        ports = (f" Against the rotation the MVSelect port stands at {pct(sel['mvselect_stale']['relative'])} {ci_pct(sel['mvselect_stale']['relative_ci95'])} and the scheduler "
                 f"port at {pct(sel['sharma_reacquire']['relative'])} {ci_pct(sel['sharma_reacquire']['relative_ci95'])} (positive: worse than the rotation; descriptive contrasts with no registered statement).")
    doc.p(f"**Against the adapted selectors from prior work.** The gain selector differs from the MVSelect port by {cited(s2)} and from the scheduler port by {cited(s3)} "
          f"(negative: the gain selector is better).{ports}")
    coverage = say(s4, "Regular coverage is worth something, and a selector has to do at least as well as that before it can add anything.",
                   "On these maps random coverage is not worse than taking turns.", "The interval does not settle whether regular coverage matters.")
    doc.p(f"**Coverage.** Asking a random living camera instead of taking turns changes the score by {cited(s4)}. {coverage}")
    rule_text = rule_paragraph(conf, data)
    if rule_text:
        doc.p(rule_text)
    selection_figure(doc, conf)
    control_callout(doc, conf.get("control"))
    continuation_callout(doc, conf.get("continuation") or {}, H(conf, "C4-1"),
                         ((conf.get("descriptive") or {}).get("selectors_vs_rotation_k1") or {}).get("clairvoyant_1step"), complete=bool(conf.get("complete", True)))
    group_table(doc, conf, ("C4-1", "C4-1b", "C4-2", "C4-3", "C5-1", "C5-2", "C5-3", "C5-4"), "Selection hypotheses.")


def strata_parts(h: dict, names: tuple) -> float | None:
    """Sum of the named strata's parts of a relative difference (share of the difference times the relative difference)."""
    shares, total = h.get("strata_share") or {}, h.get("relative_total")
    if total is None or any(shares.get(name) is None for name in names):
        return None
    return float(sum(shares[name] for name in names) * total)


def results_source(doc: D.Doc, conf: dict) -> None:
    doc.h3("Where the skill comes from")
    f1, f2 = H(conf, "C6-1"), H(conf, "C6-2")
    doc.p("The pooled score mixes region-steps of very different kinds. Each occupied region-step was assigned to a stratum by how recently *any* of the five teammates had "
          "that opponent in view, a reference that does not depend on which frames a policy bought. A difference between two configurations then splits into the parts that "
          "fall on each stratum, and the hypotheses compare those parts directly.")
    strata_figure(doc, conf)
    never, recent = strata_parts(f1, ("never_seen",)), strata_parts(f1, ("visible_now", "hidden_0_2s"))
    detail = ""
    if never is not None and recent is not None and f1.get("relative_total") is not None:
        detail = (f" In units of the prior's score, the rotation changes the total by {pct(f1['relative_total'])}, the part on opponents no teammate has seen in the round "
                  f"by {pct(never)} and the part on opponents in view now or within the last two seconds by {pct(recent)}.")
    facts = never_seen_facts(conf)
    sums = ""
    if facts:
        sums = (f" This is a statement about sums. Opponents never seen hold {pct(facts['cells'], 0, False)} of the region-steps that hold an opponent and receive "
                f"{pct(facts['improvement'], 0, False)} of the rotation's improvement on occupied region-steps; per opponent the gain is {facts['larger']} in view (Brier score "
                f"{facts['in_view'][0]:.3f} with the prior, {facts['in_view'][1]:.3f} with the rotation) than never seen ({facts['never'][0]:.3f} and "
                f"{facts['never'][1]:.3f}).")
    first = say(f1, "Summed over the map, the rotation improves on the prior more on opponents that no teammate has seen in the round than on opponents in view now or "
                    f"within the last two seconds: the difference between the two parts is {cited(f1)} of the prior's score.",
                "On these maps the frames pay mostly through what they show: the rotation's improvement over the prior is larger on opponents in view now or within the last "
                f"two seconds than on opponents never seen (difference between the two parts: {cited(f1)} of the prior's score).",
                "The rotation's improvement on opponents never seen and its improvement on opponents in view now or within the last two seconds cannot be ranked "
                f"(difference between the two parts: {cited(f1)} of the prior's score).")
    kept = sightings_kept(conf)
    without = ""
    if set(kept) == {"rotation", "all_five"}:
        much = min(v["kept"] for v in kept.values()) >= 0.25
        without = ((" Much of the skill does not depend on sightings: with" if much else " With") + " every purchased frame that showed an opponent withheld (next "
                   f"section), the observer keeps {pct(kept['rotation']['kept'], 0, False)} of its improvement over the prior at one frame per step and "
                   f"{pct(kept['all_five']['kept'], 0, False)} with all five feeds (point estimates of descriptive contrasts)")
        blind = [kept[t]["blind"] for t in ("rotation", "all_five")]
        if all(b is not None and b > 0 for b in blind):
            without += f"; with no frame at all it reaches {pct(blind[0], 0, False)} and {pct(blind[1], 0, False)} of those improvements"
        without += (". That the teammates' own positions serve as context is one reading of this; it was examined on the development map only (section *What the "
                    "observer is given*).")
    near, far = strata_parts(f2, ("visible_now", "hidden_0_2s")), strata_parts(f2, ("hidden_2_8s", "hidden_8s_plus", "never_seen"))
    detail2 = ""
    if near is not None and far is not None:
        detail2 = (f" In units of the rotation's score, the extra feeds change the part on opponents in view now or within two seconds by {pct(near)} and the part on "
                   f"all other opponents together by {pct(far)}.")
    second = say(f2, "The additional sixteen frames per second of complete information act on recent sightings: what they add is larger on opponents in view now or seen "
                     f"within two seconds than on all other opponents together (difference {cited(f2)} of the rotation's score).",
                 "On these maps the additional sixteen frames per second do not act mainly on recent sightings: what they add on all other opponents together is larger "
                 f"(difference {cited(f2)} of the rotation's score).",
                 "Whether the additional sixteen frames per second act mainly on recent sightings is not settled "
                 f"(difference between the two parts: {cited(f2)} of the rotation's score).")
    doc.p(f"{first}{detail}{sums}{without}")
    doc.p(f"{second}{detail2}")
    decomposition_figure(doc, conf)
    group_table(doc, conf, ("C6-1", "C6-2"), "Hypotheses on the source of the improvements. The statistic is a weighted sum of the strata's parts of the pooled Brier "
                                             "difference, relative to the score of the configuration the difference is taken against.")


def results_evidence(doc: D.Doc, conf: dict, retention: dict | None = None) -> None:
    doc.h3("Retained evidence: does the observer use what it saw?")
    r2, r3, r5a, r5b, r6, r7 = (H(conf, i) for i in ("C7-2", "C7-3", "C7-5a", "C7-5b", "C7-6", "C7-7"))
    m1, m2, m3 = H(conf, "M1"), H(conf, "M2"), H(conf, "M3")
    doc.p("The plan requires the gains to be explained by retained evidence. The test replays the frames a policy bought, with one intervention, and leaves the purchase "
          "times and the cost untouched.")
    rem = (conf.get("descriptive") or {}).get("removal") or {}
    controls = [rem.get(f"{trace}__remove_matched_vs_intact") for trace in ("evgru__all_five_k5", "evgru__round_robin_alive_k1")]
    control = ""
    if all(controls):
        flat = all(c["relative_ci95"][0] <= 0 <= c["relative_ci95"][1] or abs(c["relative"]) < 0.002 for c in controls)
        values = f"{pct(controls[0]['relative'])} with all five feeds and {pct(controls[1]['relative'])} on the rotation trace"
        control = (f" Withholding the matched frames alone leaves the score where it was ({values})." if flat else
                   f" Withholding the matched frames alone changes the score too, by {values}.")
    doc.p("**Sightings against matched frames.** Withholding every purchased frame that showed an opponent is compared with withholding the same number of purchased frames "
          "that showed none, drawn from the same population and as close in time as possible. With all five feeds the Brier score after withholding the sightings differs "
          f"from the score after withholding the matched frames by {cited(r2)}; on the rotation trace, by {cited(r3)}.{control}")
    shares = [h.get("share_of_occupied") for h in (r6, r7)]
    parts = [damage_parts(h) for h in (r6, r7)]
    described = ""
    if all(v is not None for v in shares) and all(parts):
        (v6, e6, n6), (v7, e7, n7) = parts
        negative = n6 < 0 and n7 < 0
        described = (f" As point estimates in units of the intact score, the damage is {pct(v6)} on opponents in view, {pct(e6)} on opponents seen earlier and {pct(n6)} "
                     f"on opponents never seen with all five feeds, and {pct(v7)}, {pct(e7)} and {pct(n7)} on the rotation trace."
                     + (" Withholding sightings slightly helps on opponents never seen." if negative else "")
                     + (f" The part on opponents seen earlier is {pct(shares[0], 0, False)} of the net damage on occupied region-steps in both settings"
                        if pct(shares[0], 0, False) == pct(shares[1], 0, False) else
                        f" The part on opponents seen earlier is {pct(shares[0], 0, False)} and {pct(shares[1], 0, False)} of the net damage on occupied region-steps")
                     + (", a sum that includes that negative part" if negative else ""))
        if min(v6, e6, v7, e7) > 0:
            described += f", and {pct(e6 / (v6 + e6), 0, False)} and {pct(e7 / (v7 + e7), 0, False)} of the damage on opponents in view or seen earlier"
        described += "."
    elif all(v is not None for v in shares):
        described = (f" As point estimates, the part on such opponents is {pct(shares[0], 0, False)} of the net damage on occupied region-steps with all five feeds and "
                     f"{pct(shares[1], 0, False)} on the rotation trace.")
    kept = say(r6, " That part of the score is what the memory had kept.", "", "") if r6["verdict"] == r7["verdict"] else ""
    doc.p("**Where the damage falls.** If the observer used only what is in view at the moment, withholding sightings would hurt on opponents currently in view and nowhere "
          "else. The registered statement is that more than a quarter of the damage on region-steps holding an opponent falls on opponents that are out of every "
          "teammate's view at that step but were seen earlier. The damage on those opponents, minus a quarter of the damage on all occupied region-steps, is "
          f"{cited(r6)} of the intact score with all five feeds and {cited(r7)} on the rotation trace (positive: more than a quarter).{described}{kept}")
    order = say(r5a, "The order of old evidence matters", "On these maps the order of old evidence does not matter in the stated direction",
                "Whether the order of old evidence matters is not settled") if r5a["verdict"] == r5b["verdict"] else "The two traces give different verdicts"
    doc.p("**Order of old evidence.** In this condition the frames of the first half of a round change places among themselves, the second half is delivered as recorded, "
          "and only the second half is scored, against the intact replay scored on the same steps. An observer without memory is unaffected by construction, so a "
          f"change shows that the observer uses when things were seen and not only what was seen. {order}: {cited(r5a)} with all five feeds and {cited(r5b)} on the "
          "rotation trace.")
    doc.p("**Manipulation checks.** Three outcomes follow from how the conditions are built. They were registered only to show that the interventions took effect and are "
          f"not counted as findings: withholding sightings hurts ({cited(m1, True)}), clearing the memory every two seconds hurts ({cited(m2, True)}), and delivering every "
          f"frame at another frame's time hurts ({cited(m3, True)}). The last two put the observer into states it never met in training, so their size mixes the loss of "
          "evidence with distribution shift; the matched removal above is the clean test.")
    removal_figure(doc, conf)
    group_table(doc, conf, ("C7-2", "C7-3", "C7-5a", "C7-5b", "C7-6", "C7-7"), "Retained-evidence hypotheses.")
    group_table(doc, conf, ("M1", "M2", "M3"), "Manipulation checks (not counted as findings).")
    import report_extras                                  # imported here: that module uses this one's helpers

    if report_extras.retention_figure(doc, retention, where="Confirmatory maps", png="conf_retention"):
        doc.p("The same stored replays show the memory directly. " + report_extras.retention_sentence(retention) + " This is a description of the trained models, added "
              "after the hypothesis list was final and before the freeze, and computed on these maps after their protocol runs; it illustrates the memory results above "
              "and carries no verdict of its own.")


SECONDARY = (("logloss_now", "Log loss, current occupancy"), ("brier_fut", "Brier score, one second ahead"), ("logloss_fut", "Log loss, one second ahead"))


def rule_holds(h: dict, ci) -> bool | None:
    """Does a pooled interval satisfy the hypothesis' rule? (The same test as the decision rule, without the count of maps.)"""
    if not ci or ci[0] is None or ci[1] is None:
        return None
    lo, hi = ci
    bound = h.get("bound", 0.0) or 0.0
    if h["kind"] in ("less", "strata_less"):
        return hi < bound
    if h["kind"] == "matched":
        return hi <= bound
    if h["kind"] == "within":
        return lo > -bound and hi < bound
    return lo > bound


def secondary_table(doc: D.Doc, conf: dict) -> None:
    """The same hypotheses under the three secondary metrics: where does the pooled interval stop satisfying the rule?"""
    rows = []
    contrasts = sum(1 for h in findings(conf) if h["kind"] in CONTRAST)
    primary = [h for h in findings(conf) if h["kind"] not in CONTRAST and rule_holds(h, h.get("ci95"))]
    if not primary:
        return
    for metric, label in SECONDARY:
        held, lost, missing = 0, [], 0
        for h in primary:
            sec = (h.get("secondary") or {}).get(metric)
            ok = rule_holds(h, sec.get("ci95")) if sec else None
            if ok is None:
                missing += 1
            elif ok:
                held += 1
            else:
                value = pct(sec["point"]) if h["kind"] in PERCENT else num(sec["point"])
                interval = ci_pct(sec["ci95"]) if h["kind"] in PERCENT else ci_num(sec["ci95"])
                lost.append(f"`{h['id']}` ({value} {interval})")
        rows.append([label, f"{held} of {len(primary) - missing}", "; ".join(lost) if lost else "none"])
    doc.h3("The same hypotheses under the secondary metrics")
    doc.p(f"The verdicts use the Brier score for current occupancy. The table repeats the interval test for the {len(primary)} hypotheses whose pooled interval satisfies its "
          "rule under that metric, with each of the three other scores in its place. A hypothesis listed as an exception is one whose conclusion depends on the metric. "
          f"The {contrasts} hypotheses on strata are defined for the primary metric only and are left out, as are the manipulation checks.")
    doc.table(["Metric", "Pooled interval still satisfies the rule", "Exceptions (estimate under that metric)"], rows, align="lrl")


def per_map_table(doc: D.Doc, conf: dict) -> None:
    """Every hypothesis on every map: the estimates behind the count of agreeing maps."""
    maps = scored_maps(conf)
    if len(maps) < 2:
        return
    rows = []
    for h in conf["hypotheses"]:
        per = h.get("per_map") or {}
        cells = []
        for m in maps:
            value = (per.get(m) or {}).get("point")
            cells.append("" if value is None else pct(value) if h["kind"] in PERCENT else num(value))
        rows.append([f"`{h['id']}`", *cells, stat_text(h)[0], agreement(h)])
    doc.details("Every hypothesis on every map (table)", ["ID", *[f"`{m}`" for m in maps], "Pooled", "Maps agreeing"], rows, align="l" + "r" * (len(maps) + 1) + "c")
    doc.p("Point estimates of every hypothesis on each confirmatory map, in the units of its pooled statistic (per cent for relative differences, frames per second "
          "for the two frame-efficiency statements). A map has five or six test matches, so a single cell is a noisy estimate; the verdicts rest on the pooled interval "
          "and on how many maps agree in direction.", cls="cap")


def results(doc: D.Doc, conf: dict, data: Data | None = None) -> None:
    doc.h2("Confirmatory results", "results")
    maps = scored_maps(conf)
    matches = scored_count(conf, "test_matches")
    episodes = scored_count(conf, "test_episodes")
    import report_replication as R                      # imported here: that module uses this one's helpers
    rep = R.load(data)
    further = (f" Every number in this section comes from that one registered run per map; what {R.count(len(rep['seeds']) - 1)} further training runs per map give "
               f"is reported in the section *{R.TITLE}*." if rep is not None else "")
    doc.p(f"Privileged-token track, {plural(len(maps), 'map')} ({', '.join('`' + m + '`' for m in maps)}), {matches} test matches, {episodes:,} episodes, one run per map with the frozen "
          "command. Differences are relative differences in Brier score for current occupancy unless stated otherwise; the last part of this section repeats the tests "
          "with log loss and with both scores for one second ahead." + further)
    integrity = conf.get("integrity") or {}
    if integrity:
        ok = integrity.get("ok")
        package = integrity.get("package_files_changed_since_freeze") or []
        run_scripts = integrity.get("run_scripts_changed_since_freeze") or []
        others = integrity.get("other_files_changed_or_added_since_freeze") or []
        amendments = integrity.get("amendments") or []
        if ok:
            text = "every confirmatory row was written after the freeze by the frozen code."
            if not package and not run_scripts and not amendments:
                text += " No file of the package and neither of the two scripts that produce and analyse the rows has changed since the freeze."
            elif amendments:
                text += f" {plural(len(amendments), 'amendment')} to the frozen code {'was' if len(amendments) == 1 else 'were'} recorded after the freeze; see the protocol."
            if others:
                text += (f" When the analysis ran, {plural(len(others), 'other file')} had changed or been added since the freeze, none of which writes a row of the "
                         "protocol (report builders, analysis and exploratory scripts); the limitations list the files as they stand in this build.")
        else:
            text = "**not clean**; see `reports/results/` for the list of rows and files that differ from the freeze record."
        doc.p("Integrity check of the stored rows against the freeze record: " + text)
    scorecard(doc, conf)
    results_gate(doc, conf, data)
    results_memory(doc, conf, data)
    results_selection(doc, conf, data)
    results_source(doc, conf)
    results_evidence(doc, conf, data.result("retention_priv_full.json") if data else None)
    secondary_table(doc, conf)
    per_map_table(doc, conf)
    score_table(doc, conf, "Pooled scores of every configuration that enters a hypothesis.")


def build(data: Data) -> tuple:
    import report_dev                                   # imported here: these modules use this one's helpers
    import report_cost
    import report_replication
    import report_summary
    import report_visual

    skipped = []
    conf = data.confirm
    doc = D.Doc(PROJECT_TITLE, PLAN_HEADLINE if headline_kept(conf) else REVISED_HEADLINE, deck_meta(data))
    if not report_summary.section_summary(doc, data):
        skipped.append("summary (reports/results/confirmatory_priv_full.json)")
    T.section_question(doc, data)
    T.section_task(doc, data)
    T.section_methods(doc, data)
    T.section_design(doc, data)
    if conf is None:
        skipped.append("confirmatory results (reports/results/confirmatory_priv_full.json)")
    else:
        results(doc, conf, data)
        if not report_replication.section(doc, data):
            skipped.append("further training runs on the confirmatory maps (reports/results/exploratory_seed_replication.json)")
    if not report_visual.section(doc, data):
        skipped.append("visual track (reports/results/analysis_vis_dino672_full_de_dust2.json, confirmatory_vis_dino672_full.json)")
    if not report_cost.section(doc, data):
        skipped.append("cost profile (reports/results/cost_profile_vis_dino672_full_de_dust2.json)")
    if conf is not None:
        report_summary.section_claim(doc, data)
    if not report_dev.section(doc, data):
        skipped.append("development map (reports/results/analysis_priv_full_de_dust2.json)")
    report_summary.section_limits(doc, data)
    T.section_checks(doc, data)
    T.section_repro(doc, data)
    return doc, skipped
