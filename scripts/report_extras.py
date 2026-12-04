"""Descriptive analyses that sit beside the hypothesis tests: retention curves, the audit of the gain labels, what the
policies look at, reliability diagrams, the ladder of input tracks, the positive control for selection, joint adaptation
and the slot-permutation check.

Every function reads one stored result and returns False when it is absent, so a build without that result simply
leaves the block out. Nothing here carries a verdict.
"""

from __future__ import annotations

import report_charts as C
import report_doc as D
from report_sections import ci_pct, pct, score

GAIN_CATEGORIES = (("new_sighting", "Shows an opponent the belief does not place"), ("resighting", "Shows only opponents the belief already places"),
                   ("no_sighting", "Shows no opponent"), ("gone_unknown", "Player gone, not yet known to the policy"), ("known_gone", "Player already known to be gone"))
COVERAGE_POLICIES = (("round_robin_alive", "Rotation", "blue", False), ("random_alive", "Random living teammate", "grey", False),
                     ("last_frame_salience", "Follow the last sighting", "grey", False), ("fixed_switch_on_death", "One feed, switch on death", "grey", False),
                     ("gain_h8", "Gain selector", "aqua", False), ("gain_h8_mlp", "Gain selector, first scorer design", "aqua", False),
                     ("gain_h1", "Gain selector, one-step labels", "aqua", False),
                     ("gain_h8_nomem", "Gain selector without memory input", "aqua", False), ("sight_new", "Sighting forecaster, new", "aqua", False),
                     ("sight_any", "Sighting forecaster, any", "aqua", False), ("mvselect_stale", "MVSelect port, stale", "aqua", False),
                     ("mvselect_seq", "MVSelect port, sequential", "aqua", False), ("sharma_reacquire", "Scheduler port, re-acquisition", "aqua", False),
                     ("sharma_belief", "Scheduler port, belief", "aqua", False), ("visibility_oracle", "Visibility oracle", "orange", True),
                     ("clairvoyant_1step", "Clairvoyant query", "orange", True))
TRACKS = {"priv_full": "Privileged token (labels of the camera player and of visible opponents)", "priv_self": "Own state only (no opponent fields)",
          "priv_det": "Detections only (regions of visible opponents)", "state": "Perfect sensor: the true current occupancy in every purchased frame",
          "ctrl_beacon": "Positive control: one informative feed at a time", "vis_dino672_full": "Video frame, frozen encoder, all patch tokens",
          "vis_dino672_pool16": "Video frame, adapter read-out of 16 pooled tokens", "vis_dino672_emb": "Video frame, read-out followed by the adapter's 128-d embedding",
          "vis_dino672_cls": "Video frame, class token of the frozen encoder (no adapter)"}


def point(entry: dict | None, key: str = "point"):
    return None if not entry else entry.get(key)


def share(entry: dict | None, digits: int = 1) -> str:
    """A stored ratio with its interval, as percentages."""
    if not entry or entry.get("point") is None:
        return ""
    return f"{pct(entry['point'], digits, False)} {ci_pct(entry.get('ci95'), digits, False)}"


# ----------------------------------------------------------------------------------------------------------------------
# retention
# ----------------------------------------------------------------------------------------------------------------------
def retention_curve(ret: dict | None, trace: str = "round_robin_alive__k1", observer: str = "evgru", condition: str = "intact", map_name: str | None = None):
    """Mean probability on the true region per time bin (first bin: in view now; last bin: never shown); one map's curve of a pooled file on request."""
    main = ((ret or {}).get("curves") or {}).get(f"{observer}__{trace}")
    cond = ((main or {}).get("conditions") or {}).get(condition)
    if not cond:
        return None
    return (cond.get("per_map") or {}).get(map_name) if map_name else cond.get("mean_probability")


def sighting_lifts(ret: dict | None, trace: str = "round_robin_alive__k1") -> bool:
    """True if an opponent on a purchased frame gets at least twice the probability of an opponent that was never shown."""
    m = retention_curve(ret, trace)
    return bool(m) and m[0] >= 2 * m[-1]


def retention_figure(doc: D.Doc, ret: dict | None, *, where: str, png: str, trace: str = "round_robin_alive__k1") -> bool:
    """Probability on an opponent's true region against the time since the last purchased sighting of that opponent."""
    if not ret:
        return False
    main = (ret.get("curves") or {}).get(f"evgru__{trace}")
    if not main or "intact" not in main["conditions"]:
        return False
    plain = (ret["curves"].get(f"gru__{trace}") or {}).get("conditions", {}).get("intact")
    bins = main["bins"]
    cats = bins[:-1] + ["", "never seen"]

    def spread(values):                                   # a gap before the last bin: it is not a point on the time axis
        return None if values is None else list(values[:-1]) + [None, values[-1]]

    def one(name, cond, role, hollow=False, dashed=False, per_map=False, label_at=None):
        return {"name": name, "role": role, "hollow": hollow, "dashed": dashed, "values": spread(cond["mean_probability"]), "lo": spread(cond.get("ci95_lo")),
                "hi": spread(cond.get("ci95_hi")), "label_at": label_at,
                "faint": [spread(v) for v in cond.get("per_map", {}).values()] if per_map and len(cond.get("per_map", {})) > 1 else []}

    conds = main["conditions"]
    series = [one("Main observer", conds["intact"], "blue", per_map=True, label_at=(1, "above"))]
    if plain:
        series.append(one("Recurrent state only", plain, "grey", label_at=(0, "above")))
    if "remove_sightings" in conds:
        series.append(one("Main observer, sightings withheld", conds["remove_sightings"], "blue", hollow=True, dashed=True, label_at=(0, "below")))
    svg = C.curves(cats, series, aria=f"{where}: probability on an opponent's true region by time since that opponent was last seen on a purchased frame",
                   y_label="Mean probability on the opponent's true region", note="higher is better", x_label="Time since the opponent last appeared on a purchased frame",
                   end_labels=False)
    extra = [one("Main observer, memory cleared every 2 s", conds[name], "blue") for name in ("reset_8",) if name in conds]
    header = ["Time since last purchased sighting", "Opponent-steps"] + [s["name"] for s in series + extra]
    rows = []
    for i, name in enumerate(bins):
        j = i if i < len(bins) - 1 else len(cats) - 1
        cells = []
        for s in series + extra:
            v, lo, hi = s["values"][j], (s["lo"] or [None] * len(cats))[j], (s["hi"] or [None] * len(cats))[j]
            cells.append("" if v is None else f"{v:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if lo is not None and hi is not None else ""))
        rows.append([name, f"{int(conds['intact']['pairs'][i]):,}"] + cells)
    n_maps = len(main.get("maps", []))
    doc.figure(f"{where}: " + ("how long a sighting stays in the belief" if sighting_lifts(ret, trace) else "what a purchased sighting does to the belief"),
               "Mean probability the observer puts on the region an opponent is really in, grouped by how long ago that opponent last appeared on a frame the policy bought "
               f"(rotation over living teammates, one frame per step; {main['matches']} test matches" + (f" of {n_maps} maps, thin lines: single maps" if n_maps > 1 else "") +
               "). Whiskers are 95 % intervals over matches and rounds. The last column holds opponents that never appeared on a purchased frame. The table view adds the "
               "main observer with its memory cleared every two seconds. Descriptive; no hypothesis refers to this figure.", svg=svg, png=png, table=(header, rows))
    return True


def retention_sentence(ret: dict | None, trace: str = "round_robin_alive__k1", reference: list | None = None) -> str:
    """The figure in words, built from the stored numbers. ``reference``: the main observer's curve with label tokens on the same map, where one is stored."""
    if not ret:
        return ""
    main = (ret.get("curves") or {}).get(f"evgru__{trace}")
    plain = (ret.get("curves") or {}).get(f"gru__{trace}")
    if not main:
        return ""
    m = main["conditions"]["intact"]["mean_probability"]
    bins = main["bins"]
    at = {name: v for name, v in zip(bins, m)}
    if not sighting_lifts(ret, trace):
        # a curve on which a sighting does not stand out (video): say what a sighting adds and what the unseen opponents get, and claim no decay
        withheld = retention_curve(ret, trace, condition="remove_sightings")
        text = f"At the step an opponent is on a purchased frame the main observer puts {m[0]:.3f} on the right region" + (
            f", where label tokens give {reference[0]:.3f}" if reference else "") + "."
        if withheld:
            text += (f" With the frames that show an opponent withheld the figure is {withheld[0]:.3f}, so the read-out of a sighting adds about {m[0] - withheld[0]:.2f}.")
        text += f" Opponents that never appeared on a purchased frame get {m[-1]:.3f}" + (f" ({reference[-1]:.3f} with label tokens)" if reference else "")
        if withheld and withheld[0] < m[-1] and m[0] < m[-1]:
            text += (": more than an opponent in view gets even with its sighting. The context predicts the places of unseen opponents better than the places of "
                     "opponents in view, and what the adapter reads from a frame does not make up the difference.")
        else:
            text += "."
        return text + f" Four to eight seconds after a sighting the main observer puts {at.get('4–7.75 s', m[5]):.3f} on the right region."
    text = (f"At the step an opponent is on a purchased frame the main observer puts {m[0]:.2f} on the right region; a quarter of a second later {m[1]:.2f}, after one to "
            f"two seconds {at.get('1–1.75 s', m[3]):.2f}, after four to eight seconds {at.get('4–7.75 s', m[5]):.2f}, and for opponents it has never been shown {m[-1]:.2f}.")
    if plain and "intact" in plain["conditions"]:
        g = plain["conditions"]["intact"]["mean_probability"]
        text += (f" The observer with a recurrent state only puts {g[0]:.2f} on the right region at the step of the sighting itself and {g[-1]:.2f} on opponents it has never "
                 "been shown: its forecast hardly moves when an opponent is in view.")
    return text


# ----------------------------------------------------------------------------------------------------------------------
# gain labels
# ----------------------------------------------------------------------------------------------------------------------
def gain_audit(doc: D.Doc, audit: dict | None) -> bool:
    if not audit or "val" not in audit.get("splits", {}):
        return False
    val, train = audit["splits"]["val"], audit["splits"].get("train")
    horizons = [h for h in audit.get("horizons", (1, 8)) if f"horizon_{h}" in val]
    if not horizons:
        return False
    panels = []
    for h in horizons:
        block = val[f"horizon_{h}"]["by_category"]
        bars = []
        for key, label in GAIN_CATEGORIES:
            e = block.get(key) or {}
            if e.get("n", 0) > 1 and e.get("se") is not None:
                bars.append((label, e["mean"], e["mean"] - 1.96 * e["se"], e["mean"] + 1.96 * e["se"]))
            else:
                bars.append((label, e.get("mean"), None, None))
        seconds = h / 4
        panels.append({"title": f"Gain over the next {seconds:g} s" + (" (the selector's training label)" if h == 8 else ""),
                       "subtitle": "squared error saved by buying this frame, summed over regions and both heads", "bars": bars, "role": "aqua"})
    svg = C.bar_panels(panels, aria="Mean counterfactual gain of one more frame, by what the frame turns out to show", unit="raw", digits=3, shared_scale=False)
    header = ["What the candidate frame turns out to be", "Share of candidates"]
    for h in horizons:
        header += [f"Mean gain, {h / 4:g} s", "Share negative"]
    rows = []
    for key, label in GAIN_CATEGORIES:
        row = [label, pct(val["category_share"].get(key), 1, False)]
        for h in horizons:
            e = val[f"horizon_{h}"]["by_category"].get(key) or {}
            row += ["" if e.get("mean") is None else f"{e['mean']:+.4f}".replace("-", "−"), "" if e.get("share_negative") is None else pct(e["share_negative"], 0, False)]
        rows.append(row)
    doc.figure("Development map: what one more frame is worth, by what it turns out to show",
               f"`de_dust2` validation matches, {val['decision_steps']:,} sampled decision steps under the rotation. For every candidate camera the frozen observer was run "
               "forward with and without that frame; the gain is the loss saved. Categories use hidden labels and exist for this audit only. Whiskers: ±1.96 standard errors "
               "over candidates (not clustered by match).", svg=svg, png="dev_gain_audit", table=(header, rows))
    h = 8 if 8 in horizons else horizons[-1]
    block = val[f"horizon_{h}"]

    def gain(x: float) -> str:
        return f"{x:+.4f}".replace("-", "−")

    def corr(x: float) -> str:
        text = f"{x:.2f}"
        return "0.00" if text in ("-0.00", "0.00") else text.replace("-", "−")

    parts = [f"Averaged over all candidates a frame is worth {gain(block['all_candidates']['mean'])}; the frame the rotation picks {gain(block['round_robin_choice']['mean'])}; "
             f"the best candidate in hindsight {gain(block['best_candidate_in_hindsight']['mean'])}."]
    sel = block.get("selector")
    if sel:
        parts.append(f"The trained gain selector's pick is worth {gain(sel['choice']['mean'])}. Its predicted gains correlate with the realised ones at "
                     f"r = {corr(sel['pearson_predicted_vs_realised'])} (rank correlation {corr(sel['spearman_predicted_vs_realised'])}), and "
                     f"{pct(sel['choice_category_share'].get('new_sighting'), 1, False)} of its picks show an opponent the belief does not place, against "
                     f"{pct(val['category_share'].get('new_sighting'), 1, False)} of all candidates.")
    if train and f"horizon_{h}" in train:
        t = train[f"horizon_{h}"]
        parts.append(f"On training matches, where the labels are made and the observer was fitted, the same averages are {gain(t['all_candidates']['mean'])} over all candidates "
                     f"and {gain(t['best_candidate_in_hindsight']['mean'])} for the best in hindsight, so the labels are "
                     + ("close to" if abs(t['all_candidates']['mean'] - block['all_candidates']['mean']) < 0.25 * abs(block['all_candidates']['mean']) + 1e-9 else "not the same as")
                     + " what held-out matches give.")
    doc.p(" ".join(parts) + f" (Units: training loss, {h / 4:g} s horizon, validation matches.)")
    return True


# ----------------------------------------------------------------------------------------------------------------------
# what the policies look at
# ----------------------------------------------------------------------------------------------------------------------
def coverage(doc: D.Doc, cov: dict | None, analysis: dict | None, budget: int = 1) -> bool:
    if not cov or not analysis:
        return False
    versus = ((analysis.get("selectors") or {}).get(f"k{budget}") or {}).get("vs_round_robin") or {}
    points, rows = [], []
    for name, label, role, hollow in COVERAGE_POLICIES:
        e = cov["policies"].get(f"{name}__k{budget}")
        if not e or "event_coverage" not in e:
            continue
        cmp = versus.get(name, {}).get("brier_now") if name != "round_robin_alive" else {"relative": 0.0, "relative_ci95": None}
        rows.append([label, share(e.get("event_coverage")), share(e.get("long_event_coverage")), share(e.get("enemy_recent_1s")), share(e.get("hit_rate")),
                     share(e.get("switch_rate"), 0) if "switch_rate" in e else "", share(e.get("stay_after_hit"), 0) if "stay_after_hit" in e else "",
                     "" if not cmp else pct(cmp["relative"])])
        if cmp:
            ci, xc = cmp.get("relative_ci95"), e["event_coverage"].get("ci95")
            points.append({"label": label, "x": e["event_coverage"]["point"], "y": cmp["relative"], "role": role, "hollow": hollow,
                           "x_lo": xc[0] if xc else None, "x_hi": xc[1] if xc else None, "y_lo": ci[0] if ci else None, "y_hi": ci[1] if ci else None})
    full = cov["policies"].get("all_five__k5")
    gate = ((analysis.get("gates") or {}).get(f"all_five_vs_round_robin_k{budget}") or {}).get("brier_now")
    if full and gate and "event_coverage" in full:
        ci = gate.get("relative_ci95")
        points.append({"label": "All five feeds", "x": full["event_coverage"]["point"], "y": gate["relative"], "role": "orange", "hollow": False,
                       "y_lo": ci[0] if ci else None, "y_hi": ci[1] if ci else None})
        rows.append(["All five feeds (20 frames/s)", share(full.get("event_coverage")), share(full.get("long_event_coverage")), share(full.get("enemy_recent_1s")),
                     share(full.get("hit_rate")), "", "", pct(gate["relative"])])
    if len(points) < 3:
        return False
    frames = "one frame" if budget == 1 else "two frames"
    svg = C.scatter(points, aria=f"Development map, {frames} per step: share of sighting events caught against Brier score relative to the rotation",
                    x_label="Share of sighting events in which a purchased frame shows the opponent at least once",
                    y_label="Brier score relative to the rotation (negative: better)", x_digits=0, y_digits=1)
    doc.figure(f"Development map, {frames} per step: catching more sightings against forecasting better",
               "`de_dust2` test split. A sighting event is a maximal run of steps during which one opponent is visible to at least one living teammate. Horizontal position: the "
               "share of events a policy catches. Vertical position: its Brier score against the rotation, same observer. Hollow markers read hidden state. Whiskers are "
               "95 % intervals over matches and rounds.", svg=svg, png=f"dev_coverage_k{budget}",
               table=(["Policy", "Events caught", "Events of 1 s or more caught", "Visible opponents seen within 1 s", "Frames that show an opponent", "Changes camera",
                       "Stays after a sighting", "Brier vs rotation"], rows))
    return True


# ----------------------------------------------------------------------------------------------------------------------
# reliability
# ----------------------------------------------------------------------------------------------------------------------
def reliability(doc: D.Doc, rel: dict | None, where: str = "Development map", config: str = "evgru__round_robin_alive__k1", png: str = "dev_reliability") -> bool:
    if not rel or config not in rel.get("configs", {}):
        return False
    entry = rel["configs"][config]
    panels = []
    for head, title in (("now", "Current occupancy"), ("fut", "Occupancy one second ahead")):
        raw, cal = entry.get(f"{head}_raw"), entry.get(f"{head}_calibrated")
        if not raw or not cal:
            continue
        panels.append({"title": title, "series": [{"name": "Raw output", "role": "grey", "hollow": True, "points": [tuple(p) for p in raw["logit_width"]]},
                                                 {"name": "After calibration on validation matches", "role": "blue", "hollow": False,
                                                  "points": [tuple(p) for p in cal["logit_width"]]}]})
    if not panels:
        return False
    svg = C.calibration(panels, aria=f"{where}: reliability diagrams of the main observer under the rotation, raw and calibrated, both heads")
    names = (("prior__no_observation__k0", "Side-and-time prior"), ("evgru__round_robin_alive__k1", "Main observer, rotation"),
             ("evgru__round_robin_alive__k2", "Main observer, rotation, two frames per step"), ("evgru__all_five__k5", "Main observer, all five feeds"),
             ("evgru__gain_h8__k1", "Main observer, gain selector"))
    rows = []
    for key, label in names:
        e = rel["configs"].get(key)
        if not e:
            continue
        rows.append([label, pct(e["now_raw"]["base_rate"], 2, False), pct(e["now_raw"]["ece_equal_mass"], 3, False), pct(e["now_calibrated"]["ece_equal_mass"], 3, False),
                     pct(e["fut_raw"]["ece_equal_mass"], 3, False), pct(e["fut_calibrated"]["ece_equal_mass"], 3, False)])
    doc.figure(f"{where}: reliability of the forecasts",
               f"Test split, main observer under the rotation, {entry['now_raw']['cells']:,} region-steps, grouped by forecast in bins of equal width in log-odds; a "
               "calibrated forecaster lies on the diagonal. The base rate of an occupied region is "
               f"{pct(entry['now_raw']['base_rate'], 1, False)}, so most of the mass sits at the lower left.", svg=svg, png=png,
               table=(["Configuration", "Base rate", "ECE now, raw", "ECE now, calibrated", "ECE +1 s, raw", "ECE +1 s, calibrated"], rows))
    return True


# ----------------------------------------------------------------------------------------------------------------------
# input tracks, positive control, joint adaptation, permutation
# ----------------------------------------------------------------------------------------------------------------------
def ladder(doc: D.Doc, analysis: dict | None, caption: str) -> bool:
    cross = (analysis or {}).get("cross_track") or {}
    configs = (("round_robin_alive_k1", "Rotation, 4 frames/s"), ("round_robin_alive_k2", "Rotation, 8 frames/s"), ("all_five_k5", "All five, 20 frames/s"))
    rows = []
    for other, block in cross.items():
        if not isinstance(block, dict) or "error" in block:
            continue
        cells = []
        for key, _ in configs:
            e = (block.get(key) or {}).get("brier_now")
            cells.append("" if not e or not e.get("a") else f"{score(e['b'])} ({pct((e['b'] - e['a']) / e['a'])})")
        if any(cells):
            rows.append([TRACKS.get(other, other)] + cells)
    if not rows:
        return False
    doc.table(["Input of the observer"] + [title for _, title in configs], rows, align="l" + "r" * len(configs), caption=caption)
    return True


def input_matched(doc: D.Doc, analysis: dict | None, other: str = "priv_det") -> bool:
    """The learned observer given the sightings alone, against the classical trackers on the same purchased frames."""
    block = ((analysis or {}).get("input_matched") or {}).get(other) or {}
    configs = (("round_robin_alive_k1", "Rotation, 4 frames/s"), ("round_robin_alive_k2", "Rotation, 8 frames/s"), ("all_five_k5", "All five, 20 frames/s"))
    rows = []
    for name, label in (("persistence", "Persistence rule (reads the same sightings)"), ("filter", "Transition filter (also reads the camera player's pose)")):
        cells = []
        for key, _ in configs:
            e = (block.get(f"{name}__{key}") or {}).get("brier_now")
            cells.append("" if not e else f"{pct(e['relative'])} {ci_pct(e.get('relative_ci95'))}")
        if any(cells):
            rows.append([label] + cells)
    if not rows:
        return False
    doc.table(["Observer given sightings only, against"] + [title for _, title in configs], rows, align="l" + "r" * len(configs),
              caption="Development map: the main observer retrained on a token that holds the regions of the opponents visible in the frame and nothing else, against the "
                      "classical trackers on the same purchased frames. Relative difference in Brier score; negative: the learned observer is better. Brackets are 95 % "
                      "intervals over matches and rounds.")
    return True


def prior_score(analysis: dict | None):
    for row in (analysis or {}).get("rows", []):
        if (row["observer"], row["policy"], row["budget"]) == ("prior", "no_observation", 0):
            return row["brier_now"]
    return None


def kept(analysis: dict | None, other: str, key: str):
    """Share of this track's improvement over the prior that the observer trained on another input keeps in one setting (point estimate), or ``None``."""
    prior = prior_score(analysis)
    block = ((analysis or {}).get("cross_track") or {}).get(other)
    e = ((block or {}).get(key) or {}).get("brier_now") if isinstance(block, dict) else None
    if prior is None or not e or e.get("a") is None or e.get("b") is None or prior - e["a"] <= 0:
        return None
    return (prior - e["b"]) / (prior - e["a"])


def input_reading(analysis: dict | None) -> str:
    """The two tables on the observer's input in words, from the stored scores."""
    prior = prior_score(analysis)
    one = {name: kept(analysis, name, "round_robin_alive_k1") for name in ("priv_self", "priv_det")}
    five = {name: kept(analysis, name, "all_five_k5") for name in ("priv_self", "priv_det")}
    parts = []
    if None not in one.values():
        text = (f"Measured against the prior ({score(prior)}) at one frame per step, the observer that is given the camera player's own state and no opponent field "
                f"keeps {pct(one['priv_self'], 0, False)} of the improvement the full token gives, and the observer given the sightings alone "
                f"{pct(one['priv_det'], 0, False)}")
        if None not in five.values():
            text += f"; with all five feeds the shares are {pct(five['priv_self'], 0, False)} and {pct(five['priv_det'], 0, False)}"
        text += "."
        if min(one.values()) > 0.5:
            text += (" Each kind of information alone recovers most of the improvement at one frame per step, and the two shares add up to more than the whole: to a "
                     "large part the camera player's own state and the sightings stand in for each other.")
        text += " The shares are point estimates from one training run of each observer."
        parts.append(text)
    block = ((analysis or {}).get("cross_track") or {}).get("state")
    e = ((block or {}).get("round_robin_alive_k1") or {}).get("brier_now") if isinstance(block, dict) else None
    if e and e.get("b") is not None:
        parts.append("The perfect sensor is a check of the machinery: handed the true occupancy in the purchased frame, the observer's error all but vanishes "
                     f"({score(e['b'])}).")
    matched = ((analysis or {}).get("input_matched") or {}).get("priv_det") or {}
    cis = [c for c in ((m.get("brier_now") or {}) for m in matched.values()) if c.get("relative_ci95")]
    if cis and all(c["relative_ci95"][1] < 0 for c in cis):
        sizes = sorted(abs(c["relative"]) for c in cis)
        parts.append("Given the sightings alone, the learned observer still beats both classical trackers on the same frames, by "
                     f"{pct(sizes[0], 1, False).replace(' %', '')} to {pct(sizes[-1], 1, False)}: its advantage over them is not only an advantage of input.")
    return " ".join(parts)


def control(doc: D.Doc, ctrl: dict | None, setting: str, labels: dict | None = None) -> bool:
    """The positive control for selection: one feed at a time carries the information and the informative feed moves."""
    if not ctrl:
        return False
    labels = labels or {}
    block = (ctrl.get("selectors") or {}).get("k1") or {}
    versus, recovered = block.get("vs_round_robin") or {}, block.get("recovered") or {}
    gate = (ctrl.get("gates") or {}).get("all_five_vs_round_robin_k1")
    names = (("gain_h8", "Gain selector"), ("gain_h8_mlp", "Gain selector, first scorer design"), ("mvselect_stale", "MVSelect port, stale views"),
             ("sharma_reacquire", "Scheduler port, re-acquisition reward"), ("last_frame_salience", "Follow the last sighting"), ("random_alive", "Random living teammate"),
             ("visibility_oracle", "Visibility oracle (hindsight)"), ("clairvoyant_1step", "Clairvoyant query (hindsight)"))
    rows = []
    if gate and "brier_now" in gate:
        rows.append(["All five feeds (20 frames/s)", pct(gate["brier_now"]["relative"]), ci_pct(gate["brier_now"].get("relative_ci95")), "100 % by definition"])
    for name, label in names:
        e = (versus.get(name) or {}).get("brier_now")
        if not e:
            continue
        rec = recovered.get(name)
        rows.append([labels.get(name, label), pct(e["relative"]), ci_pct(e.get("relative_ci95")),
                     "" if not rec else f"{pct(rec['point'], 0, False)} {ci_pct(rec.get('ci95'), 0, False)}"])
    if len(rows) < 2:
        return False
    doc.table(["Policy, one frame per step", "Brier vs rotation", "95 % interval", "Share of the rotation-to-all-five gap recovered"], rows, align="lrrr",
              caption=f"Positive control on `de_dust2`, {setting}. The last column is the share of the difference between the rotation and all five feeds that a policy "
                      "recovers; a negative share means the policy is worse than the rotation.")
    return True


def simple_contrasts(doc: D.Doc, block: dict | None, labels: dict, header: str, caption: str) -> bool:
    rows = []
    for key, entry in (block or {}).items():
        e = (entry or {}).get("brier_now")
        if not e:
            continue
        rows.append([labels.get(key, key), score(e.get("a")), score(e.get("b")), pct(e.get("relative")), ci_pct(e.get("relative_ci95"))])
    if not rows:
        return False
    doc.table([header, "Brier", "Reference", "Relative difference", "95 % interval"], rows, align="lrrrr", caption=caption)
    return True


def joint(doc: D.Doc, analysis: dict | None) -> bool:
    labels = {"joint_gain_h8_vs_frozen_k1": "Fine-tuned observer with the original selector, against the frozen pair",
              "joint_gain_h8_joint_vs_frozen_k1": "Fine-tuned observer with a refitted selector, against the frozen pair",
              "joint_round_robin_alive_vs_frozen_k1": "Fine-tuned observer under the rotation, against the frozen observer under the rotation"}
    return simple_contrasts(doc, (analysis or {}).get("joint"), labels, "Joint adaptation, one frame per step",
                            "Development map: the observer fine-tuned on the gain selector's own acquisition traces, then the selector refitted on the fine-tuned observer. "
                            "Negative: the adapted system is better than the reference.")


def permutation(doc: D.Doc, analysis: dict | None) -> bool:
    block = (analysis or {}).get("permutation") or {}
    labels, seen = {}, {}
    names = {"gain_h8": "Gain selector", "round_robin_alive": "Rotation over living teammates"}
    for key in block:
        observer, rest = key.split("__", 1)
        policy = rest.split("+perm")[0]
        seen[policy] = seen.get(policy, 0) + 1
        labels[key] = f"{names.get(policy, policy.replace('_', ' '))}, camera slots relabelled ({'first' if seen[policy] == 1 else 'second' if seen[policy] == 2 else f'no. {seen[policy]}'} relabelling)"
    return simple_contrasts(doc, block, labels, "Slot-permutation check",
                            "Development map: the same policy and observer with the five camera slots relabelled at random within each episode, against the original order. "
                            "A difference would mean something depends on a camera's fixed identity.")


def provenance(analysis: dict | None, frozen: str | None) -> str:
    """One sentence on which code produced the rows of an analysis."""
    ids = (analysis or {}).get("code_identities") or {}
    if not ids:
        return ""
    total = sum(ids.values())
    if frozen and set(ids) == {frozen}:
        return f"All {total} stored evaluations behind this section were written by the frozen code (`{frozen}`)."
    parts = []
    for identity, n in sorted(ids.items(), key=lambda kv: -kv[1]):
        if identity in ("unrecorded", "", None):
            parts.append(f"{n} carry no identity (written before identities were recorded)")
        elif frozen and identity == frozen:
            parts.append(f"{n} were written by the frozen code (`{identity}`)")
        else:
            parts.append(f"{n} by an earlier version (`{identity}`)")
    return f"Of the {total} stored evaluations behind this section, " + ", ".join(parts) + "."


MASKED = (("gain_h8", "Gain selector"), ("mvselect_stale", "MVSelect port"), ("sharma_reacquire", "Scheduler port (re-acquisition reward)"),
          ("gain_h1", "Gain selector, one-step labels"), ("gain_h8_nomem", "Gain selector without observer memory"), ("sharma_belief", "Scheduler port (belief reward)"))


def mask_changes(analysis: dict | None, before: dict | None) -> list:
    """The learned selectors that exist in both versions, first build and retrained with the dead-camera rule, one frame per step.

    Each entry: label, share of purchases without a frame and comparison with the rotation (stored paired contrast), before and after.
    """
    if not analysis or not before:
        return []
    old = {(r["policy"], r["budget"]): r for r in before.get("rows", [])}
    new = {(r["policy"], r["budget"]): r for r in analysis.get("rows", []) if r.get("observer") == "evgru" and r.get("every") == 1}
    old_vs = (before.get("vs_round_robin") or {}).get("k1") or {}
    new_vs = (((analysis.get("selectors") or {}).get("k1") or {}).get("vs_round_robin")) or {}
    out = []
    for name, label in MASKED:
        o, n = old.get((name, 1)), new.get((name, 1))
        ov, nv = old_vs.get(name), (new_vs.get(name) or {}).get("brier_now")
        if not (o and n and ov and nv) or abs(o["brier_now"] - n["brier_now"]) < 1e-8:
            continue                                            # not retrained with the mask in this build
        out.append({"label": label, "wasted_before": 1.0 - o["valid_per_step"], "before": ov, "wasted_after": 1.0 - n["valid_per_step"], "after": nv})
    return out


def mask_table(doc: D.Doc, analysis: dict | None, before: dict | None) -> bool:
    """The learned selectors as first built (free to re-buy cameras known to be dead) next to the masked versions the study uses."""
    changes = mask_changes(analysis, before)
    if not changes:
        return False
    rows = [[c["label"], pct(c["wasted_before"], 1, False), f"{pct(c['before']['relative'])} {ci_pct(c['before'].get('relative_ci95'))}",
             pct(c["wasted_after"], 1, False), f"{pct(c['after']['relative'])} {ci_pct(c['after'].get('relative_ci95'))}"] for c in changes]
    old = {(r["policy"], r["budget"]): r for r in before.get("rows", [])}
    new = {(r["policy"], r["budget"]): r for r in analysis.get("rows", []) if r.get("observer") == "evgru" and r.get("every") == 1}
    ref = new.get(("round_robin_alive", 1)) or old.get(("round_robin_alive", 1))
    doc.table(["Selector, one frame per step", "First version: purchases without a frame", "Brier vs rotation", "With the mask: purchases without a frame", "Brier vs rotation"],
              rows, align="lrrrr", compact=True,
              caption="Development map: the learned selectors as first trained, when they were free to ask a camera again after it had answered that it has no frame, and "
                      "retrained with the rule that every learned and adapted selector now follows. A purchase without a frame is charged like any other"
                      + (f"; the rotation makes {pct(1.0 - ref['valid_per_step'], 1, False)} of its purchases that way, one per teammate death." if ref else "."))
    return True
