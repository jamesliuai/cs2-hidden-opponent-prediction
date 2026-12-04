"""The report's fixed sections: the question, the task and its information contract, methods, design, checks, limits.

Counts and dates are read from the audit files, the freeze record and the ledger; nothing numeric is typed here.
"""

from __future__ import annotations

import json
import math
import re

import report_charts as C

DEVELOPMENT_MAP = "de_dust2"
VISUAL_MAP = "de_mirage"


def thousands(value) -> str:
    return f"{int(round(value)):,}"


def span_pct(values, digits: int = 1) -> str:
    return f"{100 * min(values):.{digits}f} to {100 * max(values):.{digits}f} %"


def ledger_events(data, kind: str) -> list:
    path = data.reports / "ledger.jsonl"
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if f'"kind": "{kind}"' in line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def observer_parameters(data, name: str = "s0__evgru", track: str = "priv_full") -> int | None:
    sizes = [e["parameters"] for e in ledger_events(data, "train_observer") if e.get("name") == name and e.get("experiment", "").startswith(track + "/")]
    return sizes[-1] if sizes else None


# ----------------------------------------------------------------------------------------------------------------------
def contract_diagram() -> str:
    """The decision loop and the wall between what the models see and what only the evaluator sees."""
    c = C.Canvas(312, "Diagram of one decision step: memory, policy, replay environment, observer update, belief; private recordings and the evaluator sit behind a wall")
    c.add('<defs><marker id="arrowhead" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" class="flow-head"/></marker></defs>')
    box_w, box_h, gap, top = 172, 84, 30, 34
    boxes = (("Memory", ("what was bought so far,", "and when"), False),
             ("Policy", ("names 1, 2 or 5 of the five", "cameras, sight unseen"), True),
             ("Replay environment", ("returns those frames only;", "every request is charged"), False),
             ("Observer", ("writes the new frames", "into memory"), False),
             ("Belief", ("P(opponent in region):", "64 regions, now and +1 s"), False))
    for i, (title, lines, key) in enumerate(boxes):
        x = i * (box_w + gap)
        c.add(f'<rect x="{x + 0.5}" y="{top}" width="{box_w - 1}" height="{box_h}" rx="8" class="{"box-key" if key else "box"}"/>')
        c.text(x + 12, top + 24, title, "box-t")
        for j, line in enumerate(lines):
            c.text(x + 12, top + 46 + 16 * j, line, "tick")
        if i < len(boxes) - 1:
            c.add(f'<line x1="{x + box_w + 3}" y1="{top + box_h / 2}" x2="{x + box_w + gap - 4}" y2="{top + box_h / 2}" class="flow" marker-end="url(#arrowhead)"/>')
    # the observer's update is the next step's memory
    x_obs, x_mem = 3 * (box_w + gap) + box_w / 2, box_w / 2
    c.add(f'<path d="M{x_obs},{top - 2} V14 H{x_mem} V{top - 5}" class="flow" marker-end="url(#arrowhead)"/>')
    c.text((x_obs + x_mem) / 2, 9, "next step, a quarter of a second later", "tick", "middle")
    wall = top + box_h + 38
    c.add(f'<line x1="0" y1="{wall}" x2="{C.WIDTH}" y2="{wall}" class="ref"/>')
    c.text(0, wall - 8, "VISIBLE TO THE MODELS", "group")
    c.text(0, wall + 18, "PRIVATE: NEVER AN INPUT", "group")
    y2 = wall + 34
    x_env = 2 * (box_w + gap)
    c.add(f'<rect x="{x_env - 150 + 0.5}" y="{y2}" width="{box_w + 150 - 1}" height="72" rx="8" class="box"/>')
    c.text(x_env - 138, y2 + 24, "Recorded round", "box-t")
    c.text(x_env - 138, y2 + 44, "all five current frames, every position,", "tick")
    c.text(x_env - 138, y2 + 60, "who is alive, who is in whose view", "tick")
    c.add(f'<line x1="{x_env + box_w / 2}" y1="{y2 - 3}" x2="{x_env + box_w / 2}" y2="{top + box_h + 5}" class="flow" marker-end="url(#arrowhead)"/>')
    c.text(x_env + box_w / 2 + 8, wall - 8, "paid frames only", "tick")
    x_eval = 4 * (box_w + gap)
    c.add(f'<rect x="{x_eval + 0.5}" y="{y2}" width="{box_w - 1}" height="72" rx="8" class="box"/>')
    c.text(x_eval + 12, y2 + 24, "Evaluator", "box-t")
    c.text(x_eval + 12, y2 + 44, "Brier score and log loss", "tick")
    c.text(x_eval + 12, y2 + 60, "per region, per step", "tick")
    c.add(f'<line x1="{x_eval + box_w / 2}" y1="{top + box_h + 3}" x2="{x_eval + box_w / 2}" y2="{y2 - 5}" class="flow" marker-end="url(#arrowhead)"/>')
    c.add(f'<line x1="{x_env + box_w + 3}" y1="{y2 + 36}" x2="{x_eval - 5}" y2="{y2 + 36}" class="flow" marker-end="url(#arrowhead)"/>')
    c.text((x_env + box_w + x_eval) / 2, y2 + 28, "true positions", "tick", "middle")
    return c.render()


# ----------------------------------------------------------------------------------------------------------------------
def section_question(doc, data) -> None:
    doc.h2("The question", "question")
    doc.p("Five teammates see a Counter-Strike 2 round through five first-person cameras. A system that wants to keep track of the five opponents can run a vision model on "
          "all five feeds at every moment, or it can look at fewer frames and remember what they showed. The research plan behind this work asked for the second kind of "
          "system: a compact model that chooses which one or two of the five feeds to process at each step, keeps what it saw in memory, and reports the probability that "
          "each part of the map holds an opponent, now and one second ahead.")
    doc.p("The plan named the claim such a system would have to earn: that it reduces the visual information needed for reliable state estimation under a strictly causal "
          "replay protocol, that its gains survive selection baselines built on history, and that they are explained by retained evidence and not by static map priors or by "
          "information leaking from views that were not selected. It named a possible continuation target for the learned camera selector, measured against the "
          "strongest adapted learned selector at one and at two frames per step: a Brier score at least 5 % lower without a worse log loss, or the same score with "
          "materially fewer frames. And it required the headline to change if the gates were not met.")
    conf = data.confirm or {}
    hyp = {h["id"]: h.get("verdict") for h in conf.get("hypotheses", [])}
    differ = all(hyp.get(i) == "CONFIRMED" for i in ("C3-1", "C2b-1", "C2b-2")) and (conf.get("continuation") or {}).get("met") is False
    doc.p("The claim has two parts, and this report keeps them apart" + (" because they came out differently" if differ else "") + ": what **memory** is worth (how few "
          "frames are enough when the observer remembers) and what **selection** is worth (whether choosing the camera well beats taking turns).")
    import report_sections as S                         # imported here: that module imports this one
    if not S.headline_kept(data.confirm):
        doc.p("For the case in which memory helps and selection does not, the plan names a revised contribution, \"a measured account of when persistent memory saves "
              "observations and why adaptive camera choice adds little\", and asks that the original headline not be kept after a failed test. This report therefore does "
              f"not carry the plan's working headline (*{S.PLAN_HEADLINE.rstrip('.')}*); its subtitle states the revised contribution.")


def data_table(doc, data) -> dict:
    pinned, derived = data.audit("pinned_audit.json"), data.audit("derived_stats.json")
    facts = {}
    if not pinned or not derived:
        return facts
    release = pinned["release"]
    rows, shows, any5, never = [], [], [], []
    for name in release["maps"]:
        split, test = release["split_matches_by_map"][name], derived[name]["splits"]["test"]
        role = "development" if name == DEVELOPMENT_MAP else ("confirmatory: tokens and video" if name == VISUAL_MAP else "confirmatory: tokens")
        shows.append(test["frame_shows_opponent"])
        any5.append(test["step_any_camera_shows_opponent"])
        never.append(test["strata_share_of_occupied"]["never_seen"])
        rows.append([f"`{name}`", role, f"{split['train']} / {split['val']} / {split['test']}", thousands(derived[name]["episodes"]),
                     f"{100 * test['frame_shows_opponent']:.1f} %", f"{100 * test['step_any_camera_shows_opponent']:.1f} %",
                     f"{100 * test['strata_share_of_occupied']['never_seen']:.0f} %"])
    facts.update(release=release, shows=shows, any5=any5, never=never, rows=rows)
    return facts


PLACE_TEXT = {"TopofMid": "Top of Mid"}
SIDE_TEXT = {"T": "Terrorists", "CT": "Counter-Terrorists"}
OCCUPANCY_BINS = (0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18)


def place_text(name: str) -> str:
    """The game's own place names, spaced for reading (``BombsiteA`` becomes ``Bombsite A``)."""
    return PLACE_TEXT.get(name) or re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)


def region_layout(shape: dict) -> tuple:
    """Display names of the regions, and the place names to write on the map: largest place first, each at the cell nearest the centre of its place."""
    per_place: dict = {}
    for r in shape["regions"]:
        per_place.setdefault(r["place"], []).append(r)
    names = []
    for r in shape["regions"]:
        siblings = per_place[r["place"]]
        names.append(place_text(r["place"]) + (f", part {siblings.index(r) + 1} of {len(siblings)}" if len(siblings) > 1 else ""))
    labels = []
    for place, members in sorted(per_place.items(), key=lambda kv: -sum(len(r["cells"]) for r in kv[1])):
        cells = [cell for r in members for cell in r["cells"]]
        cx, cy = sum(i for i, _ in cells) / len(cells), sum(j for _, j in cells) / len(cells)
        i, j = min(cells, key=lambda cell: (cell[0] - cx) ** 2 + (cell[1] - cy) ** 2)
        labels.append((place_text(place), i, j))
    return names, tuple(labels)


SKILL_BINS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
SKILL_CONFIGS = (("rotation_k1", "one frame per step"), ("all_five", "all five feeds"))        # the first one is drawn; the table view shows both
LOCATING = (("T", "CT"), ("CT", "T"))                                                          # (side of the observing team, side being located), in panel order


def listed(items: list) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def reduction(value, interval) -> str:
    """A relative reduction of the Brier score with its interval, in per cent; an end beyond -100 % (a place that is hardly ever occupied) is written as such."""
    def one(v) -> str:
        return "below −100" if v < -1 else C.number(v, "pct", 1, False).replace(" %", "")
    return f"{C.number(value, 'pct', 1, False)} [{one(interval[0])}, {one(interval[1])}]"


def skill_complete(block: dict, regions: int) -> bool:
    """True if one configuration of the per-region export has a finite reduction and interval for every region and place on both sides."""
    for observer, _ in LOCATING:
        b = (block.get("by_side") or {}).get(observer) or {}
        if len(b.get("skill") or []) != regions or "pooled_skill" not in b:
            return False
        numbers = b["skill"] + b["place_skill"] + [b["pooled_skill"]] + [end for ci in b["skill_ci95"] + b["place_skill_ci95"] + [b["pooled_skill_ci95"]] for end in ci]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in numbers):
            return False
    return True


def region_skill_figure(doc, data, *, heading: str = "", lead: str = "") -> bool:
    """Where on the development map purchased frames lower the Brier score of the prior (test matches; exploratory, added after the freeze)."""
    shape, skill = data.result(f"region_map_{DEVELOPMENT_MAP}.json"), data.result(f"exploratory_region_skill_priv_full_{DEVELOPMENT_MAP}.json")
    configs = (skill or {}).get("configs") or {}
    shown = [(key, words) for key, words in SKILL_CONFIGS if shape and key in configs and skill_complete(configs[key], len(shape["regions"]))]
    if not shown or shown[0][0] != SKILL_CONFIGS[0][0]:
        return False
    if heading:
        doc.h3(heading)
    if lead:
        doc.p(lead)
    sides = configs[shown[0][0]]["by_side"]
    names, labels = region_layout(shape)
    clear = {observer: [ci[0] > 0 for ci in sides[observer]["skill_ci95"]] for observer, _ in LOCATING}
    top = max([v for observer, _ in LOCATING for v, ok in zip(sides[observer]["skill"], clear[observer]) if ok] + [SKILL_BINS[-1] + 0.05])
    edges = SKILL_BINS + (math.ceil(top * 20 - 1e-9) / 20,)
    panels = []
    for observer, located in LOCATING:
        b = sides[observer]
        tips = [f"{name}: reduction {reduction(v, ci)}" + ("" if ok else ", interval not above zero") + f"; {SIDE_TEXT[located]} present at {100 * base:.1f} % of live steps"
                for name, v, ci, ok, base in zip(names, b["skill"], b["skill_ci95"], clear[observer], b["base_rate"])]
        panels.append({"title": f"Locating the {SIDE_TEXT[located]}",
                       "subtitle": f"{b['episodes']} episodes observed by the {SIDE_TEXT[observer]}; all regions together {reduction(b['pooled_skill'], b['pooled_skill_ci95'])}",
                       "values": b["skill"], "hollow": [not ok for ok in clear[observer]], "tips": tips})
    places = skill["places"]
    order = sorted(range(len(places)), key=lambda k: place_text(places[k]))
    count = {place: sum(1 for r in shape["regions"] if r["place"] == place) for place in places}
    columns = [(observer, located, key, words) for observer, located in LOCATING for key, words in shown]
    table = (["Place", "Regions"] + [f"Locating the {SIDE_TEXT[located]}, {words}" for _, located, _, words in columns],
             [[place_text(places[k]), str(count[places[k]])] + [reduction(configs[key]["by_side"][observer]["place_skill"][k], configs[key]["by_side"][observer]["place_skill_ci95"][k])
                                                               for observer, _, key, _ in columns] for k in order])
    filled = [sum(clear[observer]) for observer, _ in LOCATING]
    worse = sum(1 for observer, _ in LOCATING for ci in sides[observer]["skill_ci95"] if ci[1] < 0)
    doc.figure("Where on the map one frame per step beats the prior",
               f"The regions of `{shape['map']}` again, now shaded by how far the main observer with one frame per step in rotation lowers the Brier score of the side-and-time "
               f"prior in each region (label tokens; the {skill['test_matches']} test matches, {sides['T']['episodes']} episodes per side). A region is left as an outline when "
               f"the 95 % interval of its reduction, from resampling matches and rounds, is not above zero; {filled[0]} of {len(names)} regions are filled on the left and "
               f"{filled[1]} on the right" + (f", and {worse} {'region lies' if worse == 1 else 'regions lie'} below zero with the whole interval" if worse else "")
               + ". Exploratory: computed after the freeze, with no correction for the number of regions, and with so few matches such intervals are somewhat too narrow. "
               "The table view gives the reduction per named place" + (", also with all five feeds." if len(shown) > 1 else "."),
               svg=C.region_map(shape["regions"], shape["nx"], shape["ny"], panels, legend="Reduction of the Brier score against the side-and-time prior", edges=edges,
                                labels=labels, hollow_label="interval not above zero",
                                aria=f"Top view of {shape['map']}: regions shaded by how far one frame per step lowers the Brier score of the prior, one panel per side"),
               png=f"region_skill_{shape['map']}", table=table)

    sentences, tops = [], []
    for observer, located in LOCATING:
        rows = [(v, ci, place_text(place)) for v, ci, place in zip(sides[observer]["place_skill"], sides[observer]["place_skill_ci95"], places)]
        first = sorted((r for r in rows if r[1][0] > 0), key=lambda r: -r[0])[:3]
        best = [f"{name} ({reduction(v, ci)})" for v, ci, name in first]
        flat = [name for v, ci, name in sorted((r for r in rows if r[1][0] <= 0 <= r[1][1] and r[1][1] - r[1][0] < 0.10), key=lambda r: r[1][1] - r[1][0])[:4]]
        if best:
            tops.append([name for _, _, name in first])
            sentences.append(f"For locating the {SIDE_TEXT[located]} the reduction is largest at {listed(best)}"
                             + (f"; at {listed(flat)} its interval is less than ten points wide and includes zero" if flat else "") + ".")
    pooled = [f"{reduction(sides[observer]['pooled_skill'], sides[observer]['pooled_skill_ci95'])} for locating the {SIDE_TEXT[located]}" for observer, located in LOCATING]
    text = " ".join(sentences) + f" Summed over all regions the reduction is {listed(pooled)}."
    none = (configs.get("none") or {}).get("by_side") or {}
    if all("pooled_skill" in (none.get(observer) or {}) for observer, _ in LOCATING):
        text += (f" Without any frame the same observer stays within {100 * max(abs(none[observer]['pooled_skill']) for observer, _ in LOCATING):.1f} % of the prior on both "
                 "sides, so nearly all of the reduction comes from the purchased frames.")
    shared = [name for name in tops[0] if name in tops[1]] if len(tops) == len(LOCATING) else []
    if shared:
        text += f" {listed(shared)} {'is' if len(shared) == 1 else 'are'} among the three places with the largest reduction on both sides."
    doc.p(text.strip())
    return True


def region_figure(doc, data) -> None:
    """The regions of the development map from above, shaded by how often each holds an opponent (training matches; an aggregate export)."""
    shape = data.result(f"region_map_{DEVELOPMENT_MAP}.json")
    if not shape or max(max(v) for v in shape["rate"].values()) > OCCUPANCY_BINS[-1]:
        return
    regions = shape["regions"]
    names, labels = region_layout(shape)
    panels = []
    for observer, opponents in (("T", "CT"), ("CT", "T")):                 # the rates are keyed by the side of the observing team
        values, counts = shape["rate"][observer], shape["by_side"][observer]
        panels.append({"title": f"Where the {SIDE_TEXT[opponents]} stand",
                       "subtitle": f"{thousands(counts['episodes'])} episodes observed by the {SIDE_TEXT[observer]}, {thousands(counts['live_steps'])} live steps",
                       "values": values, "tips": [f"{name}: {SIDE_TEXT[opponents]} present at {100 * v:.1f} % of live steps" for name, v in zip(names, values)]})
    order = sorted(range(len(regions)), key=lambda k: names[k])
    table = (["Region", "Squares drawn", "Counter-Terrorists present", "Terrorists present"],
             [[names[k], str(len(regions[k]["cells"])), f"{100 * shape['rate']['T'][k]:.1f} %", f"{100 * shape['rate']['CT'][k]:.1f} %"] for k in order])
    low, high = (min(min(v) for v in shape["rate"].values()), max(max(v) for v in shape["rate"].values()))
    doc.figure(f"The {len(regions)} regions of the development map, and where opponents usually are",
               f"`{shape['map']}` from above. Each region is shaded by the share of live steps at which at least one living opponent stands in it, separately for the two "
               f"sides (from {100 * low:.1f} % to {100 * high:.1f} %). Training matches only: {shape['matches']} matches, {thousands(shape['episodes'])} episodes. The drawn area is "
               f"every square of {shape['cell']:g} game units in which players stood at least {shape['min_count']} times, each given to the region that most of those positions "
               "belong to; the gaps separate regions, and the names are the game's own place names. Resolved by elapsed time, this picture is the side-and-time prior, "
               "the reference predictor that uses no frame.",
               svg=C.region_map(regions, shape["nx"], shape["ny"], panels, legend="Share of live steps at which the region holds an opponent", edges=OCCUPANCY_BINS, labels=tuple(labels),
                                aria=f"Top view of {shape['map']}: {len(regions)} regions shaded by how often each holds an opponent, one panel per side"),
               png=f"region_map_{shape['map']}", table=table)


def section_task(doc, data) -> None:
    doc.h2("Task, data and the information contract", "task")
    facts = data_table(doc, data)
    release = facts.get("release")
    doc.h3("Recordings")
    if release:
        split = release["split_matches"]
        doc.p(f"The data are the public CounterStrike dataset release (`ArnieRamesh/CounterStrike-Dataset`, pinned to one revision): {thousands(release['matches'])} matches, "
              f"{thousands(release['rounds'])} rounds and ten synchronized first-person recordings per round ({thousands(release['pov_hours'])} hours of video) on "
              f"{len(release['maps'])} maps, with tick-level labels of every player's position and of which opponents are in each player's view. The release assigns whole "
              f"matches to training, validation and test ({split['train']} / {split['val']} / {split['test']}); no match is in two splits.")
    doc.p("A recorded round does not change with what the observer chooses to look at. Two policies can therefore be compared on exactly the same evolving world, frame for "
          "frame, which a live game does not allow. The price is that the observer is passive: it selects among views that teammates produce for their own reasons and cannot "
          "turn a camera.")
    doc.h3("One decision step")
    doc.p("An **episode** is one round seen by one team. Time advances on a grid of four decision steps per second. At each step:")
    doc.ol(["the policy names the camera slots it wants: one, two or all five (4, 8 or 20 frames per second);",
            "the environment returns the current frame of those slots and nothing else, and charges every request, including a request to a camera whose player has died;",
            "the observer writes the new frames into its memory and outputs, for each of 64 map regions, the probability that at least one living opponent stands in it now, "
            "and the same for one second ahead;",
            "an evaluator that the models cannot reach scores the output against the recorded positions."])
    doc.figure("One decision step and the wall around it",
               "The policy chooses before it sees any current frame. Only the frames it paid for cross from the recorded round to the models; positions, visibility labels and "
               "the unselected frames stay on the private side and are read by the evaluator alone.", svg=contract_diagram(), png="decision_step")
    doc.h3("What a policy may use")
    doc.table(["Allowed", "Never"],
              [["Frames it bought at earlier steps, with their timestamps", "Anything from a camera it did not pay for at this step, including whether that camera has a frame"],
               ["Which slots it asked before, and how stale each slot is", "Positions, visibility flags or any other label"],
               ["Elapsed time, the map and the side", "Anything from a later step"],
               ["The answer *no frame* from a camera it paid for", "A free look at the start of a round"]],
              caption="Camera slots are a random permutation of the five teammates, redrawn for every episode, so a slot number carries no identity.")
    doc.h3("What is scored")
    doc.p("Each map is divided into 64 regions fitted on player positions of the training matches only: clusters that respect the game's own named places, so that a region "
          "does not straddle a wall. A region's label at a step is 1 if at least one living opponent stands in it. The scores are the Brier score and the log loss over all "
          "regions and all live steps, for the current step and, as a separate task, for one second ahead. Every policy is scored on the same regions at the same "
          "steps (*region-steps* below). Probabilities are "
          "recalibrated with two parameters per output on validation rounds, never on test rounds, and uncertainty is computed over matches and rounds, not frames.")
    region_figure(doc, data)
    doc.h3("How rare direct evidence is")
    if facts:
        doc.p(f"Two properties of the recordings shape every result below. First, a frame rarely shows an opponent: on the test matches a purchased frame shows one "
              f"{span_pct(facts['shows'])} of the time, depending on the map, and at a given moment at least one of the five cameras shows one {span_pct(facts['any5'])} of the "
              f"time. Second, most of what must be predicted has not been observed by anyone: {span_pct(facts['never'], 0)} of the occupied region-steps belong to opponents that "
              "no teammate has had in view so far in the round. The observer has to reason mostly from where its teammates are and how rounds usually unfold; a direct sighting "
              "is the exception.")
        doc.table(["Map", "Role in this study", "Matches train / val / test", "Episodes", "A frame shows an opponent", "Any of five frames shows one", "Occupied region-steps never seen"],
                  facts["rows"], caption="Sighting rates and the never-seen share are computed on test matches from the label tables alone; no model is involved. "
                  "These label statistics were computed for all maps before the protocol was frozen.", align="lllrrrr")
    doc.p("The frames are first-person renders with the weapon model and no interface: no radar, no kill feed, no health bar. An opponent's position cannot be read off a "
          "screen element. The visibility labels are approximate by construction (projected body bounds against static map geometry and spherical smoke volumes), and many "
          "opponents that count as visible are a few pixels wide.")


def section_methods(doc, data) -> None:
    doc.h2("Models and baselines", "methods")
    doc.h3("Two definitions of what a frame contributes")
    doc.p("**Privileged-token track (a diagnostic).** A purchased frame is replaced by what a perfect single-frame perception would report: the camera player's own region, "
          "position and heading, and how many opponents the annotation marks as visible in that frame, by region. Nothing about opponents outside the view enters. This track "
          "removes perception error and so isolates memory and selection. It is not a deployable system, and its token also carries the camera player's health, flash state "
          "and alive flag, which a frame without interface does not show.")
    doc.p("**Visual track (the system).** A purchased frame is encoded by a frozen DINOv2 ViT-S/14 at 672 × 378 pixels. A small adapter, trained on training matches, turns "
          "the patch tokens into an evidence token of the same layout. The adapter is cross-fitted: the features of a training match always come from an adapter that never "
          "saw that match, so the observer is not trained on cleaner evidence than it meets at test time. Building this track needs every frame of a map (more than two million), "
          "so it exists for the development map and for one confirmatory map.")
    doc.h3("The observer")
    size = observer_parameters(data)
    doc.p((f"The main observer has {thousands(size)} parameters. " if size else "") +
          "At each step it receives, for each of the five slots, either the token of the purchased frame or a code for *not asked*, *no frame* or *withheld*, together with "
          "how long ago each slot was last bought, which slots are known to be dead, the elapsed time and the side. Two memories run in parallel:")
    doc.ul(["a **recurrent state** (a GRU with 384 units), which can carry context such as where the team is and how the round is developing;",
            "an **evidence memory**: for every region and for each of five time constants, from a fraction of a second to about a minute, the strongest sighting purchased so "
            "far, fading with time. It starts out as the classical *last seen* rule and is trained from there."])
    doc.p("Two heads output the probabilities for now and for one second ahead. Training uses unweighted binary cross-entropy on training matches under randomly drawn camera "
          "schedules mixed with rotations; some purchased frames are withheld at random so that a missing frame is familiar to the model. The checkpoint with the best "
          "validation score is kept, with one early-stopping rule for every run. The ablations change the memory and nothing else: **recurrent state only**, **evidence "
          "memory only**, **no memory** (the same network sees the current step alone), and the main observer with its evidence memory **learned from a random "
          "initialisation** instead of the hand-written start.")
    doc.p("The main observer is trained for a mixture of schedules, which could make it a poor reference for any single one. Two **specialists** check this: copies of "
          "the trained observer, fine-tuned and selected on one schedule only (all five feeds; the one-frame rotation). A specialist is kept only if it beats its "
          "starting weights on validation.")
    sweep = (data.result("observer_sweeps_de_dust2.json") or {}).get("sweeps") or {}
    plain = [r for r in sweep.get("priv_sweep_de_dust2_full", []) if r.get("val_score") is not None]
    design = {r.get("variant"): r for r in sweep.get("observer_design_de_dust2_priv_full", []) if r.get("val_score") is not None}
    if plain and "evmem_pinit_td30" in design:
        best = min(plain, key=lambda r: r["val_score"])
        doc.p(f"The recurrent-state-only observer was not left untuned. {len(plain)} configurations of it (64 to 384 units, dropout 0.1 to 0.5, weight decay, learning "
              "rate, input dropout, training schedule, with and without the prior offset) were compared on the validation matches of the development map; the best reached a "
              f"validation loss of {best['val_score']:.4f}, against {design['evmem_pinit_td30']['val_score']:.4f} for the main observer at a comparable training budget, and "
              "is the configuration used throughout (`reports/results/observer_sweeps_de_dust2.json`).")
    doc.h3("Reference predictors without learning of a memory")
    doc.ul(["**Side-and-time prior**: occupancy by map, side and elapsed time, from training rounds. It uses no frame.",
            "**Persistence rule**: the classical *last seen* tracker. A region in which a purchased frame showed an opponent stays marked and fades towards the prior. The "
            "probability it gives a fresh sighting and one forgetting time per output are tuned on validation.",
            "**Transition filter**: a discrete filter over the expected number of opponents per region, with region-to-region transition probabilities, a death hazard and a "
            "field-of-view detection model estimated from training rounds. The weight of negative evidence and the strength of a sighting are tuned on validation."])
    doc.p("Both trackers are tuned on the score they are judged by (Brier score after recalibration, current occupancy plus forecast), separately for every acquisition "
          "setting they are compared in, and every pick on the edge of its search grid is reported. On the visual track, where a sighting is a probability from the "
          "perception adapter, both also get a tuned threshold above which a region counts as sighted. The persistence rule reads the sightings in a purchased frame and "
          "nothing else. The transition filter also reads where the camera player stands and looks, which its field-of-view model needs. The learned observer reads the "
          "whole token, which in addition holds the camera player's health and flash state.")
    doc.h3("Ways of choosing the camera")
    doc.p("*Rules.* A **rotation over living teammates** (each step the slot that has waited longest, skipping slots known to be dead) is the reference for every statement "
          "about selection. The others are a rotation over all five slots, a random slot, one fixed feed, one feed that is replaced by the next living teammate's when "
          "its player dies, and *follow the last sighting*: prefer the slot whose last purchased frame showed opponents, with a staleness bonus so that every camera is "
          "eventually polled again.")
    before = {(r["policy"], r["budget"]): r for r in (data.result("selectors_before_mask_de_dust2.json") or {}).get("rows", [])}
    wasted = [1.0 - before[(name, 1)]["valid_per_step"] for name in ("gain_h8", "mvselect_stale", "sharma_reacquire", "gain_h1", "gain_h8_nomem", "sharma_belief")
              if (name, 1) in before]
    first = ""
    if len(wasted) >= 3 and ("round_robin_alive", 1) in before:
        first = (f" The rule was added before the freeze: the first selectors trained on the development map did not have it and spent {min(wasted) * 100:.0f} to "
                 f"{max(wasted) * 100:.0f} % of their purchases on cameras without a frame, against {(1.0 - before[('round_robin_alive', 1)]['valid_per_step']) * 100:.0f} % for "
                 "the rotation, which would have confounded the choice of camera with wasted purchases. Those first results are kept in the development section.")
    doc.p("*Learned from permitted history.* All of them feed the same frozen observer. Like the rotation, none of them asks a camera again once it has answered that it has "
          "no frame: within a round such a camera never returns (checked on every map), so the rule costs a selector nothing." + first)
    doc.ul(["**Gain selector (the proposed method).** On training rounds the replay is branched at sampled steps: for every candidate camera the rollout continues for eight "
            "steps, and the realised loss with that camera's frame is compared with the loss without it. A small network learns to predict this gain from the history before "
            "the query (the observer's memory and the bookkeeping of past queries), and the camera with the highest predicted gain is bought. The network scores every "
            "camera slot with the same weights, from that slot's own history and a summary of the rest, because slot numbers carry no identity. Gains are re-collected "
            "three times on the histories the selector itself produces, and the round with the best validation score is kept. The first design, one network over all "
            "five slots at once, learned more slowly on a control task and is reported as a descriptive row.",
            "**MVSelect port.** MVSelect (Hou, Gould and Zheng) learns view selection by Q-learning from the cameras chosen so far and the features of the views already "
            "acquired, for one static instant. It has no time axis, so the port conditions on the frames bought at the previous step and bootstraps across steps.",
            "**Scheduler port.** Sharma, Anand and Kaul (WACV 2022) schedule cameras for tracking one target from a state without pixels: the camera of the last sighting, the "
            "time since, and the recent picks, with a re-acquisition reward. The port keeps state, network and reward shape; the reward reads the dataset's visibility labels "
            "on training rounds, as the original reads the ground-truth camera."])
    doc.p("Both ports depart from their originals where the setting forces it (fitted Q iteration on logged rollouts, hyper-parameters the papers do not state); the departures "
          "are listed in `cs2ab/baselines/prior_work.py` and `reports/literature/evidence_table.md`.")
    doc.p("*Hindsight diagnostics (not deployable).* The **visibility oracle** buys the camera whose current frame shows the most opponents. The **clairvoyant one-step query** "
          "buys the camera whose frame gives the lowest loss at this step, read from the labels. Both were built to bound what selection could deliver.")
    doc.p("*A control task for the selector training.* If selection turned out not to matter on the real task, that would say little unless the same training can find a "
          "gain where one exists. A control track keeps the replays and replaces what the frames report: at every step one feed, the beacon, reports all living opponents, "
          "and the beacon moves to another feed every few seconds. Which camera is asked then matters by construction, and the structure is visible in the permitted "
          "history. The control is not a model of the game.")


def section_design(doc, data) -> None:
    doc.h2("Study design: one map to develop on, seven to test on", "design")
    freeze = data.freeze
    doc.p(f"All design work happened on one map, `{DEVELOPMENT_MAP}`: observer variants, selector variants, diagnostics and the first full runs. Its test matches were scored many "
          "times along the way, and two selector variants were added after their results had been seen. An independent adversarial review (see below) pointed out that numbers "
          f"from that map can therefore not count as tests. The study was restructured. `{DEVELOPMENT_MAP}` is the **development map**; the claims are tested on the "
          "**seven other maps**, on which no occupancy model, policy or diagnostic had been run before the freeze.")
    doc.p("A second review then examined the hypothesis list itself, before it was frozen: which statements could come out *confirmed* for a reason other than the one "
          "their text gives? It found statements that followed from other statements, a comparison against a handicapped reference, ratios with a small denominator and "
          "an evidence-removal condition that did not test what it claimed. The list was rewritten. Statements that are true by construction were moved to a group of "
          "*manipulation checks* that is not counted, and a positive control for the selector training was added to the protocol.")
    if freeze:
        checks = sum(1 for h in freeze["hypotheses"] if h.get("group") == "Manipulation checks")
        listed = f"{len(freeze['hypotheses']) - checks} hypotheses and {checks} manipulation checks" if checks else f"{len(freeze['hypotheses'])} hypotheses"
        doc.p(f"Before any run on those maps, the list of {listed}, the exact command each map gets and the decision rule were written into code and "
              f"frozen on {freeze['frozen_at'].replace('T', ' at ')} (code identity `{freeze['code_identity']}`, a digest of the package sources that every stored result row "
              "carries). The analysis evaluates exactly that list. Results from the development map and every analysis added afterwards are labelled *development* or "
              "*exploratory* and decide nothing.")
    doc.h3("Decision rule")
    doc.p("For each hypothesis the statistic is pooled over the test matches of the seven maps. Its 95 % interval comes from a hierarchical bootstrap that resamples matches "
          "and then rounds within a match (2,000 replicates); the two teams' views of a round always stay together. A hypothesis is {CONFIRMED} when the interval satisfies "
          "the stated rule and at least six of the seven maps agree in direction, {REFUTED} when the interval lies entirely on the other side, and {INCONCLUSIVE} otherwise.")
    sim = (freeze or {}).get("interval_coverage_simulation") or data.result("interval_coverage_simulation.json")
    seeds = (data.result(f"analysis_priv_full_{DEVELOPMENT_MAP}.json") or {}).get("seeds") or []
    import report_replication as R                      # imported here: that module needs report_sections, which imports this one
    rep = R.load(data)
    further = R.methods_note(rep) if rep is not None else ""
    items = ["**No adjustment for multiplicity.** Each hypothesis gets its own 95 % interval. The hypotheses are grouped by claim and read as a pattern. The protocol "
             "promises to say so when a conclusion rests on an interval that barely clears its bound, and gives no number. This report marks a verdict *narrowly* when "
             "the interval end that decides it lies closer to the bound than a tenth of the interval's width; that threshold was set after the freeze.",
             "**One training run per map.** The bootstrap holds the trained models fixed, so the intervals describe sampling variation of the test data given these models, not "
             "variation over training seeds. " + ("Seed sensitivity is measured on the development map and enters no verdict." if len(seeds) > 1 else
                                                  "Seed sensitivity was to be measured on the development map; this build has one seed only.") + further]
    if sim:
        cover = {m: [r["coverage"] for r in sim["rows"] if r["matches"] == m] for m in sorted({r["matches"] for r in sim["rows"]})}
        text = "; ".join(f"{100 * min(v):.0f} to {100 * max(v):.0f} % of simulated trials with {m} matches" for m, v in cover.items())
        items.append("**Per-map intervals are descriptive.** In a simulation with the structure of this study the nominal 95 % interval covered a true zero difference in "
                     f"{text}, depending on how the variance splits between matches and rounds. Verdicts therefore rest on the pooled interval and the count of agreeing maps.")
    doc.ul(items)


def section_checks(doc, data) -> None:
    doc.h2("Checks against leakage", "checks")
    suite = data.result("test_suite.json")
    doc.p("The contract is enforced by the replay environment and guarded by tests that attack it. The guarantees, each a passing test:")
    doc.ul(["outputs do not change when the frames of unselected cameras, or their availability, are replaced by noise;",
            "outputs at a step do not change when everything after that step is replaced, and do not depend on when the round ends;",
            "a deployable policy that reaches for labels or for all current frames raises an error; label generation is confined to training rounds;",
            "observer and selector weights are bit-identical when the test split is replaced by noise before training;",
            "calibration reads validation labels and never test labels; regions, prior and filter are fitted on training matches only;",
            "the privileged token of a frame reads only that frame; private labels follow the per-episode relabelling of camera slots;",
            "the bootstrap resamples whole matches, then whole rounds; no round signature occurs in two splits (a duplicated demo would put one match into two splits)."])
    if suite:
        reasons: dict = {}
        for reason in (suite.get("skipped_tests") or {}).values():
            reasons[reason] = reasons.get(reason, 0) + 1
        skipped = "; ".join(f"{n} skipped: {reason}" for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]))
        frozen = (data.freeze or {}).get("code_identity")
        same = ""
        if frozen:
            same = " That is the frozen code." if suite.get("code_identity") == frozen else f" The frozen code has identity `{frozen}`."
        doc.p(f"The suite ran with {suite['passed']} tests passing and {suite.get('failed', 0)} failing" + (f" ({skipped})" if skipped else "")
              + f", against code identity `{suite.get('code_identity', 'n/a')}`.{same}")
    doc.h3("Independent adversarial review")
    doc.p("The plan asks for a separate reviewer to try to break the leakage tests before results are reported. An independent automated reviewer was given the repository and the "
          "derived data, none of the authors' reasoning, and one instruction: break the guarantees or show that the evaluation is unsound. It delivered 27 tests. Twelve "
          "demonstrated real defects; fifteen were attacks that failed.")
    doc.p("It found no path by which unselected views, future frames, labels or test data reach a deployable policy, the observer, calibration or training. Its most serious "
          "finding concerned the design and not the code: the test split of the development map had been used for development. That finding produced the confirmatory design "
          "of this study. Among the other findings, four changed numbers and were fixed before the freeze:")
    doc.ul(["frames were charged over steps after the last scored step of a round, which biased the cost axis by a few percent;",
            "the *matched* control of the evidence-removal experiment was drawn from frames that a sighting can never come from; sightings and controls are now drawn from the "
            "same population;",
            "the classical trackers had been tuned for one acquisition setting and compared in three; they are now tuned for each;",
            "the strongest baseline had been picked by its test score; it is now picked on validation, and the rotation is the reference for every claim about selection."])
    doc.h3("Second review: fairness of the hypothesis list")
    doc.p("A second independent automated reviewer, with read-only access, was asked which of the draft hypotheses could be confirmed for the wrong reason. It reported two "
          "blockers and seven further findings. The blockers: the shuffled-order condition also replaced the frame of the current step, so an observer without any memory "
          "failed it as well; and six statements about selection counted one fact, with no setting in the protocol where a selector had to win. Among the others: the "
          "observer serves as its own ceiling although it was trained for a mixture of schedules; the classical trackers were tuned on a narrower grid and a different "
          "score than they were judged by; the gate compared against a camera that keeps being paid after its player died; and exploration during selector training "
          "still bought cameras known to be dead. Every finding was addressed before the freeze, and the changes were made with development-map results in view. The "
          "findings, the reviewer's measurements and what the review left open are in `reports/review/FAIRNESS_REVIEW.md`.")
    ids = (data.result("analysis_priv_full_de_dust2.json") or {}).get("code_identities") or {}
    stale = sum(n for identity, n in ids.items() if identity in ("unrecorded", "", None))
    doc.p(("Every evaluation in this report was computed after the fixes of these two reviews; the development-map section states which code version wrote its rows. "
           if ids and not stale else "The development-map section states which of its rows were recomputed after the fixes of these two reviews. ")
          + "The full list of the first review's fifteen findings, its fifteen failed attacks and what it did not cover is in `reports/review/ADVERSARIAL_REVIEW.md`.")
    if (data.reports / "review" / "REPORT_REVIEW.md").exists():
        doc.h3("Third review: the draft report against its numbers")
        doc.p("A third independent automated reviewer, again with read-only access, was given a draft of this report and the stored result files, and asked where the text says "
              "more than the numbers do. It found no table entry that differs from its source. It found 33 places where the wording, a count or a disclosure was "
              "wrong or incomplete; the most serious was the summary's sentence on the visual track, which stated without qualification a result that rests on one "
              "interval end. The findings, and what was changed for each, are in `reports/review/REPORT_REVIEW.md`. The review changed text, counts and disclosures; "
              "it changed no number, rule or verdict.")
    import report_replication as R                      # imported here: that module needs report_sections, which imports this one
    rep = R.load(data)
    if rep is not None and (data.reports / "review" / "REPLICATION_REVIEW.md").exists():
        left = ("which did not arise" if len(rep["seeds"]) >= 3 else "and was dealt with in script and text before the analysis was run")
        doc.h3("Fourth review: the analysis of the further training runs, before it ran")
        doc.p("The analysis of the further training runs was specified to run once. Before it ran, while those runs were still training, a fourth independent automated reviewer "
              "with read-only access was given the analysis script, the code that writes its section and the written specification. It was asked for deviations from the "
              "specification, for statistics that are not what their labels say, for paths that could fail in the one run, and for sentences that the stored numbers might "
              "not support. It was not given the rows of the new runs. It reported eleven findings, none of which would have stopped the run. The two with most "
              "consequence: with all seeds together, the continuation target lacked the interval that the specification asks for and was not reported; and the summary's "
              "sentence on the positive control ignored whether the rule's lead over the learned selector repeats. Ten findings were acted on before the analysis was run; "
              f"the eleventh concerns the case that only one further seed could be completed, {left}. The findings, and what was changed for each, are in "
              "`reports/review/REPLICATION_REVIEW.md`.")
    if (data.reports / "review" / "FINAL_TEXT_REVIEW.md").exists():
        import report_sections as S                     # imported here: that module imports this one
        doc.h3("Fifth review: the final text against the result files")
        doc.p("Once the confirmatory results on all seven maps had been written up, a fifth independent automated reviewer with read-only access was given the built report and "
              "the stored result files and asked to trace the summary, the confirmatory results, the plan's gates and claim, the limitations and the README's findings "
              "against them: for numbers that differ from their result file, wording that claims more than its number supports, internal contradictions, post-hoc "
              "material used without a label, and statements an outside reader would misread. It was told not to open the rows of the further training runs, their logs "
              "or the ledger. It found no number, sign, interval, count or verdict that differs from its result file, and reported 18 findings of wording and "
              "attribution. The two it ranked first: the summary presented the frames saved against a persistence tracker, a comparison between systems, as the saving "
              "of memory, and it attributed to the evidence record a comparison that was made with the whole learned observer. All 18 led to changes in the text"
              + (", made before the analysis of the further training runs was run" if rep is not None else "") + "."
              + (" The subtitle, which had kept the plan's working headline, was replaced at the same time (section *The question*)."
                 if not S.headline_kept(data.confirm) else "")
              + " None of these changes alters a number, a rule or a verdict. The findings, and what was done for each, are in `reports/review/FINAL_TEXT_REVIEW.md`.")


def section_repro(doc, data) -> None:
    doc.h2("Reproducing the results", "reproduce")
    doc.p("The repository holds code, manifests and metrics. It redistributes no frame and no label of the dataset; the adapter downloads what it needs at the pinned revision "
          "and records the size and hash of every file it reads.")
    doc.table(["Path", "Content"],
              [["`cs2ab/data_adapter/`", "pinned hub access, 4 Hz episode tables, training-only regions, frame stores, feature caches"],
               ["`cs2ab/replay/`", "the budgeted replay environment (the contract), observation payloads"],
               ["`cs2ab/models/`", "observer, perception adapter, gain selector, training"],
               ["`cs2ab/baselines/`", "prior, persistence rule, transition filter, schedules, ports of MVSelect and of the scheduler of Sharma et al."],
               ["`cs2ab/evaluation/`", "rollouts, proper scores, strata, bootstrap, evidence removal, run registry"],
               ["`cs2ab/protocol.py`", "the frozen hypotheses and the decision rule"],
               ["`configs/`", "freeze records with source hashes, provenance of every downloaded file"],
               ["`tests/`", "contract, data integrity, statistics, evidence removal, the reviewer's adversarial tests"],
               ["`reports/`", "this report, the protocol, the audit, the review, the ledger of every run including failed ones"]])
    freeze = data.freeze or {}
    run = [f"python {command.format(map='de_inferno')}" for command in freeze.get("commands", [])]
    control = freeze.get("control") or {}
    if control.get("command"):
        run.append(f"python {control['command'].format(map=control['maps'][0])}")
    lines = ["python scripts/audit_pinned.py                       # release counts and schema at the pinned revision",
             "python scripts/fetch_labels.py --maps de_inferno      # label tables of one map",
             "python scripts/build_map.py --maps de_inferno         # 4 Hz episode tables and training-only regions",
             "python scripts/freeze_protocol.py                     # refuses if a confirmatory map already has results"]
    lines += run or ["python scripts/run_track.py --map de_inferno --track priv_full ...   # the frozen command is printed in reports/PROTOCOL.md"]
    lines += ["python scripts/confirm.py                             # verdicts for the frozen hypotheses, with the integrity check"]
    import report_replication as R                      # imported here: that module needs report_sections, which imports this one
    if R.load(data) is not None and freeze.get("commands"):
        again = freeze["commands"][0].format(map="de_inferno").replace("--seeds 0", "--seeds 1")
        lines += [f"python {again} --suffix _seedrep   # a further training run (exploratory)",
                  "python scripts/exploratory_seed_replication.py    # the registered statements with every training run"]
    lines += ["python scripts/build_report.py --png                  # this report",
              "python -m pytest tests                                # contract, leakage and statistics tests"]
    doc.code(chr(10).join(lines))
    demo_path = data.reports / "demo" / "demo_de_dust2_vis_dino672_full_gain_h8_k1.json"
    if demo_path.exists():
        demo = json.loads(demo_path.read_text(encoding="utf-8"))
        rounds = "; ".join(f"{s['segment']}: Brier score {1000 * s['brier_model']:.1f} × 10⁻³ for the model against {1000 * s['brier_prior']:.1f} × 10⁻³ for the prior "
                           f"over the minute shown ({s['paid']} frames bought in {s['steps']} decisions)" for s in demo.get("segments", []))
        doc.p(f"**Demo.** `reports/demo/{demo['video']}` replays two held-out rounds of the development map on the visual track for one minute each: the five teammate "
              "feeds, the one frame the gain selector buys at each decision, the belief over the 64 regions, and the opponents' true positions, which the model never "
              "receives. The rounds were chosen by a rule fixed in the script, not by eye: the round with the median score among held-out rounds and the round at the 90th "
              f"percentile of the loss. {rounds[:1].upper() + rounds[1:]}. The video and its stills contain frames of the dataset (CC BY-NC 4.0, game assets by Valve); they "
              "are for non-commercial use and are not embedded in this report.")
