"""The report's visual-track section: the same task with purchased frames read by a frozen encoder instead of label tokens.

Sources: the perception pilot, the adapter records of each map, the development analysis of the visual track with its
cross-track comparison, and the confirmatory result of the frozen addendum. A block whose source is absent is left out.
"""

from __future__ import annotations

import report_doc as D
import report_extras as E
from report_sections import H, RELATIVE, agreement, chip, ci_pct, cited, est, narrow, num, outcome, pct, rule_text, say, score, stat_text, table_row
from report_summary import kept_share, perception_cost, size, span_size, v5_caveats, verb, video_counts

TRACK = "vis_dino672_full"
PILOT = (("s224_pool16", "224 × 224, 16 pooled tokens"), ("s448_pool16", "448 × 252, 16 pooled tokens"), ("s448_full", "448 × 252, all 576 patch tokens"),
         ("s448up672_full", "448 × 252 upsampled to 672 × 378, all 1,296 patch tokens"), ("s896_full", "frames stored at 896 × 504, all 2,304 patch tokens"))
CONTRASTS = (
    ("Evidence", (("One frame per step vs the prior", ("gates", "round_robin_k1_vs_prior")), ("All five feeds vs the prior", ("gates", "all_five_vs_prior")),
                  ("All five feeds vs the rotation", ("gates", "all_five_vs_round_robin_k1")))),
    ("Memory", (("Main observer vs no memory, rotation", ("memory", "evgru_vs_frame__round_robin_alive_k1e1")), ("Main observer vs no memory, all five", ("memory", "evgru_vs_frame__all_five_k5e1")),
                ("Main observer vs recurrent state only, rotation", ("memory", "evgru_vs_gru__round_robin_alive_k1e1")),
                ("Main observer vs evidence memory only, rotation", ("memory", "evgru_vs_evframe__round_robin_alive_k1e1")),
                ("Main observer vs persistence rule, rotation", ("classical", "evgru_vs_persistence__round_robin_alive_k1")),
                ("Main observer vs transition filter, rotation", ("classical", "evgru_vs_filter__round_robin_alive_k1")))),
    ("Selection, one frame per step", (("Gain selector vs the rotation", ("selectors", "gain_h8")), ("MVSelect port vs the rotation", ("selectors", "mvselect_stale")),
                                       ("Scheduler port vs the rotation", ("selectors", "sharma_reacquire")), ("Follow the last sighting vs the rotation", ("selectors", "last_frame_salience")),
                                       ("Visibility oracle vs the rotation (hindsight)", ("gates", "visibility_oracle_vs_round_robin_k1")),
                                       ("Clairvoyant query vs the rotation (hindsight)", ("gates", "clairvoyant_vs_round_robin_k1")))),
    ("Evidence removal", (("Sightings withheld vs intact, rotation", ("removal", "evgru__round_robin_alive_k1", "remove_sightings_vs_intact")),
                          ("Matched frames withheld vs intact, rotation", ("removal", "evgru__round_robin_alive_k1", "remove_matched_vs_intact")),
                          ("Sightings withheld vs intact, all five", ("removal", "evgru__all_five_k5", "remove_sightings_vs_intact")),
                          ("Old frames in shuffled order vs intact, all five (later steps scored)", ("removal", "evgru__all_five_k5", "shuffle_early_vs_intact_late")),
                          ("Memory cleared every 2 s vs intact, all five", ("removal", "evgru__all_five_k5", "reset_8_vs_intact")))),
)


def lookup(a: dict | None, path: tuple):
    """A stored paired comparison of an analysis file, by its place."""
    if not a:
        return None
    if path[0] == "selectors":
        return (((a.get("selectors") or {}).get("k1") or {}).get("vs_round_robin") or {}).get(path[1])
    if path[0] == "removal":
        return (((a.get("removal") or {}).get(path[1]) or {}).get("contrasts") or {}).get(path[2])
    return (a.get(path[0]) or {}).get(path[1])


def cell(entry: dict | None) -> str:
    e = (entry or {}).get("brier_now")
    return "" if not e or e.get("relative") is None else f"{pct(e['relative'])} {ci_pct(e.get('relative_ci95'))}"


def row_of(a: dict | None, observer: str, policy: str, budget: int, every: int = 1):
    for row in (a or {}).get("rows", []):
        if (row["observer"], row["policy"], row["budget"], row["every"]) == (observer, policy, budget, every):
            return row
    return None


# ----------------------------------------------------------------------------------------------------------------------
def pilot_reading(pilot: dict) -> str:
    """Which of the two changes the pilot varies helps more, read from its own numbers."""
    a, b, c = (pilot.get(key) for key in ("s224_pool16", "s448_pool16", "s448_full"))
    if not (a and b and c):
        return "No tested variant reads a frame as the labels do"
    by_size, by_tokens = b["any_auroc"] - a["any_auroc"], c["any_auroc"] - b["any_auroc"]
    numbers = (f"AUROC {a['any_auroc']:.3f} to {b['any_auroc']:.3f} for the larger input with 16 pooled tokens, {b['any_auroc']:.3f} to {c['any_auroc']:.3f} for all patch "
               "tokens of the same input")
    if by_tokens > by_size:
        return f"Keeping all patch tokens matters more than the size of the input at the sizes tested ({numbers}), and no tested variant reads a frame as the labels do"
    return f"The size of the input matters more than the number of tokens kept at the sizes tested ({numbers}), and no tested variant reads a frame as the labels do"


def pilot_table(doc: D.Doc, pilot: dict | None, play_rate: float | None = None) -> bool:
    if not pilot:
        return False
    rows = []
    for key, label in PILOT:
        e = pilot.get(key)
        if not e:
            continue
        rows.append([label + (" (used)" if key == "s448up672_full" else ""), f"{e['any_auroc']:.3f}", f"{e['any_ap']:.3f}", pct(e["any_recall_at_fpr1"], 0, False),
                     pct(e["any_recall_at_fpr5"], 0, False), pct(e.get("det_region_top1_hit_positive_frames"), 0, False), pct(e.get("region_top1_alive_random_frames"), 0, False),
                     f"{e['encoder_ms_per_frame']:.1f}"])
    if not rows:
        return False
    first = next(iter(pilot.values()))
    positives = first["val_positive_frames"] / (first["val_positive_frames"] + first["val_other_frames"])
    enriched = (f" The held-out sample is enriched: {pct(positives, 0, False)} of its frames show an opponent"
                + (f", against {pct(play_rate, 1, False)} of the frames in play on this map" if play_rate else "")
                + ", so the average precision is higher than a detector would reach on frames as they come; AUROC and the recall columns do not depend on that mix.")
    times: dict = {}
    for key, _ in PILOT:
        if pilot.get(key):
            times.setdefault(tuple(pilot[key]["encoder_size"]), []).append(pilot[key]["encoder_ms_per_frame"])
    uneven = [max(v) / min(v) for v in times.values() if len(v) > 1 and max(v) > 1.5 * min(v)]
    timing = " Encoder time is per frame in batches on the RTX 4070 Ti, without decoding" + (
        f"; it was measured once per variant inside the pilot's own loop, and two variants with the same encoder input differ by a factor of {max(uneven):.1f}, so the "
        "column gives an order of magnitude and no more. The cost section times the pipeline that was used." if uneven else ".")
    doc.table(["Input of the frozen encoder", "Opponent visible: AUROC", "Average precision", "Recall at 1 % false alarms", "Recall at 5 %", "Opponent's region, top 1",
               "Own region, top 1", "Encoder, ms per frame"], rows, align="lrrrrrrr", compact=True,
              caption=f"Perception pilot on six `de_dust2` matches: a small adapter on the frozen DINOv2 ViT-S/14 was trained on {first['train_frames_seen']:,} frames and scored on "
                      f"{first['val_positive_frames']:,} held-out frames with a visible opponent and {first['val_other_frames']:,} without. The first four score columns ask "
                      "whether a frame shows an opponent at all; *opponent's region* asks whether the region of a visible opponent is ranked first among the 64."
                      + enriched + timing)
    return True


def adapter_table(doc: D.Doc, records: dict) -> bool:
    rows = []
    for map_name, record in records.items():
        if not record:
            continue
        for split, title in (("held_out_train_fold", "training matches (cross-fitted)"), ("validation", "validation matches")):
            folds = [fold["quality"][split]["full"] for fold in record["adapters"].values() if split in fold.get("quality", {})]
            if not folds:
                continue
            mean = lambda k: sum(f[k] for f in folds) / len(folds)                                   # noqa: E731
            rows.append([f"`{map_name}`, {title}", f"{mean('any_auroc'):.3f}", pct(mean("any_recall_at_fpr1"), 0, False), pct(mean("any_recall_at_fpr5"), 0, False),
                         pct(mean("det_region_top1_hit"), 0, False), pct(mean("det_region_top5_hit"), 0, False), pct(mean("own_region_top1"), 0, False),
                         f"{mean('yaw_abs_err_deg_median'):.1f}°"])
    if not rows:
        return False
    doc.table(["Frames", "Opponent visible: AUROC", "Recall at 1 % false alarms", "Recall at 5 %", "Opponent's region, top 1", "Top 5", "Own region, top 1",
               "Median heading error"], rows, align="lrrrrrrr", compact=True,
              caption="Quality of the adapters that produce the evidence tokens of the visual track (mean of the two folds). Training matches are scored by the adapter that "
                      "did not see them, which is also how their cached features were made. The label tokens of the privileged track are correct by construction on every "
                      "one of these columns.")
    return True


def contrast_table(doc: D.Doc, vis: dict | None, priv: dict | None, map_name: str, note: str) -> bool:
    if not vis:
        return False
    rows = []
    for group, members in CONTRASTS:
        block = [[label, cell(lookup(vis, path)), cell(lookup(priv, path))] for label, path in members]
        block = [r for r in block if r[1]]
        if block:
            rows.append([f"**{group}**", "", ""])
            rows += block
    if not rows:
        return False
    doc.table(["Contrast (relative difference in Brier score)", "Video frames", "Label tokens"], rows, align="lrr",
              caption=f"`{map_name}`, test split: the same contrasts on the visual track and on the privileged-token track, each with its own trained observer and selectors. "
                      "Negative: the first-named configuration is better. " + note)
    return True


def retained(vis: dict | None, priv: dict | None) -> str:
    """How much of the label tokens' improvement over the prior the visual track keeps (point estimates from the stored rows)."""
    parts = []
    for policy, budget, title in (("round_robin_alive", 1, "with one frame per step"), ("all_five", 5, "with all five feeds")):
        v, p = row_of(vis, "evgru", policy, budget), row_of(priv, "evgru", policy, budget)
        base_v, base_p = row_of(vis, "prior", "no_observation", 0), row_of(priv, "prior", "no_observation", 0)
        if not (v and p and base_v and base_p):
            continue
        gain_v, gain_p = base_v["brier_now"] - v["brier_now"], base_p["brier_now"] - p["brier_now"]
        if gain_p > 0:
            parts.append(f"{pct(gain_v / gain_p, 0, False)} {title} (Brier {score(v['brier_now'])} from frames, {score(p['brier_now'])} from label tokens, "
                         f"{score(base_p['brier_now'])} for the prior)")
    if not parts:
        return ""
    return "Of the improvement over the prior that label tokens give, video frames keep " + " and ".join(parts) + "."


def reduced_reading(dev: dict | None, adapter: dict | None = None, dev_priv: dict | None = None) -> str:
    """The table of other visual inputs in words (one frame per step). The stored contrast is the full input relative to the other input; the table and this text give
    the other input relative to the full one. That is a decreasing function of the stored quantity, so the ends of its percentile interval carry over exactly."""
    cross = (dev or {}).get("cross_track") or {}
    prior, full = row_of(dev, "prior", "no_observation", 0), row_of(dev, "evgru", "round_robin_alive", 1)

    def other(name: str):
        block = cross.get(name)
        e = ((block or {}).get("round_robin_alive_k1") or {}).get("brier_now") if isinstance(block, dict) else None
        ci = (e or {}).get("relative_ci95")
        if not e or not e.get("a") or e.get("b") is None or not ci or None in ci or min(ci) <= -1:
            return None
        return {"score": e["b"], "relative": (e["b"] - e["a"]) / e["a"], "ci": [-ci[1] / (1 + ci[1]), -ci[0] / (1 + ci[0])]}

    pool, emb, cls = other("vis_dino672_pool16"), other("vis_dino672_emb"), other("vis_dino672_cls")
    if not (prior and full) or None in (pool, emb, cls):
        return ""
    base, ref = prior["brier_now"], full["brier_now"]
    if base - ref <= 0:
        return ""

    def shown(e: dict) -> str:
        return f"{pct(e['relative'])} {ci_pct(e['ci'])}"

    def lies(e: dict) -> str:
        return "worse" if e["ci"][0] > 0 else "better" if e["ci"][1] < 0 else "level"

    def span(values: list) -> str:
        lo, hi = round(100 * min(values)), round(100 * max(values))
        return f"{lo} %" if lo == hi else f"{lo} to {hi} %"

    weaker = ""
    try:
        adapters = (adapter or {}).get("adapters") or {}
        folds = list(adapters.values()) if isinstance(adapters, dict) else list(adapters)
        full_q = [f["quality"]["validation"]["full"]["any_recall_at_fpr1"] for f in folds]
        pool_q = [f["quality"]["validation"]["pool16"]["any_recall_at_fpr1"] for f in folds]
        if folds and all(p < f for p, f in zip(pool_q, full_q)):
            weaker = (", although the pooled adapter is the weaker detector on single frames (recall at 1 % false positives on validation frames: "
                      f"{span(pool_q)} against {span(full_q)})")
    except (KeyError, IndexError, TypeError):
        weaker = ""
    parts = []
    if lies(pool) == "level":
        parts.append("At one frame per step the observer fed the read-out of sixteen pooled tokens cannot be told apart from the one fed the read-out of the full patch "
                     f"grid ({shown(pool)}){weaker}.")
    else:
        parts.append(f"At one frame per step the observer fed the read-out of sixteen pooled tokens is {lies(pool)} than the one fed the read-out of the full patch grid "
                     f"({shown(pool)}).")
    parts.append("Appending the adapter's embedding to the read-out "
                 + {"worse": "made the observer worse", "better": "made the observer better", "level": "made no measurable difference"}[lies(emb)] + f" ({shown(emb)}).")
    share = (base - cls["score"]) / (base - ref)
    parts.append("The class token of the frozen encoder, passed to the observer as it is (no adapter, so no perception labels), "
                 + {"worse": "is worse", "better": "is better", "level": "cannot be told apart from the full read-out"}[lies(cls)]
                 + f" ({shown(cls)}); it keeps {pct(share, 0, False)} of the improvement over the prior that the full read-out gives ({score(cls['score'])} against "
                 f"{score(ref)}; prior {score(base)}).")
    found = []
    if lies(pool) == "level" and weaker:
        found.append("a weaker detector of single frames costs the observer nothing measurable")
    if share > 0.5:
        found.append("more than half of the gain needs no perception adapter at all")
    if found:
        own = E.kept(dev_priv, "priv_self", "round_robin_alive_k1")
        fit = ""
        if own is not None and own > 0.5:
            fit = ((" Both observations fit" if len(found) == 2 else " This fits") + " the label-token result that an observer given the camera player's own state and "
                   f"no opponent field keeps {pct(own, 0, False)} of the improvement: a frame pays mostly as context.")
        parts.append("So " + ", and ".join(found) + "." + fit)
    parts.append("Every observer in this table was trained once, so the differences between its rows carry the uncertainty of a training run in addition to the "
                 "intervals given here.")
    return " ".join(parts)


def addendum_table(doc: D.Doc, conf: dict, addendum: dict | None) -> bool:
    if not conf or not conf.get("hypotheses"):
        return False
    rows = []
    for h in conf["hypotheses"]:
        point, interval = stat_text(h)
        t = h.get("t_ci95") or (h.get("per_match_relative_t") or {}).get("ci95")
        if h.get("point") is None:
            t_text = ""
        elif t and t[0] is not None:
            t_text = ci_pct(t) if h["kind"] in RELATIVE else f"[{num(t[0])}, {num(t[1])}]"
        else:
            t_text = "none for this statistic"
        single = h.get("t_interval_available") is False and h["verdict"] in ("CONFIRMED", "REFUTED")
        rows.append([f"`{h['id']}`", h["text"], point, interval, t_text, rule_text(h), chip(h) + (" (bootstrap interval only)" if single else "")])
    maps = ", ".join(f"`{m}`" for m in conf.get("maps_with_results") or [])
    alone = [f"`{h['id']}`" for h in conf["hypotheses"] if h.get("t_interval_available") is False and h.get("point") is not None]
    notes = ""
    open_end = [h for h in conf["hypotheses"] if h["kind"] == "matched" and h.get("ci95") and h["ci95"][1] is None]
    if open_end:
        notes += (" *Not reached* as the end of an interval: no tested frame rate was enough in part of the bootstrap resamples ("
                  + ", ".join(f"{100 * (h.get('replicates_never_reached') or 0.0):.0f} % for `{h['id']}`" for h in open_end) + ").")
    lowest = [f"`{h['id']}`" for h in conf["hypotheses"] if h["kind"] == "matched" and h.get("censored_at_lowest_cost")]
    if lowest:
        notes += f" A rate written with ≤ was already enough at the lowest rate tested ({', '.join(lowest)})."
    frozen = (f" The list was frozen at {addendum['frozen_at']} (code identity `{addendum['code_identity']}`), before any observer, policy or selector had been run on this "
              "map's frames. The perception adapter of the map had been trained by then and its detection scores on validation frames were known.") if addendum else ""
    doc.table(["ID", "Statement fixed before the run", "Estimate", "Bootstrap 95 % interval", "Student-t interval over matches", "Rule", "Verdict"], rows, align="llrrrll",
              caption=f"Visual track on {maps}: the hypotheses of the addendum (`reports/PROTOCOL_{TRACK.upper()}.md`)." + frozen +
                      " With one map and a handful of test matches a verdict needs the bootstrap interval and, where the statistic has one, the per-match "
                      "Student-t interval to agree." + (f" {', '.join(alone)} have no per-match form and are decided by the bootstrap interval alone, which with so few "
                                                        "matches is too narrow (see the decision rule)." if alone else "")
                      + " *Narrowly*: the interval end that decides the verdict lies closer to the bound than a tenth of the interval's width." + notes)
    return True


def why_inconclusive(h: dict) -> str:
    """Which part of the rule an inconclusive statement missed, read from what the analysis stored for it."""
    if h["kind"] == "matched":
        share = h.get("replicates_never_reached") or 0.0
        return f"no tested frame rate was enough in {100 * share:.0f} % of the resamples" if share else "the interval reaches past the registered rate"
    if h.get("verdict_bootstrap_only") in ("CONFIRMED", "REFUTED"):
        return "the bootstrap interval satisfies the rule, the Student-t interval over the matches does not"
    if h["kind"] == "within":
        return "the interval reaches beyond the registered margin"
    return "the interval includes zero" if not (h.get("bound") or 0.0) else "the interval includes the registered bound"


def reading(doc: D.Doc, conf: dict, vis: dict | None, priv: dict | None, dev: dict | None = None) -> None:
    """The confirmatory results on video in words. Every sentence is chosen by the verdicts, and every direction is read from the estimate."""
    hs = conf["hypotheses"]
    if any(h["verdict"] not in ("CONFIRMED", "REFUTED", "INCONCLUSIVE") for h in hs):
        return
    g = lambda i: H(conf, i)                                                                   # noqa: E731
    def ids(*names) -> str:
        """Hypothesis ids with their exceptions; a semicolon separates them once one carries a remark, so the remark is read with its own id only."""
        parts = [f"`{i}`{outcome(g(i))}" for i in names]
        return ("; " if any("," in part for part in parts) else ", ").join(parts)

    label = lambda path: cell(lookup(priv, path))                                              # noqa: E731
    v2, v3, v4, v5, v6, v7 = (g(i) for i in ("V2", "V3", "V4", "V5", "V6", "V7"))
    trackers = ("V10", "V11", "V12", "V13")
    prior = table_row(conf, ("prior", "no_observation", 0, 1))
    tracker_rows = [table_row(conf, key) for key in (("persistence", "round_robin_alive", 1, 1), ("persistence", "all_five", 5, 1),
                                                     ("filter", "round_robin_alive", 1, 1), ("filter", "all_five", 5, 1))]
    # on video a tuned tracker can end up no better than the prior; a comparison with it then repeats the comparison with the prior
    weak = bool(prior) and all(tracker_rows) and all(row["brier_now"] > 0.998 * prior["brier_now"] for row in tracker_rows)
    v18, v20, v21 = g("V18"), g("V20"), g("V21")
    overlaps = []
    if v20.get("point") is not None and v20.get("point") == v21.get("point") and v20.get("ci95") == v21.get("ci95"):
        overlaps.append("`V20` and `V21` apply two rules to one statistic")
    if weak:
        overlaps.append("`V10` to `V13` compare with trackers that do not improve on the prior on video, so they repeat `V2`")
    if v18.get("censored_at_lowest_cost") and prior and (v18.get("target_score") or 0.0) > 0.998 * prior["brier_now"]:
        overlaps.append("`V18` is met at the lowest rate tested because the rule it refers to scores no better than the prior")
    # ---- what carried over
    text = ("The three paragraphs that follow read this table. They were written after the result was known; what was registered is the table's rows. "
            + video_counts(hs) + " ")
    if overlaps:
        text += "The statements are not independent of each other: " + "; ".join(overlaps) + ". "
    text += say(v2, f"Read through the frozen encoder, one frame per step {verb(v2, 'lowers', 'raises')} the Brier score of the prior by {size(v2)} on a map the method was not "
                    "developed on (`V2`). ",
                f"Read through the frozen encoder, one frame per step does not beat the prior ({cited(v2, True)}). ",
                f"Whether one frame per step, read through the frozen encoder, beats the prior is not settled ({cited(v2, True)}). ")
    if all(g(i)["verdict"] == "CONFIRMED" for i in trackers) and weak:
        text += (f"The learned observer scores {span_size(conf, trackers)} better than the two classical trackers tuned on the same read-outs (`V10` to `V13`), but on "
                 f"video neither tracker improves on the prior by as much as 0.2 % (persistence rule {score(tracker_rows[0]['brier_now'])} and "
                 f"{score(tracker_rows[1]['brier_now'])}, transition filter {score(tracker_rows[2]['brier_now'])} and {score(tracker_rows[3]['brier_now'])}, prior "
                 f"{score(prior['brier_now'])}), so these four statements add little to `V2`. ")
    elif all(g(i)["verdict"] == "CONFIRMED" for i in trackers):
        text += f"The learned observer beats both classical trackers tuned on the same read-outs, by {span_size(conf, trackers)} (`V10` to `V13`). "
    else:
        text += "Against the classical trackers tuned on the same read-outs: " + "; ".join(cited(g(i), True) for i in trackers) + ". "
    text += say(v6, f"Memory helps where frames are scarce: at one frame per step the observer with memory scores {size(v6)} {verb(v6, 'better', 'worse')} than the same "
                    "network without any (`V6`)",
                f"At one frame per step the observer with memory does not beat the same network without any ({cited(v6, True)})",
                f"Whether memory helps at one frame per step is not settled ({cited(v6, True)})")
    text += f"; with all five feeds the difference is {cited(v7)}."
    doc.p(text)
    # ---- what is weaker than with label tokens
    notes, five = v5_caveats(v5), kept_share(conf, "all_five_k5e1")
    cost = perception_cost(v3, v4).replace("It scores", "the observer fed frames scores", 1)
    text = ("Three things are weaker on video than with label tokens, with this encoder and at this frame size. *Perception costs accuracy*: "
            + (cost + "; " if cost else "") + f"video keeps {est(v5)} of the improvement over the prior that label tokens of the same frames give "
            f"(`V5`{'' if narrow(v5) else outcome(v5)}; registered: more than half{'; ' + notes if notes else ''})" + (f", and {five} with all five feeds" if five else "")
            + ". ")
    blind = ((conf.get("descriptive") or {}).get("against_reference_tracks") or {}).get("priv_full__no_observation_k0e1") or {}
    if blind.get("relative") is not None:
        blind_dev = (((((dev or {}).get("cross_track") or {}).get("priv_full") or {}).get("no_observation_k0") or {}).get("brier_now")) or {}
        text += ("The two observers were trained separately and differ before any frame is read: without frames, the one trained on video scores "
                 f"{pct(blind['relative'])} {ci_pct(blind.get('relative_ci95'))} against the one trained on label tokens"
                 + (f" ({pct(blind_dev['relative'])} {ci_pct(blind_dev.get('relative_ci95'))} on the development map)" if blind_dev.get("relative") is not None else "")
                 + ", so a part of `V3` and `V4` of that size is a difference between two trained models and not the cost of reading a frame. ")
    v22 = g("V22")
    text += say(v21, f"*More feeds add little*: with one observer, all five feeds and the one-frame rotation score within 1 % of each other ({est(v21)}, `V21`{outcome(v21)})",
                f"*More feeds*: all five feeds and the one-frame rotation differ by more than 1 % ({cited(v21, True)})",
                f"*More feeds*: whether all five feeds and the one-frame rotation score within 1 % of each other is not settled ({cited(v21, True)})")
    if v22.get("point") is not None:
        main_rr, tuned_rr = table_row(conf, ("evgru", "round_robin_alive", 1, 1)), table_row(conf, ("evgru_rr1_ft", "round_robin_alive", 1, 1))
        same = bool(main_rr and tuned_rr) and abs(main_rr["brier_now"] - tuned_rr["brier_now"]) < 1e-9
        text += (f"; a copy of the observer fine-tuned for all five feeds differs from the rotation by {est(v22)} (`V22`{outcome(v22)}"
                 + ("; the copy fine-tuned for the rotation did not beat its starting weights on validation, so that side is the main observer itself" if same else "") + ")")
    counterpart = label(("gates", "all_five_vs_round_robin_k1"))
    text += (f"; the same contrast with label tokens is {counterpart}. " if counterpart else ". ")
    vm1, v29, v30 = g("VM1"), g("V29"), g("V30")
    rotation, counterpart = cell(lookup(vis, ("removal", "evgru__round_robin_alive_k1", "remove_sightings_vs_intact"))), label(("removal", "evgru__all_five_k5", "remove_sightings_vs_intact"))
    text += (f"*Sightings carry little*: withholding every purchased frame that shows an opponent changes the score by {est(vm1)} with all five feeds (`VM1`{outcome(vm1)})"
             + (f", against {counterpart} with label tokens" if counterpart else "") + (f", and by {rotation} at one frame per step" if rotation else "")
             + f". The two statements that set this against withholding as many frames without an opponent: {cited(v29, True)}; {cited(v30, True)}. The observer improves "
             "on the prior by almost as much without the frames that show an opponent as with them. One reading, which no run on video isolates: the frames help mainly "
             "through what they say about the camera player (where a teammate stands and looks, which the adapter reads far more reliably than it detects opponents) "
             "and through what they show to be empty.")
    doc.p(text)
    # ---- selection, frame rates, and why some statements stayed open
    v23, v25, v26, v27, v18, v19 = (g(i) for i in ("V23", "V25", "V26", "V27", "V18", "V19"))
    text = say(v25, f"With the observer held fixed, the learned gain selector and the rotation are equivalent within 1 % ({est(v25)}, `V25`)",
               f"With the observer held fixed, the learned gain selector and the rotation differ by more than 1 % ({cited(v25, True)})",
               f"With the observer held fixed, whether the learned gain selector and the rotation are equivalent within 1 % is not settled ({cited(v25, True)})")
    text += (f"; the selector scores {size(v26)} {verb(v26, 'better', 'worse')} than the MVSelect port and {size(v27)} {verb(v27, 'better', 'worse')} than the scheduler port "
             f"({ids('V26', 'V27')})")
    cont = conf.get("continuation") or {}
    if "met" in cont:
        text += ", and the plan's target of a Brier score 5 % below the strongest learned baseline is " + ("met" if cont["met"] else "not met")
    text += f". A hindsight oracle that always buys a frame showing an opponent changes the score by {est(v23)} against the rotation (`V23`{outcome(v23)}). "
    prior = table_row(conf, ("prior", "no_observation", 0, 1))
    if v18.get("point") is not None and v18.get("target_score") is not None:
        text += (f"The two statements about frame rates need care on this map. The persistence rule fed all five feeds scores {score(v18['target_score'])}"
                 + (f", against {score(prior['brier_now'])} for the prior" if prior else "") + ", so the learned observer matches it "
                 + ("at the lowest rate tested, one frame every eight seconds" if v18.get("censored_at_lowest_cost") else f"at {v18['point']:.2f} frames per second")
                 + f" (`V18`{outcome(v18)}): on video this comparison says more about the rule than about memory. ")
    if v19.get("point") is not None:
        text += f"Against its own memoryless version fed all five feeds the estimate is {cited(v19)}. "
    open_ = [h for h in hs if h["verdict"] == "INCONCLUSIVE"]
    if open_:
        reasons: dict = {}
        for h in open_:
            reasons.setdefault(why_inconclusive(h), []).append(f"`{h['id']}`")
        text += ("Why " + ("the one statement" if len(open_) == 1 else f"the {len(open_)} statements") + " stayed inconclusive: "
                 + "; ".join(f"{', '.join(names)}: {reason}" for reason, names in reasons.items()) + ".")
    doc.p(text)


# ----------------------------------------------------------------------------------------------------------------------
def section(doc: D.Doc, data) -> bool:
    pilot = data.result("perception_pilot.json")
    adapters = {m: data.result(f"adapter_{m}_dino672.json") for m in ("de_dust2", "de_mirage")}
    dev, dev_priv = data.result(f"analysis_{TRACK}_de_dust2.json"), data.result("analysis_priv_full_de_dust2.json")
    conf_vis, conf_priv = data.result(f"analysis_{TRACK}_de_mirage.json"), data.result("analysis_priv_full_de_mirage.json")
    conf = data.visual
    if not (dev or conf):
        return False
    doc.h2("The visual track: the same task from pixels", "visual")
    doc.p("Everything above replaced a purchased frame by labels of what it shows. This section replaces the labels by the frame itself: 448 × 252 JPEG frames of the "
          "player's view without interface, upsampled to 672 × 378 and read by a frozen DINOv2 ViT-S/14 and a small adapter that was trained on the map's training matches. Observers, selectors, "
          "budgets, splits and scores are unchanged. Frames exist for two maps: the development map, where this track was built, and one confirmatory map, where a "
          "separate list of hypotheses was fixed before any observer or policy was run on its frames.")
    doc.h3("How well a single frame can be read")
    derived = data.audit("derived_stats.json") or {}
    play_rate = (((derived.get("de_dust2") or {}).get("splits") or {}).get("test") or {}).get("frame_shows_opponent")
    if pilot_table(doc, pilot, play_rate):
        doc.p(pilot_reading(pilot) + ": opponents are small, often partly hidden, and "
              "the encoder was not trained for this game. The variant used upsamples the stored frame to 672 × 378 pixels. Storing frames at twice the side length reads "
              "better still (last row), at four times the storage for more than two million frames per map, which this machine could not hold for two maps.")
    adapter_table(doc, adapters)
    if dev:
        doc.h3("Development map")
        contrast_table(doc, dev, dev_priv, "de_dust2", "Development results: the visual track was designed on this map.")
        sentence = retained(dev, dev_priv)
        if sentence:
            doc.p(sentence)
        E.ladder(doc, dev, "Development map: Brier score of observers of the main design, each trained and tested with another input in place of the full visual token; "
                           "same test episodes and acquisition (in brackets: relative to the full visual token; positive means the other input is worse).")
        reduced_text = reduced_reading(dev, data.result("adapter_de_dust2_dino672.json"), dev_priv)
        if reduced_text:
            doc.p(reduced_text)
        ret = data.result(f"retention_{TRACK}_de_dust2.json")
        if E.retention_figure(doc, ret, where="Development map, video frames", png="dev_retention_visual"):
            doc.p(E.retention_sentence(ret, reference=E.retention_curve(data.result("retention_priv_full_de_dust2.json"))))
    if conf:
        doc.h3("Confirmatory map")
        addendum_table(doc, conf, data.addendum)
        contrast_table(doc, conf_vis, conf_priv, (conf.get("maps_with_results") or ["de_mirage"])[0], "The label-token column is this map's run of the main protocol.")
        sentence = retained(conf_vis, conf_priv)
        if sentence:
            doc.p(sentence)
        reading(doc, conf, conf_vis, conf_priv, dev)
        ret = data.result(f"retention_{TRACK}_de_mirage.json")
        if E.retention_figure(doc, ret, where="Confirmatory map, video frames", png="conf_retention_visual"):
            map_name = (conf.get("maps_with_results") or ["de_mirage"])[0]
            doc.p(E.retention_sentence(ret, reference=E.retention_curve(data.result("retention_priv_full.json"), map_name=map_name))
                  + " Descriptive, like the figure: added after the addendum was frozen.")
    return True
