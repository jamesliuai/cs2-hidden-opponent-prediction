"""Confirmatory protocol: the hypotheses, contrasts and decision rules, fixed before any model touched a confirmatory map.

Why this exists. The whole method was developed on one map (``de_dust2``), and during development its TEST split was
scored many times (smoke runs, diagnostics, design iterations). Numbers from that map are therefore reported as
development results. The claims of the study are tested once, on maps that no occupancy model, policy or diagnostic
had been run on when this file and the code were frozen (``configs/protocol_freeze.json`` records the time and the
hash of every source file). Label-table statistics that involve no model (``scripts/audit_derived.py``,
``scripts/headroom.py``) had been computed on those maps before the freeze, and the perception adapter of the visual
track had been trained on the training matches of ``de_mirage``; it is not part of the track tested here, and the
freeze record states exactly what it had seen.

Every hypothesis is stated with its direction, the registry keys of the two configurations it compares, the metric
and the rule that decides it. ``scripts/confirm.py`` evaluates exactly this list and nothing else is called
confirmatory in the report.

Decision rule (all hypotheses). Primary: the 95 % interval of the statistic pooled over the confirmatory maps, from a
hierarchical bootstrap that resamples test matches of all maps together and rounds within a match. Secondary and
reported next to it: the number of maps on which the point estimate has the stated direction, with the exact
one-sided sign-test probability. A hypothesis is CONFIRMED when the pooled interval satisfies its rule AND at least
``MIN_MAPS`` maps agree in direction; REFUTED when the pooled interval excludes the stated direction; otherwise
INCONCLUSIVE. No hypothesis is added, dropped or re-specified after the freeze.

The list was reviewed for fairness before the freeze by a reviewer who had not written it (see the experiment ledger).
That review removed statements that followed from another statement, replaced comparisons against a handicapped
reference, replaced statistics that divide by a small difference, redesigned one evidence-removal condition, and moved
outcomes that follow from how a condition is built into a group of manipulation checks.
"""

from __future__ import annotations

DEVELOPMENT_MAP = "de_dust2"
CONFIRMATORY_MAPS = ("de_ancient", "de_anubis", "de_cache", "de_inferno", "de_mirage", "de_nuke", "de_overpass")
VISUAL_CONFIRMATORY_MAP = "de_mirage"       # the only confirmatory map with extracted video frames
MAIN = "evgru"
TARGET = 0.05                               # the plan's continuation target: 5 % relative Brier reduction
MIN_MAPS = 6                                # of seven
PRIMARY_METRIC = "brier_now"
SECONDARY_METRICS = ("logloss_now", "brier_fut", "logloss_fut")

# Stages and options of the one run each confirmatory map gets (privileged-token track, seed 0).
CONFIRMATORY_COMMANDS = (
    "scripts/run_track.py --map {map} --track priv_full --seeds 0 --patience 1500 "
    "--stages classical observers policies memory selectors validation removal "
    "--ablations gru frame evframe evgru_noinit evgru_all5_ft evgru_rr1_ft --budgets 1 --selectors gain_h8 gain_h8_mlp mvselect_stale sharma_reacquire",
)
RATE_FAMILY = tuple((MAIN, "round_robin_alive", 1, every) for every in (32, 16, 8, 4, 2, 1)) + ((MAIN, "round_robin_alive", 2, 1), (MAIN, "all_five", 5, 1))


def K(policy: str, budget: int, observer: str = MAIN, every: int = 1) -> tuple:
    return (observer, policy, budget, every)


PRIOR = ("prior", "no_observation", 0, 1)
RR1, RR2, ALL5 = K("round_robin_alive", 1), K("round_robin_alive", 2), K("all_five", 5)
LEARNED_BASELINES = ("mvselect_stale", "sharma_reacquire")

# kind:
#   "less"       a is better than b: the interval of the relative difference (a - b) / b lies below ``bound`` (0 unless stated;
#                a positive bound states "a is at most that much worse than b")
#   "greater"    a is worse than b: the interval lies above 0
#   "above"      the relative difference is larger than ``bound`` (used with bound = -TARGET: "a does not beat b by the target")
#   "within"     the relative difference lies inside (-bound, +bound): the two configurations are equivalent to that margin
#   "recovered"  (lo - x) / (lo - hi) exceeds ``bound`` (used only where the gap lo - hi is large: the positive control)
#   "matched"    frames per second at which RATE_FAMILY matches the target configuration is at most ``bound``
#   "strata_less" / "strata_greater"
#                a weighted sum of the strata contributions to the pooled Brier difference a - b, divided by b's pooled Brier
#                score, lies below / above 0. The strata are those of the fixed all-five visibility reference; a stratum's
#                contribution is negative where a is better. The statistic compares contributions directly: it contains no
#                ratio of two differences, which is unstable when the difference in the denominator is small.
OCCUPIED = ("visible_now", "hidden_0_2s", "hidden_2_8s", "hidden_8s_plus", "never_seen")       # strata of cells that hold an opponent
SEEN_EARLIER = {"hidden_0_2s": 0.75, "hidden_2_8s": 0.75, "hidden_8s_plus": 0.75, "visible_now": -0.25, "never_seen": -0.25}
HYPOTHESES = (
    # --- evidence
    dict(id="C1", label="All five feeds vs a single feed", group="Evidence gate", kind="less", a=ALL5, b=K("fixed_switch_on_death", 1),
         text="Five feeds beat a single feed (one teammate's camera, replaced by the next teammate's when that player dies): the task is not "
              "solved by a single view."),
    # --- memory
    dict(id="C2a-1", label="Memory vs no memory, one frame per step", group="Memory", kind="less", a=RR1, b=K("round_robin_alive", 1, observer="frame"),
         text="With one frame per step in rotation, the observer with memory beats the same network without any memory."),
    dict(id="C2a-2", label="Memory vs no memory, all five feeds", group="Memory", kind="less", a=ALL5, b=K("all_five", 5, observer="frame"),
         text="With all five feeds, the observer with memory beats the same network without any memory."),
    dict(id="C2b-1", label="Full memory vs recurrent state only, one frame per step", group="Memory", kind="less", a=RR1, b=K("round_robin_alive", 1, observer="gru"),
         text="One frame per step: the evidence memory, started as a persistence rule, adds to a plain recurrent state."),
    dict(id="C2b-2", label="Full memory vs recurrent state only, all five feeds", group="Memory", kind="less", a=ALL5, b=K("all_five", 5, observer="gru"),
         text="All five feeds: the evidence memory, started as a persistence rule, adds to a plain recurrent state."),
    dict(id="C2b-3", label="Evidence memory without its hand-written start vs recurrent state only, one frame per step", group="Memory", kind="less",
         a=K("round_robin_alive", 1, observer="evgru_noinit"), b=K("round_robin_alive", 1, observer="gru"),
         text="One frame per step: the evidence memory still adds to a plain recurrent state when it is learned from a random "
              "initialisation instead of being started as a persistence rule."),
    dict(id="C2b-4", label="Evidence memory without its hand-written start vs recurrent state only, all five feeds", group="Memory", kind="less",
         a=K("all_five", 5, observer="evgru_noinit"), b=K("all_five", 5, observer="gru"),
         text="All five feeds: the evidence memory still adds to a plain recurrent state when it is learned from a random initialisation."),
    dict(id="C2d-1", label="Full memory vs evidence memory only, one frame per step", group="Memory", kind="within", bound=0.01,
         a=RR1, b=K("round_robin_alive", 1, observer="evframe"),
         text="One frame per step: adding a recurrent state to the evidence memory changes the score by less than 1 % in either direction."),
    dict(id="C2d-2", label="Full memory vs evidence memory only, all five feeds", group="Memory", kind="within", bound=0.01,
         a=ALL5, b=K("all_five", 5, observer="evframe"),
         text="All five feeds: adding a recurrent state to the evidence memory changes the score by less than 1 % in either direction."),
    dict(id="C2c-1", label="Learned observer vs persistence rule, one frame per step", group="Memory", kind="less", a=RR1, b=("persistence", "round_robin_alive", 1, 1),
         text="One frame per step: the learned observer beats the tuned persistence rule. (The rule reads the sightings in a frame's token; "
              "the observer reads the whole token.)"),
    dict(id="C2c-2", label="Learned observer vs persistence rule, all five feeds", group="Memory", kind="less", a=ALL5, b=("persistence", "all_five", 5, 1),
         text="All five feeds: the learned observer beats the tuned persistence rule."),
    dict(id="C2c-3", label="Learned observer vs transition filter, one frame per step", group="Memory", kind="less", a=RR1, b=("filter", "round_robin_alive", 1, 1),
         text="One frame per step: the learned observer beats the tuned transition filter."),
    dict(id="C2c-4", label="Learned observer vs transition filter, all five feeds", group="Memory", kind="less", a=ALL5, b=("filter", "all_five", 5, 1),
         text="All five feeds: the learned observer beats the tuned transition filter."),
    # --- frames needed for equal accuracy
    dict(id="C3-1", label="Frames per second to match the persistence rule fed all five feeds", group="Frame efficiency", kind="matched", target=("persistence", "all_five", 5, 1), bound=4.0,
         text="The learned observer matches the persistence rule fed all five feeds (20 frames/s) with at most 4 frames/s: five times fewer. "
              "The comparison is between two systems, not two memories: the rule uses sightings only."),
    dict(id="C3-2", label="Frames per second to match the memoryless observer fed all five feeds", group="Frame efficiency", kind="matched", target=K("all_five", 5, observer="frame"), bound=4.0,
         text="The observer with memory matches the memoryless observer fed all five feeds (20 frames/s) with at most 4 frames/s."),
    # --- how much could a selector add
    dict(id="C4-1", label="All five feeds vs rotation, one frame per step", group="Selection headroom", kind="above", a=ALL5, b=RR1, bound=-TARGET,
         text="With the same observer, complete information (all five feeds) improves on a one-frame rotation by less than the 5 % target."),
    dict(id="C4-1b", label="All five feeds vs rotation, each with an observer fine-tuned for it", group="Selection headroom", kind="above",
         a=K("all_five", 5, observer="evgru_all5_ft"), b=K("round_robin_alive", 1, observer="evgru_rr1_ft"), bound=-TARGET,
         text="With one copy of the observer fine-tuned for all five feeds and another fine-tuned for the one-frame rotation, complete "
              "information still improves on the rotation by less than the 5 % target: the small headroom is not produced by asking one "
              "general observer to serve both settings."),
    dict(id="C4-2", label="Visibility oracle vs rotation", group="Selection headroom", kind="above", a=K("visibility_oracle", 1), b=RR1, bound=-TARGET,
         text="A hindsight oracle that always buys a frame showing an opponent improves on the rotation by less than the 5 % target."),
    dict(id="C4-3", label="Clairvoyant one-frame query vs all five feeds", group="Selection headroom", kind="less", a=K("clairvoyant_1step", 1), b=ALL5,
         text="The one-step clairvoyant query, which buys one frame per step, scores better than all five feeds: it picks frames by the realised "
              "outcome, so it is not a bound on what a deployable selector can deliver."),
    # --- learned selection. Directions were set from the development map: there the gain selector equals the rotation
    #     (-0.01 %, interval -0.27 to +0.26 %), the two adapted selectors and random coverage are worse than the rotation.
    dict(id="C5-1", label="Gain selector vs rotation", group="Learned selection", kind="within", bound=0.01, a=K("gain_h8", 1), b=RR1,
         text="With the observer held fixed, the gain selector, which chooses one camera per step from the observer's memory, scores "
              "within 1 % of the fixed rotation in either direction."),
    dict(id="C5-2", label="Gain selector vs adapted MVSelect", group="Learned selection", kind="less", a=K("gain_h8", 1), b=K("mvselect_stale", 1),
         text="The gain selector beats the adapted MVSelect selector (Q-learning view selection, conditioned on the previous step's frames)."),
    dict(id="C5-3", label="Gain selector vs adapted camera scheduler", group="Learned selection", kind="less", a=K("gain_h8", 1), b=K("sharma_reacquire", 1),
         text="The gain selector beats the adapted camera scheduler of Sharma et al. (Q-learning on last-sighting bookkeeping with a "
              "re-acquisition reward)."),
    dict(id="C5-4", label="Random coverage vs rotation", group="Learned selection", kind="greater", a=K("random_alive", 1), b=RR1,
         text="Asking a random living camera at every step is worse than asking the living cameras in turn."),
    # --- where the skill comes from
    dict(id="C6-1", label="Rotation vs prior: opponents never seen against opponents seen within 2 s", group="Source of the skill", kind="strata_less", a=RR1, b=PRIOR,
         weights={"never_seen": 1.0, "visible_now": -1.0, "hidden_0_2s": -1.0},
         text="The rotation improves on the prior more on opponents no teammate has seen in the round than on opponents in view now or within "
              "the last two seconds."),
    dict(id="C6-2", label="All five vs rotation: opponents seen within 2 s against all other opponents", group="Source of the skill", kind="strata_less", a=ALL5, b=RR1,
         weights={"visible_now": 1.0, "hidden_0_2s": 1.0, "hidden_2_8s": -1.0, "hidden_8s_plus": -1.0, "never_seen": -1.0},
         text="What the four extra feeds add over the rotation is larger on opponents in view now or within the last two seconds than on all "
              "other opponents together."),
    # --- retained evidence
    dict(id="C7-2", label="Sightings withheld vs matched frames withheld, all five feeds", group="Retained evidence", kind="greater", a=K("all_five+remove_sightings", 5), b=K("all_five+remove_matched", 5),
         text="All five feeds: withholding the purchased frames that show an opponent hurts more than withholding equally many time-matched "
              "frames that show no opponent."),
    dict(id="C7-3", label="Sightings withheld vs matched frames withheld, one frame per step", group="Retained evidence", kind="greater", a=K("round_robin_alive+remove_sightings", 1), b=K("round_robin_alive+remove_matched", 1),
         text="One frame per step: withholding sightings hurts more than withholding matched frames without a sighting."),
    dict(id="C7-5a", label="Old frames in a shuffled order, all five feeds", group="Retained evidence", kind="greater", a=K("all_five+shuffle_early", 5), b=K("all_five+intact_late", 5),
         text="All five feeds: when the frames of the first half of a round reach the observer in a shuffled order and the second half is "
              "delivered as recorded, the score on the second half gets worse. The observer uses when things were seen, not only what was seen. "
              "(An observer without memory is unaffected by construction.)"),
    dict(id="C7-5b", label="Old frames in a shuffled order, one frame per step", group="Retained evidence", kind="greater", a=K("round_robin_alive+shuffle_early", 1), b=K("round_robin_alive+intact_late", 1),
         text="One frame per step: the same manipulation makes the score on the second half of a round worse."),
    dict(id="C7-6", label="Damage on opponents out of view, sightings withheld, all five feeds", group="Retained evidence", kind="strata_greater",
         a=K("all_five+remove_sightings", 5), b=K("all_five+intact", 5), weights=SEEN_EARLIER,
         text="All five feeds: of the damage that withholding sightings does on cells holding an opponent, more than a quarter falls on opponents "
              "that are out of every teammate's view at that moment but were seen earlier, i.e. on what the memory had retained."),
    dict(id="C7-7", label="Damage on opponents out of view, sightings withheld, one frame per step", group="Retained evidence", kind="strata_greater",
         a=K("round_robin_alive+remove_sightings", 1), b=K("round_robin_alive+intact", 1), weights=SEEN_EARLIER,
         text="One frame per step: of the damage that withholding sightings does on cells holding an opponent, more than a quarter falls on "
              "opponents that are out of every teammate's view at that moment but were seen earlier."),
    # --- manipulation checks: outcomes that follow from how a condition is built; they show the manipulation took effect and are
    #     not counted as findings
    dict(id="M1", label="Sightings withheld vs intact, all five feeds", group="Manipulation checks", kind="greater", a=K("all_five+remove_sightings", 5), b=K("all_five+intact", 5),
         text="All five feeds: withholding the purchased frames that show an opponent hurts."),
    dict(id="M2", label="Memory cleared every 2 s vs intact, all five feeds", group="Manipulation checks", kind="greater", a=K("all_five+reset_8", 5), b=K("all_five+intact", 5),
         text="All five feeds: clearing the memory every two seconds hurts."),
    dict(id="M3", label="All frames in a shuffled order vs intact, all five feeds", group="Manipulation checks", kind="greater", a=K("all_five+shuffle_order", 5), b=K("all_five+intact", 5),
         text="All five feeds: delivering every frame of a round at another frame's time hurts. The frame of the current step is replaced too, "
              "so this says nothing about memory."),
)
FINDING_GROUPS = tuple(dict.fromkeys(h["group"] for h in HYPOTHESES if h["group"] != "Manipulation checks"))

# The plan's own continuation target, kept as written: the proposed selector against the strongest adapted learned
# selector (chosen on VALIDATION), at least TARGET better on Brier without a worse log loss. Given the headroom
# hypothesis C4-1 it cannot be met by any selector on this observer; it is reported, not counted as a finding.
CONTINUATION = dict(id="T", group="Continuation target of the plan", ours=K("gain_h8", 1), candidates=tuple(K(name, 1) for name in LEARNED_BASELINES),
                    also_against=RR1, text="Gain selector at least 5 % better (Brier) than the strongest adapted learned selector and than the rotation, log loss not worse.")

# Positive control of the selection machinery (not a statement about the game). On the control track one feed at a
# time reports every living opponent and the reporting feed changes every few seconds, so which camera is asked
# matters a great deal. If the gain selector could not find that, its results on the real task would say nothing
# about selection. It is run after the freeze, on the test split of each control map, with its own observer.
CONTROL = dict(id="P1", track="ctrl_beacon", maps=(DEVELOPMENT_MAP, VISUAL_CONFIRMATORY_MAP), kind="recovered", x=K("gain_h8", 1), lo=RR1, hi=ALL5, bound=0.5,
               command="scripts/run_track.py --map {map} --track ctrl_beacon --seeds 0 --patience 1500 --stages classical observers policies selectors validation "
                       "--ablations --budgets 1 --selectors gain_h8 gain_h8_mlp mvselect_stale sharma_reacquire",
               text="On the control task the gain selector recovers more than half of the gap between the rotation and all five feeds "
                    "(the interval of the recovered share lies above 0.5 on each control map).")


def verdict(h: dict, ci: tuple, per_map: list, n_maps: int = len(CONFIRMATORY_MAPS), min_maps: int = MIN_MAPS) -> dict:
    """The decision rule. ``ci``: pooled 95 % interval of the hypothesis' statistic; ``per_map``: its point estimate on every map.

    A verdict is issued only when all ``n_maps`` maps are present; before that the status is PENDING. ``min_maps`` is the
    number of maps that must agree in direction (the protocol's ``MIN_MAPS`` of seven; an addendum on one map uses 1).
    """
    lo, hi = ci
    kind, bound = h["kind"], h.get("bound", 0.0)
    if kind in ("less", "strata_less"):
        agree = sum(v is not None and v < bound for v in per_map)
        holds, excluded = hi is not None and hi < bound, lo is not None and lo > bound
    elif kind == "matched":
        agree = sum(v is not None and v <= bound for v in per_map)
        holds, excluded = hi is not None and hi <= bound, lo is None or lo > bound
    elif kind == "within":
        agree = sum(v is not None and abs(v) < bound for v in per_map)
        holds = lo is not None and hi is not None and lo > -bound and hi < bound
        excluded = (lo is not None and lo > bound) or (hi is not None and hi < -bound)
    else:                                        # greater, above, recovered, strata_greater: the statistic exceeds the bound
        agree = sum(v is not None and v > bound for v in per_map)
        holds, excluded = lo is not None and lo > bound, hi is not None and hi < bound
    if len(per_map) < n_maps:
        status = "PENDING"
    elif holds and agree >= min_maps:
        status = "CONFIRMED"
    elif excluded:
        status = "REFUTED"
    else:
        status = "INCONCLUSIVE"
    return {"verdict": status, "maps_agreeing": int(agree), "maps": len(per_map), "interval_satisfies_rule": bool(holds), "interval_excludes_direction": bool(excluded)}


def describe(h: dict) -> str:
    if h["kind"] in ("less", "greater", "above", "within", "strata_less", "strata_greater"):
        return f"{'/'.join(map(str, h['a']))}  vs  {'/'.join(map(str, h['b']))}"
    if h["kind"] == "recovered":
        return f"{'/'.join(map(str, h['x']))} between {'/'.join(map(str, h['lo']))} and {'/'.join(map(str, h['hi']))}"
    return f"rate family vs {'/'.join(map(str, h['target']))}"
