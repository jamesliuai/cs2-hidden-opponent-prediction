"""The statistics behind every reported interval and verdict, checked on synthetic per-episode sums with known answers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cs2ab import protocol as P
from cs2ab.evaluation import analysis as A
from cs2ab.evaluation.metrics import ScoreSums, aggregate

MATCHES, ROUNDS = 6, 5


def layout(matches: int = MATCHES, rounds: int = ROUNDS):
    """Two episodes (sides) per round, ``rounds`` rounds per match."""
    match_of = np.repeat(np.arange(matches), rounds * 2)
    round_of = np.tile(np.repeat(np.arange(rounds), 2), matches)
    return match_of, round_of


def make_sums(rng, n: int, level: float, noise: float = 0.01, base=None) -> ScoreSums:
    """Per-episode sums with a Brier score near ``level``; strata partition the cells and the loss exactly."""
    cells = np.full(n, 6400.0)
    brier = (level + noise * rng.standard_normal(n) + (0.0 if base is None else base)) * cells
    weights = np.array([0.02, 0.03, 0.05, 0.10, 0.20, 0.60])                       # share of the loss carried by each stratum
    cell_share = np.array([0.001, 0.002, 0.003, 0.009, 0.037, 0.948])
    extra = {}
    for name, w, c in zip(A.PARTITION, weights, cell_share):
        extra[f"{name}_brier"], extra[f"{name}_cells"], extra[f"{name}_logloss"] = brier * w, cells * c, brier * w * 3.0
    return ScoreSums(episodes=np.arange(n), cells_now=cells, cells_fut=cells, brier_now=brier, logloss_now=brier * 3.0, brier_fut=brier * 1.02,
                     logloss_fut=brier * 3.1, extra=extra)


def test_bootstrap_point_is_the_plain_total_and_rounds_stay_together():
    match_of, round_of = layout()
    rng = np.random.default_rng(0)
    q = rng.random(len(match_of))
    side = np.tile([1.0, -1.0], len(match_of) // 2)                                  # the two sides of a round cancel exactly
    boot = A.bootstrap_sums(match_of, round_of, {"q": q, "side": side}, n_boot=300, seed=1)
    assert boot["q"][0] == pytest.approx(q.sum())
    assert np.allclose(boot["side"], 0.0)                                            # so no replicate ever splits a round


def test_one_seed_given_as_a_matrix_equals_the_plain_bootstrap():
    match_of, round_of = layout()
    q = np.random.default_rng(1).random(len(match_of))
    plain = A.bootstrap_sums(match_of, round_of, {"q": q}, n_boot=200, seed=4)["q"]
    matrix = A.bootstrap_sums(match_of, round_of, {"q": q[None, :]}, n_boot=200, seed=4)["q"]
    assert np.array_equal(plain, matrix)


def test_seed_level_resampling_adds_the_spread_between_trained_models():
    match_of, round_of = layout()
    n = len(match_of)
    rng = np.random.default_rng(2)
    base = rng.random(n)
    same = np.stack([base, base, base])
    different = np.stack([base - 0.5, base, base + 0.5])                             # three "models" with different levels, same mean
    a = A.bootstrap_sums(match_of, round_of, {"q": same}, n_boot=600, seed=3)["q"]
    b = A.bootstrap_sums(match_of, round_of, {"q": different}, n_boot=600, seed=3)["q"]
    assert a[0] == pytest.approx(b[0])                                               # the point is the mean over seeds
    assert b[1:].std() > 1.5 * a[1:].std()                                           # the interval now contains the model-to-model spread
    with pytest.raises(ValueError):
        A.bootstrap_sums(match_of, round_of, {"q": same, "r": same[:2]}, n_boot=10)


def test_paired_difference_sign_pairing_and_seed_lists():
    match_of, round_of = layout()
    n = len(match_of)
    rng = np.random.default_rng(3)
    shared = 0.02 * rng.standard_normal(n)                                           # episode difficulty shared by both arms
    b = make_sums(rng, n, 0.040, noise=0.0005, base=shared)
    a = make_sums(rng, n, 0.038, noise=0.0005, base=shared)
    same = A.paired_difference(match_of, round_of, a, a)
    assert same["point"] == 0.0 and same["ci95"] == [0.0, 0.0]
    out = A.paired_difference(match_of, round_of, a, b, n_boot=500)
    assert out["point"] == pytest.approx(aggregate(a)["brier_now"] - aggregate(b)["brier_now"])
    assert out["relative"] == pytest.approx(out["point"] / aggregate(b)["brier_now"])
    assert out["ci95"][1] < 0 and out["matches_favouring_a"] == MATCHES and len(out["per_match"]) == MATCHES
    assert out["per_match_t"]["n"] == MATCHES and out["per_match_t"]["ci95"][1] < 0
    # pairing: the interval of the difference is far tighter than the unpaired spread of either arm
    spread = A.bootstrap_sums(match_of, round_of, {"n": a.brier_now, "d": a.cells_now}, n_boot=500)
    assert (out["ci95"][1] - out["ci95"][0]) < 0.5 * 3.92 * (spread["n"][1:] / spread["d"][1:]).std()
    seeds = A.paired_difference(match_of, round_of, [a, a], [b, b], n_boot=200)
    assert seeds["seed_level_resampled"] and seeds["point"] == pytest.approx(out["point"])
    other = make_sums(rng, n, 0.040)
    other.episodes = other.episodes[::-1].copy()
    with pytest.raises(ValueError):
        A.paired_difference(match_of, round_of, a, other)


def test_decomposition_shares_add_up_and_combos_are_weighted_sums():
    match_of, round_of = layout()
    rng = np.random.default_rng(4)
    a, b = make_sums(rng, len(match_of), 0.036), make_sums(rng, len(match_of), 0.040)
    out = A.decompose(match_of, round_of, a, b, n_boot=200, combos={"seen_now_or_recently": {"visible_now": 1.0, "hidden_0_2s": 1.0},
                                                                    "contrast": {"never_seen": 1.0, "visible_now": -1.0}})
    shares = {name: block["share"]["point"] for name, block in out["strata"].items()}
    assert sum(shares.values()) == pytest.approx(1.0)
    assert abs(out["unassigned"]) < 1e-12
    assert sum(block["cell_share"] for block in out["strata"].values()) == pytest.approx(1.0)
    assert out["combos"]["seen_now_or_recently"]["point"] == pytest.approx(shares["visible_now"] + shares["hidden_0_2s"])
    assert out["combos"]["contrast"]["point"] == pytest.approx(shares["never_seen"] - shares["visible_now"])
    assert out["total"]["point"] == pytest.approx(aggregate(a)["brier_now"] - aggregate(b)["brier_now"])


def test_strata_contrasts_compare_contributions_without_dividing_by_a_difference():
    match_of, round_of = layout()
    rng = np.random.default_rng(4)
    a, b = make_sums(rng, len(match_of), 0.036), make_sums(rng, len(match_of), 0.040)
    weights = {"never_seen": 1.0, "visible_now": -1.0, "hidden_0_2s": -1.0}
    out = A.decompose(match_of, round_of, a, b, n_boot=200, contrasts={"x": weights})
    parts = {name: block["contribution"]["point"] for name, block in out["strata"].items()}
    assert out["contrasts"]["x"]["point"] == pytest.approx(sum(w * parts[s] for s, w in weights.items()) / aggregate(b)["brier_now"])
    occupied = sum(parts[s] for s in P.OCCUPIED)
    assert out["occupied_total"]["point"] == pytest.approx(occupied)
    assert sum(out["strata"][s]["share_of_occupied"] for s in P.OCCUPIED) == pytest.approx(1.0)
    assert "share_of_occupied" not in out["strata"]["empty"]
    # The contrast stays finite and keeps its sign where a share blows up: the same two systems, so the difference in the denominator is zero.
    same = A.decompose(match_of, round_of, a, a, n_boot=50, contrasts={"x": weights})
    assert same["contrasts"]["x"]["point"] == 0.0 and same["contrasts"]["x"]["ci95"] == [0.0, 0.0]
    assert same["strata"]["never_seen"]["share_of_occupied"] is None


def test_quarter_of_the_damage_is_a_linear_statement():
    """``SEEN_EARLIER`` encodes 'more than a quarter of the damage on occupied cells falls on opponents seen earlier' without a ratio."""
    hidden = ("hidden_0_2s", "hidden_2_8s", "hidden_8s_plus")
    assert set(P.SEEN_EARLIER) == set(P.OCCUPIED)
    rng = np.random.default_rng(0)
    for _ in range(200):
        parts = dict(zip(P.OCCUPIED, rng.uniform(0.0, 1.0, len(P.OCCUPIED))))               # damage: every contribution positive
        share = sum(parts[s] for s in hidden) / sum(parts.values())
        assert (sum(w * parts[s] for s, w in P.SEEN_EARLIER.items()) > 0) == (share > 0.25)


def test_matched_cost_interpolates_censors_and_reports_never_reached():
    match_of, round_of = layout()
    n = len(match_of)
    cells = np.full(n, 100.0)

    def flat(level: float) -> ScoreSums:
        return ScoreSums(episodes=np.arange(n), cells_now=cells, cells_fut=cells, brier_now=np.full(n, level * 100.0), logloss_now=np.full(n, level * 300.0),
                         brier_fut=np.full(n, level * 100.0), logloss_fut=np.full(n, level * 300.0), extra={})

    frontier = [(4.0, flat(0.040)), (1.0, flat(0.044)), (16.0, flat(0.036)), (2.0, flat(0.045))]      # any order; cost 2 is worse than cost 1
    out = A.matched_cost(match_of, round_of, flat(0.042), frontier, n_boot=50)
    # the family's score at cost 2 is the best available at or below it (0.044, from cost 1), so the target 0.042 is met
    # halfway between cost 2 and cost 4 in log cost: the conservative reading of a non-monotone frontier
    expected = float(np.exp(np.log(2.0) + 0.5 * (np.log(4.0) - np.log(2.0))))
    assert out["matched_cost"] == pytest.approx(expected)
    assert out["ci95"] == [pytest.approx(expected), pytest.approx(expected)] and not out["never_reached"] and not out["censored_at_lowest_cost"]
    low = A.matched_cost(match_of, round_of, flat(0.050), frontier, n_boot=50)
    assert low["censored_at_lowest_cost"] and low["matched_cost"] == 1.0 and low["replicates_censored_low"] == 1.0
    never = A.matched_cost(match_of, round_of, flat(0.030), frontier, n_boot=50)
    assert never["never_reached"] and never["matched_cost"] is None and never["ci95"][1] is None and never["replicates_never_reached"] == 1.0


def fake_results(name: str, rng, level_a: float, level_b: float, matches: int, first_match: int = 0) -> A.Results:
    """A Results object over synthetic runs (no registry): keys ``a`` and ``b`` of one observer."""
    match_of, round_of = layout(matches)
    n = len(match_of)
    shared = 0.01 * rng.standard_normal(n)
    res = A.Results.__new__(A.Results)
    res.experiment, res.map_name = f"synthetic/{name}", name

    class Table:
        ep_match = match_of + first_match
        ep_round_idx = round_of

    res.table = Table()
    res.runs = []
    for policy, level in (("a", level_a), ("b", level_b)):
        sums = make_sums(rng, n, level, noise=0.002, base=shared)
        res.runs.append(A.Run(res.experiment, f"s0__obs__{policy}__k1e1", "0", "obs", policy, 1, 1, sums, sums, {"cost_paid_per_step": 1.0, "cost_valid_per_step": 0.9, "code": "x"}))
    res.groups = {run.key: [run] for run in res.runs}
    return res


def test_pooled_comparison_keeps_every_match_of_every_map_as_its_own_cluster():
    rng = np.random.default_rng(5)
    a, b = ("obs", "a", 1, 1), ("obs", "b", 1, 1)
    maps = {"m1": fake_results("m1", rng, 0.038, 0.040, 5), "m2": fake_results("m2", rng, 0.039, 0.040, 4), "m3": fake_results("m3", rng, 0.041, 0.040, 6)}
    pooled = A.Pooled(maps)
    out = pooled.compare(a, b, n_boot=300)
    assert out["n_matches"] == 15                                                     # the same match ids on different maps do not merge
    assert out["maps"] == ["m1", "m2", "m3"] and out["maps_negative"] == 2 and out["maps_positive"] == 1
    assert out["sign_test_p_one_sided"] == pytest.approx(0.5)                          # P(at least 2 of 3 on one given side)
    num_a = sum(r.sums(*a).brier_now.sum() for r in maps.values()) / sum(r.sums(*a).cells_now.sum() for r in maps.values())
    num_b = sum(r.sums(*b).brier_now.sum() for r in maps.values()) / sum(r.sums(*b).cells_now.sum() for r in maps.values())
    assert out["point"] == pytest.approx(num_a - num_b)
    for name, res in maps.items():
        assert out["per_map"][name]["relative"] == pytest.approx(res.compare(a, b, n_boot=50)["relative"])
    assert pooled.compare(a, ("obs", "missing", 1, 1)) is None
    # a per-map choice of the reference is pooled through a function of the map name
    picked = pooled.compare(a, lambda m: b, n_boot=100)
    assert picked["point"] == pytest.approx(out["point"])
    row = pooled.row(a)
    assert row["brier_now"] == pytest.approx(num_a) and row["paid_per_step"] == 1.0
    dec = pooled.decompose(a, b, n_boot=100, combos={"x": {"never_seen": 1.0}})
    assert set(dec["per_map"]) == set(maps) and dec["combos"]["x"]["point"] == pytest.approx(dec["strata"]["never_seen"]["share"]["point"])


def test_verdict_rule():
    seven = [-0.02] * 7
    less = {"kind": "less"}
    assert P.verdict(less, (-0.03, -0.01), seven)["verdict"] == "CONFIRMED"
    assert P.verdict(less, (-0.03, -0.01), [-0.02] * 5 + [0.01, 0.02])["verdict"] == "INCONCLUSIVE"      # only five maps agree
    assert P.verdict(less, (-0.03, 0.001), seven)["verdict"] == "INCONCLUSIVE"                            # interval touches zero
    assert P.verdict(less, (0.01, 0.03), [0.02] * 7)["verdict"] == "REFUTED"
    assert P.verdict(less, (-0.03, -0.01), seven[:5])["verdict"] == "PENDING"                             # not all maps present
    greater = {"kind": "greater"}
    assert P.verdict(greater, (0.004, 0.02), [0.01] * 6 + [-0.001])["verdict"] == "CONFIRMED"
    assert P.verdict(greater, (-0.02, -0.004), [-0.01] * 7)["verdict"] == "REFUTED"
    above = {"kind": "above", "bound": -0.05}
    assert P.verdict(above, (-0.02, -0.01), seven)["verdict"] == "CONFIRMED"                              # a gain, but short of the target
    assert P.verdict(above, (-0.08, -0.06), [-0.07] * 7)["verdict"] == "REFUTED"                          # the target is reached
    assert P.verdict(above, (-0.06, -0.04), [-0.045] * 7)["verdict"] == "INCONCLUSIVE"
    matched = {"kind": "matched", "bound": 4.0}
    assert P.verdict(matched, (0.3, 1.6), [0.7] * 7)["verdict"] == "CONFIRMED"
    assert P.verdict(matched, (0.3, None), [0.7] * 6 + [None])["verdict"] == "INCONCLUSIVE"               # some replicates never reach the target
    assert P.verdict(matched, (5.0, 9.0), [6.0] * 7)["verdict"] == "REFUTED"
    within = {"kind": "within", "bound": 0.01}
    assert P.verdict(within, (-0.006, 0.002), [0.003, -0.004, 0.001, -0.008, 0.002, -0.001, 0.02])["verdict"] == "CONFIRMED"   # six maps inside the margin
    assert P.verdict(within, (-0.012, 0.002), [0.001] * 7)["verdict"] == "INCONCLUSIVE"                  # interval leaves the margin
    assert P.verdict(within, (0.015, 0.03), [0.02] * 7)["verdict"] == "REFUTED" and P.verdict(within, (-0.04, -0.02), [-0.03] * 7)["verdict"] == "REFUTED"
    one = P.verdict({"kind": "less"}, (-0.05, -0.01), [-0.03], n_maps=1, min_maps=1)                        # an addendum on a single map
    assert one["verdict"] == "CONFIRMED" and P.verdict({"kind": "less"}, (-0.05, -0.01), [-0.03], n_maps=1)["verdict"] == "INCONCLUSIVE"
    near = {"kind": "less", "bound": 0.10}                                                                 # "a is at most 10 % worse than b"
    assert P.verdict(near, (0.02, 0.08), [0.05], 1, 1)["verdict"] == "CONFIRMED" and P.verdict(near, (0.12, 0.2), [0.15], 1, 1)["verdict"] == "REFUTED"
    assert P.verdict(near, (0.05, 0.12), [0.08], 1, 1)["verdict"] == "INCONCLUSIVE"
    recovered = {"kind": "recovered", "bound": 0.5}
    assert P.verdict(recovered, (0.6, 0.8), [0.7], 1, 1)["verdict"] == "CONFIRMED" and P.verdict(recovered, (0.1, 0.4), [0.3], 1, 1)["verdict"] == "REFUTED"
    for kind, other in (("strata_less", "less"), ("strata_greater", "greater")):                          # same rule as the plain comparisons
        for ci, values in (((-0.03, -0.01), seven), ((0.01, 0.03), [0.02] * 7), ((-0.01, 0.01), [0.001] * 7)):
            assert P.verdict({"kind": kind}, ci, values)["verdict"] == P.verdict({"kind": other}, ci, values)["verdict"]


def test_protocol_is_well_formed():
    ids = [h["id"] for h in P.HYPOTHESES]
    assert len(ids) == len(set(ids))
    assert P.DEVELOPMENT_MAP not in P.CONFIRMATORY_MAPS and P.VISUAL_CONFIRMATORY_MAP in P.CONFIRMATORY_MAPS
    assert set(P.OCCUPIED) == set(A.PARTITION) - {"empty"}
    for h in P.HYPOTHESES:
        assert h["kind"] in ("less", "greater", "above", "within", "matched", "strata_less", "strata_greater") and h["text"] and h["label"] and P.describe(h)
        if h["kind"].startswith("strata"):
            assert set(h["weights"]) <= set(P.OCCUPIED)                 # empty cells belong to no opponent and enter no contrast
            assert any(w > 0 for w in h["weights"].values()) and any(w < 0 for w in h["weights"].values())
        assert h["id"][0] in ("C", "M") and (h["group"] == "Manipulation checks") == h["id"].startswith("M")
        for name in ("a", "b", "x", "lo", "hi", "target"):
            if name in h:
                assert len(h[name]) == 4 and isinstance(h[name][2], int) and isinstance(h[name][3], int)
        # no hypothesis compares against a reference that keeps paying for a camera it knows to be dead
        for name in ("a", "b"):
            if name in h:
                assert h[name][1] not in ("fixed_camera", "round_robin", "random")
    assert "Manipulation checks" not in P.FINDING_GROUPS and len(P.FINDING_GROUPS) >= 6
    control = P.CONTROL
    assert control["kind"] == "recovered" and control["bound"] == 0.5 and P.DEVELOPMENT_MAP in control["maps"] and "{map}" in control["command"]
    assert all(len(control[name]) == 4 for name in ("x", "lo", "hi"))
    json.dumps([{k: (list(v) if isinstance(v, tuple) else v) for k, v in h.items()} for h in P.HYPOTHESES])


def test_references_are_chosen_from_validation_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "RUNS", tmp_path)
    folder = tmp_path / "exp" / "map" / "validation"
    folder.mkdir(parents=True)
    for seed, shift in ((0, 0.0), (1, 0.002)):
        scores = {f"{policy}__k{budget}": {"policy": policy, "budget": budget, "brier_now": value + shift, "logloss_now": 0.1, "brier_fut": 0.1, "logloss_fut": 0.1}
                  for policy, budget, value in (("mvselect_stale", 1, 0.042), ("sharma_reacquire", 1, 0.041), ("round_robin_alive", 1, 0.040), ("mvselect_stale", 2, 0.039))}
        (folder / f"s{seed}__evgru.json").write_text(json.dumps(scores))
    val = A.validation_scores("exp/map")
    assert val[("sharma_reacquire", 1)] == pytest.approx(0.042) and val[("mvselect_stale", 2)] == pytest.approx(0.040)
    assert min((k for k in val if k[1] == 1 and k[0] != "round_robin_alive"), key=val.get) == ("sharma_reacquire", 1)
    assert A.validation_scores("exp/other") == {}


def test_every_hypothesis_can_be_computed_from_the_run_a_confirmatory_map_gets():
    """A hypothesis that names a configuration the confirmatory command never produces could only come out PENDING."""
    import importlib.util
    import shlex
    from pathlib import Path

    from cs2ab import experiments as X

    spec = importlib.util.spec_from_file_location("run_track_under_test", Path(__file__).resolve().parents[1] / "scripts" / "run_track.py")
    run_track = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_track)

    def options(command: str) -> dict:
        words, out, flag = shlex.split(command), {}, None
        for word in words[1:]:
            if word.startswith("--"):
                flag = word[2:]
                out[flag] = []
            elif flag is not None:
                out[flag].append(word)
        return out

    assert len(P.CONFIRMATORY_COMMANDS) == 1
    opts = options(P.CONFIRMATORY_COMMANDS[0])
    stages, ablations, selectors = opts["stages"], opts["ablations"], opts["selectors"]
    assert opts["map"] == ["{map}"] and opts["seeds"] == ["0"] and opts["budgets"] == ["1"] and set(stages) <= set(run_track.STAGES)
    assert set(ablations) <= set(X.OBSERVERS) and set(selectors) <= set(X.SELECTORS)
    assert all(X.FINE_TUNE[name] == P.MAIN for name in ablations if name in X.FINE_TUNE)          # fine-tuned from an observer the run trains
    classical = {("no_observation", 0, 1), ("round_robin_alive", 1, 1), ("round_robin_alive", 2, 1), ("all_five", 5, 1)}
    panel = {(policy, 0 if policy == "no_observation" else budget, every) for policy, budget, every in run_track.PANEL}
    fixed = {"no_observation", "all_five", "fixed_camera", "fixed_switch_on_death", "random", "random_alive", "round_robin", "round_robin_alive",
             "last_frame_salience", "clairvoyant_1step", "visibility_oracle"}
    conditions = {"intact", "intact_late", "remove_sightings", "remove_matched", "remove_random", "shuffle_order", "shuffle_early", "reset_8", "reset_32"}

    def produced(key) -> bool:
        observer, policy, budget, every = key
        base, _, condition = policy.partition("+")
        if condition:
            traces = {("round_robin_alive", 1), ("all_five", 5), ("gain_h8", 1)} if observer == P.MAIN else {("round_robin_alive", 1), ("all_five", 5)}
            return "removal" in stages and condition in conditions and observer in (P.MAIN, "gru") and (base, budget) in traces and every == 1
        if observer in ("prior", "persistence", "filter"):
            return "classical" in stages and (base, budget, every) in classical and (observer == "prior") == (budget == 0)
        if observer == P.MAIN:
            if base == "round_robin_alive" and budget == 1:
                return "policies" in stages and every in (1, 2, 4, 8, 16, 32)
            return every == 1 and (("policies" in stages and base in fixed) or ("selectors" in stages and base in selectors and budget == 1))
        return "memory" in stages and observer in ablations and (base, budget, every) in panel

    for h in P.HYPOTHESES:
        for name in ("a", "b", "target"):
            if name in h:
                assert produced(tuple(h[name])), (h["id"], h[name])
    assert all(produced(key) for key in P.RATE_FAMILY)
    assert produced(P.CONTINUATION["ours"]) and all(produced(key) for key in P.CONTINUATION["candidates"])
    assert not produced(P.K("gain_h8", 2)) and not produced(P.K("all_five", 5, observer="window8"))     # the check can fail

    control = options(P.CONTROL["command"])
    assert control["track"] == [P.CONTROL["track"]] and control["map"] == ["{map}"] and control["ablations"] == []
    assert {"observers", "policies", "selectors", "classical", "validation"} <= set(control["stages"]) and set(control["selectors"]) <= set(X.SELECTORS)
    assert P.CONTROL["x"][1] in control["selectors"] and P.CONTROL["lo"][1] in fixed and P.CONTROL["hi"][1] in fixed
