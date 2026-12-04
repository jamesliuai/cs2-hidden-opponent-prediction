"""Tables and intervals rebuilt from the run registry (never from console output)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cs2ab.data_adapter.episodes import EpisodeTable
from cs2ab.evaluation.metrics import ScoreSums, aggregate, concat_sums
from cs2ab.evaluation.registry import list_results, load_result
from cs2ab.paths import RUNS

TAG = re.compile(r"^s(?P<seed>[^_]+)__(?P<observer>.+?)__(?P<policy>.+)__k(?P<budget>\d+)e(?P<every>\d+)$")
METRICS = ("brier_now", "logloss_now", "brier_fut", "logloss_fut")
STRATA = ("visible_now", "hidden_0_2s", "hidden_2_8s", "hidden_8s_plus", "never_seen", "occupied", "empty", "combat", "quiet")


@dataclass
class Run:
    experiment: str
    tag: str
    seed: str
    observer: str
    policy: str
    budget: int
    every: int
    sums: ScoreSums
    raw: ScoreSums
    meta: dict

    @property
    def key(self) -> tuple:
        return (self.observer, self.policy, self.budget, self.every)


def load_runs(experiment: str) -> list[Run]:
    runs = []
    for tag in list_results(experiment):
        match = TAG.match(tag)
        if not match:
            continue
        sums, raw, meta = load_result(experiment, tag)
        runs.append(Run(experiment, tag, match["seed"], match["observer"], match["policy"], int(match["budget"]), int(match["every"]), sums, raw, meta))
    return runs


def mean_sums(parts: list[ScoreSums]) -> ScoreSums:
    """Average per-episode sufficient statistics over seeds (identical episode manifests required)."""
    first = parts[0]
    for other in parts[1:]:
        if not np.array_equal(first.episodes, other.episodes):
            raise ValueError("seed runs cover different episodes")
    fields = ("cells_now", "cells_fut", "brier_now", "logloss_now", "brier_fut", "logloss_fut")
    merged = {name: np.mean([getattr(p, name) for p in parts], 0) for name in fields}
    extra = {name: np.mean([p.extra[name] for p in parts], 0) for name in first.extra}
    return ScoreSums(episodes=first.episodes, extra=extra, **merged)


def bootstrap_sums(match_of: np.ndarray, round_of: np.ndarray, quantities: dict, n_boot: int = 2000, seed: int = 0,
                   resample_rounds: bool = True) -> dict:
    """Hierarchical bootstrap of per-episode sums: resample matches, then rounds within each match.

    Both sides of a round (two episodes) always stay together. Returns ``{name: [n_boot + 1]}``; index 0 holds the
    unresampled total, so any statistic that is a function of sums can be evaluated on the point and on every replicate.

    A quantity may be ``[S, E]`` instead of ``[E]``: one row per training seed. The seeds are then resampled as an
    outer level (the same draw for every quantity, so seed-paired comparisons stay paired) and averaged, which puts
    the variation between trained models into the interval; one-dimensional quantities are shared by all seeds.
    """
    matches, m_inv = np.unique(match_of, return_inverse=True)
    key = m_inv.astype(np.int64) * (int(round_of.max()) + 1) + round_of.astype(np.int64)
    rounds, r_inv = np.unique(key, return_inverse=True)
    round_match = np.zeros(len(rounds), dtype=np.int64)
    round_match[r_inv] = m_inv
    arrays = [np.asarray(q, dtype=np.float64) for q in quantities.values()]
    n_seeds = max((a.shape[0] for a in arrays if a.ndim == 2), default=1)
    if any(a.ndim == 2 and a.shape[0] != n_seeds for a in arrays):
        raise ValueError("seed-level quantities must have the same number of seeds")
    totals = np.stack([np.stack([np.bincount(r_inv, weights=(a[s] if a.ndim == 2 else a), minlength=len(rounds)) for s in range(n_seeds)])
                       for a in arrays])                                                    # [Q, S, R]
    by_match = [np.flatnonzero(round_match == m) for m in range(len(matches))]
    rng = np.random.default_rng(seed)
    seed_rng = np.random.default_rng(seed + 7919)        # separate stream: single-seed results do not depend on this level
    mean_totals = totals.mean(1)                                                            # [Q, R]
    out = np.empty((n_boot + 1, totals.shape[0]))
    out[0] = mean_totals.sum(1)
    for i in range(1, n_boot + 1):
        picks = []
        for m in rng.integers(0, len(matches), len(matches)):
            rows = by_match[m]
            picks.append(rows[rng.integers(0, len(rows), len(rows))] if resample_rounds else rows)
        counts = np.bincount(np.concatenate(picks), minlength=len(rounds))
        if n_seeds > 1:
            weight = np.bincount(seed_rng.integers(0, n_seeds, n_seeds), minlength=n_seeds) / n_seeds
            out[i] = np.tensordot(weight, totals, axes=(0, 1)) @ counts
        else:
            out[i] = mean_totals @ counts
    return {name: out[:, j] for j, name in enumerate(quantities)}


def summarize(samples: np.ndarray) -> dict:
    """Point estimate (index 0) and percentile interval of the bootstrap replicates.

    Replicates in which the statistic is undefined (a ratio whose denominator vanishes) are left out. Where it is
    undefined in every replicate (two identical systems) the interval is reported as missing.
    """
    reps = samples[1:]
    reps = reps[np.isfinite(reps)]
    point = float(samples[0]) if np.isfinite(samples[0]) else None
    if reps.size == 0:
        return {"point": point, "ci95": [None, None], "boot_se": None, "p_boot_ge_0": None}
    return {"point": point, "ci95": [float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))],
            "boot_se": float(reps.std(ddof=1)) if reps.size > 1 else 0.0, "p_boot_ge_0": float((reps >= 0).mean())}


def _numerator(sums: ScoreSums, metric: str) -> tuple:
    """(numerator, denominator) per episode for a pooled metric (``brier_now``) or a stratum metric (``visible_now_brier``)."""
    if metric in METRICS:
        return getattr(sums, metric), getattr(sums, "cells_fut" if metric.endswith("fut") else "cells_now")
    stratum = metric.rsplit("_", 1)[0]
    return sums.extra[metric], sums.extra[f"{stratum}_cells"]


def _stack(sums, metric: str) -> tuple:
    """(numerator, denominator) of one ScoreSums ``[E]`` or of a list with one entry per training seed ``[S, E]``."""
    if isinstance(sums, (list, tuple)):
        parts = [_numerator(s, metric) for s in sums]
        return np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts])
    return _numerator(sums, metric)


def t_interval(values) -> dict:
    """Mean and two-sided 95 % Student interval of a handful of per-cluster values (a sensitivity check, not the primary interval)."""
    from scipy import stats

    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return {"mean": float(v.mean()) if len(v) else None, "ci95": [None, None], "n": int(len(v))}
    half = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return {"mean": float(v.mean()), "ci95": [float(v.mean() - half), float(v.mean() + half)], "n": int(len(v))}


def paired_difference(match_of, round_of, sums_a, sums_b, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0) -> dict:
    """metric(a) - metric(b) on identical resampled episodes (negative favours ``a``), absolute and relative to ``b``.

    ``sums_a`` / ``sums_b``: one ScoreSums, or a list with one ScoreSums per training seed (then the seeds are
    resampled too; with lists on both sides the seeds are paired by position).
    """
    first_a = sums_a[0] if isinstance(sums_a, (list, tuple)) else sums_a
    first_b = sums_b[0] if isinstance(sums_b, (list, tuple)) else sums_b
    if not np.array_equal(first_a.episodes, first_b.episodes):
        raise ValueError("paired comparison requires identical episode manifests")
    na, da = _stack(sums_a, metric)
    nb, db = _stack(sums_b, metric)
    boot = bootstrap_sums(match_of, round_of, {"na": na, "da": da, "nb": nb, "db": db}, n_boot, seed)
    a, b = boot["na"] / np.maximum(boot["da"], 1e-9), boot["nb"] / np.maximum(boot["db"], 1e-9)
    out = {"metric": metric, **summarize(a - b), "a": float(a[0]), "b": float(b[0]), "n_matches": int(len(np.unique(match_of))),
           "seed_level_resampled": bool(na.ndim == 2 or nb.ndim == 2)}
    rel = summarize((a - b) / b)
    out["relative"], out["relative_ci95"] = rel["point"], rel["ci95"]
    na, da, nb, db = (x.mean(0) if x.ndim == 2 else x for x in (na, da, nb, db))
    per_match, per_match_rel = [], []
    for m in np.unique(match_of):
        w = match_of == m
        va, vb = na[w].sum() / max(da[w].sum(), 1e-9), nb[w].sum() / max(db[w].sum(), 1e-9)
        per_match.append(float(va - vb))
        per_match_rel.append(float((va - vb) / vb) if vb else 0.0)
    out["per_match"] = per_match
    out["matches_favouring_a"] = int(sum(v < 0 for v in per_match))
    out["per_match_t"] = t_interval(per_match)
    out["per_match_relative_t"] = t_interval(per_match_rel)
    return out


def recovered_fraction(match_of, round_of, sums_x: ScoreSums, sums_lo: ScoreSums, sums_hi: ScoreSums, metric: str = "brier_now",
                       n_boot: int = 2000, seed: int = 0) -> dict:
    """Share of the gap between a weak reference ``lo`` and a strong reference ``hi`` that ``x`` closes: (lo - x) / (lo - hi)."""
    nx, d = _numerator(sums_x, metric)
    nl, _ = _numerator(sums_lo, metric)
    nh, _ = _numerator(sums_hi, metric)
    boot = bootstrap_sums(match_of, round_of, {"x": nx, "lo": nl, "hi": nh, "d": d}, n_boot, seed)
    gap = boot["lo"] - boot["hi"]
    safe = np.where(np.abs(gap) > 1e-12, gap, 1.0)
    frac = np.where(np.abs(gap) > 1e-12, (boot["lo"] - boot["x"]) / safe, np.nan)
    return summarize(frac)


PARTITION = ("visible_now", "hidden_0_2s", "hidden_2_8s", "hidden_8s_plus", "never_seen", "empty")


def decompose(match_of, round_of, sums_a: ScoreSums, sums_b: ScoreSums, n_boot: int = 2000, seed: int = 0, combos: dict | None = None,
              contrasts: dict | None = None) -> dict:
    """Split the pooled Brier difference ``a - b`` (current occupancy) into contributions of the fixed-reference strata.

    The strata partition the scored cells (five kinds of occupied cell plus empty cells), so the contributions add up
    to the pooled difference. ``share`` is a stratum's contribution divided by the pooled difference, and
    ``share_of_occupied`` its contribution divided by the difference on the cells that hold an opponent; both are
    descriptive, because they divide by a difference that can be small or change sign between bootstrap replicates.
    ``combos`` (``{name: {stratum: weight}}``) adds weighted sums of shares, bootstrapped as one statistic.
    ``contrasts`` (same form) adds weighted sums of the strata CONTRIBUTIONS divided by b's pooled score: the statistic
    decisions are taken on, because it contains no ratio of two differences.
    """
    if not np.array_equal(sums_a.episodes, sums_b.episodes):
        raise ValueError("paired comparison requires identical episode manifests")
    quantities = {"cells": sums_a.cells_now, "a": sums_a.brier_now, "b": sums_b.brier_now}
    for name in PARTITION:
        quantities[f"a_{name}"], quantities[f"b_{name}"] = sums_a.extra[f"{name}_brier"], sums_b.extra[f"{name}_brier"]
        quantities[f"n_{name}"] = sums_a.extra[f"{name}_cells"]
    boot = bootstrap_sums(match_of, round_of, quantities, n_boot, seed)
    total = (boot["a"] - boot["b"]) / boot["cells"]
    safe = np.where(np.abs(total) > 1e-12, total, np.nan)
    out = {"total": summarize(total), "relative_total": summarize(total / (boot["b"] / boot["cells"])), "strata": {}}
    covered = np.zeros_like(total)
    parts = {}
    for name in PARTITION:
        part = (boot[f"a_{name}"] - boot[f"b_{name}"]) / boot["cells"]
        parts[name] = part
        covered += part
        out["strata"][name] = {"contribution": summarize(part), "share": summarize(part / safe),
                               "cell_share": float(boot[f"n_{name}"][0] / boot["cells"][0]),
                               "a": float(boot[f"a_{name}"][0] / max(boot[f"n_{name}"][0], 1e-9)), "b": float(boot[f"b_{name}"][0] / max(boot[f"n_{name}"][0], 1e-9))}
    out["unassigned"] = float(total[0] - covered[0])
    occupied = sum(parts[name] for name in PARTITION if name != "empty")
    out["occupied_total"] = summarize(occupied)
    for name in PARTITION:
        if name != "empty":
            out["strata"][name]["share_of_occupied"] = float(parts[name][0] / occupied[0]) if abs(occupied[0]) > 1e-15 else None
    if combos:
        out["combos"] = {name: summarize(sum(weight * parts[stratum] for stratum, weight in weights.items()) / safe) for name, weights in combos.items()}
    if contrasts:
        base = boot["b"] / boot["cells"]
        out["contrasts"] = {name: summarize(sum(weight * parts[stratum] for stratum, weight in weights.items()) / base) for name, weights in contrasts.items()}
    return out


def matched_cost(match_of, round_of, target: ScoreSums, frontier: list, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0) -> dict:
    """Acquisition rate at which a family of configurations reaches the score of ``target``.

    ``frontier``: ``[(cost, ScoreSums)]`` (any order). The family's score is taken as the best score available at or
    below a cost (running minimum over ascending cost) and interpolated linearly in log cost. A target that is
    already met at the lowest cost is censored at that cost; a target never met is infinite. Both cases are counted
    over the bootstrap replicates, which resample matches and rounds jointly for the target and the whole family.
    """
    frontier = sorted(frontier, key=lambda item: item[0])
    costs = np.array([c for c, _ in frontier], dtype=np.float64)
    tn, td = _numerator(target, metric)
    quantities = {"tn": tn, "td": td}
    for i, (_, sums) in enumerate(frontier):
        if not np.array_equal(sums.episodes, target.episodes):
            raise ValueError("matched cost requires identical episode manifests")
        quantities[f"n{i}"], quantities[f"d{i}"] = _numerator(sums, metric)
    boot = bootstrap_sums(match_of, round_of, quantities, n_boot, seed)
    goal = boot["tn"] / np.maximum(boot["td"], 1e-9)                                                        # [R]
    scores = np.stack([boot[f"n{i}"] / np.maximum(boot[f"d{i}"], 1e-9) for i in range(len(frontier))])    # [C, R]
    envelope = np.minimum.accumulate(scores, axis=0)
    reached = envelope <= goal[None, :]
    first = np.where(reached.any(0), reached.argmax(0), -1)
    out = np.full(goal.shape, np.inf)
    out[first == 0] = costs[0]
    inner = np.flatnonzero(first > 0)
    i = first[inner]
    hi, lo = envelope[i - 1, inner], envelope[i, inner]
    frac = np.clip((hi - goal[inner]) / np.maximum(hi - lo, 1e-15), 0.0, 1.0)
    out[inner] = np.exp(np.log(costs[i - 1]) + frac * (np.log(costs[i]) - np.log(costs[i - 1])))
    reps = out[1:]
    finite = np.where(np.isfinite(reps), reps, 1e9)
    lo_q, hi_q = np.quantile(finite, 0.025), np.quantile(finite, 0.975)
    return {"metric": metric, "target_score": float(goal[0]), "matched_cost": float(out[0]) if np.isfinite(out[0]) else None,
            "ci95": [float(lo_q), float(hi_q) if hi_q < 1e8 else None],
            "censored_at_lowest_cost": bool(first[0] == 0), "never_reached": bool(first[0] < 0),
            "replicates_censored_low": float((first[1:] == 0).mean()), "replicates_never_reached": float((first[1:] < 0).mean()),
            "frontier": [[float(c), float(v)] for c, v in zip(costs, scores[:, 0])]}


class Results:
    """All stored evaluations of one experiment, grouped by configuration and averaged over seeds."""

    def __init__(self, experiment: str, table: EpisodeTable | None = None):
        self.experiment = experiment
        self.map_name = experiment.split("/")[-1]
        self.table = table if table is not None else EpisodeTable.load(self.map_name)
        self.runs = load_runs(experiment)
        self.groups: dict[tuple, list[Run]] = {}
        for run in self.runs:
            self.groups.setdefault(run.key, []).append(run)

    def has(self, observer: str, policy: str, budget: int, every: int = 1) -> bool:
        return (observer, policy, budget, every) in self.groups

    def sums(self, observer: str, policy: str, budget: int, every: int = 1, raw: bool = False) -> ScoreSums:
        runs = self.groups[(observer, policy, budget, every)]
        return mean_sums([r.raw if raw else r.sums for r in runs])

    def seeds(self, observer: str, policy: str, budget: int, every: int = 1) -> list[Run]:
        return self.groups[(observer, policy, budget, every)]

    def row(self, observer: str, policy: str, budget: int, every: int = 1) -> dict:
        runs = self.groups[(observer, policy, budget, every)]
        per_seed = [aggregate(r.sums) for r in runs]
        mean = aggregate(mean_sums([r.sums for r in runs]))
        out = {"observer": observer, "policy": policy, "budget": budget, "every": every, "seeds": len(runs)}
        for metric in METRICS:
            out[metric] = mean[metric]
            out[f"{metric}_seed_sd"] = float(np.std([p[metric] for p in per_seed], ddof=1)) if len(runs) > 1 else float("nan")
        for name in STRATA:
            if f"{name}_brier" in mean:
                out[f"{name}_brier"], out[f"{name}_logloss"], out[f"{name}_cells"] = mean[f"{name}_brier"], mean[f"{name}_logloss"], mean[f"{name}_cells"]
        for cost in ("paid_per_step", "valid_per_step", "privileged_peeks"):
            out[cost] = float(np.mean([r.meta.get(f"cost_{cost}", np.nan) for r in runs]))
        out["privileged_policy"] = bool(runs[0].meta.get("privileged_policy", False))
        return out

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.row(*key) for key in sorted(self.groups)])

    def compare(self, a: tuple, b: tuple, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0) -> dict:
        """Paired match-level bootstrap of metric(a) - metric(b); negative favours ``a``.

        ``metric`` is a pooled score (``brier_now``, ``logloss_fut``, ...) or a stratum score (``visible_now_brier``).
        Seed runs are averaged per episode first; the seed-level spread of the difference is reported separately.
        """
        sa, sb = self.sums(*a), self.sums(*b)
        match_of, round_of = self.table.ep_match[sa.episodes], self.table.ep_round_idx[sa.episodes]
        ga, gb = sorted(self.groups[a], key=lambda r: r.seed), sorted(self.groups[b], key=lambda r: r.seed)
        seeds_a, seeds_b = [r.seed for r in ga], [r.seed for r in gb]
        # Seeds enter the bootstrap when both sides were trained with the same seeds (paired by seed) or when one side
        # has a single run (a rule-based reference such as the prior); otherwise the seed means are compared.
        if len(ga) > 1 and seeds_a == seeds_b:
            out = paired_difference(match_of, round_of, [r.sums for r in ga], [r.sums for r in gb], metric, n_boot, seed)
        elif len(ga) > 1 and len(gb) == 1:
            out = paired_difference(match_of, round_of, [r.sums for r in ga], sb, metric, n_boot, seed)
        elif len(gb) > 1 and len(ga) == 1:
            out = paired_difference(match_of, round_of, sa, [r.sums for r in gb], metric, n_boot, seed)
        else:
            out = paired_difference(match_of, round_of, sa, sb, metric, n_boot, seed)
        out["seeds_a"], out["seeds_b"] = seeds_a, seeds_b
        if len(ga) > 1 and seeds_a == seeds_b:
            def value(run):
                n, d = _numerator(run.sums, metric)
                return n.sum() / max(d.sum(), 1e-9)
            out["per_seed"] = [float(value(x) - value(y)) for x, y in zip(ga, gb)]
            out["seeds_agree_in_sign"] = bool(all(v < 0 for v in out["per_seed"]) or all(v > 0 for v in out["per_seed"]))
        return out

    def matched_cost(self, target: tuple, family: list, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0) -> dict:
        """Frames purchased per second at which the configurations in ``family`` match ``target`` (see :func:`matched_cost`)."""
        st = self.sums(*target)
        match_of, round_of = self.table.ep_match[st.episodes], self.table.ep_round_idx[st.episodes]
        frontier = [(4.0 * self.row(*key)["paid_per_step"], self.sums(*key)) for key in family]
        out = matched_cost(match_of, round_of, st, frontier, metric, n_boot, seed)
        out["target"], out["target_cost"] = list(target), 4.0 * self.row(*target)["paid_per_step"]
        if out["matched_cost"]:
            out["fold_fewer_frames"] = out["target_cost"] / out["matched_cost"]
            out["fold_ci95"] = [out["target_cost"] / out["ci95"][1] if out["ci95"][1] else 0.0, out["target_cost"] / out["ci95"][0]]
        return out

    def decompose(self, a: tuple, b: tuple, n_boot: int = 2000, seed: int = 0, combos: dict | None = None, contrasts: dict | None = None) -> dict:
        """Contributions of the fixed-reference strata to the pooled Brier difference ``a - b`` (see :func:`decompose`)."""
        sa, sb = self.sums(*a), self.sums(*b)
        return decompose(self.table.ep_match[sa.episodes], self.table.ep_round_idx[sa.episodes], sa, sb, n_boot, seed, combos, contrasts)

    def validation_scores(self, observer: str = "evgru", metric: str = "brier_now") -> dict:
        """``{(policy, budget): raw VALIDATION score}``, averaged over the seeds that stored one (see ``stage_validation``)."""
        return validation_scores(self.experiment, observer, metric)

    def code_identities(self) -> dict:
        """``{code identity: number of stored rows}`` (rows written before identities were recorded count under ``unrecorded``)."""
        out: dict = {}
        for run in self.runs:
            key = run.meta.get("code", "unrecorded")
            out[key] = out.get(key, 0) + 1
        return out

    def recovered(self, x: tuple, lo: tuple, hi: tuple, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0) -> dict:
        sx = self.sums(*x)
        match_of, round_of = self.table.ep_match[sx.episodes], self.table.ep_round_idx[sx.episodes]
        return recovered_fraction(match_of, round_of, sx, self.sums(*lo), self.sums(*hi), metric, n_boot, seed)


def validation_scores(experiment: str, observer: str = "evgru", metric: str = "brier_now") -> dict:
    """Raw validation scores of deployable policies stored by ``stage_validation``: ``{(policy, budget): mean over seeds}``."""
    collected: dict = {}
    for path in sorted((RUNS / experiment / "validation").glob(f"s*__{observer}.json")):
        for entry in json.loads(path.read_text()).values():
            collected.setdefault((entry["policy"], int(entry["budget"])), []).append(float(entry[metric]))
    return {key: float(np.mean(values)) for key, values in collected.items()}


def cross_compare(res_a: Results, key_a: tuple, res_b: Results, key_b: tuple, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired comparison of two configurations stored under different experiments of the SAME map (same test episodes)."""
    sa, sb = res_a.sums(*key_a), res_b.sums(*key_b)
    table = res_a.table
    return paired_difference(table.ep_match[sa.episodes], table.ep_round_idx[sa.episodes], sa, sb, metric, n_boot, seed)


class Pooled:
    """Several maps treated as one test set: per-episode statistics concatenated, every match kept as its own cluster.

    Each map has its own regions, split and models; only the per-episode score sums are pooled. ``keys`` may differ
    per map through ``pick`` (a function map name -> key), which is how a per-map validation choice is pooled.
    """

    def __init__(self, results: dict):
        self.results = dict(results)                 # map name -> Results

    def maps_with(self, *keys) -> list:
        return [m for m, r in self.results.items() if all((k(m) if callable(k) else k) in r.groups for k in keys)]

    def _index(self, maps: list, key) -> tuple:
        match_parts, round_parts = [], []
        for i, m in enumerate(maps):
            r = self.results[m]
            episodes = r.sums(*(key(m) if callable(key) else key)).episodes
            match_parts.append(r.table.ep_match[episodes].astype(np.int64) + 100_000 * i)
            round_parts.append(r.table.ep_round_idx[episodes])
        return np.concatenate(match_parts), np.concatenate(round_parts)

    def sums(self, maps: list, key) -> ScoreSums:
        parts = []
        for i, m in enumerate(maps):
            s = self.results[m].sums(*(key(m) if callable(key) else key))
            parts.append(ScoreSums(episodes=s.episodes.astype(np.int64) + 1_000_000 * i, cells_now=s.cells_now, cells_fut=s.cells_fut, brier_now=s.brier_now,
                                   logloss_now=s.logloss_now, brier_fut=s.brier_fut, logloss_fut=s.logloss_fut, extra=s.extra))
        return concat_sums(parts)

    def compare(self, a, b, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0, n_boot_map: int | None = None) -> dict | None:
        maps = self.maps_with(a, b)
        if not maps:
            return None
        match_of, round_of = self._index(maps, a)
        out = paired_difference(match_of, round_of, self.sums(maps, a), self.sums(maps, b), metric, n_boot, seed)
        out.pop("per_match", None)
        per_map = {}
        for m in maps:
            c = self.results[m].compare(a(m) if callable(a) else a, b(m) if callable(b) else b, metric, n_boot_map or n_boot, seed)
            per_map[m] = {k: c[k] for k in ("point", "ci95", "relative", "relative_ci95", "a", "b", "n_matches", "matches_favouring_a")}
        out["maps"], out["per_map"] = maps, per_map
        out.update(direction_summary([v["relative"] for v in per_map.values()]))
        return out

    def recovered(self, x, lo, hi, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0) -> dict | None:
        maps = self.maps_with(x, lo, hi)
        if not maps:
            return None
        match_of, round_of = self._index(maps, x)
        out = recovered_fraction(match_of, round_of, self.sums(maps, x), self.sums(maps, lo), self.sums(maps, hi), metric, n_boot, seed)
        out["maps"] = maps
        out["per_map"] = {m: self.results[m].recovered(x, lo, hi, metric, n_boot, seed) for m in maps}
        return out

    def matched_cost(self, target, family: list, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0) -> dict | None:
        maps = self.maps_with(target, *family)
        if not maps:
            return None
        match_of, round_of = self._index(maps, target)
        cost = lambda key: float(np.mean([4.0 * self.results[m].row(*key)["paid_per_step"] for m in maps]))      # noqa: E731
        out = matched_cost(match_of, round_of, self.sums(maps, target), [(cost(key), self.sums(maps, key)) for key in family], metric, n_boot, seed)
        out["target"], out["target_cost"], out["maps"] = list(target), cost(target), maps
        if out["matched_cost"]:
            out["fold_fewer_frames"] = out["target_cost"] / out["matched_cost"]
            out["fold_ci95"] = [out["target_cost"] / out["ci95"][1] if out["ci95"][1] else 0.0, out["target_cost"] / out["ci95"][0]]
        out["per_map"] = {m: {k: v for k, v in self.results[m].matched_cost(target, family, metric, n_boot, seed).items() if k != "frontier"} for m in maps}
        return out

    def decompose(self, a, b, n_boot: int = 2000, seed: int = 0, combos: dict | None = None, contrasts: dict | None = None) -> dict | None:
        maps = self.maps_with(a, b)
        if not maps:
            return None
        match_of, round_of = self._index(maps, a)
        out = decompose(match_of, round_of, self.sums(maps, a), self.sums(maps, b), n_boot, seed, combos, contrasts)
        out["maps"] = maps
        out["per_map"] = {m: self.results[m].decompose(a, b, n_boot, seed, combos, contrasts) for m in maps}
        return out

    def row(self, key) -> dict | None:
        maps = self.maps_with(key)
        if not maps:
            return None
        out = aggregate(self.sums(maps, key))
        out["maps"] = maps
        out["paid_per_step"] = float(np.mean([self.results[m].row(*key)["paid_per_step"] for m in maps]))
        out["valid_per_step"] = float(np.mean([self.results[m].row(*key)["valid_per_step"] for m in maps]))
        return out


def direction_summary(values) -> dict:
    """How many clusters (maps) fall on each side of zero, with the exact one-sided sign-test probability, and a Student interval of the values."""
    from scipy import stats

    v = np.asarray(values, dtype=np.float64)
    negative, positive = int((v < 0).sum()), int((v > 0).sum())
    n = negative + positive
    majority = max(negative, positive)
    return {"maps_negative": negative, "maps_positive": positive,
            "sign_test_p_one_sided": float(stats.binom.sf(majority - 1, n, 0.5)) if n else None,
            "per_map_relative_t": t_interval(v)}


def pooled_compare(results: list, a: tuple, b: tuple, metric: str = "brier_now", n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired comparison pooled over several maps: matches of all maps are resampled together."""
    match_parts, round_parts, na, da, nb, db = [], [], [], [], [], []
    for index, res in enumerate(results):
        sa, sb = res.sums(*a), res.sums(*b)
        if not np.array_equal(sa.episodes, sb.episodes):
            raise ValueError("paired comparison requires identical episode manifests")
        match_parts.append(res.table.ep_match[sa.episodes].astype(np.int64) + 100_000 * index)
        round_parts.append(res.table.ep_round_idx[sa.episodes])
        x, d = _numerator(sa, metric)
        y, e = _numerator(sb, metric)
        na.append(x); da.append(d); nb.append(y); db.append(e)
    match_of, round_of = np.concatenate(match_parts), np.concatenate(round_parts)
    boot = bootstrap_sums(match_of, round_of, {"na": np.concatenate(na), "da": np.concatenate(da), "nb": np.concatenate(nb), "db": np.concatenate(db)}, n_boot, seed)
    va, vb = boot["na"] / np.maximum(boot["da"], 1e-9), boot["nb"] / np.maximum(boot["db"], 1e-9)
    out = {"metric": metric, **summarize(va - vb), "a": float(va[0]), "b": float(vb[0]), "n_matches": int(len(np.unique(match_of))), "maps": len(results)}
    rel = summarize((va - vb) / vb)
    out["relative"], out["relative_ci95"] = rel["point"], rel["ci95"]
    per_map = []
    for index in range(len(results)):
        per_map.append(float(na[index].sum() / max(da[index].sum(), 1e-9) - nb[index].sum() / max(db[index].sum(), 1e-9)))
    out["per_map"] = per_map
    out["maps_favouring_a"] = int(sum(v < 0 for v in per_map))
    return out


def fmt_ci(result: dict, scale: float = 1.0, digits: int = 5) -> str:
    lo, hi = result["ci95"]
    return f"{result['point'] * scale:+.{digits}f} [{lo * scale:+.{digits}f}, {hi * scale:+.{digits}f}]"
