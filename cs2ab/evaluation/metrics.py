"""Proper scores, calibration and match-level resampling.

Primary outcome (plan section 7): for each fixed map region and fixed
evaluation tick, the binary Brier score and log loss of current occupancy; the
same for the one-second forecast as a separate task. Every policy is scored on
the same regions at the same ticks: live decision steps of every episode in
the manifest. Nothing is dropped or reweighted per policy.

The statistical unit is the match. Confidence intervals resample matches (and
optionally rounds within a match), never frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from cs2ab.data_adapter.episodes import FORECAST_STEPS, EpisodeTable

EPS = 1e-6
HIDDEN_BINS = ((0.0, 0.0, "visible_now"), (0.0, 2.0, "hidden_0_2s"), (2.0, 8.0, "hidden_2_8s"), (8.0, np.inf, "hidden_8s_plus"))


@dataclass
class EpisodeTargets:
    """Padded targets and masks for a batch of episodes (PRIVATE: evaluator / training labels only)."""

    y_now: torch.Tensor      # [B, T, K] float
    y_fut: torch.Tensor      # [B, T, K] float, occupancy FORECAST_STEPS later
    m_now: torch.Tensor      # [B, T] bool: live decision step
    m_fut: torch.Tensor      # [B, T] bool: live step whose forecast target is also a live step
    lengths: torch.Tensor    # [B]


def _target_bank(table: EpisodeTable, device) -> dict:
    """Device copy of the private label arrays, cached on the table object."""
    cache = table.__dict__.setdefault("_bank", {})
    key = str(device)
    if key not in cache:
        cache[key] = {
            "Y": torch.as_tensor(table.Y, device=device),
            "offset": torch.as_tensor(table.ep_offset[:-1].astype(np.int64), device=device),
            "len": torch.as_tensor(table.ep_len.astype(np.int64), device=device),
            "live": torch.as_tensor(table.ep_live.astype(np.int64), device=device),
        }
    return cache[key]


def episode_targets(table: EpisodeTable, episodes, device="cpu", max_len: int | None = None) -> EpisodeTargets:
    bank = _target_bank(table, torch.device(device))
    ep = torch.as_tensor(np.asarray(episodes).astype(np.int64), device=device)
    lens, live, offset = bank["len"][ep], bank["live"][ep], bank["offset"][ep]
    T = int(lens.max()) if max_len is None else max_len
    step = torch.arange(T, device=device)[None, :]
    index = offset[:, None] + torch.minimum(step, lens[:, None] - 1)
    index_fut = offset[:, None] + torch.minimum(step + FORECAST_STEPS, lens[:, None] - 1)
    inside = step < lens[:, None]
    inside_fut = step + FORECAST_STEPS < lens[:, None]
    y_now = bank["Y"][index].float() * inside[..., None]
    y_fut = bank["Y"][index_fut].float() * inside_fut[..., None]
    m_now = step < live[:, None]
    m_fut = step + FORECAST_STEPS < live[:, None]
    return EpisodeTargets(y_now, y_fut, m_now, m_fut, lens)


def cell_losses(p: torch.Tensor, y: torch.Tensor):
    """Per-cell Brier and log loss, [B, T, K]."""
    p = p.float().clamp(EPS, 1 - EPS)
    brier = (p - y) ** 2
    logloss = -(y * torch.log(p) + (1 - y) * torch.log1p(-p))
    return brier, logloss


@dataclass
class ScoreSums:
    """Sufficient statistics per episode so any aggregate (and any bootstrap) is exact."""

    episodes: np.ndarray
    cells_now: np.ndarray
    cells_fut: np.ndarray
    brier_now: np.ndarray
    logloss_now: np.ndarray
    brier_fut: np.ndarray
    logloss_fut: np.ndarray
    extra: dict

    def to_dict(self) -> dict:
        out = {name: getattr(self, name) for name in ("episodes", "cells_now", "cells_fut", "brier_now", "logloss_now", "brier_fut", "logloss_fut")}
        out.update({f"x_{name}": value for name, value in self.extra.items()})
        return out


def score_batch(p_now: torch.Tensor, p_fut: torch.Tensor, targets: EpisodeTargets, episodes, strata: dict | None = None) -> ScoreSums:
    """Sum per-cell losses over live steps for each episode (and optionally per stratum)."""
    k = p_now.shape[-1]
    b_now, l_now = cell_losses(p_now, targets.y_now)
    b_fut, l_fut = cell_losses(p_fut, targets.y_fut)
    mn, mf = targets.m_now[..., None].float(), targets.m_fut[..., None].float()
    extra = {}
    if strata:
        for name, mask in strata.items():   # mask [B, T, K] bool
            weight = mask.float() * mn
            extra[f"{name}_cells"] = weight.sum((1, 2)).cpu().numpy()
            extra[f"{name}_brier"] = (b_now * weight).sum((1, 2)).cpu().numpy()
            extra[f"{name}_logloss"] = (l_now * weight).sum((1, 2)).cpu().numpy()
    return ScoreSums(
        episodes=np.asarray(episodes),
        cells_now=(targets.m_now.sum(1) * k).cpu().numpy().astype(np.float64),
        cells_fut=(targets.m_fut.sum(1) * k).cpu().numpy().astype(np.float64),
        brier_now=(b_now * mn).sum((1, 2)).cpu().numpy().astype(np.float64),
        logloss_now=(l_now * mn).sum((1, 2)).cpu().numpy().astype(np.float64),
        brier_fut=(b_fut * mf).sum((1, 2)).cpu().numpy().astype(np.float64),
        logloss_fut=(l_fut * mf).sum((1, 2)).cpu().numpy().astype(np.float64),
        extra=extra,
    )


def concat_sums(parts: list[ScoreSums]) -> ScoreSums:
    keys = ("episodes", "cells_now", "cells_fut", "brier_now", "logloss_now", "brier_fut", "logloss_fut")
    merged = {key: np.concatenate([getattr(p, key) for p in parts]) for key in keys}
    extra = {name: np.concatenate([p.extra[name] for p in parts]) for name in parts[0].extra}
    return ScoreSums(**merged, extra=extra)


def aggregate(sums: ScoreSums, weights: np.ndarray | None = None) -> dict:
    """Cell-weighted means over the given episodes (pooled over ticks and regions)."""
    w = np.ones(len(sums.episodes)) if weights is None else weights
    out = {
        "brier_now": float((sums.brier_now * w).sum() / (sums.cells_now * w).sum()),
        "logloss_now": float((sums.logloss_now * w).sum() / (sums.cells_now * w).sum()),
        "brier_fut": float((sums.brier_fut * w).sum() / max((sums.cells_fut * w).sum(), 1.0)),
        "logloss_fut": float((sums.logloss_fut * w).sum() / max((sums.cells_fut * w).sum(), 1.0)),
    }
    names = sorted({name.rsplit("_", 1)[0] for name in sums.extra})
    for name in names:
        cells = (sums.extra[f"{name}_cells"] * w).sum()
        if cells > 0:
            out[f"{name}_brier"] = float((sums.extra[f"{name}_brier"] * w).sum() / cells)
            out[f"{name}_logloss"] = float((sums.extra[f"{name}_logloss"] * w).sum() / cells)
            out[f"{name}_cells"] = float(cells)
    return out


def match_bootstrap(table: EpisodeTable, sums_a: ScoreSums, sums_b: ScoreSums | None = None, metric: str = "brier_now",
                    n_boot: int = 2000, seed: int = 0, resample_rounds: bool = True) -> dict:
    """Paired hierarchical bootstrap: resample matches, then rounds within each match.

    With ``sums_b`` given, returns the interval of ``metric(a) - metric(b)`` computed on
    identical resampled episodes (paired). Episodes of both sides of a round stay together.
    """
    if sums_b is not None and not np.array_equal(sums_a.episodes, sums_b.episodes):
        raise ValueError("paired comparison requires identical episode manifests")
    cells_key = "cells_fut" if metric.endswith("fut") else "cells_now"
    episodes = sums_a.episodes
    match_of = table.ep_match[episodes]
    round_of = table.ep_round_idx[episodes]
    rng = np.random.default_rng(seed)
    matches = np.unique(match_of)
    groups = {m: {r: np.flatnonzero((match_of == m) & (round_of == r)) for r in np.unique(round_of[match_of == m])} for m in matches}

    def value(sums, w):
        return (getattr(sums, metric) * w).sum() / (getattr(sums, cells_key) * w).sum()

    ones = np.ones(len(episodes))
    point = value(sums_a, ones) - (value(sums_b, ones) if sums_b is not None else 0.0)
    samples = np.empty(n_boot)
    for i in range(n_boot):
        w = np.zeros(len(episodes))
        for m in rng.choice(matches, len(matches), replace=True):
            rounds = list(groups[m])
            picks = rng.choice(len(rounds), len(rounds), replace=True) if resample_rounds else range(len(rounds))
            for j in picks:
                w[groups[m][rounds[j]]] += 1
        samples[i] = value(sums_a, w) - (value(sums_b, w) if sums_b is not None else 0.0)
    per_match = []
    for m in matches:
        w = (match_of == m).astype(float)
        per_match.append(float(value(sums_a, w) - (value(sums_b, w) if sums_b is not None else 0.0)))
    return {
        "metric": metric, "point": float(point), "ci95": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
        "boot_se": float(samples.std(ddof=1)), "n_matches": int(len(matches)), "per_match": per_match,
        "matches_negative": int(sum(v < 0 for v in per_match)), "p_boot_ge_0": float((samples >= 0).mean()),
    }


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 15, min_count: int = 200) -> dict:
    """Equal-mass reliability table and expected calibration error for pooled cells."""
    order = np.argsort(p)
    p, y = p[order], y[order]
    edges = np.linspace(0, len(p), bins + 1).astype(int)
    conf, freq, count = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi > lo:
            conf.append(float(p[lo:hi].mean())); freq.append(float(y[lo:hi].mean())); count.append(int(hi - lo))
    conf_a, freq_a, count_a = np.array(conf), np.array(freq), np.array(count)
    ece = float((np.abs(conf_a - freq_a) * count_a).sum() / count_a.sum())
    # Fixed-width bins as well (the usual ECE definition).
    width_edges = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(p, width_edges) - 1, 0, 9)
    ece_width, rows = 0.0, []
    for b in range(10):
        sel = which == b
        if sel.any():
            ece_width += abs(p[sel].mean() - y[sel].mean()) * sel.sum()
            rows.append((float(width_edges[b]), float(p[sel].mean()), float(y[sel].mean()), int(sel.sum())))
    # Bins of equal width in log-odds: readable when most cells sit near zero (rare-event forecasts).
    logit_edges = np.linspace(-8.0, 6.0, 29)
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(p, 1e-6, 1 - 1e-6))
    which = np.clip(np.digitize(z, logit_edges) - 1, 0, len(logit_edges) - 2)
    logit_rows = []
    for b in range(len(logit_edges) - 1):
        sel = which == b
        if sel.sum() >= min_count:
            logit_rows.append((float(p[sel].mean()), float(y[sel].mean()), int(sel.sum())))
    return {"ece_equal_mass": ece, "ece_equal_width": float(ece_width / len(p)), "equal_mass": list(zip(conf, freq, count)), "equal_width": rows,
            "logit_width": logit_rows, "cells": int(len(p)), "base_rate": float(y.mean()), "mean_forecast": float(p.mean())}


def reference_strata(table: EpisodeTable, episodes, device="cpu", max_len: int | None = None) -> dict:
    """Fixed-reference strata masks [B, T, K], defined independently of any policy's queries.

    Occupied cells are split by how long the nearest-seen opponent in that region has been
    hidden from ALL five team cameras (all-team visibility reference). Empty cells are their
    own stratum. ``combat`` marks steps within 2 s after any gunfire by either team.
    """
    episodes = np.asarray(episodes)
    lens = table.ep_len[episodes]
    T = int(lens.max()) if max_len is None else max_len
    k = int(table.k)
    masks = {name: np.zeros((len(episodes), T, k), dtype=bool) for _, _, name in HIDDEN_BINS}
    masks.update({name: np.zeros((len(episodes), T, k), dtype=bool) for name in ("never_seen", "empty", "occupied", "combat", "quiet")})
    for b, e in enumerate(episodes):
        lo, n = int(table.ep_offset[e]), int(lens[b])
        region = table.enemy_region[lo: lo + n].astype(np.int64)      # (n, 5), -1 dead
        hidden = table.hidden_s[lo: lo + n]                            # (n, 5), inf = never seen
        occupied = table.Y[lo: lo + n]
        best = np.full((n, k), np.inf, dtype=np.float32)               # min hidden time among opponents in the region
        seen_any = np.zeros((n, k), dtype=bool)
        for j in range(5):
            rows = np.flatnonzero(region[:, j] >= 0)
            cols = region[rows, j]
            np.minimum.at(best, (rows, cols), hidden[rows, j])
            seen_any[rows, cols] |= np.isfinite(hidden[rows, j])
        masks["occupied"][b, :n] = occupied
        masks["empty"][b, :n] = ~occupied
        masks["never_seen"][b, :n] = occupied & ~np.isfinite(best)
        for lo_s, hi_s, name in HIDDEN_BINS:
            if name == "visible_now":
                masks[name][b, :n] = occupied & (best == 0)
            else:
                masks[name][b, :n] = occupied & (best > lo_s) & (best <= hi_s) & np.isfinite(best)
        fire = table.team_fire[lo: lo + n] | table.enemy_fire[lo: lo + n]
        recent = np.convolve(fire.astype(np.int32), np.ones(8, dtype=np.int32))[:n] > 0   # this step or the previous 7
        masks["combat"][b, :n] = recent[:, None]
        masks["quiet"][b, :n] = ~recent[:, None]
    return {name: torch.as_tensor(mask, device=device) for name, mask in masks.items()}
