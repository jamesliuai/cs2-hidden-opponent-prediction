"""Matched evidence removal on a FIXED acquisition trace (plan section 7).

A trace is recorded once (which slots were paid for at which step). It is then replayed several
times with the same timestamps and the same cost, changing only what the observer receives:

``intact``             every purchased frame is delivered;
``remove_sightings``   every purchased frame of a scored step that shows an annotated-visible opponent is
                       withheld (the observer receives a DELETED token: it knows a frame was bought);
``remove_matched``     equally many purchased frames WITHOUT a visible opponent are withheld, each
                       drawn as close in time as possible to one of the sighting frames;
``remove_random``      equally many purchased frames drawn uniformly;
                       both controls are drawn from the population a sighting can come from: frames of
                       living players at scored steps (no death-camera frames, no frames after the round);
``shuffle_order``      the purchased frames of an episode are delivered in a random order (each
                       camera slot keeps its own frames; timestamps and counts unchanged). The frame
                       of the current step is replaced too, so this condition hurts any observer that
                       reads its input; it is a manipulation check, not a test of memory;
``shuffle_early``      only the frames purchased in the FIRST HALF of the scored steps are delivered in
                       a random order (same rule); from the midpoint on everything is delivered as
                       recorded, and only the second half is scored. What the observer remembers at
                       a scored step is then the right set of frames with the wrong times, while every
                       frame it receives at a scored step is the true one. An observer without memory
                       gives exactly the intact output;
``intact_late``        the intact replay scored on the same second half (the reference of
                       ``shuffle_early``);
``reset_<n>``          the observer's memory is cleared every ``n`` steps.

The interventions are designed from private labels by the evaluator; the observer never sees them.
Besides the usual scores the module returns a retention curve: the probability assigned to an
opponent's true region as a function of the time since that opponent last appeared on a purchased
frame of the intact trace.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from cs2ab.data_adapter.derive import VIS_VISIBLE
from cs2ab.evaluation.metrics import ScoreSums, episode_targets, reference_strata, score_batch
from cs2ab.evaluation.rollout import Calibrator, rollout
from cs2ab.models.observer import DELETED
from cs2ab.replay.env import FRAME, ReplayStore

AGE_EDGES = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 4000])      # decision steps since the last purchased sighting


def record_trace(observer, policy, store: ReplayStore, episodes, budget: int, every: int = 1) -> np.ndarray:
    """Queried-slot mask [E, T, 5] of a deployable policy on ``episodes``."""
    result = rollout(observer, policy, store, episodes, budget, every=every, keep_trace=True)
    return result.trace != 0


def eligible_frames(table, episode: int, trace_row: np.ndarray) -> np.ndarray:
    """[n, 5] delivered frames of living players at scored steps: the population sightings and controls are drawn from."""
    lo, n, live = int(table.ep_offset[episode]), int(table.ep_len[episode]), int(table.ep_live[episode])
    ok = trace_row[:n] & table.avail[lo: lo + n] & table.cam_alive[lo: lo + n]
    ok[live:] = False
    return ok


def sighting_frames(table, episodes, trace: np.ndarray) -> np.ndarray:
    """[E, T, 5] purchased frames of scored steps that show at least one annotated-visible living opponent."""
    out = np.zeros_like(trace)
    for i, e in enumerate(np.asarray(episodes)):
        lo, n = int(table.ep_offset[e]), int(table.ep_len[e])
        seen = ((table.vis[lo: lo + n] & VIS_VISIBLE) > 0) & table.cam_alive[lo: lo + n][:, :, None] & table.enemy_alive[lo: lo + n][:, None, :]
        out[i, :n] = eligible_frames(table, int(e), trace[i]) & seen.any(-1)
    return out


def removal_masks(table, episodes, trace: np.ndarray, seed: int = 0) -> dict:
    """Deletion masks [E, T, 5] for the matched conditions."""
    rng = np.random.default_rng(seed)
    episodes = np.asarray(episodes)
    relevant = sighting_frames(table, episodes, trace)
    matched, random = np.zeros_like(trace), np.zeros_like(trace)
    for i, e in enumerate(episodes):
        n = int(table.ep_len[e])
        got = eligible_frames(table, int(e), trace[i])                     # delivered frames of living players at scored steps
        rel = relevant[i, :n]
        pool = np.argwhere(got & ~rel)                                     # (t, slot) of such frames without a sighting
        targets = np.argwhere(rel)
        if len(targets) == 0 or len(pool) == 0:
            continue
        free = np.ones(len(pool), dtype=bool)
        for t, _ in targets[rng.permutation(len(targets))]:
            if not free.any():
                break
            candidates = np.flatnonzero(free)
            pick = candidates[np.argmin(np.abs(pool[candidates, 0] - t) + rng.random(len(candidates)) * 0.5)]
            free[pick] = False
            matched[i, pool[pick, 0], pool[pick, 1]] = True
        everything = np.argwhere(got)
        chosen = everything[rng.choice(len(everything), min(len(targets), len(everything)), replace=False)]
        random[i, chosen[:, 0], chosen[:, 1]] = True
    return {"remove_sightings": relevant, "remove_matched": matched, "remove_random": random}


def withhold(payload: torch.Tensor, response: torch.Tensor, delete: torch.Tensor):
    """Replace the purchased frames marked in ``delete`` [B, T, 5] by DELETED tokens with empty payloads."""
    drop = delete & (response == FRAME)
    response = torch.where(drop, torch.full_like(response, DELETED), response)
    return payload * (~drop)[..., None], response


def shuffle_in_time(payload: torch.Tensor, response: torch.Tensor, generator: torch.Generator, before: torch.Tensor | None = None) -> torch.Tensor:
    """Within every (episode, slot) deliver the purchased frames in a random order at the SAME timestamps.

    ``before`` [B]: only frames delivered at steps earlier than this are shuffled (among themselves); later frames stay.
    """
    got = response == FRAME
    move = got if before is None else got & (torch.arange(got.shape[1], device=got.device)[None, :, None] < before.to(got.device)[:, None, None])
    key = torch.rand(got.shape, generator=generator).to(payload.device)
    order_src = torch.argsort(torch.where(move, key, torch.full_like(key, 2.0)), dim=1)                               # frames to move, random order
    order_dst = torch.argsort(torch.where(move, torch.zeros_like(key), torch.ones_like(key)), dim=1, stable=True)     # their timestamps, time order
    src = payload.gather(1, order_src[..., None].expand_as(payload))
    shuffled = torch.zeros_like(payload).scatter_(1, order_dst[..., None].expand_as(payload), src)
    return torch.where(move[..., None], shuffled, payload) * got[..., None]


@torch.no_grad()
def replay_trace(observer, store: ReplayStore, episodes, trace: np.ndarray, *, delete: np.ndarray | None = None, shuffle_seed: int | None = None,
                 shuffle_before: np.ndarray | None = None, reset_every: int | None = None, batch_size: int = 256):
    """Deliver a recorded trace to the observer (optionally intervened). Returns logits [E, T, K] (now, future) on the store device.

    ``shuffle_before`` [E]: with ``shuffle_seed``, only frames delivered before this step of each episode change places.
    """
    episodes = np.asarray(episodes)
    device = store.device
    observer.eval()
    T_all, k = trace.shape[1], observer.cfg.k
    out_now = torch.zeros(len(episodes), T_all, k, device=device)
    out_fut = torch.zeros(len(episodes), T_all, k, device=device)
    gen = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    for lo in range(0, len(episodes), batch_size):
        eps = episodes[lo: lo + batch_size]
        ep_t = torch.as_tensor(eps, device=device)
        schedule = torch.as_tensor(trace[lo: lo + batch_size], device=device)
        payload, response, _ = store.gather_open_loop(ep_t, schedule)
        if delete is not None:
            payload, response = withhold(payload, response, torch.as_tensor(delete[lo: lo + batch_size], device=device))
        if gen is not None:
            before = None if shuffle_before is None else torch.as_tensor(np.asarray(shuffle_before)[lo: lo + batch_size], device=device)
            payload = shuffle_in_time(payload, response, gen, before)
        side = store.static_context(ep_t)["side"]
        if reset_every is None:
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                ln, lf = observer(payload, response, side)
        else:
            state = observer.init_state(len(eps), device)
            ln = torch.zeros(len(eps), payload.shape[1], k, device=device)
            lf = torch.zeros_like(ln)
            for t in range(payload.shape[1]):
                if t and t % reset_every == 0:
                    fresh = observer.init_state(len(eps), device)
                    fresh["t"] = state["t"]
                    state = fresh
                with torch.autocast("cuda", enabled=device.type == "cuda"):
                    a, b, state = observer.step(payload[:, t], response[:, t], side, state)
                ln[:, t], lf[:, t] = a.float(), b.float()
        out_now[lo: lo + len(eps), : ln.shape[1]] = ln.float()
        out_fut[lo: lo + len(eps), : lf.shape[1]] = lf.float()
    return out_now, out_fut


def retention_curve(table, episodes, trace: np.ndarray, p_now: torch.Tensor) -> dict:
    """Mean probability on an opponent's true region versus steps since its last sighting on a purchased frame (intact trace).

    Returns per-episode sums so that matches can be resampled: ``sum[E, A]`` and ``count[E, A]`` for the
    age bins ``AGE_EDGES`` plus a final bin for opponents never sighted on a purchased frame.
    """
    episodes = np.asarray(episodes)
    n_bins = len(AGE_EDGES)
    sums = np.zeros((len(episodes), n_bins))
    counts = np.zeros((len(episodes), n_bins))
    p = p_now.float().cpu().numpy()
    for i, e in enumerate(episodes):
        lo, n, live = int(table.ep_offset[e]), int(table.ep_len[e]), int(table.ep_live[e])
        seen = ((table.vis[lo: lo + n] & VIS_VISIBLE) > 0) & table.cam_alive[lo: lo + n][:, :, None]          # [n, slot, opponent]
        seen = (seen & (trace[i, :n] & table.avail[lo: lo + n])[:, :, None]).any(1)                           # sighted on a purchased frame
        steps = np.arange(n)[:, None]
        last = np.maximum.accumulate(np.where(seen, steps, -1), axis=0)
        age = np.where(last >= 0, steps - last, -1)
        region = table.enemy_region[lo: lo + n].astype(np.int64)
        for j in range(5):
            ok = (region[:live, j] >= 0)
            t_idx = np.flatnonzero(ok)
            prob = p[i, t_idx, region[t_idx, j]]
            a = age[t_idx, j]
            bins = np.where(a < 0, n_bins - 1, np.searchsorted(AGE_EDGES, a, side="right") - 1)
            np.add.at(sums[i], bins, prob)
            np.add.at(counts[i], bins, 1.0)
    return {"sum": sums, "count": counts}


LATE_SCORED = ("intact_late", "shuffle_early")          # conditions scored on the second half of the scored steps only


def late_cut(table, episodes) -> np.ndarray:
    """[E] first step of the second half of each episode's scored steps."""
    return (np.asarray(table.ep_live)[np.asarray(episodes)] // 2).astype(np.int64)


def run_removal(observer, store: ReplayStore, table, episodes, trace: np.ndarray, calibrator: Calibrator | None = None, seed: int = 0,
                resets=(8, 32)) -> dict:
    """All conditions on one trace. Returns ``{condition: {"sums": ScoreSums, "sums_raw": ScoreSums, "retention": {...}, "removed": int}}``."""
    episodes = np.asarray(episodes)
    device = store.device
    T = trace.shape[1]
    targets = episode_targets(table, episodes, device=device, max_len=T)
    strata = reference_strata(table, episodes, device=device, max_len=T)
    masks = removal_masks(table, episodes, trace, seed=seed)
    conditions = {"intact": {}}
    conditions.update({name: {"delete": mask} for name, mask in masks.items()})
    conditions["shuffle_order"] = {"shuffle_seed": seed}
    conditions.update({f"reset_{n}": {"reset_every": n} for n in resets})
    # Old evidence in a shuffled order: frames of the first half of the scored steps change places, the second half is scored.
    cut = late_cut(table, episodes)
    late = torch.arange(T, device=device)[None, :] >= torch.as_tensor(cut, device=device)[:, None]
    late_targets = replace(targets, m_now=targets.m_now & late, m_fut=targets.m_fut & late)
    conditions["intact_late"] = {}
    conditions["shuffle_early"] = {"shuffle_seed": seed + 1, "shuffle_before": cut}
    out = {}
    for name, kwargs in conditions.items():
        scored = late_targets if name in LATE_SCORED else targets
        ln, lf = replay_trace(observer, store, episodes, trace, **kwargs)
        raw: ScoreSums = score_batch(torch.sigmoid(ln), torch.sigmoid(lf), scored, episodes, strata)
        if calibrator is not None:
            ln, lf = calibrator(ln, lf)
        p_now, p_fut = torch.sigmoid(ln), torch.sigmoid(lf)
        sums: ScoreSums = score_batch(p_now, p_fut, scored, episodes, strata) if calibrator is not None else raw
        out[name] = {"sums": sums, "sums_raw": raw, "retention": retention_curve(table, episodes, trace, p_now),
                     "removed": int(kwargs["delete"].sum()) if "delete" in kwargs else 0}
    return out
