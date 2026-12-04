"""Non-neural reference predictors with the observer interface.

* :class:`TimePrior`      map / side / elapsed-time occupancy prior (uses no observation at all);
* :class:`Persistence`    last observed opponent regions, exponentially forgotten toward the prior;
* :class:`TransitionFilter`  a discrete PHD-style intensity filter with learned region transitions,
  a learned death hazard and a learned camera-region detection model.

All are fitted on TRAINING episodes only and expose ``init_state`` / ``step`` / ``memory_vector`` so
they run through exactly the same paid-query rollout and evaluator as the neural observers. The
last two read label-derived tokens (camera pose and annotated-visible opponent regions) and are
therefore members of the privileged diagnostic track unless fed by a visual evidence head.
"""

from __future__ import annotations

import numpy as np
import torch

from cs2ab.data_adapter.derive import VIS_VISIBLE
from cs2ab.data_adapter.episodes import FORECAST_STEPS, SPLIT_CODE, EpisodeTable
from cs2ab.data_adapter.regions import RegionMap
from cs2ab.replay.env import FRAME, NUM_SLOTS, UNAVAILABLE
from cs2ab.replay.sensors import POS_SCALE, token_layout

TIME_EDGES = (0, 32, 64, 128, 256)      # decision steps: 0-8 s, 8-16 s, 16-32 s, 32-64 s, 64 s+
HALF_FOV_DEG = 53.0                     # horizontal half field of view at 16:9
NEAR_UNITS = 250.0                      # a region centre this close counts as inside the view cone


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _train_steps(table: EpisodeTable):
    """Row indices of live training steps plus their episode id and step-in-episode."""
    episodes = table.episodes_of("train")
    rows, eps, steps = [], [], []
    for e in episodes:
        lo, live = int(table.ep_offset[e]), int(table.ep_live[e])
        rows.append(np.arange(lo, lo + live))
        eps.append(np.full(live, e))
        steps.append(np.arange(live))
    return np.concatenate(rows), np.concatenate(eps), np.concatenate(steps)


class ClassicalObserver:
    """Shared bookkeeping so policies see the same staleness / known-dead history as with a neural observer."""

    k: int

    def eval(self):
        return self

    def _base_state(self, batch: int, device) -> dict:
        return {
            "t": 0,
            "stale": torch.zeros(batch, NUM_SLOTS, dtype=torch.long, device=device),
            "seen": torch.zeros(batch, NUM_SLOTS, dtype=torch.bool, device=device),
            "dead": torch.zeros(batch, NUM_SLOTS, dtype=torch.bool, device=device),
        }

    @staticmethod
    def _book(response: torch.Tensor, state: dict) -> dict:
        got = response == FRAME
        return {
            "t": state["t"] + 1,
            "stale": torch.where(got, torch.zeros_like(state["stale"]), state["stale"] + 1),
            "seen": state["seen"] | got,
            "dead": state["dead"] | (response == UNAVAILABLE),
        }

    def memory_vector(self, state: dict) -> torch.Tensor:
        return torch.zeros(state["stale"].shape[0], 1, device=state["stale"].device)


# ---------------------------------------------------------------------------------------------
class TimePrior(ClassicalObserver):
    """P(region occupied | observer side, elapsed time), for now and one second ahead."""

    name = "time_prior"

    def __init__(self, table: EpisodeTable, bin_steps: int = 8, smoothing: float = 30.0, device="cpu"):
        self.k = int(table.k)
        self.bin_steps = bin_steps
        rows, eps, steps = _train_steps(table)
        side = (table.ep_side[eps] == 3).astype(np.int64)
        bins = steps // bin_steps
        nb = int(bins.max()) + 1
        y_now = table.Y[rows].astype(np.float64)
        ok_fut = steps + FORECAST_STEPS < table.ep_live[eps]
        y_fut = table.Y[np.minimum(rows + FORECAST_STEPS, len(table.Y) - 1)].astype(np.float64)
        tables = []
        for y, ok in ((y_now, np.ones(len(rows), bool)), (y_fut, ok_fut)):
            count = np.zeros((2, nb, self.k))
            total = np.zeros((2, nb, 1))
            np.add.at(count, (side[ok], bins[ok]), y[ok])
            np.add.at(total, (side[ok], bins[ok]), 1.0)
            marginal = count.sum(1, keepdims=True) / np.maximum(total.sum(1, keepdims=True), 1.0)
            tables.append((count + smoothing * marginal) / (total + smoothing))
        self.p_now = torch.as_tensor(tables[0], dtype=torch.float32, device=device)
        self.p_fut = torch.as_tensor(tables[1], dtype=torch.float32, device=device)
        self.logit_now, self.logit_fut = torch.logit(self.p_now.clamp(1e-4, 1 - 1e-4)), torch.logit(self.p_fut.clamp(1e-4, 1 - 1e-4))

    def prior(self, side: torch.Tensor, t: int):
        b = min(t // self.bin_steps, self.p_now.shape[1] - 1)
        return self.p_now[side, b], self.p_fut[side, b]

    def init_state(self, batch: int, device) -> dict:
        return self._base_state(batch, device)

    def step(self, payload, response, side, state):
        b = min(state["t"] // self.bin_steps, self.logit_now.shape[1] - 1)
        return self.logit_now[side, b], self.logit_fut[side, b], self._book(response, state)


# ---------------------------------------------------------------------------------------------
class Persistence(ClassicalObserver):
    """Hold the last observed opponent regions, forgetting exponentially toward the time prior."""

    name = "last_observation"

    def __init__(self, prior: TimePrior, tau_now: float = 6.0, tau_fut: float = 4.0, hit: float = 0.9, det_threshold: float = 0.0):
        # ``det_threshold``: a region counts as sighted when its detection value exceeds this (0 for label-derived
        # counts; an operating point chosen on validation for probabilistic visual read-outs).
        self.prior_model, self.k = prior, prior.k
        self.tau_now, self.tau_fut, self.hit, self.det_threshold = tau_now, tau_fut, hit, det_threshold
        self.layout = token_layout(self.k)

    def init_state(self, batch: int, device) -> dict:
        state = self._base_state(batch, device)
        state["age"] = torch.full((batch, self.k), 1e4, device=device)
        return state

    def step(self, payload, response, side, state):
        new = self._book(response, state)
        got = (response == FRAME)[..., None]
        det = ((payload[..., self.layout["det"]].float() > self.det_threshold) & got).any(1)           # [B, K]
        age = torch.where(det, torch.zeros_like(state["age"]), state["age"] + 1)
        new["age"] = age
        p_now, p_fut = self.prior_model.prior(side, state["t"])
        q_now = p_now + (1 - p_now) * self.hit * torch.exp(-age / self.tau_now)
        q_fut = p_fut + (1 - p_fut) * self.hit * torch.exp(-(age + FORECAST_STEPS) / self.tau_fut)
        return torch.logit(q_now.clamp(1e-4, 1 - 1e-4)), torch.logit(q_fut.clamp(1e-4, 1 - 1e-4)), new


# ---------------------------------------------------------------------------------------------
class TransitionFilter(ClassicalObserver):
    """Discrete PHD-style filter over region intensities (expected opponents per region).

    predict : lambda <- survive(side, phase) * lambda @ A(side, phase)
    update  : for each purchased frame of a living camera in region c with yaw psi,
              lambda_r <- lambda_r * (1 - D[fov(r | pose), c, r]) ** miss_power + det_gain * detections_r
    output  : P(region occupied) = 1 - exp(-lambda_r); the forecast applies four more predict steps.
    """

    name = "transition_filter"

    def __init__(self, table: EpisodeTable, device="cpu", self_loop: float = 0.5, det_smoothing: float = 2.0, miss_power: float = 1.0,
                 det_threshold: float = 0.0, det_gain: float = 1.0):
        self.det_threshold = det_threshold                                    # see Persistence
        # ``det_gain``: intensity added per sighted opponent. With 1 (the textbook update) a region in which an opponent is
        # in view right now gets 1 - exp(-1) = 0.63; a larger gain lets a sighting count as near-certain (2.3 gives 0.90,
        # 3.5 gives 0.97). Chosen on validation like ``miss_power``; none of the fitted tables depends on either.
        self.det_gain = det_gain
        # ``miss_power`` tempers negative evidence: occlusion is strongly correlated between consecutive
        # 4 Hz frames and between nearby cameras, so treating every missed detection as independent
        # evidence empties regions far too quickly. It is a hyper-parameter chosen on validation.
        self.miss_power = miss_power
        self.k = k = int(table.k)
        self.layout = token_layout(k)
        self.device = torch.device(device)
        regions = RegionMap.load(table.map_name)
        centers = regions.centers.astype(np.float32)
        rows, eps, steps = _train_steps(table)
        side = (table.ep_side[eps] == 3).astype(np.int64)                    # observer side: 0 = T, 1 = CT
        phase = np.searchsorted(np.array(TIME_EDGES), steps, side="right") - 1
        n_phase = len(TIME_EDGES)

        # --- opponent motion and survival, from consecutive live steps of the same episode -------
        has_next = steps + 1 < table.ep_live[eps]
        cur, nxt = rows[has_next], rows[has_next] + 1
        s, ph = side[has_next], phase[has_next]
        trans = np.zeros((2, n_phase, k, k))
        alive_n = np.zeros((2, n_phase))
        stay_n = np.zeros((2, n_phase))
        region = table.enemy_region.astype(np.int64)
        for j in range(NUM_SLOTS):
            a0, a1 = region[cur, j] >= 0, region[nxt, j] >= 0
            np.add.at(alive_n, (s[a0], ph[a0]), 1.0)
            both = a0 & a1
            np.add.at(stay_n, (s[both], ph[both]), 1.0)
            np.add.at(trans, (s[both], ph[both], region[cur[both], j], region[nxt[both], j]), 1.0)
        trans += self_loop * np.eye(k)[None, None]
        trans /= trans.sum(-1, keepdims=True)
        survive = stay_n / np.maximum(alive_n, 1.0)

        # --- initial intensity ---------------------------------------------------------------------
        first = steps == 0
        init = np.zeros((2, k))
        for j in range(NUM_SLOTS):
            ok = first & (region[rows, j] >= 0)
            np.add.at(init, (side[ok], region[rows[ok], j]), 1.0)
        init /= np.maximum(np.bincount(side[first], minlength=2)[:, None], 1)

        # --- detection model D[fov, camera region, opponent region] ---------------------------------
        visible = (table.vis[rows] & VIS_VISIBLE) > 0                        # [n, cams, opponents]
        cam_alive, cam_region = table.cam_alive[rows], table.cam_region[rows].astype(np.int64)
        cam_pos, cam_yaw = table.cam_pos[rows], np.deg2rad(table.cam_yaw[rows])
        hits = np.zeros((2, k, k))
        tries = np.zeros((2, k, k))
        for c in range(NUM_SLOTS):
            for j in range(NUM_SLOTS):
                ok = cam_alive[:, c] & (region[rows, j] >= 0)
                r = region[rows[ok], j]
                fov = self._in_fov_np(cam_pos[ok, c], cam_yaw[ok, c], centers[r])
                np.add.at(tries, (fov, cam_region[ok, c], r), 1.0)
                np.add.at(hits, (fov, cam_region[ok, c], r), visible[ok, c, j].astype(np.float64))
        base = hits.sum((1, 2), keepdims=True) / np.maximum(tries.sum((1, 2), keepdims=True), 1.0)
        detect = (hits + det_smoothing * base) / (tries + det_smoothing)

        as_t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)  # noqa: E731
        self.A = as_t(trans * survive[..., None, None])                      # [2, P, K, K], rows sum to the survival rate
        self.A4 = torch.linalg.matrix_power(self.A, FORECAST_STEPS)
        self.init = as_t(init)
        self.detect = as_t(detect).clamp(0.0, 0.98)
        self.centers = as_t(centers)
        self.edges = torch.as_tensor(TIME_EDGES, device=self.device)
        self.fit_summary = {"survive_per_step": survive.tolist(), "mean_detect_in_fov": float(base[1, 0, 0]), "mean_detect_out_fov": float(base[0, 0, 0]),
                            "self_transition_mean": float(np.mean([np.trace(trans[a, b]) / k for a in range(2) for b in range(n_phase)]))}

    @staticmethod
    def _in_fov_np(pos: np.ndarray, yaw: np.ndarray, target: np.ndarray) -> np.ndarray:
        delta = target[:, :2] - pos[:, :2]
        dist = np.hypot(delta[:, 0], delta[:, 1])
        bearing = np.arctan2(delta[:, 1], delta[:, 0])
        off = np.abs((bearing - yaw + np.pi) % (2 * np.pi) - np.pi)
        return ((off < np.deg2rad(HALF_FOV_DEG)) | (dist < NEAR_UNITS)).astype(np.int64)

    def _in_fov(self, pos: torch.Tensor, sin_yaw: torch.Tensor, cos_yaw: torch.Tensor) -> torch.Tensor:
        """pos [M, 3] world units, yaw as sin/cos [M] -> long [M, K]: is each region centre inside the view cone."""
        delta = self.centers[None, :, :2] - pos[:, None, :2]
        dist = delta.norm(dim=-1)
        forward = torch.stack([cos_yaw, sin_yaw], -1)[:, None, :]
        cos_off = (delta * forward).sum(-1) / dist.clamp_min(1e-3)
        return ((cos_off > np.cos(np.deg2rad(HALF_FOV_DEG))) | (dist < NEAR_UNITS)).long()

    def _phase(self, t: int) -> int:
        return int(np.searchsorted(np.array(TIME_EDGES), t, side="right") - 1)

    def init_state(self, batch: int, device) -> dict:
        state = self._base_state(batch, device)
        state["lam"] = None                                                   # set from the side on the first step
        return state

    def memory_vector(self, state: dict) -> torch.Tensor:
        lam = state.get("lam")
        return torch.zeros(state["stale"].shape[0], self.k, device=state["stale"].device) if lam is None else lam

    def step(self, payload, response, side, state):
        new = self._book(response, state)
        t = state["t"]
        phase = self._phase(t)
        if state.get("lam") is None:
            lam = self.init[side]
        else:
            lam = torch.einsum("bk,bkj->bj", state["lam"], self.A[side, self._phase(t - 1)])
        L = self.layout
        payload = payload.float()
        alive = (response == FRAME) & (payload[..., L["alive"]] > 0.5)        # purchased frame of a living camera
        if alive.any():
            b_idx, slot = alive.nonzero(as_tuple=True)
            tok = payload[b_idx, slot]
            cam_region = tok[:, L["own"]].argmax(-1)
            pos = tok[:, L["pos"]] * torch.as_tensor(POS_SCALE, device=tok.device)
            fov = self._in_fov(pos, tok[:, L["yaw"]][:, 0], tok[:, L["yaw"]][:, 1])          # [M, K]
            p_detect = self.detect[fov, cam_region[:, None].expand_as(fov), torch.arange(self.k, device=tok.device)[None].expand_as(fov)]
            log_miss = torch.zeros_like(lam).index_add_(0, b_idx, torch.log1p(-p_detect))
            # Detections of the same opponent by several cameras should not add up: keep the largest count per region.
            per_slot = torch.zeros(lam.shape[0], NUM_SLOTS, self.k, device=lam.device)
            det = tok[:, L["det"]]
            per_slot[b_idx, slot] = det * (det > self.det_threshold)
            lam = lam * torch.exp(self.miss_power * log_miss) + self.det_gain * per_slot.max(1).values
        new["lam"] = lam
        lam_fut = torch.einsum("bk,bkj->bj", lam, self.A4[side, phase])
        p_now = (1 - torch.exp(-lam)).clamp(1e-4, 1 - 1e-4)
        p_fut = (1 - torch.exp(-lam_fut)).clamp(1e-4, 1 - 1e-4)
        return torch.logit(p_now), torch.logit(p_fut), new
