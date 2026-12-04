"""Budgeted replay environment implementing the observation contract.

One decision step (4 Hz):
  1. the observer propagates its memory using elapsed time;
  2. the policy selects camera slots from that memory only;
  3. :meth:`BudgetedReplay.query` returns ONLY the selected current recorded frames;
  4. the observer updates its memory and outputs probabilities;
  5. a separate evaluator (``cs2ab.evaluation``) reads private state and scores the output.

What a policy can ever receive from this module:
  * the payload of a camera slot it paid for at the current step, or an
    ``UNAVAILABLE`` response if that camera has no recorded frame (charged the same);
  * nothing about unselected slots: their payload is returned as zeros and their
    response code is ``NOT_QUERIED`` regardless of whether a frame exists.

The recorded match never changes with the queries, so two policies can be
compared on exactly the same evolving world.

Privileged access (all current frames at once) exists for two declared uses
only: supervised gain-label generation on TRAINING episodes
(``mode="label_generation"``) and hindsight diagnostics that are reported as
non-executable (``mode="oracle_diagnostic"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from cs2ab.data_adapter.episodes import SPLIT_CODE, EpisodeTable

NOT_QUERIED, FRAME, UNAVAILABLE = 0, 1, 2
NUM_SLOTS = 5
MODES = ("deploy", "label_generation", "oracle_diagnostic")


@dataclass
class CostLedger:
    """Per-episode accounting of what was paid for."""

    paid: torch.Tensor            # camera queries charged
    valid: torch.Tensor           # queries that returned a frame
    steps: torch.Tensor           # decision steps elapsed inside the episode
    privileged_peeks: int = 0     # number of all-camera peeks (never zero-cost in reports)
    trace: list = field(default_factory=list)

    def summary(self) -> dict:
        steps = self.steps.sum().item()
        return {
            "paid_queries": int(self.paid.sum().item()),
            "valid_frames": int(self.valid.sum().item()),
            "decision_steps": int(steps),
            "paid_per_step": float(self.paid.sum().item() / max(steps, 1)),
            "valid_per_step": float(self.valid.sum().item() / max(steps, 1)),
            "privileged_peeks": int(self.privileged_peeks),
        }


class ReplayStore:
    """Private recordings of one map for one observation modality.

    ``payload`` is a ``[N, 5, D]`` tensor aligned with the episode table's step
    axis and camera slots. It is deliberately not a public attribute: model and
    policy code receive observations only through :class:`BudgetedReplay` or
    the open-loop bulk reader :meth:`gather_open_loop`.
    """

    def __init__(self, table: EpisodeTable, payload: torch.Tensor, name: str, device: str | torch.device = "cpu"):
        if payload.shape[0] != len(table.avail) or payload.shape[1] != NUM_SLOTS:
            raise ValueError("payload must be [N, 5, D] aligned with the episode table")
        self.table = table
        self.name = name
        self.device = torch.device(device)
        self.dim = int(payload.shape[-1])
        self.__payload = payload.to(self.device)
        self.__avail = torch.as_tensor(table.avail, dtype=torch.bool, device=self.device)
        self.offsets = torch.as_tensor(table.ep_offset[:-1], dtype=torch.long, device=self.device)
        self.lengths = torch.as_tensor(table.ep_len, dtype=torch.long, device=self.device)
        self.sides = torch.as_tensor(table.ep_side, dtype=torch.long, device=self.device)
        self.splits = torch.as_tensor(table.ep_split, dtype=torch.long, device=self.device)

    # ---- declared static context (allowed inputs) -------------------------------------------------
    def static_context(self, episodes: torch.Tensor) -> dict:
        """Map id is implied by the store; the team side is declared static context."""
        return {"side": (self.sides[episodes] == 3).long()}  # 0 = T observer, 1 = CT observer

    # ---- contract-safe readers --------------------------------------------------------------------
    def _read(self, episodes: torch.Tensor, steps: torch.Tensor, choice: torch.Tensor):
        """episodes [B], steps [B] or [B,T], choice bool [..., 5] -> payload [..., 5, D], response [..., 5]."""
        lengths = self.lengths[episodes]
        offsets = self.offsets[episodes]
        if steps.dim() == 2:
            lengths, offsets = lengths[:, None], offsets[:, None]
        inside = steps < lengths
        index = offsets + torch.minimum(steps, lengths - 1)
        avail = self.__avail[index] & inside[..., None]
        queried = choice & inside[..., None]
        response = torch.where(queried, torch.where(avail, FRAME, UNAVAILABLE), NOT_QUERIED).to(torch.uint8)
        got = response == FRAME
        payload = self.__payload[index].float() * got[..., None]
        return payload, response, inside

    def gather_open_loop(self, episodes: torch.Tensor, schedule: torch.Tensor):
        """Bulk replay of an OPEN-LOOP schedule ``[B, T, 5]`` (chosen without seeing any observation).

        Open-loop schedules cannot depend on observations, so returning all scheduled
        frames at once is equivalent to stepping the environment.
        """
        steps = torch.arange(schedule.shape[1], device=self.device)[None, :].expand(schedule.shape[0], -1)
        payload, response, inside = self._read(episodes, steps, schedule.to(self.device))
        return payload, response, inside

    def _peek_all(self, episodes: torch.Tensor, step: int):
        steps = torch.full_like(episodes, step)
        choice = torch.ones(len(episodes), NUM_SLOTS, dtype=torch.bool, device=self.device)
        return self._read(episodes, steps, choice)


class BudgetedReplay:
    """Closed-loop paid query API over a batch of episodes."""

    def __init__(self, store: ReplayStore, episodes, budget: int, mode: str = "deploy", record_trace: bool = False,
                 slot_perm: torch.Tensor | None = None, sequential: bool = False):
        """``slot_perm`` [B, 5]: optional re-labelling of the anonymous camera slots; presented slot ``i``
        is recorded slot ``slot_perm[b, i]``. Slot numbers carry no meaning, so any permutation is a valid
        episode (used for augmentation and for the camera-ID permutation test)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.store = store
        self.episodes = torch.as_tensor(np.asarray(episodes), dtype=torch.long, device=store.device)
        self.slot_perm = None if slot_perm is None else slot_perm.to(store.device).long()
        self.sequential = bool(sequential)
        if mode == "label_generation" and not bool((store.splits[self.episodes] == SPLIT_CODE["train"]).all()):
            raise PermissionError("gain labels may only be generated from TRAINING episodes")
        self.budget = int(budget)
        self.mode = mode
        self.t = 0
        self.max_steps = int(store.lengths[self.episodes].max().item())
        self._queried = False
        self._spent = torch.zeros(len(self.episodes), NUM_SLOTS, dtype=torch.bool, device=store.device)
        self._record = record_trace
        zeros = torch.zeros(len(self.episodes), dtype=torch.long, device=store.device)
        self.ledger = CostLedger(paid=zeros.clone(), valid=zeros.clone(), steps=zeros.clone())

    @property
    def batch(self) -> int:
        return len(self.episodes)

    @property
    def done(self) -> bool:
        return self.t >= self.max_steps

    def static_context(self) -> dict:
        return self.store.static_context(self.episodes)

    def active(self) -> torch.Tensor:
        """Which episodes are still running at the current step (public: the clock is public)."""
        return self.t < self.store.lengths[self.episodes]

    def query(self, choice: torch.Tensor):
        """Pay for the selected slots of the current step. ``choice``: bool ``[B, 5]``.

        Returns ``(payload [B, 5, D], response [B, 5])``. One call per step under the default contract
        (all cameras of a step are chosen before any current frame is returned). A second call in the
        same step is accepted only in ``sequential`` use: it must stay within the remaining budget of
        the step and may not re-query a slot.
        """
        choice = choice.to(self.store.device).bool()
        if choice.shape != (self.batch, NUM_SLOTS):
            raise ValueError("choice must be [B, 5]")
        if self._queried:
            if not self.sequential:
                raise RuntimeError("only one query call per decision step")
            if bool((choice & self._spent).any()):
                raise ValueError("a slot may be queried only once per step")
        if int((choice | self._spent).sum(1).max().item()) > self.budget:
            raise ValueError(f"query exceeds the budget of {self.budget} cameras per step")
        self._spent = self._spent | choice
        first_call = not self._queried
        steps = torch.full_like(self.episodes, self.t)
        payload, response, inside = self.store._read(self.episodes, steps, self._to_recorded(choice))
        payload, response = self._to_presented(payload, response)
        self.ledger.paid += (response != NOT_QUERIED).sum(1)
        self.ledger.valid += (response == FRAME).sum(1)
        if first_call:
            self.ledger.steps += inside.long()
        if self._record:
            if first_call:
                self.ledger.trace.append(response.cpu().numpy().copy())
            else:
                self.ledger.trace[-1] = np.maximum(self.ledger.trace[-1], response.cpu().numpy())
        self._queried = True
        return payload, response

    def advance(self) -> None:
        if not self._queried:
            # A step with no purchase is legal; it is still a decision step.
            self.ledger.steps += self.active().long()
            if self._record:
                self.ledger.trace.append(np.zeros((self.batch, NUM_SLOTS), dtype=np.uint8))
        self.t += 1
        self._queried = False
        self._spent = torch.zeros_like(self._spent)

    def peek_all(self):
        """All five current frames. Privileged: label generation or hindsight diagnostics only."""
        if self.mode == "deploy":
            raise PermissionError("peek_all is forbidden in deploy mode (unselected current frames are private)")
        self.ledger.privileged_peeks += 1
        payload, response, _ = self.store._peek_all(self.episodes, self.t)
        return self._to_presented(payload, response)

    def peek_ahead(self, steps_ahead: int):
        """All five frames ``steps_ahead`` steps in the future. Privileged: counterfactual branches only."""
        if self.mode == "deploy":
            raise PermissionError("peek_ahead is forbidden in deploy mode (future frames are private)")
        self.ledger.privileged_peeks += 1
        payload, response, _ = self.store._peek_all(self.episodes, self.t + int(steps_ahead))
        return self._to_presented(payload, response)

    # ---- slot re-labelling ------------------------------------------------------------------------
    def _to_recorded(self, choice: torch.Tensor) -> torch.Tensor:
        if self.slot_perm is None:
            return choice
        return torch.zeros_like(choice).scatter(1, self.slot_perm, choice)

    def _to_presented(self, payload: torch.Tensor, response: torch.Tensor):
        if self.slot_perm is None:
            return payload, response
        return payload.gather(1, self.slot_perm[:, :, None].expand(-1, -1, payload.shape[-1])), response.gather(1, self.slot_perm)
