"""World-state observers: frame-only, short-window and recurrent memory.

All variants consume exactly the same per-step input built from the paid
query responses of the current decision step, so that memory is the only
difference between them:

    x_t = [ token(slot 0) ... token(slot 4) | staleness(5) | known-dead(5) | time features | side ]

``token(slot)`` is an embedding of the response code (not queried / frame /
unavailable / deleted) plus, for a returned frame, an encoding of its payload.
Outputs are per-region logits for current occupancy and occupancy one second
ahead (marginal probabilities, not a joint posterior).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from cs2ab.replay.env import FRAME, NUM_SLOTS, UNAVAILABLE

DELETED = 3                      # purchased frame withheld by an evidence-removal control
NUM_RESPONSES = 4
TIME_PERIODS = (8.0, 16.0, 32.0, 64.0, 128.0)
GRID_HZ = 4.0


@dataclass
class ObserverConfig:
    obs_dim: int
    k: int = 64
    obs_tokens: int = 1            # payload = obs_tokens x (obs_dim // obs_tokens)
    slot_dim: int = 128
    hidden: int = 384
    layers: int = 1
    memory: str = "gru"            # "gru" | "frame" | "window"
    window: int = 8                # steps of history for memory="window"
    dropout: float = 0.1
    payload_dropout: float = 0.0   # input feature dropout on frozen visual features
    prior_bins: int = 0            # > 0: add the fitted side/time prior logits as a fixed output offset
    prior_bin_steps: int = 8
    trace_taus: tuple = ()         # evidence memory: time constants (decision steps) of the leaky-max traces; () disables it
    evidence_dim: int = 0          # evidence channels per frame (default 2 * k)
    evidence_gain: float = 1.0     # fixed gain on the raw-payload read-in of the evidence channels
    readout_gain: float = 1.0      # fixed gain on the trace read-out
    trace_dropout: float = 0.0     # dropout on the traces before the read-out (training only)
    det_start: int = -1            # >= 0: payload columns [det_start, det_start + k) hold per-region sighting values; the
                                   # evidence memory then STARTS as a persistence rule on them (and is trained from there)


def time_features(step: torch.Tensor) -> torch.Tensor:
    """Elapsed-time features from the public step counter. step: [...] long -> [..., 12]."""
    seconds = step.float() / GRID_HZ
    feats = [seconds / 60.0, (seconds / 60.0) ** 2]
    for period in TIME_PERIODS:
        feats += [torch.sin(2 * math.pi * seconds / period), torch.cos(2 * math.pi * seconds / period)]
    return torch.stack(feats, -1)


class PayloadEncoder(nn.Module):
    def __init__(self, cfg: ObserverConfig):
        super().__init__()
        self.tokens = cfg.obs_tokens
        token_dim = cfg.obs_dim // cfg.obs_tokens
        self.drop_in = nn.Dropout(cfg.payload_dropout)
        self.proj = nn.Sequential(nn.Linear(token_dim, cfg.slot_dim), nn.GELU())
        if self.tokens > 1:
            self.query = nn.Parameter(torch.randn(1, 1, cfg.slot_dim) * 0.02)
            self.position = nn.Parameter(torch.zeros(1, self.tokens, cfg.slot_dim))
            self.attn = nn.MultiheadAttention(cfg.slot_dim, 4, batch_first=True)
            self.norm = nn.LayerNorm(cfg.slot_dim)
        self.out = nn.Sequential(nn.Linear(cfg.slot_dim, cfg.slot_dim), nn.GELU(), nn.Linear(cfg.slot_dim, cfg.slot_dim))

    def forward(self, payload: torch.Tensor) -> torch.Tensor:
        """payload [M, D] -> [M, slot_dim]."""
        payload = self.drop_in(payload)
        if self.tokens == 1:
            return self.out(self.proj(payload))
        tokens = self.proj(payload.view(payload.shape[0], self.tokens, -1)) + self.position
        pooled, _ = self.attn(self.query.expand(len(tokens), -1, -1), self.norm(tokens), self.norm(tokens), need_weights=False)
        return self.out(pooled[:, 0] + tokens.mean(1))


class BeliefObserver(nn.Module):
    def __init__(self, cfg: ObserverConfig):
        super().__init__()
        self.cfg = cfg
        self.payload = PayloadEncoder(cfg)
        self.response = nn.Embedding(NUM_RESPONSES, cfg.slot_dim)
        self.side = nn.Embedding(2, 8)
        in_dim = NUM_SLOTS * cfg.slot_dim + NUM_SLOTS * 2 + 2 + 2 * len(TIME_PERIODS) + 8
        self.inp = nn.Sequential(nn.Linear(in_dim, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout))
        if cfg.memory in ("gru", "window"):
            self.rnn = nn.GRU(cfg.hidden, cfg.hidden, num_layers=cfg.layers, batch_first=True)
        elif cfg.memory == "frame":
            self.rnn = None
            self.mix = nn.Sequential(nn.Linear(cfg.hidden, cfg.hidden), nn.GELU())
        else:
            raise ValueError(cfg.memory)
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, 2 * cfg.k))
        if cfg.prior_bins > 0:
            # Side/time prior logits fitted on training episodes (see baselines.priors.TimePrior); the network
            # learns the evidence-driven deviation from it.
            self.register_buffer("prior_logits", torch.zeros(2, cfg.prior_bins, 2 * cfg.k))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        self.n_traces = len(cfg.trace_taus)
        if self.n_traces:
            # Evidence memory. Every purchased frame is read into `n_ev` evidence channels in [0, 1]; the channels are
            # held by leaky-max traces with fixed time constants (a rare sighting is written once and decays on a
            # known clock instead of having to survive in the recurrent state), and the traces add to the output
            # logits through one linear map (log-odds of independent evidence add).
            # A sighting must move a region's log-odds by many units, through weights that an adaptive optimiser
            # moves by at most the learning rate per step; the fixed gain puts that swing within reach without a
            # larger learning rate for the rest of the network.
            self.n_ev = cfg.evidence_dim or 2 * cfg.k
            self.evidence = nn.Linear(cfg.slot_dim, self.n_ev)
            nn.init.constant_(self.evidence.bias, -4.0)
            self.evidence_raw = nn.Linear(cfg.obs_dim, self.n_ev, bias=False) if cfg.obs_tokens == 1 else None
            self.register_buffer("trace_log_decay", -1.0 / torch.tensor(cfg.trace_taus, dtype=torch.float32))
            self.trace_readout = nn.Linear(self.n_traces * self.n_ev, 2 * cfg.k)
            nn.init.normal_(self.trace_readout.weight, std=0.01)
            nn.init.zeros_(self.trace_readout.bias)
            self.trace_drop = nn.Dropout(cfg.trace_dropout)
            if cfg.det_start >= 0 and self.evidence_raw is not None and self.n_ev >= cfg.k:
                self._init_as_persistence()

    def _init_as_persistence(self) -> None:
        """Start the evidence memory at a hand-written rule: channel r = "a purchased frame shows an opponent in region r",
        and a sighting raises the log-odds of the same region, fading over the trace time constants.

        Only an initialisation: every weight involved stays trainable, and the remaining channels start empty.
        """
        cfg, k = self.cfg, self.cfg.k
        bumps = {0.25: 3.0, 4.0: 2.0, 16.0: 1.5, 64.0: 0.5}                      # log-odds added per fully active trace
        with torch.no_grad():
            self.evidence.weight.zero_()
            self.evidence_raw.weight.zero_()
            region = torch.arange(k)
            self.evidence_raw.weight[region, cfg.det_start + region] = 8.0 / cfg.evidence_gain     # sigmoid(8 x - 4): on at x = 1
            weight = self.trace_readout.weight.view(2 * k, self.n_traces, self.n_ev)
            weight.zero_()
            for j, tau in enumerate(cfg.trace_taus):
                bump = bumps.get(float(tau), 0.0) / cfg.readout_gain
                weight[region, j, region] = bump                                      # current occupancy
                weight[k + region, j, region] = bump * (0.5 if tau < 1 else 1.0)      # one second ahead: the freshest trace counts less

    def set_prior(self, prior) -> None:
        """Copy a fitted TimePrior's logit tables into the offset buffer."""
        table = torch.cat([prior.logit_now, prior.logit_fut], -1)
        if table.shape != self.prior_logits.shape:
            raise ValueError(f"prior table {tuple(table.shape)} does not match config {tuple(self.prior_logits.shape)}")
        self.prior_logits.copy_(table)

    def _offset(self, side: torch.Tensor, step: torch.Tensor):
        """side [B], step [B] or [B, T] -> prior logits [..., 2K] (zeros when no prior is configured)."""
        if self.cfg.prior_bins <= 0:
            return 0.0
        bins = (step // self.cfg.prior_bin_steps).clamp(max=self.cfg.prior_bins - 1)
        side = side if step.dim() == 1 else side[:, None].expand_as(step)
        return self.prior_logits[side, bins]

    # ---- shared input construction ------------------------------------------------------------
    def tokens(self, payload: torch.Tensor, response: torch.Tensor, with_evidence: bool = False):
        """payload [..., 5, D], response [..., 5] -> slot tokens [..., 5, slot_dim].

        With ``with_evidence`` also returns the per-slot evidence read-out [..., 5, n_ev] (float32, zero for
        slots that returned no frame).
        """
        resp = response.long()
        out = self.response(resp)
        got = resp == FRAME
        evidence = torch.zeros(*resp.shape, self.n_ev, device=resp.device) if with_evidence else None
        if got.any():
            raw = payload[got]
            if raw.dtype != torch.float32 and not torch.is_autocast_enabled():
                raw = raw.float()                      # half-precision feature caches outside an autocast region
            encoded = self.payload(raw)
            out = out.clone()
            out[got] = out[got] + encoded.to(out.dtype)
            if with_evidence:
                z = self.evidence(encoded).float()
                if self.evidence_raw is not None:
                    z = z + self.cfg.evidence_gain * self.evidence_raw(raw.to(encoded.dtype)).float()
                evidence[got] = torch.sigmoid(z)
        return (out, evidence) if with_evidence else out

    def step_input(self, payload, response, stale, dead, step, side):
        """Build x for any leading shape. stale/dead [..., 5], step [...], side [B] or [...].

        Returns ``(x, evidence)``; ``evidence`` [..., 5, n_ev] is None when the evidence memory is disabled.
        """
        evidence = None
        if self.n_traces:
            tokens, evidence = self.tokens(payload, response, with_evidence=True)
        else:
            tokens = self.tokens(payload, response)
        tokens = tokens.flatten(-2)
        side_emb = self.side(side)
        while side_emb.dim() < tokens.dim():
            side_emb = side_emb.unsqueeze(1)
        side_emb = side_emb.expand(*tokens.shape[:-1], -1)
        stale_feat = torch.log1p(stale.float()) / 5.0
        x = torch.cat([tokens, stale_feat, dead.float(), time_features(step), side_emb], -1)
        return self.inp(x), evidence

    def _traces_open_loop(self, evidence: torch.Tensor) -> torch.Tensor:
        """evidence [B, T, n_ev] in [0, 1] -> leaky-max traces [B, T, J, n_ev] (same recursion as ``step``).

        m_t = max(e_t, decay * m_{t-1}) = max_{s <= t} e_s * decay^(t-s), evaluated in the log domain with a
        cumulative maximum so that no Python loop over time is needed.
        """
        T = evidence.shape[1]
        steps = torch.arange(T, device=evidence.device, dtype=torch.float32)[None, :, None, None]
        log_decay = self.trace_log_decay[None, None, :, None]
        log_e = torch.log(evidence.float().clamp_min(1e-9))[:, :, None, :]
        return torch.exp((log_e - steps * log_decay).cummax(1).values + steps * log_decay)

    @staticmethod
    def bookkeeping(response: torch.Tensor):
        """Staleness and known-dead flags implied by the response history (open-loop, [B, T, 5]).

        ``stale[t]``: steps since the slot last returned a frame, counting the current response.
        ``dead[t]``: the slot has returned UNAVAILABLE at or before step t (it never recovers).
        """
        B, T, S = response.shape
        got = response == FRAME
        idx = torch.arange(T, device=response.device)[None, :, None].expand(B, T, S)
        last = torch.where(got, idx, torch.full_like(idx, -1)).cummax(1).values
        stale = torch.where(last >= 0, idx - last, idx + 1)
        dead = (response == UNAVAILABLE).cummax(1).values
        return stale, dead

    # ---- open-loop (teacher-forced schedule) ---------------------------------------------------
    def forward(self, payload, response, side, h0=None, return_hidden: bool = False):
        """payload [B,T,5,D], response [B,T,5], side [B] -> logits_now, logits_fut [B,T,K]."""
        B, T = response.shape[:2]
        stale, dead = self.bookkeeping(response)
        step = torch.arange(T, device=response.device)[None, :].expand(B, T)
        x, evidence = self.step_input(payload, response, stale, dead, step, side)
        if self.cfg.memory == "gru":
            hidden, _ = self.rnn(x, h0)
        elif self.cfg.memory == "frame":
            hidden = self.mix(x)
        else:
            W = self.cfg.window
            padded = torch.cat([x.new_zeros(B, W - 1, x.shape[-1]), x], 1)
            windows = padded.unfold(1, W, 1).permute(0, 1, 3, 2).reshape(B * T, W, -1)
            _, last = self.rnn(windows)
            hidden = last[-1].view(B, T, -1)
        logits = self.head(hidden).float() + self._offset(side, step)
        if self.n_traces:
            with torch.autocast("cuda", enabled=False):
                traces = self._traces_open_loop(evidence.max(-2).values)
                logits = logits + self.cfg.readout_gain * self.trace_readout(self.trace_drop(traces.flatten(-2)))
        out = (logits[..., : self.cfg.k], logits[..., self.cfg.k:])
        return (*out, hidden) if return_hidden else out

    # ---- closed-loop stepping ---------------------------------------------------------------------
    def init_state(self, batch: int, device) -> dict:
        cfg = self.cfg
        state = {
            "t": 0,
            "stale": torch.zeros(batch, NUM_SLOTS, dtype=torch.long, device=device),
            "seen": torch.zeros(batch, NUM_SLOTS, dtype=torch.bool, device=device),
            "dead": torch.zeros(batch, NUM_SLOTS, dtype=torch.bool, device=device),
        }
        if cfg.memory == "gru":
            state["h"] = torch.zeros(cfg.layers, batch, cfg.hidden, device=device)
        elif cfg.memory == "window":
            state["buf"] = torch.zeros(batch, cfg.window, cfg.hidden, device=device)
        if self.n_traces:
            state["trace"] = torch.zeros(batch, self.n_traces, self.n_ev, device=device)
            state["slot_trace"] = torch.zeros(batch, NUM_SLOTS, self.n_traces, device=device)     # per camera: strongest evidence it delivered
        return state

    @staticmethod
    def clone_state(state: dict) -> dict:
        return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in state.items()}

    @property
    def memory_dim(self) -> int:
        extra = self.n_traces * (self.n_ev + NUM_SLOTS) if self.n_traces else 0
        return self.cfg.hidden + extra

    def memory_vector(self, state: dict) -> torch.Tensor:
        """The pre-query memory a selector may read: [B, memory_dim] (recurrent state, evidence traces)."""
        if self.cfg.memory == "gru":
            core = state["h"][-1]
        elif self.cfg.memory == "window":
            core = state["buf"][:, -1]
        else:
            core = torch.zeros(state["stale"].shape[0], self.cfg.hidden, device=state["stale"].device)
        if not self.n_traces:
            return core
        return torch.cat([core.float(), state["trace"].flatten(1), state["slot_trace"].flatten(1)], -1)

    def step(self, payload, response, side, state: dict):
        """One decision step. payload [B,5,D], response [B,5]. Returns logits_now, logits_fut, new_state."""
        got = response == FRAME
        t = state["t"]
        # Same definition as bookkeeping(): steps since the last returned frame, counting this response.
        seen = state["seen"] | got
        stale = torch.where(got, torch.zeros_like(state["stale"]), state["stale"] + 1)
        dead = state["dead"] | (response == UNAVAILABLE)
        step = torch.full((response.shape[0],), t, device=response.device, dtype=torch.long)
        x, evidence = self.step_input(payload, response, stale, dead, step, side)
        new_state = {"t": t + 1, "stale": stale, "seen": seen, "dead": dead}
        if self.cfg.memory == "gru":
            out, h = self.rnn(x[:, None], state["h"].to(x.dtype))
            hidden = out[:, 0]
            new_state["h"] = h.float()
        elif self.cfg.memory == "frame":
            hidden = self.mix(x)
        else:
            buf = torch.cat([state["buf"][:, 1:].to(x.dtype), x[:, None]], 1)
            _, last = self.rnn(buf)
            hidden = last[-1]
            new_state["buf"] = buf.float()
        logits = self.head(hidden).float() + self._offset(side, step)
        if self.n_traces:
            with torch.autocast("cuda", enabled=False):
                decay = torch.exp(self.trace_log_decay)
                trace = torch.maximum(evidence.max(1).values[:, None, :], state["trace"] * decay[None, :, None])
                slot_trace = torch.maximum(evidence.max(-1).values[:, :, None], state["slot_trace"] * decay[None, None, :])
                logits = logits + self.cfg.readout_gain * self.trace_readout(self.trace_drop(trace.flatten(1)))
            new_state["trace"], new_state["slot_trace"] = trace, slot_trace
        return logits[..., : self.cfg.k], logits[..., self.cfg.k:], new_state

    def describe(self) -> dict:
        return {"config": asdict(self.cfg), "parameters": sum(p.numel() for p in self.parameters())}
