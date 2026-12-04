"""Observer training on open-loop schedules (teacher-forced acquisition traces).

The observer is trained with unweighted proper losses (binary cross-entropy for current
occupancy and for occupancy one second ahead) on live steps of TRAINING episodes, under a
mixture of randomized and round-robin camera schedules, with missing-frame corruption so that
evidence-removal tokens are in distribution. Checkpoint selection uses validation episodes.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cs2ab.baselines import schedules as S
from cs2ab.evaluation.metrics import episode_targets
from cs2ab.models.observer import DELETED, BeliefObserver, ObserverConfig
from cs2ab.replay.env import FRAME, ReplayStore


@dataclass
class TrainConfig:
    steps: int = 3000
    batch: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup: int = 100
    grad_clip: float = 1.0
    delete_prob: float = 0.2          # share of episodes receiving missing-frame corruption
    delete_frac_max: float = 0.6      # per corrupted episode, up to this share of purchased frames is withheld
    schedule: str = "mixture"         # "mixture" | "all" | "rr1" | "random1"
    permute_slots: bool = True        # re-randomise the anonymous camera slots of every sampled episode
    eval_every: int = 250
    seed: int = 0
    amp: bool = True
    patience: int = 0                 # > 0: stop once the validation score has not improved for this many steps


def make_schedule(kind: str, B: int, T: int, device, generator: torch.Generator) -> torch.Tensor:
    if kind == "mixture":
        return S.training_mixture(B, T, device=device, generator=generator)
    if kind == "all":
        return S.all_schedule(B, T, device=device)
    if kind == "rr1":
        phase = torch.randint(0, 5, (B,), generator=generator)
        return S.round_robin_schedule(B, T, k=1, device=device, phase=phase)
    if kind == "rr2":
        phase = torch.randint(0, 5, (B,), generator=generator)
        return S.round_robin_schedule(B, T, k=2, device=device, phase=phase)
    if kind == "random1":
        return S.random_schedule(B, T, k=1, device=device, generator=generator)
    if kind == "none":
        return S.none_schedule(B, T, device=device)
    raise ValueError(kind)


def masked_bce(logit_now, logit_fut, targets) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean per-cell binary cross-entropy over live steps (now, one-second forecast)."""
    k = logit_now.shape[-1]
    bn = F.binary_cross_entropy_with_logits(logit_now.float(), targets.y_now, reduction="none").sum(-1)
    bf = F.binary_cross_entropy_with_logits(logit_fut.float(), targets.y_fut, reduction="none").sum(-1)
    now = (bn * targets.m_now).sum() / (targets.m_now.sum().clamp_min(1) * k)
    fut = (bf * targets.m_fut).sum() / (targets.m_fut.sum().clamp_min(1) * k)
    return now, fut


@torch.no_grad()
def open_loop_scores(observer: BeliefObserver, store: ReplayStore, episodes, kind: str, seed: int = 1234, batch: int = 256) -> dict:
    """Validation scores under a fixed open-loop schedule family (deterministic given ``seed``)."""
    observer.eval()
    table, device = store.table, store.device
    gen = torch.Generator().manual_seed(seed)
    episodes = np.asarray(episodes)
    tot = {"bce_now": 0.0, "bce_fut": 0.0, "brier_now": 0.0, "brier_fut": 0.0, "n_now": 0.0, "n_fut": 0.0}
    for lo in range(0, len(episodes), batch):
        eps = episodes[lo: lo + batch]
        T = int(table.ep_len[eps].max())
        targets = episode_targets(table, eps, device=device, max_len=T)
        schedule = make_schedule(kind, len(eps), T, device, gen)
        ep_t = torch.as_tensor(eps, device=device)
        payload, response, _ = store.gather_open_loop(ep_t, schedule)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            ln, lf = observer(payload, response, store.static_context(ep_t)["side"])
        ln, lf = ln.float(), lf.float()
        mn, mf = targets.m_now[..., None].float(), targets.m_fut[..., None].float()
        tot["bce_now"] += float((F.binary_cross_entropy_with_logits(ln, targets.y_now, reduction="none") * mn).sum())
        tot["bce_fut"] += float((F.binary_cross_entropy_with_logits(lf, targets.y_fut, reduction="none") * mf).sum())
        tot["brier_now"] += float((((torch.sigmoid(ln) - targets.y_now) ** 2) * mn).sum())
        tot["brier_fut"] += float((((torch.sigmoid(lf) - targets.y_fut) ** 2) * mf).sum())
        tot["n_now"] += float(mn.sum()) * ln.shape[-1]
        tot["n_fut"] += float(mf.sum()) * ln.shape[-1]
    return {"logloss_now": tot["bce_now"] / tot["n_now"], "logloss_fut": tot["bce_fut"] / tot["n_fut"],
            "brier_now": tot["brier_now"] / tot["n_now"], "brier_fut": tot["brier_fut"] / tot["n_fut"]}


VAL_PANEL = ("rr1", "random1", "rr2", "all")


def train_observer(store: ReplayStore, cfg: ObserverConfig, tc: TrainConfig, *, val_panel=VAL_PANEL, verbose: bool = True,
                   init: BeliefObserver | None = None, traces: dict | None = None, prior=None, keep_start: bool = False):
    """Train an observer. Returns ``(observer, history)`` with the best-validation weights loaded.

    ``traces``: optional ``{"episodes": [M], "schedule": [M, T, 5] bool}`` of recorded closed-loop
    acquisition traces on training episodes; when given, half of every batch replays them
    (fine-tuning toward a selector's own acquisition distribution).
    ``keep_start``: the starting weights are scored on validation too and kept when no later checkpoint is
    better, so a fine-tuned observer is never worse on its validation panel than the one it started from.
    """
    table, device = store.table, store.device
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    gen = torch.Generator().manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    observer = init if init is not None else BeliefObserver(cfg)
    observer = observer.to(device)
    if init is None and cfg.prior_bins > 0:
        if prior is None:
            raise ValueError("cfg.prior_bins > 0 requires a fitted TimePrior")
        observer.set_prior(prior)
    decay, no_decay = [], []
    for name, p in observer.named_parameters():
        (no_decay if p.dim() < 2 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=tc.lr)
    lr_at = lambda i: tc.lr * min(1.0, (i + 1) / tc.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / tc.steps)))  # noqa: E731
    scaler = torch.amp.GradScaler("cuda", enabled=tc.amp and device.type == "cuda")
    train_eps, val_eps = table.episodes_of("train"), table.episodes_of("val")
    history, best, best_state, best_step = [], float("inf"), None, 0
    started = time.time()
    running = []
    if keep_start:
        panel = {kind: open_loop_scores(observer, store, val_eps, kind) for kind in val_panel}
        best = float(np.mean([v["logloss_now"] + v["logloss_fut"] for v in panel.values()]))
        best_state = {k: v.detach().clone() for k, v in observer.state_dict().items()}
        history.append({"step": 0, "train_now": None, "train_fut": None, "val_score": best, "val": panel, "elapsed_s": 0.0})
    for it in range(tc.steps):
        observer.train()
        for group in opt.param_groups:
            group["lr"] = lr_at(it)
        eps = rng.choice(train_eps, tc.batch, replace=False)
        T = int(table.ep_len[eps].max())
        schedule = make_schedule(tc.schedule, tc.batch, T, device, gen)
        if traces is not None:
            half = tc.batch // 2
            pick = rng.choice(len(traces["episodes"]), half, replace=False)
            eps[:half] = traces["episodes"][pick]
            T = int(table.ep_len[eps].max())
            schedule = make_schedule(tc.schedule, tc.batch, T, device, gen)
            rec = torch.as_tensor(traces["schedule"][pick], device=device)
            width = min(T, rec.shape[1])
            schedule[:half] = False
            schedule[:half, :width] = rec[:, :width]
        ep_t = torch.as_tensor(eps, device=device)
        payload, response, _ = store.gather_open_loop(ep_t, schedule)
        if tc.delete_prob > 0:
            corrupt = torch.rand(tc.batch, generator=gen) < tc.delete_prob
            frac = torch.rand(tc.batch, generator=gen) * tc.delete_frac_max * corrupt
            drop = (torch.rand(response.shape, generator=gen) < frac[:, None, None]).to(device) & (response == FRAME)
            response = torch.where(drop, torch.full_like(response, DELETED), response)
            payload = payload * (~drop)[..., None]
        if tc.permute_slots:
            perm = torch.argsort(torch.rand(tc.batch, 5, generator=gen), dim=1).to(device)
            response = response.gather(2, perm[:, None, :].expand(-1, T, -1))
            payload = payload.gather(2, perm[:, None, :, None].expand(-1, T, -1, payload.shape[-1]))
        targets = episode_targets(table, eps, device=device, max_len=T)
        with torch.autocast("cuda", enabled=tc.amp and device.type == "cuda"):
            ln, lf = observer(payload, response, store.static_context(ep_t)["side"])
        now, fut = masked_bce(ln, lf, targets)
        loss = now + fut
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(observer.parameters(), tc.grad_clip)
        scaler.step(opt)
        scaler.update()
        running.append((float(now.detach()), float(fut.detach())))
        if (it + 1) % tc.eval_every == 0 or it + 1 == tc.steps:
            panel = {kind: open_loop_scores(observer, store, val_eps, kind) for kind in val_panel}
            score = float(np.mean([v["logloss_now"] + v["logloss_fut"] for v in panel.values()]))
            row = {"step": it + 1, "train_now": float(np.mean([r[0] for r in running])), "train_fut": float(np.mean([r[1] for r in running])),
                   "val_score": score, "val": panel, "elapsed_s": time.time() - started}
            history.append(row)
            running = []
            if score < best:
                best, best_state, best_step = score, {k: v.detach().clone() for k, v in observer.state_dict().items()}, it + 1
            if verbose:
                brief = " ".join(f"{kind}:{v['brier_now']:.5f}" for kind, v in panel.items())
                print(f"  step {it + 1:5d} train {row['train_now']:.4f}/{row['train_fut']:.4f} val {score:.5f} | brier_now {brief} | {row['elapsed_s']:.0f}s", flush=True)
            if tc.patience > 0 and it + 1 - best_step >= tc.patience:
                break
    observer.load_state_dict(best_state)
    observer.eval()
    return observer, {"config": asdict(cfg), "train": asdict(tc), "history": history, "best_val_score": best,
                      "parameters": sum(p.numel() for p in observer.parameters()), "train_seconds": time.time() - started}
