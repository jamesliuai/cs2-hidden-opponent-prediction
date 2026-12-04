"""Evidence adapter: a small trainable head on frozen image-encoder tokens of ONE frame.

It compresses a purchased frame into a compact evidence token for the temporal observer. The
adapter is supervised with per-frame labels of TRAINING matches (camera region, heading, alive
flag, annotated-visible opponents and their boxes). At deployment it sees a single purchased
image and nothing else.

The same module handles a full patch grid or a coarse pooled grid (for example the 4 x 4 = 16
spatially pooled tokens used as the low-budget representation).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EvidenceConfig:
    dim: int = 384
    width: int = 192
    out: int = 128
    k: int = 64
    dropout: float = 0.1


class EvidenceHead(nn.Module):
    def __init__(self, cfg: EvidenceConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.patch = nn.Sequential(nn.LayerNorm(cfg.dim), nn.Linear(cfg.dim, w), nn.GELU())
        self.patch_logit = nn.Linear(w, 1)
        self.context_score = nn.Linear(w, 1)
        self.cls = nn.Sequential(nn.LayerNorm(cfg.dim), nn.Linear(cfg.dim, w), nn.GELU())
        self.mix = nn.Sequential(nn.Linear(3 * w + 5, 2 * w), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * w, cfg.out), nn.LayerNorm(cfg.out))
        self.region = nn.Linear(cfg.out, cfg.k)
        self.det = nn.Linear(cfg.out, cfg.k)
        self.misc = nn.Linear(cfg.out, 5)          # any opponent visible, alive, sin(yaw), cos(yaw), count

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> dict:
        """cls [B, C], patches [B, gh, gw, C] -> embedding and auxiliary predictions."""
        B, gh, gw, _ = patches.shape
        tokens = self.patch(patches.float().reshape(B, gh * gw, -1))
        logit = self.patch_logit(tokens).squeeze(-1)                                  # opponent-in-patch logit
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, gh, device=patches.device), torch.linspace(-1, 1, gw, device=patches.device), indexing="ij")
        coords = torch.stack([xs.flatten(), ys.flatten()], -1)                         # [P, 2]
        w_enemy = torch.softmax(logit, -1)
        w_ctx = torch.softmax(self.context_score(tokens).squeeze(-1), -1)
        f_enemy = torch.einsum("bp,bpc->bc", w_enemy, tokens)
        f_ctx = torch.einsum("bp,bpc->bc", w_ctx, tokens)
        where = torch.einsum("bp,pc->bc", w_enemy, coords)
        top = logit.topk(min(4, logit.shape[-1]), -1).values
        stats = torch.stack([top[:, 0], top.mean(-1), torch.logsumexp(logit, -1)], -1) / 5.0
        embed = self.mix(torch.cat([self.cls(cls.float()), f_ctx, f_enemy, where, stats], -1))
        misc = self.misc(embed)
        return {"embed": embed, "patch_logit": logit.view(B, gh, gw), "region": self.region(embed), "det": self.det(embed),
                "any": misc[:, 0], "alive": misc[:, 1], "yaw": misc[:, 2:4], "count": misc[:, 4]}

    def describe(self) -> dict:
        return {"config": asdict(self.cfg), "parameters": sum(p.numel() for p in self.parameters())}


def box_patch_targets(boxes: torch.Tensor, valid: torch.Tensor, grid: tuple[int, int], src=(1280, 720)) -> torch.Tensor:
    """Rasterise annotated boxes onto the patch grid. boxes [B, M, 4] (x0, y0, x1, y1), valid [B, M] -> [B, gh, gw] float."""
    gh, gw = grid
    B, M, _ = boxes.shape
    b = boxes.float()
    x0, x1 = b[..., 0] / src[0] * gw, b[..., 2] / src[0] * gw
    y0, y1 = b[..., 1] / src[1] * gh, b[..., 3] / src[1] * gh
    # A box always covers at least the cell that contains its centre.
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, x1 = torch.minimum(x0, cx.floor()), torch.maximum(x1, cx.floor() + 1)
    y0, y1 = torch.minimum(y0, cy.floor()), torch.maximum(y1, cy.floor() + 1)
    xs = torch.arange(gw, device=boxes.device).float()[None, None, :]
    ys = torch.arange(gh, device=boxes.device).float()[None, None, :]
    in_x = (xs + 1 > x0[..., None]) & (xs < x1[..., None])                               # [B, M, gw]
    in_y = (ys + 1 > y0[..., None]) & (ys < y1[..., None])                               # [B, M, gh]
    mask = in_y[..., :, None] & in_x[..., None, :] & valid[..., None, None]
    return mask.any(1).float()


def evidence_loss(out: dict, labels: dict, patch_pos_weight: float = 8.0) -> tuple[torch.Tensor, dict]:
    """labels: region [B] long, alive [B] bool, yaw [B] deg, any [B] bool, det [B, K] float, count [B], patch [B, gh, gw]."""
    alive = labels["alive"].float()
    parts = {}
    region = F.cross_entropy(out["region"], labels["region"], reduction="none")
    parts["region"] = (region * alive).sum() / alive.sum().clamp_min(1)
    parts["alive"] = F.binary_cross_entropy_with_logits(out["alive"], alive)
    parts["any"] = F.binary_cross_entropy_with_logits(out["any"], labels["any"].float())
    parts["det"] = F.binary_cross_entropy_with_logits(out["det"], (labels["det"] > 0).float()) * out["det"].shape[-1] / 8.0
    yaw = torch.deg2rad(labels["yaw"])
    parts["yaw"] = (((out["yaw"] - torch.stack([torch.sin(yaw), torch.cos(yaw)], -1)) ** 2).sum(-1) * alive).sum() / alive.sum().clamp_min(1)
    parts["count"] = F.smooth_l1_loss(out["count"], labels["count"].float())
    weight = torch.as_tensor(patch_pos_weight, device=out["patch_logit"].device)
    parts["patch"] = F.binary_cross_entropy_with_logits(out["patch_logit"], labels["patch"], pos_weight=weight) * 20.0
    total = sum(parts.values())
    return total, {name: float(value.detach()) for name, value in parts.items()}
