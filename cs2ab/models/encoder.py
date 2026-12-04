"""Frozen image encoder (DINOv2 ViT-S/14) for purchased frames.

Only independent single-frame encodings are produced: one image in, one set of tokens out.
Nothing here ever sees more than one frame, so a cached token cannot contain future images.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PATCH = 14
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MODEL_ID = "facebook/dinov2-small"


class FrozenDino(nn.Module):
    """DINOv2 ViT-S/14 with frozen weights. Input uint8 RGB frames, output CLS and the patch grid."""

    def __init__(self, size: tuple[int, int] = (448, 252), model_id: str = MODEL_ID, half: bool = True):
        super().__init__()
        from transformers import AutoModel

        width, height = size
        if width % PATCH or height % PATCH:
            raise ValueError("encoder input size must be a multiple of the 14 px patch")
        self.size = (width, height)
        self.grid = (height // PATCH, width // PATCH)
        self.model = AutoModel.from_pretrained(model_id)
        self.model.eval().requires_grad_(False)
        self.half = half
        if half:
            self.model.half()
        self.dim = int(self.model.config.hidden_size)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255.0, persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255.0, persistent=False)

    def train(self, mode: bool = True):  # always inference mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, frames: torch.Tensor):
        """frames uint8 [B, H, W, 3] (RGB) at any resolution -> (cls [B, C], patches [B, gh, gw, C])."""
        x = frames.permute(0, 3, 1, 2).float()
        width, height = self.size
        if x.shape[-2:] != (height, width):
            x = torch.nn.functional.interpolate(x, size=(height, width), mode="bicubic", align_corners=False, antialias=x.shape[-1] > width)
        x = (x - self.mean) / self.std
        if self.half:
            x = x.half()
        out = self.model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
        gh, gw = self.grid
        return out[:, 0], out[:, 1:].reshape(out.shape[0], gh, gw, self.dim)

    def parameters_millions(self) -> float:
        return sum(p.numel() for p in self.model.parameters()) / 1e6


def pooled_grid(patches: torch.Tensor, rows: int = 4, cols: int = 4) -> torch.Tensor:
    """Average-pool the patch grid to ``rows x cols`` spatial tokens: [B, gh, gw, C] -> [B, rows*cols, C]."""
    x = patches.permute(0, 3, 1, 2).float()
    x = torch.nn.functional.adaptive_avg_pool2d(x, (rows, cols))
    return x.flatten(2).transpose(1, 2)
