"""Training and evaluation of the single-frame evidence adapter on top of the frozen image encoder.

The adapter is the only visual component trained with labels. Because its outputs become the
observer's inputs, an adapter must never produce the features of a match it was trained on
(otherwise the observer would learn from evidence that is cleaner than what it meets at test time).
:func:`fold_assignment` therefore splits the TRAINING matches into folds; fold adapters are trained on
the other folds only, and validation / test matches are served by the first fold adapter.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from cs2ab.data_adapter.frame_labels import match_frame_labels
from cs2ab.data_adapter.frames import FrameStore
from cs2ab.models.encoder import FrozenDino
from cs2ab.models.evidence import EvidenceConfig, EvidenceHead, box_patch_targets, evidence_loss
from cs2ab.replay.sensors import token_layout

GRIDS = {"full": None, "pool16": (4, 4)}          # full patch grid vs the 16 spatially pooled tokens of the low-budget representation
EXTRA = ("any_prob", "patch_max_prob", "where_x", "where_y", "mass", "top4_prob")   # image-plane evidence statistics appended to the token


class FrameDataset(torch.utils.data.Dataset):
    """Single frames with their private labels (adapter supervision / adapter evaluation)."""

    def __init__(self, tag: str, match_ids: list[str], items: np.ndarray, labels: list):
        self.tag, self.match_ids, self.items, self.labels = tag, match_ids, items, labels
        self._stores: dict[int, FrameStore] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        m, n, pov = (int(v) for v in self.items[i])
        store = self._stores.get(m)
        if store is None:
            store = self._stores[m] = FrameStore(self.tag, self.match_ids[m])
        lab = self.labels[m]
        image = np.asarray(store.get_image(int(lab.round_idx[n]), pov, int(lab.step[n])).convert("RGB"))
        return {
            "image": torch.from_numpy(image.copy()),
            "region": int(lab.region[n, pov]), "alive": bool(lab.alive[n, pov]), "yaw": float(lab.yaw[n, pov]),
            "any": bool(lab.nvis[n, pov] > 0), "count": float(lab.nvis[n, pov]),
            "det": torch.from_numpy(lab.det[n, pov].astype(np.float32)),
            "boxes": torch.from_numpy(lab.boxes[n, pov].astype(np.float32)), "box_valid": torch.from_numpy(lab.box_valid[n, pov]),
        }


def sample_items(labels: list, rng: np.random.Generator, negatives_per_positive: float | None = 4.0, negatives_total: int | None = None,
                 positives_total: int | None = None):
    """All (or ``positives_total``) frames with an annotated-visible opponent plus random other frames: [M, 3] (match, row, pov)."""
    pos, neg = [], []
    for m, lab in enumerate(labels):
        has = lab.avail & (lab.nvis > 0)
        n, p = np.nonzero(has)
        pos.append(np.stack([np.full(len(n), m), n, p], 1))
        n, p = np.nonzero(lab.avail & ~has)
        neg.append(np.stack([np.full(len(n), m), n, p], 1))
    pos, neg = np.concatenate(pos), np.concatenate(neg)
    if positives_total is not None and len(pos) > positives_total:
        pos = pos[rng.choice(len(pos), positives_total, replace=False)]
    want = negatives_total if negatives_total is not None else int(len(pos) * negatives_per_positive)
    neg = neg[rng.choice(len(neg), min(want, len(neg)), replace=False)]
    return np.concatenate([pos, neg]), len(pos), len(neg)


def fold_assignment(match_ids: list[str], folds: int, seed: int = 0) -> dict:
    """Deterministic assignment of training matches to folds."""
    order = np.random.default_rng(seed).permutation(len(match_ids))
    return {match_ids[i]: int(rank % folds) for rank, i in enumerate(order)}


def grid_tokens(patches: torch.Tensor, pooled):
    """patches [B, gh, gw, C] -> the token grid an adapter reads (optionally average-pooled)."""
    if pooled is None:
        return patches
    x = torch.nn.functional.adaptive_avg_pool2d(patches.permute(0, 3, 1, 2).float(), pooled)
    return x.permute(0, 2, 3, 1)


def token_readout(out: dict, centers: torch.Tensor, k: int) -> torch.Tensor:
    """Adapter outputs -> [B, 2k + 10 + len(EXTRA)] in the privileged-token layout (probabilities, not logits)."""
    B = out["region"].shape[0]
    layout = token_layout(k)
    token = torch.zeros(B, layout["dim"] + len(EXTRA), device=out["region"].device)
    own = torch.softmax(out["region"].float(), -1)
    token[:, layout["own"]] = own
    token[:, layout["pos"]] = own @ centers
    token[:, layout["yaw"]] = torch.nn.functional.normalize(out["yaw"].float(), dim=-1)
    token[:, layout["alive"]] = torch.sigmoid(out["alive"].float())
    token[:, layout["det"]] = torch.sigmoid(out["det"].float())
    token[:, layout["nvis"]] = out["count"].float().clamp(0, 5) / 5.0
    logit = out["patch_logit"].float().flatten(1)
    gh, gw = out["patch_logit"].shape[1:]
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, gh, device=logit.device), torch.linspace(-1, 1, gw, device=logit.device), indexing="ij")
    weight = torch.softmax(logit, -1)
    prob = torch.sigmoid(logit)
    extra = torch.stack([torch.sigmoid(out["any"].float()), prob.max(1).values, weight @ xs.flatten(), weight @ ys.flatten(),
                         torch.log1p(prob.sum(1)) / 3.0, prob.topk(min(4, prob.shape[1]), 1).values.mean(1)], -1)
    token[:, layout["dim"]:] = extra
    return token


def _to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_adapter(map_name: str, tag: str, size: tuple, matches: list[str], *, grids: dict = GRIDS, epochs: int = 3, batch: int = 64,
                  workers: int = 10, lr: float = 2e-3, seed: int = 0, log=print) -> tuple[dict, dict]:
    """Train one evidence adapter per token grid on ``matches`` (they share the frozen encoder pass).

    Returns ``({grid name: head}, info)``.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda")
    labels = [match_frame_labels(map_name, m) for m in matches]
    items, n_pos, n_neg = sample_items(labels, rng)
    encoder = FrozenDino(size).to(device)
    heads = {name: EvidenceHead(EvidenceConfig()).to(device) for name in grids}
    opts = {name: torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4) for name, head in heads.items()}
    loader = torch.utils.data.DataLoader(FrameDataset(tag, matches, items, labels), batch_size=batch, num_workers=workers, pin_memory=True,
                                         shuffle=True, drop_last=True, persistent_workers=True)
    total = epochs * len(loader)
    scheds = {name: torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.1) for name, opt in opts.items()}
    started, seen, step = time.time(), 0, 0
    for _ in range(epochs):
        for head in heads.values():
            head.train()
        for batch_data in loader:
            b = _to_device(batch_data, device)
            cls, patches = encoder(b["image"])
            losses = {}
            for name, head in heads.items():
                tokens = grid_tokens(patches, grids[name])
                out = head(cls, tokens)
                target = dict(b, patch=box_patch_targets(b["boxes"], b["box_valid"], tokens.shape[1:3]))
                loss, _ = evidence_loss(out, target)
                opts[name].zero_grad(set_to_none=True)
                loss.backward()
                opts[name].step()
                scheds[name].step()
                losses[name] = round(float(loss.detach()), 4)
            seen += len(b["image"])
            step += 1
            if step % 200 == 0:
                log(f"  adapter step {step}/{total} loss {losses} {seen / (time.time() - started):.0f} img/s")
    for head in heads.values():
        head.eval()
    info = {"matches": list(matches), "frames": int(len(items)), "positive_frames": int(n_pos), "other_frames": int(n_neg), "epochs": epochs,
            "frames_seen": seen, "train_seconds": time.time() - started, "encoder_size": list(size), "frame_tag": tag, "seed": seed,
            "grids": {k: (list(v) if v else None) for k, v in grids.items()}}
    del encoder
    torch.cuda.empty_cache()
    return heads, info


@torch.no_grad()
def evaluate_adapter(heads: dict, map_name: str, tag: str, size: tuple, matches: list[str], *, grids: dict = GRIDS, negatives_total: int = 12000,
                     positives_total: int | None = 6000, batch: int = 64, workers: int = 10, seed: int = 1) -> dict:
    """Single-frame read-out quality on ``matches`` for every grid variant (per frame, no temporal context)."""
    device = torch.device("cuda")
    rng = np.random.default_rng(seed)
    labels = [match_frame_labels(map_name, m) for m in matches]
    items, _, _ = sample_items(labels, rng, negatives_per_positive=None, negatives_total=negatives_total, positives_total=positives_total)
    encoder = FrozenDino(size).to(device)
    loader = torch.utils.data.DataLoader(FrameDataset(tag, matches, items, labels), batch_size=batch, num_workers=workers, pin_memory=True)
    keys = ("any_logit", "patch_max", "alive_logit", "region_ok", "region_top5", "yaw_err", "det_logit")
    rows = {name: {k: [] for k in keys} for name in heads}
    truth = {k: [] for k in ("any", "alive", "det")}
    for head in heads.values():
        head.eval()
    for batch_data in loader:
        b = _to_device(batch_data, device)
        cls, patches = encoder(b["image"])
        truth["any"].append(b["any"].cpu())
        truth["alive"].append(b["alive"].cpu())
        truth["det"].append((b["det"] > 0).cpu())
        for name, head in heads.items():
            out = head(cls, grid_tokens(patches, grids[name]))
            r = rows[name]
            r["any_logit"].append(out["any"].float().cpu())
            r["patch_max"].append(out["patch_logit"].flatten(1).max(1).values.float().cpu())
            r["alive_logit"].append(out["alive"].float().cpu())
            r["region_ok"].append((out["region"].argmax(-1) == b["region"]).cpu())
            r["region_top5"].append((out["region"].topk(5, -1).indices == b["region"][:, None]).any(-1).cpu())
            yaw = torch.rad2deg(torch.atan2(out["yaw"][:, 0], out["yaw"][:, 1]))
            r["yaw_err"].append((((yaw - b["yaw"]) + 180) % 360 - 180).abs().cpu())
            r["det_logit"].append(out["det"].float().cpu())
    y = torch.cat(truth["any"]).numpy().astype(bool)
    alive = torch.cat(truth["alive"]).numpy().astype(bool)
    det = torch.cat(truth["det"]).numpy()
    neg = ~y
    del encoder
    torch.cuda.empty_cache()
    out = {}
    for name in heads:
        r = {k: torch.cat(v).numpy() for k, v in rows[name].items()}
        det_pos, det_logit = det[y], r["det_logit"][y]
        top5 = np.argsort(-det_logit, 1)[:, :5]
        out[name] = {
            "matches": len(matches), "positive_frames": int(y.sum()), "other_frames": int(neg.sum()),
            "any_auroc": float(roc_auc_score(y, r["any_logit"])), "any_ap": float(average_precision_score(y, r["any_logit"])),
            "any_recall_at_fpr1": float((r["any_logit"][y] > np.quantile(r["any_logit"][neg], 0.99)).mean()),
            "any_recall_at_fpr5": float((r["any_logit"][y] > np.quantile(r["any_logit"][neg], 0.95)).mean()),
            "patchmax_auroc": float(roc_auc_score(y, r["patch_max"])),
            "own_region_top1": float(r["region_ok"][neg & alive].mean()), "own_region_top5": float(r["region_top5"][neg & alive].mean()),
            "yaw_abs_err_deg_median": float(np.median(r["yaw_err"][neg & alive])),
            "alive_auroc": float(roc_auc_score(alive[neg], r["alive_logit"][neg])) if (~alive[neg]).any() else float("nan"),
            "det_region_ap_micro": float(average_precision_score(det_pos.ravel(), det_logit.ravel())),
            "det_region_top1_hit": float(det_pos[np.arange(len(det_pos)), det_logit.argmax(1)].mean()),
            "det_region_top5_hit": float(np.take_along_axis(det_pos, top5, 1).any(1).mean()),
        }
    return out
