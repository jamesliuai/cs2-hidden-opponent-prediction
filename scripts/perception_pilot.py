"""Perception pilot: what can a small adapter read from ONE frozen-encoder frame?

Trains the evidence adapter on a subset of training matches and scores it on validation matches
for several input resolutions and token budgets. This is the "visual versus visible-token"
gate: it measures how much of the annotated per-frame evidence (camera region, heading,
opponent-visible flag and regions) survives the frozen encoder at each resolution.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from cs2ab.data_adapter.frame_labels import match_frame_labels
from cs2ab.data_adapter.frames import FrameStore
from cs2ab.models.encoder import FrozenDino
from cs2ab.models.evidence import EvidenceConfig, EvidenceHead, box_patch_targets, evidence_loss
from cs2ab.paths import RESULTS, RUNS, ensure

VARIANTS = {
    # name: (frame tag, encoder input size, pooled grid or None for the full patch grid)
    "s224_pool16": ("448x252_q85", (224, 224), (4, 4)),
    "s448_pool16": ("448x252_q85", (448, 252), (4, 4)),
    "s448_full": ("448x252_q85", (448, 252), None),
    "s448up672_full": ("448x252_q85", (672, 378), None),
    "s896_full": ("896x504_q88", (896, 504), None),
    "s896_pool16": ("896x504_q88", (896, 504), (4, 4)),
}


class FrameDataset(torch.utils.data.Dataset):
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


def sample_items(labels: list, rng: np.random.Generator, negatives_per_positive: float | None, negatives_total: int | None):
    """All frames with an annotated-visible opponent plus random other frames."""
    pos, neg = [], []
    for m, lab in enumerate(labels):
        has = lab.avail & (lab.nvis > 0)
        n, p = np.nonzero(has)
        pos.append(np.stack([np.full(len(n), m), n, p], 1))
        n, p = np.nonzero(lab.avail & ~has)
        neg.append(np.stack([np.full(len(n), m), n, p], 1))
    pos, neg = np.concatenate(pos), np.concatenate(neg)
    want = negatives_total if negatives_total is not None else int(len(pos) * negatives_per_positive)
    neg = neg[rng.choice(len(neg), min(want, len(neg)), replace=False)]
    return np.concatenate([pos, neg]), len(pos), len(neg)


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def grid_tokens(patches: torch.Tensor, pooled):
    if pooled is None:
        return patches
    x = torch.nn.functional.adaptive_avg_pool2d(patches.permute(0, 3, 1, 2).float(), pooled)
    return x.permute(0, 2, 3, 1)


def run_variant(name: str, train_ds_args, val_ds_args, epochs: int, batch: int, workers: int, lr: float, seed: int) -> dict:
    tag, size, pooled = VARIANTS[name]
    torch.manual_seed(seed)
    device = torch.device("cuda")
    encoder = FrozenDino(size).to(device)
    head = EvidenceHead(EvidenceConfig()).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    train_ds = FrameDataset(tag, *train_ds_args)
    val_ds = FrameDataset(tag, *val_ds_args)
    loader_args = dict(batch_size=batch, num_workers=workers, pin_memory=True, persistent_workers=False)
    train_loader = torch.utils.data.DataLoader(train_ds, shuffle=True, drop_last=True, **loader_args)
    val_loader = torch.utils.data.DataLoader(val_ds, shuffle=False, **loader_args)
    total = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.1)
    started, seen, encode_s = time.time(), 0, 0.0
    for epoch in range(epochs):
        head.train()
        for batch_data in train_loader:
            b = to_device(batch_data, device)
            t0 = time.time()
            cls, patches = encoder(b["image"])
            torch.cuda.synchronize()
            encode_s += time.time() - t0
            tokens = grid_tokens(patches, pooled)
            out = head(cls, tokens)
            b["patch"] = box_patch_targets(b["boxes"], b["box_valid"], tokens.shape[1:3])
            loss, _ = evidence_loss(out, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            seen += len(b["image"])
    train_seconds = time.time() - started

    head.eval()
    rows = {k: [] for k in ("any_logit", "patch_max", "any", "alive", "alive_logit", "region_ok", "yaw_err", "det_logit", "det", "count", "count_pred")}
    with torch.no_grad():
        for batch_data in val_loader:
            b = to_device(batch_data, device)
            cls, patches = encoder(b["image"])
            out = head(cls, grid_tokens(patches, pooled))
            rows["any_logit"].append(out["any"].float().cpu())
            rows["patch_max"].append(out["patch_logit"].flatten(1).max(1).values.float().cpu())
            rows["any"].append(b["any"].cpu())
            rows["alive"].append(b["alive"].cpu())
            rows["alive_logit"].append(out["alive"].float().cpu())
            rows["region_ok"].append((out["region"].argmax(-1) == b["region"]).cpu())
            yaw = torch.rad2deg(torch.atan2(out["yaw"][:, 0], out["yaw"][:, 1]))
            rows["yaw_err"].append((((yaw - b["yaw"]) + 180) % 360 - 180).abs().cpu())
            rows["det_logit"].append(out["det"].float().cpu())
            rows["det"].append((b["det"] > 0).cpu())
            rows["count"].append(b["count"].cpu())
            rows["count_pred"].append(out["count"].float().cpu())
    r = {k: torch.cat(v).numpy() for k, v in rows.items()}
    y = r["any"].astype(bool)
    alive = r["alive"].astype(bool)
    neg = ~y

    def recall_at_fpr(score, fpr):
        threshold = np.quantile(score[neg], 1 - fpr)
        return float((score[y] > threshold).mean())

    metrics = {
        "variant": name, "tag": tag, "encoder_size": list(size), "grid": list(encoder.grid), "tokens_to_adapter": int(np.prod(pooled) if pooled else np.prod(encoder.grid)),
        "adapter_parameters": head.describe()["parameters"], "train_frames_seen": seen, "train_seconds": train_seconds,
        "encoder_ms_per_frame": 1000 * encode_s / max(seen, 1),
        "any_auroc": float(roc_auc_score(y, r["any_logit"])), "any_ap": float(average_precision_score(y, r["any_logit"])),
        "any_recall_at_fpr1": recall_at_fpr(r["any_logit"], 0.01), "any_recall_at_fpr5": recall_at_fpr(r["any_logit"], 0.05),
        "patchmax_auroc": float(roc_auc_score(y, r["patch_max"])), "patchmax_recall_at_fpr1": recall_at_fpr(r["patch_max"], 0.01),
        "region_top1_alive_random_frames": float(r["region_ok"][neg & alive].mean()),
        "yaw_abs_err_deg_median": float(np.median(r["yaw_err"][neg & alive])), "yaw_abs_err_deg_mean": float(r["yaw_err"][neg & alive].mean()),
        "alive_auroc": float(roc_auc_score(alive[neg], r["alive_logit"][neg])),
        "det_region_ap_micro_positive_frames": float(average_precision_score(r["det"][y].ravel(), r["det_logit"][y].ravel())),
        "det_region_top1_hit_positive_frames": float(r["det"][y][np.arange(int(y.sum())), r["det_logit"][y].argmax(1)].mean()),
        "val_positive_frames": int(y.sum()), "val_other_frames": int(neg.sum()),
    }
    torch.save({"head": head.state_dict(), "config": head.describe(), "variant": name, "metrics": metrics}, ensure(RUNS / "perception") / f"pilot_{name}.pt")
    del encoder, head
    torch.cuda.empty_cache()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--train", nargs="+", default=["6aed3f0c2a", "0312516b8d", "21e79c0028", "22cf775ba9"])
    parser.add_argument("--val", nargs="+", default=["2762714ec0", "41bcd2c602"])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="perception_pilot.json")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    train_labels = [match_frame_labels(args.map, m) for m in args.train]
    val_labels = [match_frame_labels(args.map, m) for m in args.val]
    train_items, tp, tn = sample_items(train_labels, rng, negatives_per_positive=4.0, negatives_total=None)
    val_items, vp, vn = sample_items(val_labels, rng, negatives_per_positive=None, negatives_total=12000)
    print(f"train frames {len(train_items)} ({tp} with a visible opponent, {tn} other) | val frames {len(val_items)} ({vp} / {vn})", flush=True)
    out_path = ensure(RESULTS) / args.out
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in args.variants:
        batch = 32 if VARIANTS[name][1][0] >= 896 else 64
        metrics = run_variant(name, (args.train, train_items, train_labels), (args.val, val_items, val_labels), args.epochs, batch, args.workers, args.lr, args.seed)
        results[name] = metrics
        out_path.write_text(json.dumps(results, indent=1))
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}), flush=True)


if __name__ == "__main__":
    main()
