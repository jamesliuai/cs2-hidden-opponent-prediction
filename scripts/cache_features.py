"""Cache single-frame visual features for every extracted 4 Hz frame of a map.

Each frame is encoded on its own by the frozen image encoder and read out by a cross-fitted evidence
adapter: training matches are served by the fold adapter that was NOT trained on them, validation
and test matches by fold 0 (see scripts/train_adapter.py). Three caches are written from one pass:

``<name>_full``    adapter read-out of the full patch grid, in the layout of the privileged token
                   (own-region probabilities, expected position, heading, alive, visible-opponent
                   region probabilities, count) followed by six image-plane evidence statistics
``<name>_pool16``  the same read-out from the adapter that only receives 16 spatially pooled tokens
``<name>_emb``     the full-grid read-out followed by the adapter's 128-d embedding (richer evidence token)
``<name>_cls``     the raw CLS token of the frozen encoder (label-free representation)

Rows are aligned with the derived step tables of each match ([steps, 10, D]); frames that do not
exist stay zero. The script accounts for every packed frame.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from cs2ab.data_adapter.episodes import EpisodeTable, load_derived
from cs2ab.data_adapter.features import feature_dir
from cs2ab.data_adapter.frames import FrameStore
from cs2ab.data_adapter.regions import RegionMap
from cs2ab.models.encoder import FrozenDino
from cs2ab.models.evidence import EvidenceConfig, EvidenceHead
from cs2ab.models.perception import EXTRA, GRIDS, grid_tokens, token_readout
from cs2ab.paths import FRAMES, RUNS, ensure
from cs2ab.replay.sensors import POS_SCALE, token_layout

class MatchFrames(torch.utils.data.Dataset):
    def __init__(self, tag: str, match_id: str, keys: list):
        self.tag, self.match_id, self.keys = tag, match_id, keys
        self._store = None

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int):
        if self._store is None:
            self._store = FrameStore(self.tag, self.match_id)
        image = np.asarray(self._store.get_image(*self.keys[i]).convert("RGB"))
        return torch.from_numpy(image.copy()), i


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--tag", default="448x252_q85")
    parser.add_argument("--size", type=int, nargs=2, default=[672, 378])
    parser.add_argument("--name", default="dino672")
    parser.add_argument("--matches", nargs="*", default=None)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    device = torch.device("cuda")
    table = EpisodeTable.load(args.map)
    k = int(table.k)
    centers = torch.as_tensor(RegionMap.load(args.map).centers / POS_SCALE, dtype=torch.float32, device=device)
    encoder = FrozenDino(tuple(args.size)).to(device)
    adapter_dir = RUNS / "perception" / args.map
    adapters, serves = {}, {}
    for path in sorted(adapter_dir.glob(f"{args.name}_fold*.pt")):
        blob = torch.load(path, map_location=device, weights_only=False)
        heads = {}
        for grid, state in blob["heads"].items():
            head = EvidenceHead(EvidenceConfig(**blob["config"]["config"])).to(device)
            head.load_state_dict(state)
            heads[grid] = head.eval()
        adapters[int(blob["fold"])] = heads
        for match_id in blob["serves"]:
            serves[match_id] = int(blob["fold"])
        trained_on = set(blob["trained_on"])
        assert not trained_on & set(blob["serves"])
    if not adapters:
        raise SystemExit(f"no adapters named {args.name}_fold*.pt in {adapter_dir}")
    train_ids = {str(m) for m, s in zip(table.match_ids, table.match_split) if int(s) == 0}
    token_dim = token_layout(k)["dim"] + len(EXTRA)
    embed_dim = next(iter(next(iter(adapters.values())).values())).cfg.out
    dims = {**{grid: token_dim for grid in GRIDS}, "emb": token_dim + embed_dim, "cls": encoder.dim}
    wanted = [str(m) for m in table.match_ids] if not args.matches else args.matches
    for kind, dim in dims.items():
        folder = ensure(feature_dir(f"{args.name}_{kind}", args.map))
        meta = {"name": f"{args.name}_{kind}", "dim": dim, "frame_tag": args.tag, "encoder": "facebook/dinov2-small", "encoder_size": args.size,
                "adapter": args.name if kind != "cls" else None, "grid": "full" if kind == "emb" else kind, "cross_fitted": kind != "cls"}
        if kind != "cls":
            meta.update(layout="privileged_token+extra", extra=list(EXTRA), detect_column=token_layout(k)["dim"])
        (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    log_path = feature_dir(f"{args.name}_cls", args.map) / "cache_log.jsonl"
    total_frames, started_all = 0, time.time()
    for match_id in wanted:
        targets = {kind: feature_dir(f"{args.name}_{kind}", args.map) / f"{match_id}.npy" for kind in dims}
        if all(p.exists() for p in targets.values()):
            continue
        if not (FRAMES / args.tag / match_id).exists():
            print(f"skip {match_id}: frames not extracted", flush=True)
            continue
        if match_id in train_ids and match_id not in serves:
            raise SystemExit(f"training match {match_id} has no out-of-fold adapter")
        fold = serves.get(match_id, 0)
        heads = adapters[fold]
        started = time.time()
        derived = load_derived(args.map, match_id)
        position = {int(r): i for i, r in enumerate(derived["round_idx"])}
        offsets, clip_steps = derived["offsets"], derived["clip_steps"]
        store = FrameStore(args.tag, match_id)
        keys = sorted(store.keys())
        expected = int(clip_steps.sum())
        rows = np.array([offsets[position[r]] + s for r, _, s in keys], dtype=np.int64)
        povs = np.array([p for _, p, _ in keys], dtype=np.int64)
        n_steps = int(offsets[-1])
        arrays = {kind: np.zeros((n_steps, 10, dim), dtype=np.float16) for kind, dim in dims.items()}
        loader = torch.utils.data.DataLoader(MatchFrames(args.tag, match_id, keys), batch_size=args.batch, num_workers=args.workers, pin_memory=True)
        with torch.no_grad():
            for images, index in loader:
                cls, patches = encoder(images.to(device, non_blocking=True))
                idx = index.numpy()
                for grid, head in heads.items():
                    out = head(cls, grid_tokens(patches, GRIDS[grid]))
                    token = token_readout(out, centers, k)
                    arrays[grid][rows[idx], povs[idx]] = token.cpu().numpy().astype(np.float16)
                    if grid == "full":
                        arrays["emb"][rows[idx], povs[idx]] = torch.cat([token, out["embed"].float()], -1).cpu().numpy().astype(np.float16)
                arrays["cls"][rows[idx], povs[idx]] = cls.float().cpu().numpy().astype(np.float16)
        for kind, path in targets.items():
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, arrays[kind])
            tmp.replace(path)
        total_frames += len(keys)
        row = {"match": match_id, "adapter_fold": fold, "training_match": match_id in train_ids, "frames": len(keys), "expected_frames": expected,
               "complete": len(keys) == expected, "seconds": time.time() - started}
        with log_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"{match_id}: fold {fold} {len(keys)} frames (expected {expected}) {len(keys) / (time.time() - started):.0f} fps | total {total_frames} in {time.time() - started_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
