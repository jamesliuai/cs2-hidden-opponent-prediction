"""Stream base shards from the pinned hub revision, keep 4 Hz JPEG frames, evict the shards.

For each selected match: download a shard, decode all ten POV clips of each
round in parallel, write one packed frame file per shard and resolution, then
delete the shard. Completed shard packs are skipped on restart.

Usage:
  python scripts/extract_frames.py --map de_dust2 --specs 448x252:85 \
      --hi-specs 896x504:88 --hi-matches 6aed3f0c2a ... --workers 20
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from cs2ab.data_adapter import hub
from cs2ab.data_adapter.frames import INDEX_DTYPE, decode_clip_grid, grid_steps, parse_spec, read_shard_members
from cs2ab.paths import FRAMES, SHARD_TMP, ensure


def _decode_task(args):
    shard_path, key, offset, size, frames, specs = args
    try:
        with open(shard_path, "rb") as handle:
            handle.seek(offset)
            payload = handle.read(size)
        if len(payload) != size:
            raise ValueError("short read")
        return key, decode_clip_grid(payload, frames, specs), None
    except Exception as error:  # reported and logged by the parent
        return key, None, f"{type(error).__name__}: {error}"


def download_shard(remote: str, expected_bytes: int) -> Path:
    local = hub.fetch(remote, record=False, local_dir=SHARD_TMP)
    actual = local.stat().st_size
    if actual != expected_bytes:
        raise IOError(f"{remote}: size {actual} != index {expected_bytes}")
    return local


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--matches", nargs="*", default=None, help="restrict to these match ids")
    parser.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    parser.add_argument("--specs", nargs="+", default=["448x252:85"])
    parser.add_argument("--hi-specs", nargs="*", default=[])
    parser.add_argument("--hi-matches", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--prefetch", type=int, default=3, help="shards kept downloaded ahead of decoding")
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    parser.add_argument("--downloaders", type=int, default=2)
    parser.add_argument("--order", nargs="*", default=[], help="match ids to process first")
    args = parser.parse_args()

    ensure(FRAMES, SHARD_TMP)
    specs = [parse_spec(s) for s in args.specs]
    hi_specs = [parse_spec(s) for s in args.hi_specs]

    release = pd.read_parquet(hub.fetch(f"releases/{hub.RELEASE}/matches.parquet"))
    matches = pd.read_parquet(hub.fetch("metadata/matches.parquet")).merge(release[["match_id", "split"]], on="match_id")
    matches = matches[(matches["map"] == args.map) & matches.split.isin(args.splits)]
    if args.matches:
        matches = matches[matches.match_id.isin(args.matches)]
    priority: dict[str, int] = {}
    for match_id in [*args.order, *args.hi_matches]:
        priority.setdefault(match_id, len(priority))
    matches = matches.assign(rank=[priority.get(m, len(priority)) for m in matches.match_id]).sort_values(["rank", "match_id"])
    shards = pd.read_parquet(hub.fetch("indexes/shards.parquet"))
    clips = pd.read_parquet(hub.fetch("metadata/clips.parquet"))

    jobs = []
    for match in matches.itertuples():
        match_specs = specs + (hi_specs if match.match_id in set(args.hi_matches) else [])
        for shard in shards[shards.match_id == match.match_id].sort_values("file").itertuples():
            stem = Path(shard.file).stem
            pending = [s for s in match_specs if not (FRAMES / s[0] / match.match_id / f"{stem}.idx.npy").exists()]
            if pending:
                jobs.append((match.match_id, shard.file, int(shard.bytes), stem, pending))
    total_bytes = sum(j[2] for j in jobs)
    print(f"{len(matches)} matches, {len(jobs)} shards to process, {total_bytes / 1e9:.1f} GB to stream", flush=True)

    log_path = FRAMES / f"extract_{args.map}.log.jsonl"
    todo: queue.Queue = queue.Queue(maxsize=args.prefetch)

    job_queue: queue.Queue = queue.Queue()
    for job in jobs:
        job_queue.put(job)
    live_downloaders = [args.downloaders]
    lock = threading.Lock()

    def producer():
        while True:
            try:
                job = job_queue.get_nowait()
            except queue.Empty:
                break
            while shutil.disk_usage(str(FRAMES)).free < args.min_free_gb * 1e9:
                print("low disk space; downloader waiting", flush=True)
                time.sleep(30)
            for attempt in range(4):
                try:
                    started = time.time()
                    local = download_shard(job[1], job[2])
                    todo.put((job, local, time.time() - started))
                    break
                except Exception as error:
                    print(f"download failed ({attempt}): {job[1]}: {error}", flush=True)
                    time.sleep(10 * (attempt + 1))
            else:
                todo.put((job, None, 0.0))
        with lock:
            live_downloaders[0] -= 1
            if live_downloaders[0] == 0:
                todo.put(None)

    for _ in range(args.downloaders):
        threading.Thread(target=producer, daemon=True).start()

    done_bytes, done_frames, started_all = 0, 0, time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            item = todo.get()
            if item is None:
                break
            (match_id, remote, nbytes, stem, pending), local, dl_seconds = item
            if local is None:
                with open(log_path, "a") as log:
                    log.write(json.dumps({"shard": remote, "error": "download failed"}) + "\n")
                continue
            t0 = time.time()
            members = read_shard_members(local)
            expected = clips[clips.sample_key.isin(list(members))].set_index("sample_key")
            tasks = []
            for key, entry in members.items():
                meta = entry["meta"]
                row = expected.loc[key]
                if (meta["frames"], meta["frame0_tick"], meta["fps"], meta["frame_tick_stride"]) != (row.num_frames, row.frame0_tick, row.fps, row.frame_tick_stride):
                    raise ValueError(f"shard timing differs from clip index: {key}")
                if meta["fps"] != 32 or meta["frame_tick_stride"] != 2:
                    raise ValueError(f"unexpected frame rate: {key}")
                offset, size = entry["rgb.mp4"]
                tasks.append((str(local), key, offset, size, int(meta["frames"]), pending))
            tasks.sort(key=lambda t: -t[3])
            results = list(pool.map(_decode_task, tasks, chunksize=1))

            errors = [(key, err) for key, _, err in results if err]
            frames_here = 0
            if not errors:
                for tag, _, _, _ in pending:
                    directory = FRAMES / tag / match_id
                    ensure(directory)
                    rows, offset = [], 0
                    tmp_bin = directory / f"{stem}.bin.tmp"
                    with open(tmp_bin, "wb") as blob:
                        for key, encoded, _ in sorted(results, key=lambda r: r[0]):
                            meta = members[key]["meta"]
                            if len(encoded[tag]) != grid_steps(meta["frames"]):
                                raise ValueError(f"grid length mismatch: {key}")
                            for step, data in enumerate(encoded[tag]):
                                blob.write(data)
                                rows.append((meta["round_idx"], meta["pov_idx"], step, offset, len(data)))
                                offset += len(data)
                    index = np.array(rows, dtype=INDEX_DTYPE)
                    frames_here = len(index)
                    os.replace(tmp_bin, directory / f"{stem}.bin")
                    tmp_idx = directory / f"{stem}.idx.tmp.npy"
                    np.save(tmp_idx, index)
                    os.replace(tmp_idx, directory / f"{stem}.idx.npy")
            try:
                local.unlink()
            except OSError:
                pass
            done_bytes += nbytes
            done_frames += frames_here
            elapsed = time.time() - started_all
            record = {"shard": remote, "bytes": nbytes, "clips": len(tasks), "grid_frames": frames_here, "download_s": round(dl_seconds, 1),
                      "decode_s": round(time.time() - t0, 1), "errors": errors, "tags": [p[0] for p in pending]}
            with open(log_path, "a") as log:
                log.write(json.dumps(record) + "\n")
            eta = (total_bytes - done_bytes) / max(done_bytes / elapsed, 1)
            print(f"[{done_bytes / 1e9:7.1f}/{total_bytes / 1e9:.1f} GB] {remote} dl {dl_seconds:5.1f}s dec {time.time() - t0:5.1f}s "
                  f"frames {frames_here} errs {len(errors)} | {done_bytes / 1e6 / elapsed:.1f} MB/s eta {eta / 60:.0f} min", flush=True)
    print("extraction finished", flush=True)


if __name__ == "__main__":
    main()
