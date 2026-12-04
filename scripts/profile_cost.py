"""End-to-end cost of the raw-video pipeline on one held-out round, and its agreement with the cached features.

One base shard of a TEST match is fetched at the pinned revision (about 1.4 GB, removed afterwards). The ten
POV clips of one round are decoded from the original 1280 x 720 video and the two episodes of that round
(one per observing team) are run through the complete pipeline, one decision at a time:

    video decode -> 448 x 252 resize -> JPEG (q85) -> frozen encoder -> evidence adapter -> observer -> selector

Reported, all on this machine:
  * component costs: decode per source frame, preprocessing per purchased frame, encoder at batch 1 / 2 / 5,
    adapter, observer step, selector score;
  * closed-loop cost per decision for each acquisition policy: paid queries, frames that exist (= encoder
    calls), GPU-synchronised wall-clock per decision, peak GPU memory of the models;
  * agreement of tokens and beliefs computed from raw video with those of the cached-feature experiments.

Run it on an otherwise idle GPU: python scripts/profile_cost.py --map de_dust2 --track vis_dino672_full
"""

from __future__ import annotations

import argparse
import io
import json
import time

import numpy as np
import torch

from cs2ab import experiments as X
from cs2ab.baselines import schedules as S
from cs2ab.data_adapter import hub
from cs2ab.data_adapter.frames import GRID_STRIDE_FRAMES, read_shard_members
from cs2ab.data_adapter.regions import RegionMap
from cs2ab.evaluation.registry import log_event
from cs2ab.evaluation.rollout import Tracker, rollout
from cs2ab.models.encoder import FrozenDino
from cs2ab.models.evidence import EvidenceConfig, EvidenceHead
from cs2ab.models.perception import GRIDS, grid_tokens, token_readout
from cs2ab.paths import RESULTS, RUNS, SHARD_TMP, ensure
from cs2ab.replay.env import FRAME, NUM_SLOTS, UNAVAILABLE
from cs2ab.replay.sensors import POS_SCALE


def decode_clip(payload: bytes, threads: str = "NONE") -> tuple[list, dict]:
    """Decode a whole POV clip; keep every 8th frame at 448 x 252 exactly as the extraction does."""
    import av

    kept, decode_s, resize_s, count = [], 0.0, 0.0, 0
    with av.open(io.BytesIO(payload)) as container:
        stream = container.streams.video[0]
        stream.thread_type = threads
        frames = container.decode(stream)
        while True:
            started = time.perf_counter()
            try:
                frame = next(frames)
            except StopIteration:
                break
            decode_s += time.perf_counter() - started
            if count % GRID_STRIDE_FRAMES == 0:
                started = time.perf_counter()
                kept.append(frame.to_ndarray(width=448, height=252, format="rgb24", interpolation="AREA"))
                resize_s += time.perf_counter() - started
            count += 1
    with av.open(io.BytesIO(payload)) as container:
        stream = container.streams.video[0]
        keyframes = sum(1 for packet in container.demux(stream) if packet.size and packet.is_keyframe)
        codec, width, height = stream.codec_context.name, stream.codec_context.width, stream.codec_context.height
    return kept, {"source_frames": count, "decode_s": decode_s, "resize_s": resize_s, "kept_frames": len(kept), "keyframes": keyframes,
                  "codec": codec, "width": width, "height": height, "bytes": len(payload)}


def jpeg_roundtrip(array: np.ndarray, quality: int = 85) -> np.ndarray:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))


def timed(fn, reps: int = 60, warmup: int = 15) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        started = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - started) * 1e3)
    return {"median_ms": float(np.median(samples)), "p90_ms": float(np.quantile(samples, 0.9)), "mean_ms": float(np.mean(samples))}


def stats(values: list) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {"mean_ms": float(v.mean()), "median_ms": float(np.median(v)), "p90_ms": float(np.quantile(v, 0.9)), "max_ms": float(v.max())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="vis_dino672_full")
    parser.add_argument("--adapter", default="dino672")
    parser.add_argument("--observer", default="evgru")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, nargs=2, default=[672, 378])
    parser.add_argument("--keep-shard", action="store_true")
    parser.add_argument("--suffix", default="", help="registry suffix of the run whose models are profiled")
    args = parser.parse_args()

    device = torch.device("cuda")
    import pandas as pd

    torch.cuda.reset_peak_memory_stats()
    track = X.load_track(args.map, args.track)
    track.suffix = args.suffix
    table, store = track.table, track.store
    store_bytes = torch.cuda.memory_allocated()
    k = int(table.k)
    kind = args.track.rsplit("_", 1)[-1]
    grid = "full" if kind in ("full", "emb") else kind
    observer = X.load_observer(track, f"s{args.seed}__{args.observer}")
    if observer is None:
        raise SystemExit("train the observer first (scripts/run_track.py)")
    encoder = FrozenDino(tuple(args.size)).to(device)
    blob = torch.load(RUNS / "perception" / args.map / f"{args.adapter}_fold0.pt", map_location=device, weights_only=False)   # fold 0 serves held-out matches
    head = EvidenceHead(EvidenceConfig(**blob["config"]["config"])).to(device)
    head.load_state_dict(blob["heads"][grid])
    head.eval()
    centers = torch.as_tensor(RegionMap.load(args.map).centers / POS_SCALE, dtype=torch.float32, device=device)
    policies = {"round_robin_alive_k1": (S.RoundRobin(skip_dead=True), 1), "round_robin_alive_k2": (S.RoundRobin(skip_dead=True), 2), "all_five_k5": (S.AllCameras(), 5)}
    for budget in (1, 2):
        selector = X.load_selector(track, observer, args.seed, args.observer, "gain_h8", budget)
        if selector is not None:
            policies[f"gain_h8_k{budget}"] = (selector, budget)
    models_bytes = torch.cuda.memory_allocated() - store_bytes

    @torch.no_grad()
    def encode(frames: torch.Tensor) -> torch.Tensor:
        """uint8 [B, 252, 448, 3] -> evidence tokens [B, D] (same arithmetic and float16 rounding as the feature cache)."""
        cls, patches = encoder(frames)
        out = head(cls, grid_tokens(patches, GRIDS[grid]))
        token = token_readout(out, centers, k)
        if kind == "emb":
            token = torch.cat([token, out["embed"].float()], -1)
        return token.half().float()

    # ------------------------------------------------------------------ one shard of a test match
    ids = [str(m) for m in table.match_ids]
    test_ids = [m for m, s in zip(ids, table.match_split) if int(s) == 2]
    shards = pd.read_parquet(hub.fetch("indexes/shards.parquet"))
    choice = shards[shards.match_id.isin(test_ids)].sort_values("bytes").iloc[0]
    match_id, remote = str(choice.match_id), str(choice.file)
    started = time.time()
    local = hub.fetch(remote, record=False, local_dir=SHARD_TMP)
    download_s = time.time() - started
    members = read_shard_members(local)
    rounds: dict[int, dict[int, str]] = {}
    for key, entry in members.items():
        rounds.setdefault(int(entry["meta"]["round_idx"]), {})[int(entry["meta"]["pov_idx"])] = key
    round_idx = sorted(r for r, povs in rounds.items() if len(povs) == 10)[0]
    m = ids.index(match_id)

    clips, decode_rows = {}, []
    with open(local, "rb") as handle:
        for pov, key in sorted(rounds[round_idx].items()):
            offset, size = members[key]["rgb.mp4"]
            handle.seek(offset)
            payload = handle.read(size)
            frames, info = decode_clip(payload, "NONE")
            _, info_auto = decode_clip(payload, "AUTO") if pov < 2 else (None, None)
            started = time.perf_counter()
            clips[pov] = [jpeg_roundtrip(f) for f in frames]
            info["jpeg_roundtrip_s"] = time.perf_counter() - started
            if info_auto:
                info["decode_s_multithread"] = info_auto["decode_s"]
            decode_rows.append({"pov": pov, **info})
    source = sum(r["source_frames"] for r in decode_rows)
    kept = sum(r["kept_frames"] for r in decode_rows)
    decode = {
        "clips": len(decode_rows), "codec": decode_rows[0]["codec"], "resolution": [decode_rows[0]["width"], decode_rows[0]["height"]],
        "source_frames": source, "ms_per_source_frame_one_thread": 1e3 * sum(r["decode_s"] for r in decode_rows) / source,
        "ms_per_source_frame_multithread": 1e3 * sum(r["decode_s_multithread"] for r in decode_rows if "decode_s_multithread" in r)
        / max(sum(r["source_frames"] for r in decode_rows if "decode_s_multithread" in r), 1),
        "mean_frames_between_keyframes": source / max(sum(r["keyframes"] for r in decode_rows), 1),
        "resize_ms_per_kept_frame": 1e3 * sum(r["resize_s"] for r in decode_rows) / kept,
        "jpeg_roundtrip_ms_per_kept_frame": 1e3 * sum(r["jpeg_roundtrip_s"] for r in decode_rows) / kept,
        "megabits_per_second": 8e-6 * sum(r["bytes"] for r in decode_rows) / (source / 32.0),
    }
    decode["one_stream_realtime_cpu_share"] = decode["ms_per_source_frame_one_thread"] * 32.0 / 1000.0

    # ------------------------------------------------------------------ component costs
    sample = torch.from_numpy(np.stack([clips[p][min(40, len(clips[p]) - 1)] for p in sorted(clips)[:5]])).to(device)
    components = {}
    for b in (1, 2, 5):
        components[f"encoder_adapter_batch{b}"] = timed(lambda b=b: encode(sample[:b]))
        with torch.no_grad():
            components[f"encoder_only_batch{b}"] = timed(lambda b=b: encoder(sample[:b]))
    side = torch.zeros(1, dtype=torch.long, device=device)
    state = observer.init_state(1, device)
    payload = torch.zeros(1, NUM_SLOTS, store.dim, device=device)
    payload[0, 0] = encode(sample[:1])[0]
    response = torch.zeros(1, NUM_SLOTS, dtype=torch.uint8, device=device)
    response[0, 0] = FRAME

    def observe():
        with torch.no_grad(), torch.autocast("cuda"):
            observer.step(payload, response, side, state)

    components["observer_step"] = timed(observe)
    tracker = Tracker(1, store.dim, k, device, detect_fn=getattr(store, "detect_fn", None))
    ctx = tracker.context(5, 1, 1, observer, state, side)
    for name, (policy, budget) in policies.items():
        policy.reset(1, device)
        components[f"select_{name}"] = timed(lambda policy=policy: policy.select(ctx))
    components["upload_one_frame"] = timed(lambda: torch.from_numpy(clips[0][0]).to(device))

    # ------------------------------------------------------------------ closed loop from raw video, both observing teams
    episodes = np.flatnonzero((table.ep_match == m) & (table.ep_round_idx == round_idx))
    closed, agreement = {}, {}
    for name, (policy, budget) in policies.items():
        rows = {"select": [], "prepare": [], "encode": [], "observe": [], "total": []}
        paid = valid = steps = 0
        max_token_diff, logit_diffs, same_choice, total_choice = 0.0, [], 0, 0
        torch.cuda.reset_peak_memory_stats()
        for e in episodes:
            cams = [int(c) for c in table.ep_cams[e]]
            T = int(table.ep_len[e])
            side = store.static_context(torch.as_tensor([e], device=device))["side"]
            reference = rollout(observer, policy, store, np.array([e]), budget, keep_logits=True, keep_trace=True)
            state = observer.init_state(1, device)
            tracker = Tracker(1, store.dim, k, device, detect_fn=getattr(store, "detect_fn", None))
            policy.reset(1, device)
            live_logits = np.zeros((T, k), dtype=np.float32)
            for t in range(T):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                ctx = tracker.context(t, budget, 1, observer, state, side)
                pick = policy.select(ctx)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                slots = [s for s in range(NUM_SLOTS) if bool(pick[0, s])]
                exists = [s for s in slots if t < len(clips[cams[s]])]
                payload = torch.zeros(1, NUM_SLOTS, store.dim, device=device)
                response = torch.zeros(1, NUM_SLOTS, dtype=torch.uint8, device=device)
                for s in slots:
                    response[0, s] = FRAME if s in exists else UNAVAILABLE
                frames = torch.from_numpy(np.stack([clips[cams[s]][t] for s in exists])).to(device) if exists else None
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                if exists:
                    tokens = encode(frames)
                    for j, s in enumerate(exists):
                        payload[0, s] = tokens[j]
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                with torch.no_grad(), torch.autocast("cuda"):
                    logit_now, logit_fut, state = observer.step(payload, response, side, state)
                logit_now = logit_now.float()
                tracker.update(payload, response, torch.sigmoid(logit_now))
                torch.cuda.synchronize()
                t4 = time.perf_counter()
                for key, value in (("select", t1 - t0), ("prepare", t2 - t1), ("encode", t3 - t2), ("observe", t4 - t3), ("total", t4 - t0)):
                    rows[key].append(1e3 * value)
                paid, valid, steps = paid + len(slots), valid + len(exists), steps + 1
                live_logits[t] = logit_now[0].cpu().numpy()
                recorded = reference.trace[0, t] != 0
                same_choice += int(np.array_equal(recorded, pick[0].cpu().numpy()))
                total_choice += 1
            logit_diffs.append(np.abs(live_logits - reference.logit_now[0, :T].astype(np.float32)))
        diffs = np.concatenate(logit_diffs)
        closed[name] = {"budget": budget, "decisions": steps, "paid_per_decision": paid / steps, "encoder_calls_per_decision": valid / steps,
                        **{f"{key}_{stat}": value for key in rows for stat, value in stats(rows[key]).items()},
                        "peak_model_memory_mb": (torch.cuda.max_memory_allocated() - store_bytes) / 2 ** 20}
        agreement[name] = {"same_choice_share": same_choice / total_choice, "logit_abs_diff_mean": float(diffs.mean()),
                           "logit_abs_diff_p99": float(np.quantile(diffs, 0.99)), "logit_abs_diff_max": float(diffs.max())}

    # ------------------------------------------------------------------ token agreement with the cache (all frames of the two episodes)
    token_diff = []
    for e in episodes:
        cams = [int(c) for c in table.ep_cams[e]]
        T = int(table.ep_len[e])
        schedule = torch.ones(1, T, NUM_SLOTS, dtype=torch.bool, device=device)
        cached, response, _ = store.gather_open_loop(torch.as_tensor([e], device=device), schedule)      # audit read of a held-out episode
        for s in range(NUM_SLOTS):
            n = min(T, len(clips[cams[s]]))
            for lo in range(0, n, 64):
                frames = torch.from_numpy(np.stack(clips[cams[s]][lo: min(lo + 64, n)])).to(device)
                live = encode(frames)
                token_diff.append((live - cached[0, lo: lo + len(frames), s]).abs().max(-1).values.cpu().numpy())
            assert bool((response[0, :n, s] == FRAME).all()) and bool((response[0, n:, s] != FRAME).all()), "frame availability differs from the table"
    token_diff = np.concatenate(token_diff)

    out = {"map": args.map, "track": args.track, "match": match_id, "round_idx": int(round_idx), "episodes": [int(e) for e in episodes],
           "shard": remote, "shard_bytes": int(choice.bytes), "download_s": download_s, "gpu": torch.cuda.get_device_name(0),
           "encoder": "facebook/dinov2-small", "encoder_input": args.size, "encoder_parameters_m": encoder.parameters_millions(),
           "adapter_parameters": sum(p.numel() for p in head.parameters()), "observer_parameters": sum(p.numel() for p in observer.parameters()),
           "selector_parameters": {name: sum(p.numel() for p in policy.scorer.parameters()) for name, (policy, _) in policies.items() if hasattr(policy, "scorer")},
           "model_memory_mb": models_bytes / 2 ** 20, "decode": decode, "components": components, "closed_loop": closed,
           "agreement_with_cached_features": {"token_max_abs_diff_mean": float(token_diff.mean()), "token_max_abs_diff_p99": float(np.quantile(token_diff, 0.99)),
                                              "token_max_abs_diff_max": float(token_diff.max()), "frames_compared": int(len(token_diff)), "beliefs": agreement}}
    path = ensure(RESULTS) / f"cost_profile_{args.track}{args.suffix}_{args.map}.json"
    path.write_text(json.dumps(out, indent=1))
    log_event("cost_profile", **{k_: v for k_, v in out.items() if k_ not in ("components", "closed_loop")})
    if not args.keep_shard:
        local.unlink(missing_ok=True)
    print(json.dumps({"decode": decode, "components": components}, indent=1))
    for name, row in closed.items():
        print(f"{name:22s} paid {row['paid_per_decision']:.2f} encoder calls {row['encoder_calls_per_decision']:.2f} total {row['total_mean_ms']:.2f} ms "
              f"(p90 {row['total_p90_ms']:.2f}) encode {row['encode_mean_ms']:.2f} observe {row['observe_mean_ms']:.2f} select {row['select_mean_ms']:.2f} "
              f"peak {row['peak_model_memory_mb']:.0f} MB | choices equal {agreement[name]['same_choice_share']:.4f} logit diff max {agreement[name]['logit_abs_diff_max']:.4f}")
    print("token agreement", out["agreement_with_cached_features"]["token_max_abs_diff_mean"], out["agreement_with_cached_features"]["token_max_abs_diff_max"])


if __name__ == "__main__":
    main()
