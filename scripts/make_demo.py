"""Two-minute demo video: five teammate feeds, the frames the policy paid for, the belief map and the truth.

python scripts/make_demo.py --map de_dust2 --track vis_dino672_full --policy gain_h8 --budget 1

Two held-out rounds are shown for one minute each. They are chosen by a rule that does not look at how well
the model does on them beyond its rank: among test episodes with at least a minute of live play, the episode
with the MEDIAN Brier score under this policy and the episode at the 90th percentile (a bad round). Within a
round the one-minute window is the one in which the five cameras show opponents most often (a property of
the recording, not of the policy). Misses are marked on the map.

Feeds that were not purchased are shown darkened for the viewer; the model never receives them.
The video contains frames of the dataset (CC BY-NC 4.0, game assets by Valve): keep it non-commercial.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from cs2ab import experiments as X
from cs2ab.baselines import schedules as S
from cs2ab.data_adapter.derive import VIS_VISIBLE
from cs2ab.data_adapter.episodes import load_derived, map_matches
from cs2ab.data_adapter.frames import FrameStore
from cs2ab.data_adapter.regions import RegionMap
from cs2ab.evaluation.metrics import episode_targets
from cs2ab.evaluation.rollout import fit_calibrator, rollout
from cs2ab.paths import DERIVED, REPORTS, ensure

W, H, SS = 1280, 720, 2                      # canvas, supersampling factor
SURFACE, PAGE, INK, INK2, GRID = "#191919", "#0b0b0b", "#efefef", "#9c9c9c", "#303030"
BLUE, ORANGE, AQUA, CRITICAL, MUTED = "#338ced", "#e76624", "#00a888", "#dc3c3d", "#5c5c5c"
RAMP = ["#262626", "#0e3d7e", "#1757ac", "#338ced", "#9dc8f7", "#eaf3fe"]       # one hue, dark surface: more is lighter
MAP_BOX = (14, 228, 700, 706)
SIDE_BOX = (716, 228, 1266, 706)
MISS_BELOW = 0.05
STEPS = 240                                  # one minute at 4 Hz


def rgb(hex_color: str) -> tuple:
    return tuple(int(hex_color[i: i + 2], 16) for i in (1, 3, 5))


def font(size: int, bold: bool = False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size * SS)
        except OSError:
            continue
    return ImageFont.load_default()


def ramp_lut() -> np.ndarray:
    stops = np.array([rgb(c) for c in RAMP], dtype=np.float64)
    x = np.linspace(0, 1, 256) * (len(stops) - 1)
    lo = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
    frac = (x - lo)[:, None]
    return (stops[lo] * (1 - frac) + stops[lo + 1] * frac).astype(np.uint8)


def map_raster(map_name: str, width: int, height: int) -> dict:
    """Top-view raster: every walkable pixel is labelled with the region of the nearest training position."""
    path = DERIVED / map_name / f"demo_raster_{width}x{height}.npz"
    if path.exists():
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    from scipy.spatial import cKDTree

    regions = RegionMap.load(map_name)
    rng = np.random.default_rng(0)
    points, ids = [], []
    for row in map_matches(map_name).itertuples():
        if row.split != "train":
            continue
        d = load_derived(map_name, row.match_id)
        mask = d["alive"]
        pos, place = d["pos"][mask], d["place"][mask]
        keep = rng.choice(len(pos), min(len(pos), 20000), replace=False)
        points.append(pos[keep]); ids.append(regions.assign(pos[keep], place[keep]))
    points, ids = np.concatenate(points), np.concatenate(ids)
    lo, hi = points[:, :2].min(0) - 150, points[:, :2].max(0) + 150
    scale = min(width / (hi[0] - lo[0]), height / (hi[1] - lo[1]))
    offset = np.array([(width - scale * (hi[0] - lo[0])) / 2, (height - scale * (hi[1] - lo[1])) / 2])
    xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    world = np.stack([(xs - offset[0]) / scale + lo[0], hi[1] - (ys - offset[1]) / scale], -1).reshape(-1, 2)
    dist, nearest = cKDTree(points[:, :2]).query(world, k=1)
    label = np.where(dist < 70.0, ids[nearest], -1).astype(np.int16).reshape(height, width)
    out = {"label": label, "lo": lo, "hi": hi, "scale": np.float64(scale), "offset": offset}
    np.savez_compressed(path, **out)
    return out


def to_pixel(raster: dict, xy: np.ndarray) -> np.ndarray:
    x = (xy[..., 0] - raster["lo"][0]) * raster["scale"] + raster["offset"][0]
    y = (raster["hi"][1] - xy[..., 1]) * raster["scale"] + raster["offset"][1]
    return np.stack([x, y], -1)


def pick_window(table, e: int) -> int:
    """Start of the one-minute window in which the five cameras show living opponents most often."""
    lo, live = table.span(e)[0], int(table.ep_live[e])
    shows = (((table.vis[lo: lo + live] & VIS_VISIBLE) > 0) & table.enemy_alive[lo: lo + live][:, None, :] & table.cam_alive[lo: lo + live][:, :, None]).any(-1).sum(1)
    if live <= STEPS:
        return 0
    total = np.convolve(shows, np.ones(STEPS, dtype=np.int64), mode="valid")
    return int(total.argmax())


def circle(draw, xy, r, fill=None, outline=None, width=1):
    x, y = xy
    draw.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=fill, outline=outline, width=width * SS)


def text(draw, xy, value, size=13, color=INK, bold=False, anchor="la"):
    draw.text((xy[0] * SS, xy[1] * SS), value, font=font(size, bold), fill=color, anchor=anchor)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="vis_dino672_full")
    parser.add_argument("--observer", default="evgru")
    parser.add_argument("--policy", default="gain_h8")
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frame-tag", default="448x252_q85")
    parser.add_argument("--suffix", default="", help="registry suffix of the run that trained the models")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    import av

    track = X.load_track(args.map, args.track)
    track.suffix = args.suffix
    table, store = track.table, track.store
    k = int(table.k)
    observer = X.load_observer(track, f"s{args.seed}__{args.observer}")
    if observer is None:
        raise SystemExit("train the observer first")
    if args.policy == "round_robin_alive":
        policy = S.RoundRobin(skip_dead=True)
    elif args.policy == "all_five":
        policy = S.AllCameras()
    else:
        policy = X.load_selector(track, observer, args.seed, args.observer, args.policy, args.budget)
        if policy is None:
            raise SystemExit("train the selector first")
    prior = X.TimePrior(table, device=store.device)
    val_eps, test_eps = table.episodes_of("val"), table.episodes_of("test")

    def calibrate(model, schedule, budget):
        """Platt scaling fitted on validation rounds only, exactly as in the reported tables."""
        val = rollout(model, schedule, store, val_eps, budget, keep_logits=True)
        return fit_calibrator(val.logit_now, val.logit_fut, episode_targets(table, val_eps, device=store.device, max_len=val.logit_now.shape[1]), device=store.device)

    calibrator = calibrate(observer, policy, args.budget)
    prior_calibrator = calibrate(prior, S.NoQuery(), 1)
    test = rollout(observer, policy, store, test_eps, args.budget, calibrator=calibrator)
    score = test.sums.brier_now / test.sums.cells_now
    long_enough = np.flatnonzero(table.ep_live[test_eps] >= STEPS)
    order = long_enough[np.argsort(score[long_enough])]
    chosen = [("a typical round (median score among held-out rounds)", int(test_eps[order[len(order) // 2]])),
              ("a hard round (90th percentile of the loss)", int(test_eps[order[int(0.9 * (len(order) - 1))]]))]
    episodes = np.array([e for _, e in chosen])
    result = rollout(observer, policy, store, episodes, args.budget, keep_logits=True, keep_trace=True)
    base = rollout(prior, S.NoQuery(), store, episodes, 1, keep_logits=True)
    cal_now = torch.sigmoid(torch.as_tensor(result.logit_now.astype(np.float32)) * calibrator.a_now + calibrator.b_now).numpy()
    prior_now = torch.sigmoid(torch.as_tensor(base.logit_now.astype(np.float32)) * prior_calibrator.a_now + prior_calibrator.b_now).numpy()

    raster = map_raster(args.map, MAP_BOX[2] - MAP_BOX[0], MAP_BOX[3] - MAP_BOX[1])
    label = np.kron(raster["label"], np.ones((SS, SS), dtype=np.int16))
    lut = ramp_lut()
    out_dir = ensure(REPORTS / "demo")
    out_path = out_dir / (args.out or f"demo_{args.map}_{args.track}_{args.policy}_k{args.budget}.mp4")
    container = av.open(str(out_path), "w")
    stream = container.add_stream("libx264", rate=8)
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
    stream.options = {"crf": "21", "preset": "medium"}
    policy_text = {"gain_h8": "Gain selector", "round_robin_alive": "Round robin", "all_five": "All five cameras"}.get(args.policy, args.policy)
    input_text = "camera frames through the frozen encoder and the evidence adapter" if args.track.startswith("vis_") else "label-derived evidence tokens (privileged track)"
    stills, manifest = [], []
    tile_w, tile_h, tile_gap, tile_y = 244, 137, 8, 52

    for segment, (title, e) in enumerate(chosen):
        lo, T = table.span(e)[0], int(table.ep_len[e])
        start = pick_window(table, e)
        match_id = str(table.match_ids[int(table.ep_match[e])])
        frames = FrameStore(args.frame_tag, match_id)
        round_idx, cams = int(table.ep_round_idx[e]), [int(c) for c in table.ep_cams[e]]
        y_now = table.Y[lo: lo + T].astype(np.float32)
        p_now, q_now = cal_now[segment, :T], prior_now[segment, :T]
        brier_model, brier_prior = ((p_now - y_now) ** 2).mean(1), ((q_now - y_now) ** 2).mean(1)
        trace = result.trace[segment, :T]
        steps = range(start, min(start + STEPS, int(table.ep_live[e])))
        paid = valid = 0
        manifest.append({"segment": title, "episode": e, "match": match_id, "round_idx": round_idx, "side": "CT" if int(table.ep_side[e]) == 3 else "T",
                         "first_step": start, "steps": len(steps), "brier_model": float(brier_model[list(steps)].mean()), "brier_prior": float(brier_prior[list(steps)].mean())})
        for t in steps:
            canvas = Image.new("RGB", (W * SS, H * SS), rgb(PAGE))
            draw = ImageDraw.Draw(canvas)
            text(draw, (14, 12), f"Where are the opponents?  {args.map} · held-out match {match_id} · round {round_idx} · {title}", 15, INK, bold=True)
            text(draw, (W - 14, 12), f"{t / 4:5.1f} s", 15, INK, bold=True, anchor="ra")
            # --- feeds
            for s in range(5):
                x0 = 14 + s * (tile_w + tile_gap)
                code = int(trace[t, s])
                key = (round_idx, cams[s], t)
                if key in frames:
                    image = frames.get_image(*key).convert("RGB").resize((tile_w * SS, tile_h * SS), Image.Resampling.BILINEAR)
                    if code != 1:
                        image = ImageEnhance.Brightness(ImageEnhance.Color(image).enhance(0.15)).enhance(0.3)
                else:
                    image = Image.new("RGB", (tile_w * SS, tile_h * SS), rgb(SURFACE))
                canvas.paste(image, (x0 * SS, tile_y * SS))
                if key not in frames:
                    text(draw, (x0 + tile_w / 2, tile_y + tile_h / 2), "no frame: this player is gone", 12, INK2, anchor="mm")
                status = {0: "not purchased", 1: "purchased", 2: "purchased, nothing returned"}.get(code, "purchased, removed")
                if code != 0:
                    draw.rectangle([x0 * SS, tile_y * SS, (x0 + tile_w) * SS - 1, (tile_y + tile_h) * SS - 1], outline=rgb(AQUA), width=(3 if code == 1 else 1) * SS)
                valid += int(code == 1)
                paid += int(code != 0)
                text(draw, (x0, tile_y + tile_h + 6), f"Camera {s + 1}", 12, INK, bold=True)
                text(draw, (x0 + 66, tile_y + tile_h + 6), status, 12, INK if code == 1 else INK2)
            # --- belief map
            mx, my = MAP_BOX[0], MAP_BOX[1]
            draw.rectangle([mx * SS, my * SS, MAP_BOX[2] * SS, MAP_BOX[3] * SS], fill=rgb(SURFACE))
            level = np.clip(np.sqrt(p_now[t]) * 255, 0, 255).astype(np.int64)
            colors = np.concatenate([lut[level], np.array([rgb(SURFACE)], dtype=np.uint8)])       # index -1 -> surface
            canvas.paste(Image.fromarray(colors[label]), (mx * SS, my * SS))
            cam_px = to_pixel(raster, table.cam_pos[lo + t][:, :2]) + [mx, my]
            for s in range(5):
                if not table.cam_alive[lo + t, s]:
                    continue
                yaw = np.deg2rad(float(table.cam_yaw[lo + t, s]))
                tip = cam_px[s] + 13 * np.array([np.cos(yaw), -np.sin(yaw)])
                draw.line([cam_px[s][0] * SS, cam_px[s][1] * SS, tip[0] * SS, tip[1] * SS], fill=rgb(INK), width=2 * SS)
                circle(draw, cam_px[s], 5, fill=rgb(INK), outline=rgb(SURFACE), width=2)
                if int(trace[t, s]) == 1:
                    circle(draw, cam_px[s], 10, outline=rgb(AQUA), width=2)
            enemy_px = to_pixel(raster, table.enemy_pos[lo + t][:, :2]) + [mx, my]
            misses = 0
            for j in range(5):
                if not table.enemy_alive[lo + t, j]:
                    continue
                circle(draw, enemy_px[j], 6, fill=rgb(ORANGE), outline=rgb(SURFACE), width=2)
                if p_now[t, int(table.enemy_region[lo + t, j])] < MISS_BELOW:
                    circle(draw, enemy_px[j], 12, outline=rgb(CRITICAL), width=2)
                    misses += 1
            text(draw, (mx + 12, my + 10), "Belief: probability that a region holds an opponent", 13, INK, bold=True)
            # ramp legend (square-root scale)
            lx, ly = mx + 12, MAP_BOX[3] - 30
            bar_img = Image.fromarray(np.repeat(lut[np.linspace(0, 255, 160 * SS).astype(int)][None], 8 * SS, 0))
            canvas.paste(bar_img, (lx * SS, ly * SS))
            for value in (0.0, 0.1, 0.5, 1.0):
                text(draw, (lx + 160 * np.sqrt(value), ly + 11), f"{value:.0%}", 11, INK2, anchor="ma")
            # --- side panel
            sx, sy = SIDE_BOX[0], SIDE_BOX[1]
            draw.rectangle([sx * SS, sy * SS, SIDE_BOX[2] * SS, SIDE_BOX[3] * SS], fill=rgb(SURFACE))
            done = t - start + 1
            lines = [("Policy", f"{policy_text}, {args.budget} of 5 cameras per decision (4 decisions per second)"),
                     ("Model input", input_text),
                     ("Frames purchased", f"{paid} so far, {valid} of them exist; all five cameras would be {5 * done}"),
                     ("Brier score so far ×1000", f"model {1e3 * brier_model[start: t + 1].mean():.1f}   prior without frames {1e3 * brier_prior[start: t + 1].mean():.1f}"),
                     ("Opponents alive", f"{int(table.enemy_alive[lo + t].sum())}, of which {misses} in a region the model gives under {MISS_BELOW:.0%}")]
            for i, (name, value) in enumerate(lines):
                text(draw, (sx + 16, sy + 12 + i * 38), name, 12, INK2)
                text(draw, (sx + 16, sy + 28 + i * 38), value, 13, INK)
            # strip chart: per-step Brier, model vs prior
            cx0, cy0, cx1, cy1 = sx + 16, sy + 238, SIDE_BOX[2] - 46, sy + 348
            text(draw, (cx0, cy0 - 22), "Brier score per decision ×1000 (lower is better)", 12, INK2)
            window = np.arange(start, start + len(steps))
            top = max(float(brier_prior[window].max()), float(brier_model[window].max())) * 1.1
            for frac in (0.0, 0.5, 1.0):
                yy = cy1 - frac * (cy1 - cy0)
                draw.line([cx0 * SS, yy * SS, cx1 * SS, yy * SS], fill=rgb(GRID), width=SS)
                text(draw, (cx1 + 8, yy), f"{1e3 * frac * top:.0f}", 10, INK2, anchor="lm")
            for series, color in ((brier_prior, MUTED), (brier_model, BLUE)):
                pts = [((cx0 + (i / max(len(window) - 1, 1)) * (cx1 - cx0)) * SS, (cy1 - min(series[w] / top, 1.0) * (cy1 - cy0)) * SS) for i, w in enumerate(window) if w <= t]
                if len(pts) > 1:
                    draw.line(pts, fill=rgb(color), width=2 * SS, joint="curve")
            # legend
            ly = sy + 364
            draw.line([(sx + 16) * SS, (ly + 8) * SS, (sx + 40) * SS, (ly + 8) * SS], fill=rgb(BLUE), width=2 * SS)
            text(draw, (sx + 48, ly), "model", 12, INK2)
            draw.line([(sx + 110) * SS, (ly + 8) * SS, (sx + 134) * SS, (ly + 8) * SS], fill=rgb(MUTED), width=2 * SS)
            text(draw, (sx + 142, ly), "prior without frames", 12, INK2)
            ly += 28
            circle(draw, (sx + 24, ly + 8), 6, fill=rgb(ORANGE), outline=rgb(SURFACE), width=2)
            text(draw, (sx + 48, ly), "opponent (truth, never shown to the model)", 12, INK2)
            ly += 24
            circle(draw, (sx + 24, ly + 8), 9, outline=rgb(CRITICAL), width=2)
            circle(draw, (sx + 24, ly + 8), 4, fill=rgb(ORANGE))
            text(draw, (sx + 48, ly), f"miss: opponent in a region given under {MISS_BELOW:.0%}", 12, INK2)
            ly += 24
            circle(draw, (sx + 24, ly + 8), 5, fill=rgb(INK), outline=rgb(SURFACE), width=2)
            text(draw, (sx + 48, ly), "teammate camera and heading", 12, INK2)
            circle(draw, (sx + 262, ly + 8), 9, outline=rgb(AQUA), width=2)
            circle(draw, (sx + 262, ly + 8), 5, fill=rgb(INK))
            text(draw, (sx + 280, ly), "frame purchased now", 12, INK2)
            frame_rgb = np.asarray(canvas.resize((W, H), Image.Resampling.LANCZOS))
            video_frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            for _ in range(2):                                                   # 8 fps container, 4 decisions per second
                for packet in stream.encode(video_frame):
                    container.mux(packet)
            if t - start in (STEPS // 4, STEPS // 2, 3 * STEPS // 4):
                still = out_dir / f"still_{args.track}_{args.policy}_s{segment}_t{t}.png"
                Image.fromarray(frame_rgb).save(still)
                stills.append(still.name)
        frames.close()
        manifest[-1].update(paid=paid, valid=valid)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    (out_dir / (out_path.stem + ".json")).write_text(json.dumps({"video": out_path.name, "track": args.track, "policy": args.policy, "budget": args.budget,
                                                                 "observer": args.observer, "seed": args.seed, "segments": manifest, "stills": stills}, indent=1))
    print("wrote", out_path, manifest)


if __name__ == "__main__":
    main()
