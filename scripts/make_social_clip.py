"""Square social clip: one held-out round seen by the visual-track observer, which reads one teammate camera per
decision step and maps where it believes the opponents are.

    python scripts/make_social_clip.py

The defaults rebuild reports/demo/social_de_dust2_vis_dino672_full_gain_h8_k1.mp4 (1080x1080, 32 fps, about 25 s,
silent). Models, calibration (Platt scaling on validation rounds) and policy are those of scripts/make_demo.py.

Stages. Each caches its result under DATA_ROOT/social and reuses it on the next run (--fresh recomputes):
  rollout   calibrated belief on every held-out round, the purchase trace and the calibrated time prior
  window    the clip, chosen by a fixed rule: the held-out round whose purchased frames show an opponent most often
            within some 96-step window. The clip starts 3 steps before the first such frame and ends 1.5 s after
            the last opponent death within 96 steps of that start. This is a showcase pick, and the clip says so.
  geometry  top view of the map: each pixel takes the region that most nearby training positions belong to
            (smoothed), with a soft edge where the walkable area ends; training matches only
  footage   the round's five teammate camera clips, read by HTTP range requests out of the base shard at the
            pinned dataset revision (only those members), decoded at the source rate of 32 fps
  render    frames drawn at 2x and downsampled (PIL + numpy), H.264 High, CRF 15, yuv420p, tagged BT.709

Writes the MP4 and a JSON manifest to reports/demo/. The clip contains dataset frames (CC BY-NC 4.0, game assets by
Valve): keep its use non-commercial and keep the credit line. Fonts: Inter and JetBrains Mono (SIL OFL), installed.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from cs2ab.data_adapter import hub
from cs2ab.paths import DATA_ROOT, DERIVED, FRAMES, HUB_DIR, REPORTS, ensure

FPS = 32                                    # source clips: one frame per 2 ticks; a 4 Hz decision step is 8 frames
SS = 2                                      # supersampling
WINDOW = 96                                 # steps scanned for sightings (24 s)
LEAD, TAIL = 3, 6                           # steps shown before the first sighting and after the last opponent death
C4_SECONDS = 40.0

# ---------------------------------------------------------------- layout (output pixels)
W = H = 1080
MARGIN = 44
TILE_X, TILE_W, TILE_H, TILE_GAP, TILE_Y = 44, 280, 158, 11, 150
MAP_X, MAP_Y, MAP_W, MAP_H = 352, 150, 684, 730
RADIUS = 7

# ---------------------------------------------------------------- palette
BG = (10, 11, 13)
PANEL = (19, 21, 25)
MAP_BASE = (31, 34, 40)
TEXT1, TEXT2, TEXT3 = (236, 237, 239), (152, 158, 168), (98, 104, 114)
BLUE = (112, 170, 255)
WHITE = (246, 246, 246)
HEAT = [(0.00, MAP_BASE), (0.20, (52, 42, 42)), (0.36, (112, 44, 26)), (0.52, (186, 66, 18)),
        (0.68, (243, 112, 28)), (0.85, (252, 184, 116)), (1.00, (255, 236, 212))]
GAMMA = 0.6                                 # colour position = probability ** GAMMA
PLACE_LABELS = {
    "de_dust2": {"BombsiteA": "A SITE", "BombsiteB": "B SITE", "LongA": "LONG", "Catwalk": "CATWALK", "Middle": "MID",
                 "CTSpawn": "CT SPAWN", "TSpawn": "T SPAWN", "UpperTunnel": "TUNNELS"},
}

FONT_DIRS = (Path.home() / "AppData/Local/Microsoft/Windows/Fonts", Path("C:/Windows/Fonts"))


def font_path(name: str) -> str:
    for folder in FONT_DIRS:
        if (folder / name).exists():
            return str(folder / name)
    raise SystemExit(f"font {name} not found: install Inter (variable) and JetBrains Mono, both SIL OFL")


INTER = font_path("Inter-VariableFont_opsz,wght.ttf")
MONO = font_path("JetBrainsMono-Medium.ttf")
MONO_BOLD = font_path("JetBrainsMono-Bold.ttf")


def inter(size: float, weight: int = 400) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(INTER, round(size * SS))
    font.set_variation_by_axes([min(max(size, 14), 32), weight])
    return font


def mono(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(MONO_BOLD if bold else MONO, round(size * SS))


def tracked(draw, xy, text, font, fill, tracking=1.0, anchor="l"):
    """Draw text with extra letter spacing (tracking in output px). anchor: l, m or r on the x axis, baseline-middle y."""
    widths = [draw.textlength(ch, font=font) for ch in text]
    total = sum(widths) + tracking * SS * (len(text) - 1)
    x = xy[0] - {"l": 0, "m": total / 2, "r": total}[anchor]
    for ch, w in zip(text, widths):
        draw.text((x, xy[1]), ch, font=font, fill=fill, anchor="lm")
        x += w + tracking * SS
    return total


def heat_lut(n: int = 1024) -> np.ndarray:
    xs = np.linspace(0, 1, n)
    stops = np.array([s for s, _ in HEAT]); cols = np.array([c for _, c in HEAT], np.float32)
    return np.stack([np.interp(xs, stops, cols[:, i]) for i in range(3)], -1).astype(np.float32)


# ---------------------------------------------------------------- anti-aliased drawing on a float canvas
def sdf_disc(shape, cx, cy, r):
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return np.clip(r - np.hypot(xs + 0.5 - cx, ys + 0.5 - cy) + 0.5, 0, 1)


def rounded_rect_alpha(w, h, r):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    qx = np.maximum(np.abs(xs - w / 2) - (w / 2 - r), 0)
    qy = np.maximum(np.abs(ys - h / 2) - (h / 2 - r), 0)
    return np.clip(0.5 - (np.hypot(qx, qy) - r), 0, 1)


def _clip(canvas, x0, y0, h, w):
    X0, Y0 = max(x0, 0), max(y0, 0)
    X1, Y1 = min(x0 + w, canvas.shape[1]), min(y0 + h, canvas.shape[0])
    return X0, Y0, X1, Y1


def blend(canvas, x0, y0, color, alpha):
    h, w = alpha.shape
    X0, Y0, X1, Y1 = _clip(canvas, x0, y0, h, w)
    if X1 <= X0 or Y1 <= Y0:
        return
    a = alpha[Y0 - y0: Y1 - y0, X0 - x0: X1 - x0, None]
    c = np.asarray(color, np.float32)
    if c.ndim == 3:
        c = c[Y0 - y0: Y1 - y0, X0 - x0: X1 - x0]
    region = canvas[Y0:Y1, X0:X1]
    region += (c - region) * a


def screen(canvas, x0, y0, color, alpha):
    """Screen blend: lightens what is underneath, never darkens it."""
    h, w = alpha.shape
    X0, Y0, X1, Y1 = _clip(canvas, x0, y0, h, w)
    if X1 <= X0 or Y1 <= Y0:
        return
    a = alpha[Y0 - y0: Y1 - y0, X0 - x0: X1 - x0, None]
    c = np.asarray(color, np.float32) / 255.0
    region = canvas[Y0:Y1, X0:X1]
    region[:] = 255.0 - (255.0 - region) * (1 - c * a)


def disc(canvas, cx, cy, r, color, alpha=1.0):
    pad = int(r + 3)
    x0, y0 = int(np.floor(cx)) - pad, int(np.floor(cy)) - pad
    blend(canvas, x0, y0, color, sdf_disc((2 * pad + 2, 2 * pad + 2), cx - x0, cy - y0, r) * alpha)


def ring(canvas, cx, cy, r, width, color, alpha=1.0):
    pad = int(r + width + 3)
    x0, y0 = int(np.floor(cx)) - pad, int(np.floor(cy)) - pad
    shape = (2 * pad + 2, 2 * pad + 2)
    a = sdf_disc(shape, cx - x0, cy - y0, r + width / 2) - sdf_disc(shape, cx - x0, cy - y0, r - width / 2)
    blend(canvas, x0, y0, color, np.clip(a, 0, 1) * alpha)


def segment(canvas, p, q, width, color, alpha=1.0):
    x0, y0 = int(min(p[0], q[0]) - width - 2), int(min(p[1], q[1]) - width - 2)
    x1, y1 = int(max(p[0], q[0]) + width + 3), int(max(p[1], q[1]) + width + 3)
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
    pa = np.stack([xs - p[0], ys - p[1]], -1)
    ba = np.array([q[0] - p[0], q[1] - p[1]], np.float32)
    t = np.clip((pa @ ba) / max(float(ba @ ba), 1e-6), 0, 1)
    d = np.linalg.norm(pa - t[..., None] * ba, axis=-1)
    blend(canvas, x0, y0, color, np.clip(width / 2 - d + 0.5, 0, 1) * alpha)


def wedge_alpha(shape, cx, cy, yaw, half_angle, length):
    """A view cone: circular sector that fades out with distance; anti-aliased sides."""
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32) + 0.5
    dx, dy = xs - cx, ys - cy
    dist = np.hypot(dx, dy)
    diff = np.abs((np.arctan2(-dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi)
    edge = np.clip((half_angle - diff) * np.maximum(dist, 1) + 0.5, 0, 1)
    return edge * np.clip(1 - dist / length, 0, 1) ** 1.6


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


# ---------------------------------------------------------------- stage 1: rollout
def run_rollout(args, path: Path) -> None:
    import torch

    from cs2ab import experiments as X
    from cs2ab.baselines import schedules as S
    from cs2ab.evaluation.metrics import episode_targets
    from cs2ab.evaluation.rollout import fit_calibrator, rollout

    track = X.load_track(args.map, args.track)
    track.suffix = args.suffix
    table, store = track.table, track.store
    observer = X.load_observer(track, f"s{args.seed}__{args.observer}")
    if observer is None:
        raise SystemExit("train the observer first")
    policy = X.load_selector(track, observer, args.seed, args.observer, args.policy, args.budget)
    if policy is None:
        raise SystemExit("train the selector first")
    prior = X.TimePrior(table, device=store.device)
    val_eps, test_eps = table.episodes_of("val"), table.episodes_of("test")

    def calibrate(model, schedule, budget):
        """Platt scaling fitted on validation rounds only, exactly as in the reported tables."""
        val = rollout(model, schedule, store, val_eps, budget, keep_logits=True)
        return fit_calibrator(val.logit_now, val.logit_fut, episode_targets(table, val_eps, device=store.device, max_len=val.logit_now.shape[1]), device=store.device)

    cal, cal_prior = calibrate(observer, policy, args.budget), calibrate(prior, S.NoQuery(), 1)
    res = rollout(observer, policy, store, test_eps, args.budget, keep_logits=True, keep_trace=True)
    base = rollout(prior, S.NoQuery(), store, test_eps, 1, keep_logits=True)

    def prob(logits, a, b):
        return torch.sigmoid(torch.as_tensor(logits.astype(np.float32)) * a + b).numpy().astype(np.float16)

    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, episodes=test_eps, p_now=prob(res.logit_now, cal.a_now, cal.b_now),
                        q_now=prob(base.logit_now, cal_prior.a_now, cal_prior.b_now), trace=res.trace)
    tmp.replace(path)


# ---------------------------------------------------------------- stage 2: the clip window
def pick_clip(table, beliefs) -> dict:
    """The held-out round and steps to show; uses what the policy bought and what the cameras saw, not the score."""
    from cs2ab.data_adapter.derive import VIS_VISIBLE

    best = None
    for row, e in enumerate(beliefs["episodes"]):
        e = int(e)
        lo, live = table.span(e)[0], int(table.ep_live[e])
        if live < WINDOW + 8:
            continue
        enemy_alive, cam_alive = table.enemy_alive[lo: lo + live], table.cam_alive[lo: lo + live]
        visible = ((table.vis[lo: lo + live] & VIS_VISIBLE) > 0) & enemy_alive[:, None, :] & cam_alive[:, :, None]
        sighted = (visible & (beliefs["trace"][row, :live] == 1)[:, :, None]).any((1, 2))      # purchased frame shows one
        counts = np.convolve(sighted.astype(float), np.ones(WINDOW), "valid")
        s = int(counts.argmax())
        if best is None or counts[s] > best["sightings"]:
            best = {"episode": e, "row": row, "scan_start": s, "sightings": int(counts[s]), "sighted": sighted,
                    "enemy_alive": enemy_alive, "live": live}
    if best is None:
        raise SystemExit(f"no held-out round has {WINDOW + 8} live steps")
    s = best["scan_start"]
    start = max(1, s + int(np.argmax(best["sighted"][s: s + WINDOW])) - LEAD)
    alive = best["enemy_alive"]
    deaths = np.flatnonzero(np.r_[False, (alive[:-1] & ~alive[1:]).any(1)])
    deaths = deaths[(deaths >= start) & (deaths < start + WINDOW)]
    end = int(deaths[-1]) + TAIL if len(deaths) else start + WINDOW
    best.update(start=start, end=min(end, best["live"]))
    return best


def clip_scores(table, beliefs, clip) -> dict:
    """Brier score of the clip and of its round against the calibrated time prior, and the round's rank."""
    gains = []
    for row, e in enumerate(beliefs["episodes"]):
        lo, live = table.span(int(e))[0], int(table.ep_live[int(e)])
        y = table.Y[lo: lo + live].astype(np.float32)
        p, q = beliefs["p_now"][row, :live].astype(np.float32), beliefs["q_now"][row, :live].astype(np.float32)
        gains.append(1 - ((p - y) ** 2).mean() / ((q - y) ** 2).mean())
    gains = np.array(gains)
    row, e = clip["row"], clip["episode"]
    lo, live = table.span(e)[0], clip["live"]
    y = table.Y[lo: lo + live].astype(np.float32)
    bm = ((beliefs["p_now"][row, :live].astype(np.float32) - y) ** 2).mean(1)
    bq = ((beliefs["q_now"][row, :live].astype(np.float32) - y) ** 2).mean(1)
    w = slice(clip["start"], clip["end"])
    trace = beliefs["trace"][row, w]
    return {
        "brier_clip": {"model": float(bm[w].mean()), "prior": float(bq[w].mean()), "gain_over_prior": float(1 - bm[w].mean() / bq[w].mean())},
        "brier_round_live_steps": {"model": float(bm.mean()), "prior": float(bq.mean()), "gain_over_prior": float(gains[row])},
        "round_gain_rank": [int((gains > gains[row]).sum()) + 1, len(gains)],
        "median_round_gain_over_prior": float(np.median(gains)),
        "purchases_in_clip": {"steps": int(trace.shape[0]), "frame_returned": int((trace == 1).sum()), "dead_camera": int((trace == 2).sum())},
    }


# ---------------------------------------------------------------- stage 3: map geometry
def build_geometry(map_name: str, w2: int, h2: int, path: Path) -> None:
    from scipy import ndimage
    from scipy.spatial import cKDTree

    from cs2ab.data_adapter.episodes import load_derived, map_matches
    from cs2ab.data_adapter.regions import RegionMap

    regions = RegionMap.load(map_name)
    rng = np.random.default_rng(0)
    points, ids = [], []
    for row in map_matches(map_name).itertuples():
        if row.split != "train":
            continue
        d = load_derived(map_name, row.match_id)
        mask = d["alive"]
        pos, place = d["pos"][mask], d["place"][mask]
        keep = rng.choice(len(pos), min(len(pos), 40000), replace=False)
        points.append(pos[keep, :2]); ids.append(regions.assign(pos[keep], place[keep]))
    points, ids = np.concatenate(points).astype(np.float64), np.concatenate(ids)

    pad = 110.0
    lo, hi = points.min(0) - pad, points.max(0) + pad
    scale = min(w2 / (hi[0] - lo[0]), h2 / (hi[1] - lo[1]))            # px per world unit
    offset = np.array([(w2 - scale * (hi[0] - lo[0])) / 2, (h2 - scale * (hi[1] - lo[1])) / 2])
    xs, ys = np.meshgrid(np.arange(w2) + 0.5, np.arange(h2) + 0.5)
    world = np.stack([(xs - offset[0]) / scale + lo[0], hi[1] - (ys - offset[1]) / scale], -1).reshape(-1, 2)

    # distance-weighted vote over the 24 nearest training positions
    dist, nearest = cKDTree(points).query(world, k=24, workers=-1)
    near_ids = ids[nearest]
    weight = 1.0 / np.maximum(dist, 4.0)
    label = np.full(len(world), -1, dtype=np.int16)
    todo = np.flatnonzero(dist[:, 0] < 90.0)
    for start in range(0, len(todo), 100000):
        rows = todo[start: start + 100000]
        flat = (np.arange(len(rows))[:, None] * regions.k + near_ids[rows]).ravel()
        votes = np.bincount(flat, weights=weight[rows].ravel(), minlength=len(rows) * regions.k).reshape(len(rows), regions.k)
        label[rows] = votes.argmax(1)
    label = label.reshape(h2, w2)

    # majority smoothing: each pixel takes the region with the largest Gaussian-weighted share nearby
    best = np.full(label.shape, -1.0, dtype=np.float32)
    smooth = np.full(label.shape, -1, dtype=np.int16)
    for r in range(regions.k):
        share = ndimage.gaussian_filter((label == r).astype(np.float32), 5.0)
        better = share > best
        best[better], smooth[better] = share[better], r
    label = smooth
    # one connected piece per region; stray pieces (floors that overlap seen from above) join their neighbours
    for r in range(regions.k):
        comp, n = ndimage.label(label == r)
        if n > 1:
            sizes = ndimage.sum(np.ones(comp.shape, np.float32), comp, range(1, n + 1))
            label[(comp > 0) & (comp != 1 + int(np.argmax(sizes)))] = -1
    missing = label < 0
    if missing.any():
        near = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
        label = label[near[0], near[1]]

    # walkable coverage: close to a training position, smooth anti-aliased edge, no specks
    inside = (dist[:, 0] < 46.0).reshape(h2, w2)
    inside = ndimage.binary_closing(inside, iterations=3)
    inside = ndimage.binary_opening(inside, iterations=2)
    lab, n = ndimage.label(inside)
    sizes = ndimage.sum(inside, lab, range(1, n + 1))
    inside = np.isin(lab, 1 + np.flatnonzero(sizes > 0.002 * inside.sum()))
    inside = ndimage.gaussian_filter(inside.astype(np.float32), 2.5) > 0.5
    coverage = ndimage.gaussian_filter(inside.astype(np.float32), 0.9)
    coverage = np.clip((coverage - 0.5) * 2.0 + 0.5, 0, 1)

    # thin gaps between regions (about one output pixel)
    edge = np.zeros_like(inside)
    for dy, dx in ((0, 1), (1, 0)):
        edge |= (np.roll(label, dy, 0) != label) if dy else (np.roll(label, dx, 1) != label)
    edge = ndimage.binary_dilation(edge, structure=np.ones((2, 2), bool))
    gap = np.clip(ndimage.gaussian_filter(edge.astype(np.float32), 0.6) * 1.25, 0, 1)

    # label anchors: the point deepest inside each named place
    spec = json.loads((DERIVED / map_name / f"regions_k{regions.k}.json").read_text())
    region_place = np.array(spec["place_name"])
    anchors = {}
    for name in sorted(set(region_place)):
        member = np.isin(label, np.flatnonzero(region_place == name)) & inside
        if member.sum() < 50:
            continue
        depth = ndimage.distance_transform_edt(member)
        y, x = np.unravel_index(depth.argmax(), depth.shape)
        anchors[name] = (float(x), float(y), float(depth.max()))

    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, label=label, coverage=coverage.astype(np.float32), gap=gap.astype(np.float32), inside=inside,
                        lo=lo, hi=hi, scale=np.float64(scale), offset=offset, region_place=region_place,
                        anchor_names=np.array(list(anchors)), anchor_xyd=np.array(list(anchors.values())))
    tmp.replace(path)


# ---------------------------------------------------------------- stage 4: footage
def clip_name(match: str, round_idx: int, pov: int) -> str:
    return f"match_{match}__r{round_idx:03d}_p{pov:02d}.rgb.mp4"


def shard_candidates(map_name: str, match: str, round_idx: int, frame_tag: str) -> list[str]:
    """Base shards that may hold the round: those whose local frame-store index lists it, else all of the match's."""
    found = []
    for index in sorted((FRAMES / frame_tag / match).glob("*.idx.npy")):
        if (np.load(index)["round_idx"] == round_idx).any():
            found.append(f"shards/{hub.match_dir(map_name, match)}/{index.name.replace('.idx.npy', '.tar')}")
    if found:
        return found
    listing = HUB_DIR / "indexes" / "shards.parquet"
    shards = pd.read_parquet(listing if listing.exists() else hub.fetch("indexes/shards.parquet"))
    return sorted(shards[shards.match_id == match].file)


def fetch_footage(map_name: str, match: str, round_idx: int, povs: list[int], frame_tag: str, raw: Path) -> dict:
    """Copy the round's camera clips out of their base shard by range requests, without downloading the shard."""
    from huggingface_hub import HfFileSystem

    source = raw / "source.json"
    want = {clip_name(match, round_idx, pov) for pov in povs}
    if source.exists() and all((raw / name).exists() for name in want):
        return json.loads(source.read_text())
    ensure(raw)
    fs, got, used = HfFileSystem(), set(), []
    for shard in shard_candidates(map_name, match, round_idx, frame_tag):
        with fs.open(f"datasets/{hub.REPO_ID}@{hub.DATASET_REVISION}/{shard}", "rb", block_size=1 << 15) as handle, \
                tarfile.open(fileobj=handle, mode="r:") as archive:
            for member in archive:
                name = member.name.rsplit("/", 1)[-1]
                if name not in want or name in got or not member.isfile():
                    continue
                part = raw / (name + ".part")
                part.write_bytes(archive.extractfile(member).read())
                part.replace(raw / name)
                got.add(name)
                if shard not in used:
                    used.append(shard)
                print(f"  {name} from {shard}", flush=True)
                if got == want:
                    break
        if got == want:
            break
    if got != want:
        raise SystemExit(f"camera clips not found: {sorted(want - got)}")
    record = {"repo": hub.REPO_ID, "revision": hub.DATASET_REVISION, "shards": used, "members": sorted(want)}
    source.write_text(json.dumps(record, indent=2))
    return record


def decode_footage(raw: Path, out: Path, match: str, round_idx: int, povs: list[int], first: int, last: int) -> None:
    """Video frames [first, last) of each camera as JPEG named by frame index (frame i is tick f0 + 2 i).
    A camera's recording stops when its player dies; the renderer draws that tile as "player down"."""
    import av

    for pov in povs:
        folder = out / f"pov{pov}"
        done = folder / "frames.txt"
        if done.exists():
            continue
        ensure(folder)
        count = 0
        with av.open(str(raw / clip_name(match, round_idx, pov))) as container:
            stream = container.streams.video[0]
            if abs(float(stream.average_rate) - FPS) > 1e-6:
                raise SystemExit(f"expected {FPS} fps source footage, got {stream.average_rate}")
            stream.thread_type = "AUTO"
            for index, frame in enumerate(container.decode(stream)):
                if index >= last:
                    break
                if index >= first:
                    Image.fromarray(frame.to_ndarray(width=640, height=360, format="rgb24", interpolation="AREA")).save(folder / f"{index:05d}.jpg", quality=93)
                    count += 1
        done.write_text(f"{count} of {last - first} frames\n")
        print(f"  camera {pov}: {count} of {last - first} frames", flush=True)


# ---------------------------------------------------------------- stage 5: render
def load_round(map_name: str, table, beliefs, clip, footage: Path) -> dict:
    e, row = clip["episode"], clip["row"]
    T = int(table.ep_len[e])
    match = str(table.match_ids[int(table.ep_match[e])])
    data = {
        "map": map_name,
        "f0": int(table.ep_f0[e]),
        "cams": [int(c) for c in table.ep_cams[e]],
        "enemies": [int(c) for c in table.ep_enemies[e]],
        "p": beliefs["p_now"][row, :T].astype(np.float32),
        "trace": beliefs["trace"][row, :T],
        "round_idx": int(table.ep_round_idx[e]),
        "footage": footage,
    }

    def label_table(name):
        path = hub.label_path(map_name, match, name)
        return HUB_DIR / path if (HUB_DIR / path).exists() else hub.fetch(path)

    states = pd.read_parquet(label_table("states"), columns=["tick", "player_id", "round_idx", "yaw", "pos_x", "pos_y", "player_alive"])
    states = states[states.round_idx == data["round_idx"]].sort_values(["tick", "player_id"])
    ticks = np.sort(states.tick.unique())
    n = len(ticks)
    assert (np.diff(ticks) == 1).all() and len(states) == 10 * n, "expected 10 players on every tick"
    data["tick0"] = int(ticks[0])
    data["pos"] = states[["pos_x", "pos_y"]].to_numpy(np.float64).reshape(n, 10, 2)
    data["yaw"] = states["yaw"].to_numpy(np.float64).reshape(n, 10)
    data["alive"] = states["player_alive"].to_numpy(bool).reshape(n, 10)
    events = pd.read_parquet(label_table("events"))
    events = events[events.round_idx == data["round_idx"]]
    deaths = events[events.event == "player_death"]
    data["deaths"] = [(int(r.tick), int(r.player_id), float(r.player_x), float(r.player_y)) for r in deaths.itertuples()]
    plant = events[events.event == "bomb_planted"]
    data["plant"] = (int(plant.tick.iloc[0]), str(plant.site.iloc[0])) if len(plant) else None
    return data


class Renderer:
    def __init__(self, data, geom_path: Path):
        self.d = data
        g = np.load(geom_path)
        self.label = np.clip(g["label"].astype(np.int64), 0, None)
        self.alpha = (g["coverage"] * (1 - g["gap"])).astype(np.float32)[..., None]
        self.coverage = g["coverage"].astype(np.float32)
        self.lo, self.hi, self.scale, self.offset = g["lo"], g["hi"], float(g["scale"]), g["offset"]
        self.anchors = {str(n): xyd for n, xyd in zip(g["anchor_names"], g["anchor_xyd"])}
        self.lut = heat_lut()
        self.tile_mask = rounded_rect_alpha(TILE_W * SS, TILE_H * SS, RADIUS * SS)
        inner = np.pad(rounded_rect_alpha(TILE_W * SS - 5 * SS, TILE_H * SS - 5 * SS, (RADIUS - 2.5) * SS), int(2.5 * SS))
        self.tile_ring = np.clip(self.tile_mask - inner, 0, 1)
        self.base = self.build_base()
        self.labels_layer = self.build_place_labels()

    # coordinates ------------------------------------------------------
    def to_px(self, xy):
        xy = np.asarray(xy, np.float64)
        x = (xy[..., 0] - self.lo[0]) * self.scale + self.offset[0] + MAP_X * SS
        y = (self.hi[1] - xy[..., 1]) * self.scale + self.offset[1] + MAP_Y * SS
        return np.stack([x, y], -1)

    def coverage_patch(self, x0, y0, h, w):
        """Walkable coverage under a canvas patch (zero outside the map box)."""
        out = np.zeros((h, w), np.float32)
        mx, my = MAP_X * SS, MAP_Y * SS
        ch, cw = self.coverage.shape
        X0, Y0 = max(x0, mx), max(y0, my)
        X1, Y1 = min(x0 + w, mx + cw), min(y0 + h, my + ch)
        if X1 > X0 and Y1 > Y0:
            out[Y0 - y0: Y1 - y0, X0 - x0: X1 - x0] = self.coverage[Y0 - my: Y1 - my, X0 - mx: X1 - mx]
        return out

    def tile_xy(self, slot):
        return TILE_X, TILE_Y + slot * (TILE_H + TILE_GAP)

    def color_of(self, p):
        level = np.clip(p, 0, 1) ** GAMMA
        return self.lut[(level * (len(self.lut) - 1)).astype(int)]

    def frame(self, pov: int, tick: int):
        path = self.d["footage"] / f"pov{pov}" / f"{(tick - self.d['f0']) // 2:05d}.jpg"
        return Image.open(path).convert("RGB") if path.exists() else None

    # static layers ----------------------------------------------------
    def build_base(self):
        s = SS
        img = Image.new("RGB", (W * s, H * s), BG)
        draw = ImageDraw.Draw(img)
        draw.text((MARGIN * s, 41 * s), "Tracking hidden opponents, one camera at a time", font=inter(30, 620), fill=TEXT1)
        draw.text((MARGIN * s, 86 * s), "The model sees one of five teammate cameras, four frames a second, and maps where it thinks the enemy team is.",
                  font=inter(16.5, 420), fill=TEXT2)
        tracked(draw, (TILE_X * s, 131 * s), "TEAMMATE CAMERAS", mono(10), TEXT3, tracking=1.4)
        tracked(draw, (MAP_X * s, 131 * s), "MODEL'S BELIEF", mono(10), TEXT3, tracking=1.4)
        for slot in range(5):
            x, y = self.tile_xy(slot)
            draw.rounded_rectangle([x * s, y * s, (x + TILE_W) * s - 1, (y + TILE_H) * s - 1], radius=RADIUS * s, fill=PANEL)
        # legend, row 1: the colour scale
        lx, ly = MAP_X, MAP_Y + MAP_H + 22
        bar_w = 132
        ramp = self.lut[(np.linspace(0, 1, bar_w * s) * (len(self.lut) - 1)).astype(int)]
        img.paste(Image.fromarray(np.repeat(ramp[None], 6 * s, 0).astype(np.uint8)), (lx * s, (ly - 3) * s))
        for v in (0.0, 0.1, 0.5, 1.0):
            draw.text(((lx + bar_w * v ** GAMMA) * s, (ly + 9) * s), f"{v:.0%}", font=mono(10), fill=TEXT3, anchor="ma")
        draw.text(((lx + bar_w + 16) * s, ly * s), "Model's belief: chance that a region holds an opponent", font=inter(14, 450), fill=TEXT2, anchor="lm")
        # legend, rows 2 and 3: markers
        canvas = np.asarray(img, np.float32).copy()
        y2, y3 = ly + 32, ly + 58
        disc(canvas, (lx + 8) * s, y2 * s, 6.5 * s, BG)
        disc(canvas, (lx + 8) * s, y2 * s, 5.0 * s, WHITE)
        disc(canvas, (lx + 8) * s, y3 * s, 8.5 * s, BLUE)
        img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(img)
        draw.text(((lx + 8) * s, (y3 + 0.5) * s), "1", font=mono(10, True), fill=BG, anchor="mm")
        draw.text(((lx + 26) * s, y2 * s), "Opponent's true position, hidden from the model", font=inter(14, 450), fill=TEXT2, anchor="lm")
        draw.text(((lx + 26) * s, y3 * s), "Teammate's camera, lit while the model is reading it", font=inter(14, 450), fill=TEXT2, anchor="lm")
        # footer
        where = f"{self.d['map']}, round {self.d['round_idx'] + 1}"
        draw.text((MARGIN * s, 1019 * s), f"Held-out match, not used in training  ·  {where}  ·  Clip picked for action: the held-out window with the most opponent sightings",
                  font=inter(11.5, 420), fill=TEXT3, anchor="ls")
        draw.text((MARGIN * s, 1038 * s), "Gameplay: CounterStrike-Dataset (ArnieRamesh), CC BY-NC 4.0  ·  Counter-Strike 2 © Valve",
                  font=inter(11.5, 420), fill=TEXT3, anchor="ls")
        return np.asarray(img, np.float32)

    def build_place_labels(self):
        """RGBA layer (map box only) with the place names; composited over the belief each frame."""
        layer = Image.new("RGBA", (MAP_W * SS, MAP_H * SS), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        font = mono(9.5)
        for key, text in PLACE_LABELS.get(self.d["map"], {}).items():
            if key not in self.anchors:
                continue
            x, y, _ = self.anchors[key]
            tracked(draw, (x, y), text, font, (214, 218, 226, 150), tracking=1.1, anchor="m")
        arr = np.asarray(layer, np.float32)
        return arr[..., :3], arr[..., 3:] / 255.0

    # dynamic ----------------------------------------------------------
    def state_at(self, tick: int):
        i = int(np.clip(tick - self.d["tick0"], 0, len(self.d["pos"]) - 1))
        return self.d["pos"][i], self.d["yaw"][i], self.d["alive"][i]

    def belief_at(self, tick: float):
        """Belief after the step that last ended, eased in over 0.18 s from the one before."""
        d = self.d
        k = int((tick - d["f0"]) // 16)
        dt = (tick - d["f0"] - 16 * k) / 64.0
        return d["p"][k - 1] + (d["p"][k] - d["p"][k - 1]) * ease(dt / 0.18), k

    def lit(self, tick: float, k: int):
        """1 while the model reads a camera (its step), fading in over 60 ms and out over 140 ms."""
        tr, f0 = self.d["trace"], self.d["f0"]
        out = np.zeros(5, np.float32)
        for s in range(5):
            if tr[k, s] == 1:
                fresh_in = tr[k - 1, s] != 1
                out[s] = ease((tick - (f0 + 16 * k)) / 64.0 / 0.06) if fresh_in else 1.0
            elif tr[k - 1, s] == 1:
                out[s] = 1 - ease((tick - (f0 + 16 * k)) / 64.0 / 0.14)
        return out

    def render(self, tick: int) -> Image.Image:
        d, s = self.d, SS
        canvas = self.base.copy()
        p, k = self.belief_at(tick)
        lit = self.lit(tick, k)
        pos, yaw, alive = self.state_at(tick)
        cams = d["cams"]

        # --- belief map and place names
        fill = self.color_of(p)[self.label]
        mx, my = MAP_X * s, MAP_Y * s
        h, w = self.label.shape
        region = canvas[my: my + h, mx: mx + w]
        region += (fill - region) * self.alpha
        rgb, a = self.labels_layer
        region += (rgb - region) * a

        # --- view cones (screen blend: they lighten the map and never muddy it)
        cam_px = self.to_px(pos[cams])
        length, half = 74 * s, np.deg2rad(52)
        for slot, player in enumerate(cams):
            if alive[player]:
                cx, cy = cam_px[slot]
                pad = int(length + 2)
                x0, y0 = int(cx) - pad, int(cy) - pad
                cone = wedge_alpha((2 * pad, 2 * pad), cx - x0, cy - y0, np.deg2rad(yaw[player]), half, length)
                cone *= self.coverage_patch(x0, y0, 2 * pad, 2 * pad)
                screen(canvas, x0, y0, BLUE, cone * (0.16 + 0.50 * lit[slot]))
        # --- opponents (truth)
        for player in d["enemies"]:
            if alive[player]:
                ex, ey = self.to_px(pos[player])
                disc(canvas, ex, ey, 7.1 * s, BG)
                disc(canvas, ex, ey, 5.5 * s, WHITE)
        # --- deaths: a cross that holds, then fades
        for t_death, player, x, y in d["deaths"]:
            age = (tick - t_death) / 64.0
            if 0 <= age < 3.0:
                a = 1.0 if age < 1.6 else 1 - (age - 1.6) / 1.4
                cx, cy = self.to_px((x, y))
                color = BLUE if player in cams else WHITE
                r = 4.6 * s
                for sign in (1, -1):
                    segment(canvas, (cx - r, cy - sign * r), (cx + r, cy + sign * r), 4.4 * s, BG, a)
                for sign in (1, -1):
                    segment(canvas, (cx - r, cy - sign * r), (cx + r, cy + sign * r), 2.0 * s, color, a)
        # --- teammates
        for slot, player in enumerate(cams):
            if alive[player]:
                cx, cy = cam_px[slot]
                disc(canvas, cx, cy, 10.0 * s, BG)
                disc(canvas, cx, cy, 8.5 * s, BLUE)
                if lit[slot] > 0:
                    ring(canvas, cx, cy, 12.5 * s, 1.6 * s, WHITE, 0.9 * lit[slot])

        # --- camera tiles: full colour while read, dimmed otherwise; a dead player's feed fades out
        death_tick = {player: t for t, player, _, _ in d["deaths"]}
        fade = np.ones(5, np.float32)
        for slot, player in enumerate(cams):
            x, y = self.tile_xy(slot)
            if alive[player]:
                image = self.frame(player, tick)
            else:
                age = (tick - death_tick.get(player, -10**9)) / 64.0
                fade[slot] = 1 - ease(age / 0.45)
                image = self.frame(player, tick) if fade[slot] > 0 else None
            if image is None:
                continue
            if image.size != (TILE_W * s, TILE_H * s):
                image = image.resize((TILE_W * s, TILE_H * s), Image.Resampling.BICUBIC)
            arr = np.asarray(image, np.float32)
            f = float(lit[slot])
            gray = arr.mean(-1, keepdims=True)
            arr = (gray + (arr - gray) * (0.45 + 0.55 * f)) * (0.50 + 0.50 * f)
            blend(canvas, x * s, y * s, arr, self.tile_mask * fade[slot])
            if f > 0:
                blend(canvas, x * s, y * s, BLUE, self.tile_ring * f)

        out = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(out)
        for slot, player in enumerate(cams):
            x, y = self.tile_xy(slot)
            if alive[player]:
                draw.ellipse([(x + 10) * s, (y + 10) * s, (x + 27) * s, (y + 27) * s], fill=BLUE)
                draw.text(((x + 18.5) * s, (y + 19) * s), str(slot + 1), font=mono(10.5, True), fill=BG, anchor="mm")
                cx, cy = cam_px[slot]
                draw.text((cx, cy + 0.5 * s), str(slot + 1), font=mono(10, True), fill=BG, anchor="mm")
            else:
                draw.ellipse([(x + 10) * s, (y + 10) * s, (x + 27) * s, (y + 27) * s], outline=TEXT3, width=int(1.4 * s))
                draw.text(((x + 18.5) * s, (y + 19) * s), str(slot + 1), font=mono(10.5, True), fill=TEXT3, anchor="mm")
                if fade[slot] < 1:
                    shade = tuple(int(PANEL[i] + (TEXT3[i] - PANEL[i]) * (1 - fade[slot])) for i in range(3))
                    tracked(draw, ((x + TILE_W / 2) * s, (y + TILE_H / 2) * s), "PLAYER DOWN", mono(10.5), shade, tracking=1.2, anchor="m")
        # bomb timer, bottom right of the map
        plant = d["plant"]
        if plant and tick >= plant[0]:
            left = max(0.0, C4_SECONDS - (tick - plant[0]) / 64.0)
            rx, by = (MAP_X + MAP_W) * s, (MAP_Y + MAP_H - 8) * s
            draw.text((rx, by), f"0:{int(np.ceil(left)):02d}", font=mono(24, True), fill=TEXT1, anchor="rs")
            tracked(draw, (rx, by - 40 * s), f"BOMB PLANTED  ·  {plant[1][-1]} SITE", mono(9.5), TEXT3, tracking=1.1, anchor="r")
        return out.resize((W, H), Image.Resampling.LANCZOS)


def encode(renderer: Renderer, t_start: int, n_frames: int, path: Path) -> None:
    import av

    part = path.with_name(path.stem + ".part.mp4")
    container = av.open(str(part), "w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=FPS)
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
    cc = stream.codec_context
    cc.color_primaries = cc.color_trc = cc.colorspace = 1            # BT.709
    cc.color_range = 1                                                # limited (TV) range
    stream.options = {"crf": "15", "preset": "slow", "profile": "high", "g": str(2 * FPS)}
    t0 = time.time()
    for i in range(n_frames):
        frame = av.VideoFrame.from_image(renderer.render(t_start + 2 * i))
        # convert with the BT.709 matrix the stream is tagged with (PyAV's implicit conversion would use BT.601)
        frame = frame.reformat(format="yuv420p", dst_colorspace="ITU709", dst_color_range="MPEG")
        for packet in stream.encode(frame):
            container.mux(packet)
        if i % (4 * FPS) == 0:
            print(f"  frame {i} / {n_frames}  ({time.time() - t0:.0f} s)", flush=True)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    part.replace(path)


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Square social clip of one held-out round (see the module docstring).")
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--track", default="vis_dino672_full")
    parser.add_argument("--observer", default="evgru")
    parser.add_argument("--policy", default="gain_h8")
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frame-tag", default="448x252_q85", help="local frame store whose index says which shard holds the round")
    parser.add_argument("--suffix", default="", help="registry suffix of the run that trained the models")
    parser.add_argument("--stills", nargs="+", type=float, default=None, help="write PNG stills at these seconds of the clip instead of the video")
    parser.add_argument("--fresh", action="store_true", help="recompute the cached stages")
    args = parser.parse_args()
    if args.budget != 1:
        raise SystemExit("the on-screen text describes one camera per step: use --budget 1")

    from cs2ab.data_adapter.episodes import EpisodeTable

    name = f"social_{args.map}_{args.track}_{args.policy}_k{args.budget}"
    work = ensure(DATA_ROOT / "social" / f"{args.map}_{args.track}_{args.observer}_{args.policy}_k{args.budget}_s{args.seed}{args.suffix}")
    t0 = time.time()

    beliefs_path = work / "beliefs.npz"
    if args.fresh or not beliefs_path.exists():
        print("rollout", flush=True)
        run_rollout(args, beliefs_path)
    beliefs = dict(np.load(beliefs_path))
    table = EpisodeTable.load(args.map)

    clip = pick_clip(table, beliefs)
    e, start, end = clip["episode"], clip["start"], clip["end"]
    match = str(table.match_ids[int(table.ep_match[e])])
    round_idx, povs = int(table.ep_round_idx[e]), [int(c) for c in table.ep_cams[e]]
    print(f"clip: episode {e}, match {match}, round {round_idx}, steps [{start}, {end}) ({(end - start) / 4:.2f} s), "
          f"{clip['sightings']} sightings in steps [{clip['scan_start']}, {clip['scan_start'] + WINDOW})", flush=True)

    geometry = ensure(DATA_ROOT / "social" / "geometry") / f"{args.map}_{MAP_W * SS}x{MAP_H * SS}.npz"
    if args.fresh or not geometry.exists():
        print("geometry", flush=True)
        build_geometry(args.map, MAP_W * SS, MAP_H * SS, geometry)

    footage_root = DATA_ROOT / "social" / "footage" / f"{match}_r{round_idx:03d}"
    print("footage", flush=True)
    source = fetch_footage(args.map, match, round_idx, povs, args.frame_tag, footage_root / "raw")
    frames_dir = footage_root / f"frames_{8 * start:05d}_{8 * end:05d}"
    decode_footage(footage_root / "raw", frames_dir, match, round_idx, povs, 8 * start, 8 * end)

    renderer = Renderer(load_round(args.map, table, beliefs, clip, frames_dir), geometry)
    t_start = int(table.ep_f0[e]) + 16 * start
    n_frames = 8 * (end - start)
    if args.stills:
        folder = ensure(work / "stills")
        for sec in args.stills:
            renderer.render(t_start + 2 * min(int(round(sec * FPS)), n_frames - 1)).save(folder / f"{name}_{sec:05.2f}.png")
        print("stills in", folder)
        return

    out_dir = ensure(REPORTS / "demo")
    video = out_dir / f"{name}.mp4"
    print(f"render {n_frames} frames", flush=True)
    encode(renderer, t_start, n_frames, video)
    manifest = {
        "video": video.name,
        "format": {"width": W, "height": H, "fps": FPS, "frames": n_frames, "seconds": n_frames / FPS, "audio": None,
                   "codec": "H.264 High, yuv420p, CRF 15, BT.709"},
        "map": args.map, "track": args.track, "observer": args.observer, "policy": args.policy, "budget": args.budget,
        "seed": args.seed, "suffix": args.suffix,
        "episode": e, "match": match, "round_idx": round_idx, "side": "CT" if int(table.ep_side[e]) == 3 else "T",
        "first_step": start, "end_step": end, "seconds_from_round_start": [start / 4, end / 4],
        "selection": (f"Showcase pick by a fixed rule: among held-out rounds with at least {WINDOW + 8} live steps, the "
                      f"round and {WINDOW}-step window in which the purchased frame shows a visible opponent most often; "
                      f"the clip starts {LEAD} steps before the first such frame and ends {TAIL} steps after the last "
                      f"opponent death within {WINDOW} steps of that start. Not a typical round: compare the clip's "
                      f"gain over the prior with the median round gain below."),
        "sightings": {"steps": clip["sightings"], "scan_window": [clip["scan_start"], clip["scan_start"] + WINDOW]},
        **clip_scores(table, beliefs, clip),
        "footage": source,
        "licence": ("Contains frames of CounterStrike-Dataset (ArnieRamesh), CC BY-NC 4.0; Counter-Strike 2 assets "
                    "© Valve. Non-commercial use only; keep the credit line."),
    }
    (out_dir / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {video} and {name}.json  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
