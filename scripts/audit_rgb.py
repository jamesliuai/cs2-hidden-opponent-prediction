"""RGB audit: overlay the approximate visibility annotations on extracted 4 Hz frames.

For a match with extracted frames, sample clips (round, POV) and draw the annotated boxes of
other players: green = opponent annotated visible, red = opponent in frame but annotated
occluded (no static line of sight or possible smoke), yellow = teammate annotated visible.
Contact sheets are written to ``reports/audit/rgb``; a JSON index records what was drawn so
that a human reviewer can accept or reject each clip.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

from cs2ab.data_adapter.derive import VIS_IN_FRAME, VIS_LOS, VIS_SMOKE, VIS_VISIBLE
from cs2ab.data_adapter.episodes import load_derived
from cs2ab.data_adapter.frames import FrameStore
from cs2ab.paths import REPORTS, ensure

SRC_W, SRC_H = 1280, 720
TILE = (640, 360)


def annotate(image: Image.Image, vis_row: np.ndarray, bbox_row: np.ndarray, team: np.ndarray, pov: int, caption: str) -> Image.Image:
    image = image.convert("RGB").resize(TILE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    sx, sy = TILE[0] / SRC_W, TILE[1] / SRC_H
    for j in range(10):
        flags = int(vis_row[j])
        if j == pov or not flags & VIS_IN_FRAME:
            continue
        enemy = team[j] != team[pov]
        visible = bool(flags & VIS_VISIBLE)
        if not enemy and not visible:
            continue
        color = ((60, 230, 60) if visible else (240, 50, 50)) if enemy else (240, 220, 40)
        x0, y0, x1, y1 = [float(v) for v in bbox_row[j]]
        box = [x0 * sx, y0 * sy, max(x1 * sx, x0 * sx + 1), max(y1 * sy, y0 * sy + 1)]
        draw.rectangle(box, outline=color, width=2 if visible else 1)
        tag = f"{'E' if enemy else 'T'}{j}{'' if flags & VIS_LOS else ' noLOS'}{' smoke' if flags & VIS_SMOKE else ''}"
        draw.text((box[0], max(box[1] - 11, 20)), tag, fill=color)
    draw.rectangle([0, 0, TILE[0], 14], fill=(0, 0, 0))
    draw.text((4, 2), caption, fill=(255, 255, 255))
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    parser.add_argument("--match", default="6aed3f0c2a")
    parser.add_argument("--tag", default="896x504_q88")
    parser.add_argument("--clips", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    derived = load_derived(args.map, args.match)
    frames = FrameStore(args.tag, args.match)
    rng = np.random.default_rng(args.seed)
    out_dir = ensure(REPORTS / "audit" / "rgb")
    vis, bbox, offsets = derived["vis"], derived["bbox"], derived["offsets"]
    index = []
    for r in rng.permutation(len(derived["round_idx"])):
        if len(index) >= args.clips:
            break
        lo, hi = int(offsets[r]), int(offsets[r + 1])
        team = derived["team"][r]
        round_idx = int(derived["round_idx"][r])
        for pov in rng.permutation(10):
            enemies = np.flatnonzero(team != team[pov])
            v = vis[lo:hi, pov][:, enemies]
            any_visible = ((v & VIS_VISIBLE) > 0).any(1)
            seen = np.flatnonzero(any_visible)
            occluded = np.flatnonzero((((v & VIS_IN_FRAME) > 0) & ((v & VIS_VISIBLE) == 0)).any(1) & ~any_visible)
            if len(seen) < 4 or len(occluded) < 2:
                continue
            # Four annotated-visible frames spread over the clip and two frames with only occluded opponents in frame.
            picks = list(seen[np.linspace(0, len(seen) - 1, 4).astype(int)]) + list(occluded[np.linspace(0, len(occluded) - 1, 2).astype(int)])
            keys = [(round_idx, int(pov), int(t)) for t in picks]
            if not all(key in frames for key in keys):
                continue
            sheet = Image.new("RGB", (TILE[0] * 3, TILE[1] * 2))
            for n, (key, t) in enumerate(zip(keys, picks)):
                tick = int(derived["frame0_tick"][r]) + 16 * int(t)
                tile = annotate(frames.get_image(*key), vis[lo + t, pov], bbox[lo + t, pov], team, int(pov),
                                f"{args.match} r{round_idx} pov{pov} step{int(t)} tick{tick}")
                sheet.paste(tile, ((n % 3) * TILE[0], (n // 3) * TILE[1]))
            name = f"{args.match}_r{round_idx:02d}_p{pov}.jpg"
            sheet.save(out_dir / name, quality=88)
            index.append({"file": name, "match": args.match, "round_idx": round_idx, "pov": int(pov), "steps": [int(t) for t in picks],
                          "visible_steps_in_clip": int(len(seen)), "occluded_only_steps_in_clip": int(len(occluded))})
            break
    (out_dir / f"index_{args.match}.json").write_text(json.dumps(index, indent=1))
    print(f"wrote {len(index)} contact sheets to {out_dir}")
    for row in index:
        print(row["file"], row["steps"])


if __name__ == "__main__":
    main()
