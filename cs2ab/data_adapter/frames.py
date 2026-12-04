"""Packed JPEG frame stores on the 4 Hz decision grid.

A store holds, for one match and one resolution tag, the recorded frames at
decision steps ``t = 0, 1, ...`` where step ``t`` is video frame ``8 * t`` of a
POV clip (32 FPS video, 4 Hz grid) and therefore demo tick
``frame0_tick + 16 * t``. Frames are packed into one binary blob per source
shard because the bulk volume is exFAT with large clusters.

Layout: ``<FRAMES>/<tag>/<match_id>/<shard_stem>.bin`` + ``.idx.npy``.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np

from cs2ab.paths import FRAMES

GRID_STRIDE_FRAMES = 8          # 32 FPS video -> 4 Hz decision grid
GRID_STRIDE_TICKS = 16          # 64 Hz demo ticks per decision step
GRID_HZ = 4

INDEX_DTYPE = np.dtype([("round_idx", "<i2"), ("pov_idx", "i1"), ("step", "<i2"), ("offset", "<i8"), ("size", "<i4")])
SUFFIXES = ("rgb.mp4", "audio.flac", "actions.npy", "states.npy", "metadata.json")


def parse_spec(spec: str) -> tuple[str, int, int, int]:
    """``'448x252:85'`` -> (tag, width, height, quality)."""
    size, quality = spec.split(":")
    width, height = (int(v) for v in size.split("x"))
    return f"{width}x{height}_q{quality}", width, height, int(quality)


def read_shard_members(shard: Path) -> dict[str, dict]:
    """Return ``{sample_key: {suffix: (offset, size), 'meta': {...}}}`` for a base shard."""
    clips: dict[str, dict] = {}
    with tarfile.open(shard, "r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            suffix = next((s for s in SUFFIXES if member.name.endswith("." + s)), None)
            if suffix is None:
                continue
            key = member.name[: -(len(suffix) + 1)]
            if not key or Path(key).name != key:
                raise ValueError("Unsafe sample key in shard")
            entry = clips.setdefault(key, {})
            entry[suffix] = (member.offset_data, member.size)
            if suffix == "metadata.json":
                entry["meta"] = json.load(archive.extractfile(member))
    return clips


def decode_clip_grid(payload: bytes, expected_frames: int, specs: list[tuple[str, int, int, int]]) -> dict[str, list[bytes]]:
    """Decode one POV clip and JPEG-encode every 8th frame at each requested size.

    Every decoded frame's timestamp is checked against its index, and the
    decoded frame count must equal the verified clip length.
    """
    import av
    from PIL import Image

    out: dict[str, list[bytes]] = {tag: [] for tag, _, _, _ in specs}
    with av.open(io.BytesIO(payload)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        fps = stream.average_rate
        origin = stream.start_time or 0
        count = 0
        for frame in container.decode(stream):
            at = round((frame.pts - origin) * stream.time_base * fps)
            if at != count:
                raise ValueError(f"frame timestamp {at} != index {count}")
            if count % GRID_STRIDE_FRAMES == 0:
                for tag, width, height, quality in specs:
                    interp = "AREA" if width * 2 <= frame.width else "BICUBIC"
                    array = frame.to_ndarray(width=width, height=height, format="rgb24", interpolation=interp)
                    buffer = io.BytesIO()
                    Image.fromarray(array).save(buffer, "JPEG", quality=quality)
                    out[tag].append(buffer.getvalue())
            count += 1
    if count != expected_frames:
        raise ValueError(f"decoded {count} frames, metadata says {expected_frames}")
    return out


def grid_steps(num_frames: int) -> int:
    """Number of 4 Hz decision steps covered by a clip of ``num_frames`` video frames."""
    return (num_frames + GRID_STRIDE_FRAMES - 1) // GRID_STRIDE_FRAMES


class FrameStore:
    """Random access to one match's packed frames at one resolution tag."""

    def __init__(self, tag: str, match_id: str, root: Path | None = None):
        self.dir = (FRAMES if root is None else Path(root)) / tag / match_id
        parts = sorted(self.dir.glob("*.idx.npy"))
        if not parts:
            raise FileNotFoundError(f"no frame packs under {self.dir}")
        self._files = []
        self._lookup: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        for number, index_path in enumerate(parts):
            index = np.load(index_path)
            self._files.append(index_path.with_name(index_path.name.replace(".idx.npy", ".bin")))
            for row in index:
                self._lookup[(int(row["round_idx"]), int(row["pov_idx"]), int(row["step"]))] = (number, int(row["offset"]), int(row["size"]))
        self._handles: dict[int, object] = {}

    def __contains__(self, key: tuple[int, int, int]) -> bool:
        return key in self._lookup

    def __len__(self) -> int:
        return len(self._lookup)

    def keys(self):
        return self._lookup.keys()

    def get_bytes(self, round_idx: int, pov_idx: int, step: int) -> bytes:
        number, offset, size = self._lookup[(round_idx, pov_idx, step)]
        handle = self._handles.get(number)
        if handle is None:
            handle = open(self._files[number], "rb")
            self._handles[number] = handle
        handle.seek(offset)
        return handle.read(size)

    def get_image(self, round_idx: int, pov_idx: int, step: int):
        from PIL import Image

        image = Image.open(io.BytesIO(self.get_bytes(round_idx, pov_idx, step)))
        image.load()
        return image

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
