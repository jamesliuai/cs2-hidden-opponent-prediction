"""Per-frame labels for single-image perception heads (PRIVATE supervision, training matches only).

Every row describes what one POV camera shows at one 4 Hz decision step: where the camera is,
whether its player is alive, and which opponents are annotated visible in that frame (with their
approximate boxes and map regions). Used to train and to evaluate the small evidence adapter on
top of the frozen image encoder; never an input of any deployable model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cs2ab.data_adapter.derive import VIS_VISIBLE
from cs2ab.data_adapter.episodes import load_derived
from cs2ab.data_adapter.regions import RegionMap

MAX_BOXES = 5


@dataclass
class FrameLabels:
    match_id: str
    round_pos: np.ndarray     # [N] position of the round inside the derived arrays
    round_idx: np.ndarray     # [N] round index used in file names
    step: np.ndarray          # [N] decision step inside the round
    avail: np.ndarray         # [N, 10] the POV clip has a frame at this step
    alive: np.ndarray         # [N, 10]
    region: np.ndarray        # [N, 10] own region
    yaw: np.ndarray           # [N, 10] degrees
    pitch: np.ndarray         # [N, 10]
    det: np.ndarray           # [N, 10, K] uint8 count of annotated-visible opponents per region
    nvis: np.ndarray          # [N, 10]
    boxes: np.ndarray         # [N, 10, 5, 4] int16 (x0, y0, x1, y1) at 1280x720, zeros when unused
    box_valid: np.ndarray     # [N, 10, 5]

    def __len__(self) -> int:
        return len(self.step)


def match_frame_labels(map_name: str, match_id: str, regions: RegionMap | None = None) -> FrameLabels:
    regions = regions or RegionMap.load(map_name)
    d = load_derived(map_name, match_id)
    n_steps, k = len(d["alive"]), regions.k
    offsets = d["offsets"]
    rounds = len(d["round_idx"])
    round_pos = np.repeat(np.arange(rounds), np.diff(offsets))
    step = np.arange(n_steps) - offsets[round_pos]
    avail = step[:, None] < d["clip_steps"][round_pos]
    alive = d["alive"].astype(bool)
    region = regions.assign(d["pos"].reshape(-1, 3), d["place"].reshape(-1)).reshape(n_steps, 10).astype(np.int16)
    team = d["team"][round_pos]                                             # [N, 10]
    opponent = team[:, :, None] != team[:, None, :]                          # [N, pov, target]
    visible = ((d["vis"] & VIS_VISIBLE) > 0) & opponent & alive[:, :, None] & alive[:, None, :] & avail[:, :, None]
    det = np.zeros((n_steps, 10, k), dtype=np.uint8)
    rows, povs, targets = np.nonzero(visible)
    np.add.at(det, (rows, povs, region[rows, targets].astype(np.int64)), 1)
    boxes = np.zeros((n_steps, 10, MAX_BOXES, 4), dtype=np.int16)
    box_valid = np.zeros((n_steps, 10, MAX_BOXES), dtype=bool)
    slot = np.cumsum(visible, -1) - 1                                        # running index of the visible opponents of a POV
    ok = slot[rows, povs, targets] < MAX_BOXES
    rows, povs, targets = rows[ok], povs[ok], targets[ok]
    s = slot[rows, povs, targets]
    boxes[rows, povs, s] = d["bbox"][rows, povs, targets]
    box_valid[rows, povs, s] = True
    return FrameLabels(match_id=match_id, round_pos=round_pos, round_idx=d["round_idx"][round_pos].astype(np.int64), step=step.astype(np.int64),
                       avail=avail, alive=alive, region=region, yaw=d["yaw"].astype(np.float32), pitch=d["pitch"].astype(np.float32),
                       det=det, nvis=visible.sum(-1).astype(np.uint8), boxes=boxes, box_valid=box_valid)
