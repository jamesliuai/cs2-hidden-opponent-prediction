"""Fixed map regions from training-only position clusters.

Regions are built by place-constrained bisecting k-means: every named map
place (the game's own navigation labels, e.g. ``LongA``) with enough training
mass starts as one cluster, and the cluster with the largest within-cluster
sum of squares is split until ``K`` regions exist. Splits never cross a place
boundary, so a region does not straddle the walls that separate named places.
Clustering uses ``(x, y, z_scale * z)`` so vertically stacked areas separate.

Only training-split matches contribute. The mapping is frozen to disk before
any validation data is read and is identical for every policy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cs2ab.paths import DERIVED

K_REGIONS = 64
Z_SCALE = 2.0
MIN_PLACE_FRACTION = 0.002


def _two_means(points: np.ndarray, rng: np.random.Generator, restarts: int = 4, iters: int = 25):
    best = None
    for _ in range(restarts):
        first = points[rng.integers(len(points))]
        d2 = ((points - first) ** 2).sum(1)
        second = points[rng.choice(len(points), p=d2 / d2.sum())] if d2.sum() > 0 else points[rng.integers(len(points))]
        centers = np.stack([first, second])
        for _ in range(iters):
            assign = ((points[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
            if assign.min() == assign.max():
                break
            new = np.stack([points[assign == c].mean(0) for c in (0, 1)])
            if np.allclose(new, centers, atol=1e-3):
                centers = new
                break
            centers = new
        assign = ((points[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
        if assign.min() == assign.max():
            continue
        sse = sum(((points[assign == c] - centers[c]) ** 2).sum() for c in (0, 1))
        if best is None or sse < best[0]:
            best = (sse, assign)
    return None if best is None else best[1]


def fit_regions(positions: np.ndarray, places: np.ndarray, place_names: dict[int, str], k: int = K_REGIONS,
                z_scale: float = Z_SCALE, seed: int = 0, max_points: int = 400_000) -> dict:
    """positions (N,3) float, places (N,) int place ids of living players in training matches."""
    rng = np.random.default_rng(seed)
    if len(positions) > max_points:
        keep = rng.choice(len(positions), max_points, replace=False)
        positions, places = positions[keep], places[keep]
    scaled = positions.astype(np.float64) * np.array([1.0, 1.0, z_scale])
    total = len(scaled)
    clusters = []  # (place_id, member indices)
    for place in np.unique(places):
        members = np.flatnonzero(places == place)
        if place_names.get(int(place), "") == "" or len(members) < MIN_PLACE_FRACTION * total:
            continue
        clusters.append((int(place), members))
    if len(clusters) > k:
        raise ValueError(f"{len(clusters)} named places exceed {k} regions")

    def sse(members):
        pts = scaled[members]
        return float(((pts - pts.mean(0)) ** 2).sum())

    scores = [sse(m) for _, m in clusters]
    while len(clusters) < k:
        order = np.argsort(scores)[::-1]
        for index in order:
            place, members = clusters[index]
            assign = _two_means(scaled[members], rng)
            if assign is None:
                continue
            a, b = members[assign == 0], members[assign == 1]
            clusters[index] = (place, a)
            scores[index] = sse(a)
            clusters.append((place, b))
            scores.append(sse(b))
            break
        else:
            raise RuntimeError("no cluster could be split")

    # Stable ordering: by place name, then x, then y.
    centers = np.stack([positions[m].mean(0) for _, m in clusters])
    names = [place_names[p] for p, _ in clusters]
    order = sorted(range(len(clusters)), key=lambda i: (names[i], round(float(centers[i][0]), 1), round(float(centers[i][1]), 1)))
    regions = {
        "k": k, "z_scale": z_scale, "seed": seed,
        "centers": [[float(v) for v in centers[i]] for i in order],
        "place_id": [int(clusters[i][0]) for i in order],
        "place_name": [names[i] for i in order],
        "train_points": [int(len(clusters[i][1])) for i in order],
        "spread_rms": [float(np.sqrt(((positions[clusters[i][1]][:, :2] - centers[i][:2]) ** 2).sum(1).mean())) for i in order],
        "fit_points": int(total),
    }
    counter: dict[str, int] = {}
    labels = []
    for name in regions["place_name"]:
        counter[name] = counter.get(name, 0) + 1
        labels.append(f"{name}#{counter[name]}")
    regions["label"] = labels
    return regions


class RegionMap:
    """Assign world positions to region ids (nearest centre within the player's named place)."""

    def __init__(self, regions: dict):
        self.k = int(regions["k"])
        self.z_scale = float(regions["z_scale"])
        self.centers = np.asarray(regions["centers"], dtype=np.float64)
        self.place_id = np.asarray(regions["place_id"], dtype=np.int64)
        self.labels = list(regions["label"])
        self._scaled = self.centers * np.array([1.0, 1.0, self.z_scale])
        self._by_place = {int(p): np.flatnonzero(self.place_id == p) for p in np.unique(self.place_id)}

    @classmethod
    def load(cls, map_name: str) -> "RegionMap":
        return cls(json.loads(region_path(map_name).read_text()))

    def assign(self, positions: np.ndarray, places: np.ndarray) -> np.ndarray:
        """positions (...,3), places (...) -> region ids (...) int16."""
        flat = positions.reshape(-1, 3).astype(np.float64) * np.array([1.0, 1.0, self.z_scale])
        flat_place = places.reshape(-1).astype(np.int64)
        out = np.empty(len(flat), dtype=np.int16)
        handled = np.zeros(len(flat), dtype=bool)
        for place, candidates in self._by_place.items():
            sel = np.flatnonzero(flat_place == place)
            if not len(sel):
                continue
            d2 = ((flat[sel][:, None, :] - self._scaled[candidates][None]) ** 2).sum(-1)
            out[sel] = candidates[d2.argmin(1)]
            handled[sel] = True
        rest = np.flatnonzero(~handled)
        if len(rest):
            d2 = ((flat[rest][:, None, :] - self._scaled[None]) ** 2).sum(-1)
            out[rest] = d2.argmin(1)
        return out.reshape(places.shape)


def region_path(map_name: str) -> Path:
    return DERIVED / map_name / f"regions_k{K_REGIONS}.json"
