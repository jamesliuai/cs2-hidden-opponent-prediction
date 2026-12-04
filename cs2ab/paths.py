"""Filesystem locations.

Bulk data (hub downloads, temporary shards, feature caches) lives under
``CS2AB_DATA`` (default ``E:/cs2_active_belief``). Code, configs, small result
files and reports live in the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("CS2AB_DATA", "E:/cs2_active_belief"))

HUB_DIR = DATA_ROOT / "hub"            # pinned mirror of selected hub files
SHARD_TMP = DATA_ROOT / "tmp_shards"   # shards being processed (evicted after use)
DERIVED = DATA_ROOT / "derived"        # per-match derived label tables
FEATURES = DATA_ROOT / "features"      # frozen visual feature caches
FRAMES = DATA_ROOT / "frames"          # packed JPEG frame stores (audit / demo)
RUNS = DATA_ROOT / "runs"              # checkpoints and bulky run outputs

CONFIGS = REPO_ROOT / "configs"
REPORTS = REPO_ROOT / "reports"
RESULTS = REPO_ROOT / "reports" / "results"
FIGURES = REPO_ROOT / "reports" / "figures"


def ensure(*paths: Path):
    """Create the directories; returns the single path (or the tuple) for chaining."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)
    return paths[0] if len(paths) == 1 else paths
