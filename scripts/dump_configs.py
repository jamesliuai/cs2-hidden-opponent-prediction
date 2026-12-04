"""Write every default hyper-parameter of the study to ``configs/defaults.json``.

The values are read from the code (dataclass defaults, the observer and selector registries, the protocol module), so the
file cannot drift from what the experiments ran with; it is rewritten by this script, never edited by hand.

    python scripts/dump_configs.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs2ab import experiments as X  # noqa: E402
from cs2ab import protocol as P  # noqa: E402
from cs2ab.baselines.prior_work import QTrainConfig  # noqa: E402
from cs2ab.evaluation import removal as R  # noqa: E402
from cs2ab.evaluation.registry import code_identity  # noqa: E402
from cs2ab.models.evidence import EvidenceConfig  # noqa: E402
from cs2ab.models.observer import GRID_HZ, ObserverConfig  # noqa: E402
from cs2ab.models.selector import SelectorConfig, SightConfig  # noqa: E402
from cs2ab.models.train import TrainConfig  # noqa: E402


def defaults(cls, **required) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(cls(**required)).items()}


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return plain(dataclasses.asdict(value))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main() -> None:
    observers = {name: {"description": text, "overrides": plain(overrides)} for name, (overrides, text) in X.OBSERVERS.items()}
    selectors = {}
    for kind in X.SELECTORS:
        if kind.startswith("gain"):
            horizon = 1 if kind.endswith("h1") else 8
            selectors[kind] = {"trainer": "train_gain_selector", "config": "SelectorConfig",
                               "overrides": {"horizon": horizon, "use_memory": "nomem" not in kind, "scorer": "mlp" if kind.endswith("_mlp") else "slot"}}
        elif kind.startswith("sight"):
            selectors[kind] = {"trainer": "train_sight_selector", "config": "SightConfig",
                               "overrides": {"novel_below": 0.5 if kind == "sight_new" else None}}
        else:
            selectors[kind] = {"trainer": "train_q_selector", "config": "QTrainConfig", "overrides": {"kind": kind, "rounds": "rounds + 2 (5 by default)"}}
    out = {
        "written_by": "scripts/dump_configs.py",
        "code_identity": code_identity(),
        "decision_grid_hz": GRID_HZ,
        "observer": {
            "base": {"note": "obs_dim, k and prior_bins come from the track; hidden, slot_dim and dropout are set in experiments.observer_config",
                     "defaults": defaults(ObserverConfig, obs_dim=0)},
            "variants": observers,
            "evidence_time_constants_steps": list(X.EVIDENCE_TAUS),
            "training": {"defaults": defaults(TrainConfig),
                         "run_track": {"steps": 6000, "eval_every": 500, "batch": 64, "patience_confirmatory": 1500,
                                       "window_observer": "one third of the steps and batch 32 (stated in the report)"}},
            "trained_on_one_schedule": plain(X.TRAIN_SCHEDULE),
            "fine_tuned_from": plain(X.FINE_TUNE),
            "fine_tune_training": {"overrides": plain(X.FINE_TUNE_TRAIN),
                                   "note": "the starting weights are a candidate checkpoint; selection on the validation rounds of the one schedule"},
        },
        "classical_baselines": {
            "search_grid": plain(X.CLASSICAL_GRID),
            "criterion": "validation Brier after validation recalibration, current occupancy plus the one-second forecast, "
                         "separately for every acquisition setting (one camera in turn, two cameras in turn, all five)",
        },
        "selectors": {
            "kinds": selectors,
            "SelectorConfig": defaults(SelectorConfig),
            "SightConfig": defaults(SightConfig),
            "QTrainConfig": defaults(QTrainConfig),
            "run_track": {"rounds": 3, "budgets_development": [1, 2], "budgets_confirmatory": [1]},
        },
        "perception_adapter": {"EvidenceConfig": defaults(EvidenceConfig)},
        "evidence_removal": {"age_edges_steps": [int(v) for v in R.AGE_EDGES], "reset_every_steps": [8, 32],
                             "scored_on_the_second_half_of_a_round": list(R.LATE_SCORED),
                             "note": "conditions are built in cs2ab/evaluation/removal.py: intact, matched deletions, frames of the first half of a "
                                     "round in a shuffled order (scored on the second half), all frames in a shuffled order, periodic resets"},
        "protocol": {
            "development_map": P.DEVELOPMENT_MAP,
            "confirmatory_maps": list(P.CONFIRMATORY_MAPS),
            "visual_confirmatory_map": P.VISUAL_CONFIRMATORY_MAP,
            "main_observer": P.MAIN,
            "continuation_target": P.TARGET,
            "min_maps_agreeing": P.MIN_MAPS,
            "primary_metric": P.PRIMARY_METRIC,
            "secondary_metrics": list(P.SECONDARY_METRICS),
            "confirmatory_commands": plain(P.CONFIRMATORY_COMMANDS),
            "hypotheses": plain(P.HYPOTHESES),
            "finding_groups": list(P.FINDING_GROUPS),
            "continuation": plain(P.CONTINUATION),
            "positive_control": plain(P.CONTROL),
        },
    }
    path = ROOT / "configs" / "defaults.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1000:.1f} kB), code identity {out['code_identity']}")


if __name__ == "__main__":
    main()
