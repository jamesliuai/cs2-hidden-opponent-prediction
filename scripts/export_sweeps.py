"""Copy the validation sweeps of the observer (bulky files under ``RUNS/sweeps``) into one small result file.

python scripts/export_sweeps.py --map de_dust2

The sweeps were run on the development map and selected on its validation split only. The report cites them to say
how the plain recurrent observer was chosen. Output: ``reports/results/observer_sweeps_<map>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs2ab.paths import RESULTS, RUNS, ensure          # noqa: E402

KEEP = ("name", "variant", "parameters", "best_step", "val_score", "final_val_score", "steps", "seed", "split", "track")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="de_dust2")
    args = parser.parse_args()
    out = {"map": args.map, "note": "val_score: mean over four acquisition settings of the log loss of both heads on validation matches (lower is better).", "sweeps": {}}
    for path in sorted((RUNS / "sweeps").glob(f"*{args.map}*.jsonl")):
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                rows.append({k: record[k] for k in KEEP if k in record})
        out["sweeps"][path.stem] = rows
        print(f"{path.name}: {len(rows)} configurations")
    target = ensure(RESULTS) / f"observer_sweeps_{args.map}.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", target)


if __name__ == "__main__":
    main()
