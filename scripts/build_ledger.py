"""Render the experiment ledger (``reports/ledger.jsonl`` plus exploratory sweep files) as ``reports/LEDGER.md``.

python scripts/build_ledger.py

The ledger is append-only and written by the code that runs an experiment, so it also lists runs that were
superseded, interrupted or negative. ``reports/ledger_notes.md`` (hand-written, optional) is appended verbatim: it
records failures that never reached the registry (killed jobs, discarded designs) and why they were dropped.
"""

from __future__ import annotations

import json
from collections import defaultdict

from cs2ab.evaluation.registry import LEDGER
from cs2ab.paths import REPORTS, RUNS


def fmt(value, digits: int = 5) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(header: list, rows: list) -> list:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return out


def main() -> None:
    events = [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]
    by_kind = defaultdict(list)
    for event in events:
        by_kind[event["kind"]].append(event)
    lines = ["# Experiment ledger", "",
             f"Rendered from `reports/ledger.jsonl` ({len(events)} entries, {events[0]['time']} to {events[-1]['time']}). "
             "Every evaluation, training run and tuning decision appends one line when it happens; nothing is removed afterwards. "
             "Experiments whose name ends in `_smoke` are short code-validation runs and are never used for a reported number.", ""]

    # ---- runs started / finished
    lines += ["## Runs", ""]
    starts, ends = by_kind.get("run_start", []), by_kind.get("run_end", [])
    rows = []
    for start in starts:
        later = [e for e in ends if e["experiment"] == start["experiment"] and e["time"] >= start["time"]]
        next_start = [s for s in starts if s["experiment"] == start["experiment"] and s["time"] > start["time"]]
        end = later[0] if later and (not next_start or later[0]["time"] <= next_start[0]["time"]) else None
        args = start.get("args", {})
        rows.append([start["time"], start["experiment"], " ".join(str(s) for s in args.get("seeds", [])), " ".join(args.get("stages", [])),
                     f"{end['seconds'] / 60:.0f} min" if end else "no end record (interrupted, superseded or still running)"])
    lines += table(["started", "experiment", "seeds", "stages", "finished"], rows) + [""]

    # ---- exploratory design runs (validation split only)
    design = by_kind.get("observer_design", [])
    if design:
        lines += ["## Observer design iterations (validation split, never test)", "",
                  "Closed-loop Brier score of the current-occupancy head on the validation matches. `visible` is the Brier score on cells "
                  "holding an opponent that a teammate camera shows at that moment (all five cameras purchased).", ""]
        rows = []
        for e in design:
            rows.append([e["time"], e.get("variant"), e.get("steps"), e.get("parameters"), e.get("best_step"), e.get("val_score"),
                         (e.get("rr_alive_k1") or {}).get("brier_now"), (e.get("rr_alive_k2") or {}).get("brier_now"), (e.get("all_five") or {}).get("brier_now"),
                         (e.get("all_five") or {}).get("visible_now")])
        lines += table(["time", "variant", "steps", "parameters", "best step", "val log loss (now + 1 s)", "round robin k=1", "round robin k=2", "all five", "visible, all five"], rows) + [""]
    for path in sorted((RUNS / "sweeps").glob("priv_sweep_*.jsonl")):
        sweep = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        lines += [f"## Hyper-parameter sweep `{path.name}` (validation split)", ""]
        rows = [[e.get("name"), e.get("parameters"), e.get("best_step"), e.get("val_score"), (e.get("val", {}).get("rr1") or {}).get("brier_now"),
                 (e.get("val", {}).get("all") or {}).get("brier_now"), f"{e.get('seconds', 0):.0f} s"] for e in sweep]
        lines += table(["variant", "parameters", "best step", "val log loss (now + 1 s)", "round robin k=1", "all five", "training time"], rows) + [""]

    # ---- training events
    if by_kind.get("train_adapter"):
        lines += ["## Perception adapters", ""]
        rows = []
        for e in by_kind["train_adapter"]:
            info, quality = e.get("info", {}), e.get("quality", {})
            for split, grids in quality.items():
                for grid, q in grids.items():
                    rows.append([e["time"], e.get("map"), e.get("name"), e.get("fold"), len(info.get("matches", [])), info.get("frames"), split, grid,
                                 q.get("any_auroc"), q.get("any_ap"), q.get("any_recall_at_fpr1"), q.get("own_region_top1"), q.get("det_region_top1_hit")])
        lines += table(["time", "map", "name", "fold", "train matches", "train frames", "evaluated on", "tokens", "opponent-visible AUROC", "AP", "recall at 1% FPR",
                        "own region top-1", "opponent region top-1"], rows) + [""]
    if by_kind.get("tune_classical"):
        lines += ["## Classical trackers tuned on validation", ""]
        rows = [[e["time"], e["experiment"], e.get("persistence_tau_now", (e.get("persistence_tau") or [None])[0]),
                 e.get("persistence_tau_fut", (e.get("persistence_tau") or [None, None])[-1]), e.get("persistence_det_threshold"), e.get("filter_miss_power"),
                 e.get("filter_det_threshold")] for e in by_kind["tune_classical"]]
        lines += table(["time", "experiment", "persistence tau now (steps)", "tau +1 s", "detection threshold", "filter miss power", "filter threshold"], rows) + [""]
    if by_kind.get("train_observer"):
        lines += ["## Observers", ""]
        rows = [[e["time"], e["experiment"], e["name"], e.get("parameters"), (e.get("train") or {}).get("steps"), e.get("best_step"), e.get("val_score"),
                 f"{e.get('seconds', 0):.0f} s"] for e in by_kind["train_observer"]]
        lines += table(["time", "experiment", "name", "parameters", "steps", "best step", "val log loss (now + 1 s)", "training time"], rows) + [""]
    if by_kind.get("train_selector"):
        lines += ["## Selectors", "", "Validation Brier score (current occupancy) of the closed loop after each policy-improvement round.", ""]
        rows = []
        for e in by_kind["train_selector"]:
            log = e.get("log") or []
            rows.append([e["time"], e["experiment"], e.get("seed"), e.get("selector"), e.get("budget"),
                         " / ".join(f"{r.get('val_brier_now', float('nan')):.5f}" for r in log), f"{e.get('seconds', 0):.0f} s"])
        lines += table(["time", "experiment", "seed", "selector", "cameras per step", "validation Brier per round", "training time"], rows) + [""]
    if by_kind.get("joint_finetune"):
        lines += ["## Joint adaptation", ""]
        rows = [[e["time"], e["experiment"], e.get("seed"), e.get("budget"), e.get("val_before"), e.get("val_observer_tuned"), e.get("val_joint")]
                for e in by_kind["joint_finetune"]]
        lines += table(["time", "experiment", "seed", "cameras per step", "val before", "observer fine-tuned", "selector refitted"], rows) + [""]

    # ---- evaluations
    lines += ["## Evaluations", "", "Scores are validation-calibrated unless the column says raw. `paid` and `valid` are purchased frames and frames that "
              "exist, per decision step.", ""]
    by_experiment = defaultdict(list)
    for e in by_kind.get("evaluation", []):
        by_experiment[e["experiment"]].append(e)
    for experiment in sorted(by_experiment):
        lines += [f"### {experiment}", ""]
        rows = [[e["time"][11:], e["name"], e.get("brier_now"), e.get("logloss_now"), e.get("brier_fut"), e.get("logloss_fut"), e.get("raw_brier_now"),
                 fmt(e.get("cost_paid_per_step"), 3), fmt(e.get("cost_valid_per_step"), 3)] for e in by_experiment[experiment]]
        lines += table(["time", "run", "Brier now", "log loss now", "Brier +1 s", "log loss +1 s", "raw Brier now", "paid", "valid"], rows) + [""]

    other = [k for k in by_kind if k not in ("run_start", "run_end", "observer_design", "train_adapter", "tune_classical", "train_observer", "train_selector",
                                             "joint_finetune", "evaluation")]
    if other:
        lines += ["## Other events", ""]
        for kind in other:
            for e in by_kind[kind]:
                lines.append(f"- `{e['time']}` **{kind}** " + json.dumps({k: v for k, v in e.items() if k not in ("time", "kind")}, default=str)[:600])
        lines.append("")
    notes = REPORTS / "ledger_notes.md"
    if notes.exists():
        lines += [notes.read_text(encoding="utf-8").rstrip(), ""]
    (REPORTS / "LEDGER.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", REPORTS / "LEDGER.md", len(lines), "lines")


if __name__ == "__main__":
    main()
