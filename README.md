# CS2 Predicting Hidden Opponents with a Limited Budget of Teammate Frames

**When memory saves frames, and why choosing the camera adds little.**

[Website](https://jamesliuai.github.io/cs2-hidden-opponent-prediction/) ·
[Technical report (PDF, 10 pages)](paper/technical_report.pdf) ·
[Full report](reports/REPORT.md) ·
[Frozen protocol](reports/PROTOCOL.md)

<p align="center">
  <a href="https://jamesliuai.github.io/cs2-hidden-opponent-prediction/"><img src="site/assets/hidden-opponents-clip-poster.jpg" width="560" alt="Five teammate camera views beside a top-down map of de_dust2 shaded by the model's belief about where the opponents are, with white dots at their true positions"></a>
</p>

<sub>A held-out round on the development map, `de_dust2` (a test match never used in training). The model reads one
teammate camera per step from raw video and shades each map region by its belief that an opponent stands there; the
white dots are the true positions, which it never sees. Picked for action, not a typical round; the video is on the
website. Gameplay frames: CounterStrike-Dataset (Ramesh, 2026), CC BY-NC 4.0, resized and composited with the model's
output. Counter-Strike 2 © Valve.</sub>

## What this is

Five teammates in a Counter-Strike 2 round each carry a camera. To know where the five opponents are, a system could
run a vision model on all five feeds all the time, or read a few frames and remember what they showed. How few frames
are enough, and does it pay to choose which camera to read?

Recorded rounds of professional play are replayed, so every policy faces exactly the same round. Four times a second
a policy buys one, two or all five of the teammates' current frames, choosing before it sees any of them, and an
observer gives, for each of 64 map regions, the probability that a living opponent stands there now and one second
later. This repository contains the replay environment that enforces that rule, the observers and camera-selection
policies compared in it, the frozen protocol, the stored results (aggregate scores and intervals), and the analysis and
reports built on them.

Everything was developed on one map, `de_dust2`. Then 31 hypotheses, 3 manipulation checks, the exact command for every
map and the rule that decides each hypothesis were frozen in code (2 December 2026, code identity
`da134a736845498b`) before anything ran on seven held-out maps (37 test matches, 1,228 episodes); the frozen analysis
then ran once on all seven.

## Findings

All 31 hypotheses and the 3 manipulation checks came out as stated. In the main results the dataset's labels of what a
frame shows stand in for perception. Numbers are relative differences in Brier score with 95 % intervals in brackets;
negative means the first-named system is better.

* **Memory saves frames.** With memory, the observer matches the same network without memory reading all five feeds
  (20 frames per second) at 1.47 frames/s [1.17, 1.84]: fourteen times fewer frames. It matches a persistence tracker
  fed all five feeds at 0.72 frames/s [0.54, 0.97].
* **The kind of memory matters.** Removing the explicit record of what was seen, where and when, and keeping only a
  recurrent state, costs 2.76 to 4.36 %, and the learned observer beats two tuned classical trackers by 4.25 to 6.57 %. Adding the recurrent
  state on top of the record changes the score by less than 1 % in every training run.
* **Choosing the camera adds little.** Reading all five feeds beats taking turns by only 1.63 % [1.41, 1.85], so no
  selector that chooses before it sees can gain much. The learned gain selector ties with taking turns,
  −0.06 % [−0.19, +0.07], and beats ports of MVSelect and of a camera scheduler, both of which do worse than taking
  turns. A hand-written rule, *follow the last sighting*, beats taking turns by 0.23 % [0.12, 0.33].
* **The selector training finds a gain where one exists.** On a control task where one feed at a time reports every
  opponent, the same training recovers 69 % and 70 % of the gap between taking turns and all five feeds.
* **Much of the skill does not depend on sightings.** Opponents nobody has seen in the round hold 72 % of the
  region-steps with an opponent. With every purchased frame that showed an opponent withheld, the observer keeps 62 %
  of its improvement over the prior at one frame per step.
* **What was seen is kept and used.** With all five feeds, withholding the purchased frames that showed an opponent costs
  4.76 % [4.29, 5.30] more than withholding as many frames without one, and a sighting stays in the belief for seconds.
* **From pixels, about half survives.** On the held-out map with frames (`de_mirage`, 5 test matches), a frozen
  DINOv2 encoder and a small adapter keep 58.2 % [50.1, 66.6] of the improvement that label tokens of the same frames
  give at one frame per step (46.9 % with all five feeds). Of 32 hypotheses registered for video, 26 were confirmed, none refuted and 6 stayed inconclusive. With this
  encoder and frame size, perception is what limits the system.
* **Two more training runs per map** (exploratory, specified before they ran) repeat 32 of the 34 verdicts. The two
  others are the ±1 % equivalence of the full memory and the evidence memory alone, inconclusive with one of the runs.

Every number above is taken from [`reports/REPORT.md`](reports/REPORT.md), which gives the per-map results, every
table and figure, the limitations and the disclosures.

## What is in the repository

| Path | Content |
|---|---|
| `cs2ab/data_adapter/` | Pinned downloads, 4 Hz step tables, training-only regions, episode tables, frame extraction, cached features |
| `cs2ab/replay/` | The budgeted replay environment: purchases, the cost ledger, sensors for each observation track |
| `cs2ab/models/` | Observer (recurrent state plus evidence memory), perception adapter on a frozen DINOv2-S/14, gain selector, training loops |
| `cs2ab/baselines/` | Priors, persistence and transition filters, fixed schedules, re-implemented MVSelect and tracking selectors |
| `cs2ab/evaluation/` | Rollouts, proper scores, visibility strata, evidence removal, match-level bootstrap, the run registry |
| `cs2ab/protocol.py` | The confirmatory hypotheses and the decision rule |
| `scripts/` | One script per step of the pipeline (table below) |
| `configs/` | `defaults.json` (every default hyper-parameter, written from the code), `protocol_freeze.json`, `visual_addendum.json`, hub provenance |
| `tests/` | Contract, leakage, removal, statistics and data-integrity tests |
| `reports/` | Full report, protocol, data audit, the five reviews, literature table, experiment ledger, result files, figures, demo |
| `paper/` | The technical report (HTML source, PDF, figures) and the script that prints it |
| `site/` | The project website |

Datasets, extracted frames, cached features, checkpoints and run registries are **not** in the repository. They live
under the data root, `E:/cs2_active_belief` by default; set the environment variable `CS2AB_DATA` to move it.

## The information contract

A policy picks its cameras for step *t* from what it has already paid for: earlier purchased frames and when they were
taken, its own earlier choices, the elapsed time, the map and the side. Camera slots are shuffled anew in every episode,
so a slot number carries no identity. A purchase from a dead teammate's camera returns a "missing" response and is still
charged. Nothing from an unselected view, from the hidden game state or from the future reaches the policy or the
observer. `tests/test_contract.py` and `tests/test_adversarial.py` try to break each of these rules.

Five reviews were run where a mistake would matter most, each by a separate automated reviewer with read-only access
to the project: an attack on the leakage guarantees
([`ADVERSARIAL_REVIEW.md`](reports/review/ADVERSARIAL_REVIEW.md); 12 defects found and fixed before the freeze, no
leakage path), a review of which hypotheses could be confirmed for the wrong reason
([`FAIRNESS_REVIEW.md`](reports/review/FAIRNESS_REVIEW.md); the list was rewritten before the freeze), two reviews of
the report's text against the result files ([`REPORT_REVIEW.md`](reports/review/REPORT_REVIEW.md),
[`FINAL_TEXT_REVIEW.md`](reports/review/FINAL_TEXT_REVIEW.md)), and a review of the replication analysis before it
ran ([`REPLICATION_REVIEW.md`](reports/review/REPLICATION_REVIEW.md)).

## Quick start

```
git clone https://github.com/jamesliuai/cs2-hidden-opponent-prediction
cd cs2-hidden-opponent-prediction
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[test]"      # on Linux and macOS: .venv/bin/python
.venv/Scripts/python -m pytest
.venv/Scripts/python scripts/build_report.py
```

The tests and the report need neither the dataset nor a GPU: the report is built from the files in `reports/results/`
alone. Tests that need the derived data skip without it.

## Reproducing the study

Requirements: Python 3.11 or newer, a CUDA GPU with 12 GB, about 32 GB of RAM, and about 135 GB of free disk. At the
end of the study the 4 Hz frames of two maps took 86 GB, a higher-resolution sample of frames for the perception pilot
21 GB, cached features 14 GB, downloads from the pinned release 9 GB, the derived tables 3 GB, and checkpoints with the
run registry 2 GB. The label-token experiments need none of the frames and about 15 GB. The study ran on one RTX 4070
Ti. With 32 GB of RAM, run at most two `run_track.py` jobs at a time: one job commits 9 to 14 GB, and training the two
sighting-forecast selectors of the development map commits about 31 GB on its own.

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[visual,test]"
```

The data come from the Hugging Face dataset `ArnieRamesh/CounterStrike-Dataset`, pinned to revision
`4a431fb0123d1c8deb11059cca56d5cdc326232f`; the scripts download what they need from that revision and record every
file they read in `configs/provenance/hub_files.jsonl`.

| Step | Command | Output |
|---|---|---|
| Audit the release | `scripts/audit_pinned.py` | `reports/audit/pinned_audit.json` |
| Label tables | `scripts/fetch_labels.py --maps de_dust2 de_mirage …` | label tables under the data root |
| Step tables, regions, episodes | `scripts/build_map.py --maps de_dust2 …` | derived tables; regions are fitted on training matches only |
| Audit the derived tables | `scripts/audit_derived.py`, `scripts/headroom.py` | `reports/audit/derived_stats.json`, `reports/results/headroom_tables.json` |
| Label-token experiments | `scripts/run_track.py --map <map> --track priv_full …` | run registry and checkpoints |
| Positive control for selection | `scripts/run_track.py --map <map> --track ctrl_beacon …` | run registry and checkpoints |
| Frames (visual track) | `scripts/extract_frames.py --map de_dust2` | 4 Hz frames, 448 × 252 |
| Perception adapter | `scripts/train_adapter.py --map de_dust2`, then `scripts/cache_features.py --map de_dust2` | cross-fitted adapters, cached features |
| Visual experiments | `scripts/run_track.py --map <map> --track vis_dino672_full …` | run registry and checkpoints |
| Freeze the protocol | `scripts/freeze_protocol.py`, `scripts/freeze_addendum.py` | `configs/protocol_freeze.json`, `reports/PROTOCOL.md`; `configs/visual_addendum.json`, `reports/PROTOCOL_VIS_DINO672_FULL.md` |
| Confirmatory analysis | `scripts/confirm.py`; for the visual track `scripts/confirm.py --track vis_dino672_full --addendum configs/visual_addendum.json` | `reports/results/confirmatory_*.json` |
| Exploratory: wider search ranges for the classical trackers | `scripts/exploratory_edges.py --tune`, then `--analyze` | `reports/results/exploratory_wide_grid.json` (added after the freeze; carries no verdict) |
| Exploratory: the learned selector against the hand-written rule | `scripts/exploratory_rule_vs_selector.py` | `reports/results/exploratory_rule_vs_selector.json` (paired contrast from the stored rows of the confirmatory maps, aggregates only; added after the freeze and after the pooled results had been read; carries no verdict) |
| Exploratory: two more training seeds on the confirmatory maps | the confirmatory command of `scripts/run_track.py` with `--seeds 1` and with `--seeds 2`, each with `--suffix _seedrep`, on every confirmatory map; then `scripts/exploratory_seed_replication.py` | `reports/results/exploratory_seed_replication.json` (every registered statement with each seed alone and with all three together, aggregates only; decided after the registered results had been read, analysed by a specification written to the ledger before the first run; changes no verdict) |
| Development-map analysis | `scripts/analyze.py`, `gain_audit.py`, `coverage.py`, `reliability.py`, `retention.py` | `reports/results/*.json`. `analyze.py` computes its tables from one training seed (`--seed`, default 0); further stored seeds enter its two seed tables only |
| Region figure of the report | `scripts/export_region_map.py --map de_dust2` | `reports/results/region_map_de_dust2.json` (an aggregate of training positions on a 50-unit grid; added after the freeze, descriptive) |
| Exploratory: where on the map the frames help | `scripts/exploratory_region_skill.py --map de_dust2 --track priv_full` | `reports/results/exploratory_region_skill_priv_full_de_dust2.json` (Brier score per region on the test matches, aggregates only; runs the stored observer again and needs the GPU; added after the freeze, carries no verdict) |
| Cost on raw video | `scripts/profile_cost.py` | `reports/results/cost_profile_*.json` |
| Demo video and social clip | `scripts/make_demo.py`, `scripts/make_social_clip.py` | `reports/demo/` (contain dataset frames; see `DATA_NOTICE.md`) |
| Report and ledger | `scripts/build_report.py --png`, `scripts/build_ledger.py` | `reports/REPORT.md`, `reports/report.html`, `reports/LEDGER.md` |
| Charts for the technical report and the website | `scripts/export_release_figures.py` | `paper/figures/*.png`, `site/assets/figures/*_{light,dark}.png` |
| Technical report | `python paper/build_pdf.py` (needs the `paper` extra) | `paper/technical_report.pdf` from `paper/technical_report.html` |
| Tests | `scripts/run_tests.py` | `reports/results/test_suite.json` |

The exact command that every confirmatory map received is stored in `cs2ab/protocol.py` and repeated in
`reports/PROTOCOL.md`. Each stored evaluation carries a digest of the package sources that produced it. The
confirmatory analysis checks every row it reads against the digest recorded at the freeze, and the report states the
outcome of that check and which code version each development-map table comes from.

Every stage of `run_track.py` resumes: stored evaluations and checkpoints are reused. After retraining a model, pass
`--reeval`, or the stored rows of its predecessor are kept without a message. `reports/ledger_notes.md` records the one
time this happened in the study and how it was found.

`build_report.py --png` renders every chart with a headless Edge, Chrome or Chromium and saves it under
`reports/figures/` for the Markdown report. Without such a browser the build still succeeds; the Markdown report then
keeps the table view of each figure and `report.html` is unaffected.

## Website

`site/` is a static page. `.github/workflows/pages.yml` publishes it, with a copy of `paper/technical_report.pdf`, to
GitHub Pages when run by hand from the Actions tab (set Pages to "GitHub Actions" first). To preview it locally, copy
the PDF into `site/` and serve the folder, for example with `python -m http.server --directory site`.

## Names

The project's working name was *CS2 Active Belief*. The Python package keeps the name `cs2ab` and its version 0.1.0,
because changing the package would change the frozen code identity that every stored result carries; the release is
v1.0.0 of the project. The research plan that the reports refer to is a planning document and is not part of this
repository; the report states the plan's targets and gates where it uses them.

## Data and licences

The dataset is released by its author under CC BY-NC 4.0, and Valve keeps the rights to the game's assets. This
repository redistributes no video, frame or label table of the dataset. A few media show its frames (the demo videos
and stills, the audit's contact sheets, Figure 1 of the technical report, and the website's clip, poster and link
preview); they fall under the dataset's licence, for non-commercial use with the credit line. This project is not
affiliated with or endorsed by Valve.

The source code is released under the MIT licence ([`LICENSE`](LICENSE)); the reports, results, figures and website
text under CC BY-NC 4.0. [`LICENSES.md`](LICENSES.md) maps every part of the repository to its licence, and
[`DATA_NOTICE.md`](DATA_NOTICE.md) gives the dataset's terms and attribution. Thanks to Anirudhh Ramesh for releasing
the dataset.

## Citation

```bibtex
@misc{liu2026hiddenopponents,
  author = {Liu, James},
  title  = {{CS2} Predicting Hidden Opponents with a Limited Budget of Teammate Frames},
  year   = {2026},
  note   = {Technical report, release v1.0.0},
  url    = {https://jamesliuai.github.io/cs2-hidden-opponent-prediction/}
}
```
