## Notes on runs and designs that never reached the registry

The automatic ledger above records what was run to completion. This section is written by hand and lists what was
killed, discarded or replaced, and why. Times are local (2 December 2026) where a log gives one.

### Data pipeline

* **Derivation failed on three Dust2 matches** (`0312516b8d`, `42c82cacb8`, `8264eac3e1`): the state tables hold an
  eleventh `player_id` (10) with team 0 that is never alive and has no video. Rows with `player_id >= 10` are now
  dropped with a guard that fails if such a player is ever alive. All 40 Dust2 matches then derived.
* **Frame extraction order bug**: the six matches wanted first for the perception pilot were moved to the end of the
  queue by a dictionary comprehension that overwrote earlier indices. Fixed before the bulk pass; no frames affected.
* **Counts quoted in the plan could not be reproduced exactly** from the pinned revision (see `reports/audit/`); the
  audit reports the numbers found and does not force them to match.
* A test that asserted "an available frame implies a living camera player" failed on real data: POV clips continue
  for about 1.5 s after a death. This is a property of the recordings; the test now asserts the property as found and
  the frames are kept as purchasable (they are charged like any other frame).

### Observer designs that were discarded (development map, validation split)

* **Plain recurrent observer, first version**: best validation score at step 500, then overfitting. Cause: camera
  slots had a fixed order within an episode. Fixed with slot-permutation augmentation and a prior offset.
* **Plain recurrent observer, second version**: ignored direct sightings. Brier on cells with an opponent in view was
  0.78 against 0.01 for a hand-written persistence rule, and five feeds were no better than one. The gains of that
  model came from teammate poses. Had the study gone on with it, "selection does not matter" would have been an
  artefact of the observer. An evidence memory (leaky maximum over purchased sightings) was added.
* **Evidence memory with fixed read-out gains (8, 16)**: learned sightings quickly, then overfitted (best step 500).
  Replaced by an evidence memory initialised as the persistence rule, with dropout on the trace (0.3). Ledger entries
  of kind `observer_design` hold the validation numbers of every variant tried.
* **Transition filter with independent misses**: got worse with more feeds. A tempering exponent on the miss
  likelihood (`miss_power`) was added and is tuned on validation per setting.
* **First ports of the prior-work selectors** were generic reactive Q-learners. They were replaced, after reading the
  papers (`reports/literature/`), by ports of MVSelect and of the pixel-free scheduler of Sharma et al.
* **Adaptive-rate thresholds from quantiles of always-query scores** produced almost no queries (skipping a query
  changes the memory the next score is computed from). Replaced by bisection on the realised validation rate.
* **Gain-label collection** branched every episode of a batch at every step and then subsampled; it now samples whole
  steps (p = 0.25). Same labels in expectation, a quarter of the compute.

### Perception pilot

* DINOv2-S with 16 pooled tokens loses small opponents: about 18 to 20 % recall at 1 % false positives. The full patch
  grid at the stored 448x252 resolution gives 24.5 %. Variants and numbers are in `reports/results/perception_pilot.json`.
* The last pilot variant (`s896_pool16`) was killed when three jobs filled the GPU memory; it is absent from the table.

### Jobs that were killed or interrupted

* A quick end-to-end run exceeded a tool time limit; its window-8 observer needed 289 s for about 133 steps because
  three jobs shared the GPU. Stopped; the run was repeated later.
* Three exploratory sweeps of the gain selector (`diag3`, the last variant of `diag4`, `diag5`) were killed when
  GPU memory reached 11.7 GB of 12 GB and throughput collapsed. From then on at most three queued jobs ran at once.
* A smoke test of a post-hoc "sighting forecaster" selector was started as a fourth GPU job, stalled all jobs (11.4 GB,
  15 % utilisation) and was killed together with its orphaned child process.
* The job runner crashed once on a byte-order mark in a queue file written by PowerShell; fixed and restarted.
* **01:54 smoke run**: `stage_selectors` raised `TypeError` (a keyword collided with the ledger's `kind` field).
  Fixed, restarted at 01:59 and completed at 02:21. Its registry (`priv_full_smoke`) is not a result and is removed
  from the release; its ledger lines remain.
* **02:42 seed-0 run on the development map**: stopped after the `policies` stage and split into three queued job
  chains (03:15) so that selectors, memory ablations and feature caching could progress side by side.
* **03:15 selector job (old code)**: killed at 04:11:29 after 3,389 s (exit code 1 in the queue history). The
  adversarial review had shown that its `sparse` stage would raise for Q-learning selectors, and every evaluation of
  that process had to be recomputed anyway under the corrected cost accounting.

### After the adversarial review (`reports/review/ADVERSARIAL_REVIEW.md`)

* All evaluations on the development map were recomputed with the corrected code (`--reeval`). Observer and selector
  checkpoints trained before the review were kept: the fixes concern evaluation, cost accounting, tuning and
  provenance, not the training objective. Ledger lines without a `code` field were written before code identities
  were recorded.
* The early-stopping rule (`--patience 1500`) was introduced after the first full run had shown its best validation
  step at 2,000 of 6,000; for that run the rule returns the same checkpoint.
* `sight_new` / `sight_any` selectors were added after seeing the first selector results and are exploratory.

### Rehearsals before the freeze

* `priv_full_rehearsal/de_dust2`: the exact confirmatory command in quick mode on the development map (validation
  split, 400 training steps), to find crashes before the freeze instead of after it.
* `vis_synth672_*_synthdry/de_dust2`: the visual-track code path on synthetic features (label tokens plus noise in the
  feature-cache format), with a mock addendum frozen at 04:39:56. Neither is a result; registries and caches were
  deleted afterwards and their ledger lines remain.

### Feature caching for the visual track

* **First caching job on the development map (12 loader workers)**: killed at 05:01:06 after 6,365 s and 927,620 frames
  (exit code 1 in the queue history). Committed memory had reached the machine's limit while three experiment jobs were
  running; each loader worker commits about 2.4 GB on Windows. Restarted with four workers. The cache is written per
  match, so finished matches were kept and no frame was encoded twice in the stored features.

### Decisions taken before the freeze

* **The seed-0 observers of the development map were not retrained under the frozen code.** They were trained before
  the review fixes, which do not touch the training objective. The main observer had been trained without early
  stopping and has its best validation step at 2,000 with worse scores at 2,500, 3,000 and 3,500, so the frozen rule
  (stop after 1,500 steps without improvement) returns the same checkpoint. Every evaluation of these checkpoints was
  recomputed with the frozen code. Seeds 1 and 2 and all confirmatory maps were trained under the frozen code.
* **Learned selectors re-bought cameras known to be dead (found 06:10, fixed before the freeze).** The reference
  rotation skips a camera once it has answered "unavailable"; the gain selector, the sighting forecasters and both
  Q-learning ports had the known-dead flags only as an input feature. On the development map they spent 14 %
  (gain selector), 20 % (MVSelect port) and 24 % (scheduler port) of their purchases on cameras without a frame,
  against 2 % for the rotation, so "learned selection is slightly worse than the rotation" was partly a measure of
  wasted purchases. All learned and adapted selectors now mask cameras known to be dead, in exploration, in the greedy
  choice and (for the Q-learners) in the bootstrap target. A camera that became unavailable never returns within a
  round on any of the eight maps (checked on the availability tables, now a data-integrity test), so the rule discards
  nothing. The development-map selectors were retrained; their first results are kept in
  `reports/results/selectors_before_mask_de_dust2.json` and the old checkpoints in `models_before_mask/` of the run
  folder. The quick positive-control run and the synthetic visual dry run that were in progress at the time used the
  code before this change.
* **No hypothesis about when to look.** On the development map a selector that buys a frame only when its predicted
  gain is high was worse than a fixed schedule of the same cost, and a learned selector on a thinned schedule matched
  the rotation at best. These are reported as development-map results; the confirmatory list tests which camera, not
  when.
* **The plain recurrent observer was tuned before it became a baseline.** Twelve configurations (width 64 to 384,
  dropout 0.1 to 0.5, weight decay, learning rate, payload dropout, schedule, prior offset) were compared on validation;
  the best is the one used. The sweep is exported to `reports/results/observer_sweeps_de_dust2.json`.
* **Retention curves** (probability on an opponent's true region against the time since the last purchased sighting)
  were added after the hypothesis list was final. They are descriptive and carry no verdict.
* **Window observer.** The two-second-window observer trains more than ten times slower per step than the others
  (6,974 s for 2,000 steps with three jobs on the GPU). It got a third of the steps and half the batch, and its best
  validation step was its last one, so it may be under-trained. It is reported on the development map only and is not
  part of any hypothesis.

### Second review before the freeze (`reports/review/FAIRNESS_REVIEW.md`)

A second independent reviewer was asked whether the draft hypothesis list was fair to both sides. Its ten findings,
and what each changed, are in the review document. This section records the runs and decisions around it.

* **Hypothesis list rewritten after development-map results had been seen.** Removed: three "the selector does not
  beat the rotation by 5 %" statements (corollaries of the headroom statement), a ratio statistic with a small
  denominator, three share statistics, and the whole-round shuffle as evidence about memory. Added: C2b-3/4, C4-1b,
  C5-1 to C5-4 in a form that can fail in either direction, C7-5a/b, manipulation checks M1 to M3 and the positive
  control P1. The frozen list has 34 statements. Nothing had been run on a confirmatory map.
* **Directions of C5 were set from these development-map numbers** (test split, before the freeze, one seed): gain
  selector 0.04151 against rotation 0.04152 (-0.01 %, interval -0.27 to +0.26 %); adapted MVSelect +1.68 %; adapted
  camera scheduler +0.59 %; random coverage +0.52 %. On validation the gain selector's three training rounds scored
  0.03977, 0.03978 and 0.03988 against 0.03990 for the rotation (-0.33 % at best); the difference did not carry over
  to the test matches.
* **Scorer of the gain selector changed after the positive control.** The first design, a flat network over the
  concatenated camera slots, recovered 63.6 % of the gap between rotation (0.01368) and all five feeds (0.00228) on the
  quick control run (validation, 400-step observer); a hand-written rule that follows the last sighting recovered
  74.7 %. A scorer that applies one network to every slot and a pooled context recovered 69.7 % and became the main
  selector. The flat design is kept as `gain_h8_mlp` on every map as a descriptive row (development map, test: 0.04216,
  1.5 % worse than the rotation). Its validation rounds: 0.04030, 0.04001, 0.04010.
* **Exploration bought cameras known to be dead** (reviewer: 41 of 945 purchases in the gain selector's training
  mixture). Exploration now draws among cameras not known to be dead; the selectors of the development map were
  retrained once more.
* **Specialist observers, first attempt (discarded as a check).** Observers trained from scratch on one schedule
  overfitted within 500 steps (validation log loss 0.298 at best, 0.402 at step 2,000) and were worse than the general
  observer in their own setting: +0.57 % with all five feeds, +1.44 % with the rotation. They are reported on the
  development map only.
* **Specialist observers, second attempt (in the protocol).** Copies of the trained observer fine-tuned for 1,500
  steps on one schedule, with the starting weights kept unless a later checkpoint is better on validation. All five
  feeds: validation 0.29271 to 0.29089 (step 300), test -0.44 % (interval -0.79 to -0.12 %). Rotation: validation
  0.29694 to 0.29690, test -0.19 % (-0.48 to +0.10 %). Gap between the two specialists 1.69 % (1.27 to 2.16 %),
  against 1.44 % with the general observer.
* **Tuning grid of the classical trackers widened three times.** After the first widening the filter's picks sat on the edge
  of the grid for the weight of negative evidence (1.0) and the sighting strength (1.0) with two and five feeds; after
  the second the sighting strength for the rotation sat on the new lower edge (0.5), so the grid was extended a third
  time, down to 0.1.
  Picks on a grid edge are stored with every row and printed in the report. Test scores moved in the fourth decimal
  (filter, rotation: 0.04338 before, 0.04342 after).
* **Evidence-removal stage rerun** with the redesigned shuffled-order condition (old frames shuffled, later steps
  scored). The whole-round shuffle is kept as a manipulation check.
* **A perception adapter for `de_mirage` was trained before the freeze** (finished 07:29, 2,357 s) on that map's
  training matches, and its validation detection metrics were printed (any-opponent AUROC 0.927 with the full patch
  grid). No occupancy model, policy or diagnostic had been run on any confirmatory map, and no test-split frame of
  `de_mirage` had been scored. The frozen protocol states this exception; the hypotheses of the visual track are
  frozen separately, before any visual evaluation on that map.
* **Queue changes.** The selector audit and the reliability diagrams of the development map were moved behind the
  freeze so that they are computed once, with the frozen code.
* **Selectors of the development map are retrained under the frozen code.** The checkpoints trained before the freeze
  are moved to `models_before_freeze/` in the run folder. The seed-0 observers are kept (see above).

### An incident with the test files (07:21)

A patch script failed halfway and left `tests/test_adversarial.py` empty: it wrote the file with an invalid `newline`
argument, which truncates the target before the error is raised, and the shell line that ran it did not stop at an
earlier failed step. The project is not under version control. The file was rebuilt from the last complete copy in
the log of the edits (653 lines) by replaying the three later patches in order, and checked against line numbers quoted
in earlier outputs. All of its tests pass. Since then every multi-file change goes through one all-or-nothing patch
helper, and the code is copied to a backup folder before each such change.

### Literature

* A helper process that was asked to read the prior-work papers saved three PDF files of those papers to a scratch
  folder with a command-line download. They were only read. They are not part of this repository or of any release.

### Last changes before the freeze (08:00 to the freeze)

* **Final search grid of the classical trackers.** After the grid for the filter's sighting strength was extended
  downwards (0.1 to 3.5), a quick rehearsal of the exact confirmatory command on the development map
  (`priv_full_rehearsal2`, validation split) picked interior values in all three acquisition settings: persistence
  rule 3 s forgetting time for both outputs and hit probability 0.9 everywhere; filter negative-evidence weight 0.7
  and sighting strength 0.5 for one and two frames per step, 0.35 and 0.25 for all five feeds. No pick lies on a
  grid edge. Before the extension the sighting strength had been picked at the lower edge (0.5) in all three settings.
* **Search grid of the classical trackers on video.** A quick rehearsal of the visual track on the development map
  (`vis_dino672_full_rehearsal2`, validation split) picked the persistence rule's hit probability (0.8) and the filter's
  sighting threshold (0.3) on the lower edge of their grids, with one and with two frames per step. For probabilistic
  read-outs the hit probability was then searched from 0.35 and the threshold from 0.05, and the threshold is searched
  a second time at the chosen parameters. The label-token track evaluates exactly the candidates it did before
  (one threshold, the same hit grid). The rehearsal was stopped and restarted with the new grid.
* **Search grid on video, second extension.** With that grid the persistence rule's hit probability sat on the new
  lower edge (0.35) in all three settings and the filter's weight of negative evidence on its lower edge (0.1) with
  all five feeds. The visual-only ranges were extended once more: hit probability 0.05 to 0.97, weight of negative
  evidence 0.03 to 2.0. A rerun of the tuning alone (`vis_dino672_full_gridcheck`, validation split) returned the same
  picks, none of them on an edge any more: persistence rule forgetting time 3 s (1.5 s for current occupancy with all
  five feeds), hit probability 0.35, threshold 0.3; filter negative-evidence weight 0.5 / 0.2 / 0.1 and sighting
  strength 0.5 / 0.25 / 0.25 for one frame, two frames and all five feeds, threshold 0.1 / 0.1 / 0.2. On video the
  tuned persistence rule is barely better than the prior on validation (Brier 0.04250 against 0.04262 with one frame
  per step); the filter reaches 0.04226.
* **Rehearsals of every command (08:00 to 09:50).** Before the freeze each command the frozen code has to run later
  was run once on the development map with a short training budget (400 steps, one selector round) and scored on the
  validation split, into registries with the suffix `_rehearsal2`: the confirmatory command and its analysis, the
  control command, the re-evaluation stages of the development map (all ten selectors, two frames per step, joint
  training, the selector audit, reliability, coverage, retention), the three reduced-input tracks, the visual track
  with its analysis under a scratch addendum, the cost profile on raw video and the demo render. The pooled analysis
  was run on seven copies of one rehearsal registry to exercise the multi-map path. All of them finished without an
  error after the fixes listed here. None of these registries is a result; they enter no table.
* **Memory release added.** Four jobs at once exhausted the machine's memory during the rehearsals (0.2 GB of 32 GB
  free, GPU utilisation 23 to 42 %): each process kept the largest GPU allocation it had ever needed, and what did
  not fit on the 12 GB card was moved to system memory by the driver. The pipeline now releases cached memory after
  every training and every stored evaluation. This changes no number. At most three jobs run at once from here on.
* **A stale helper process.** A verification script that had been stopped at 09:04 kept running without a parent. At
  09:35 it repeated the control and reduced-input rehearsals (all cached, a few seconds each) and started a second
  cost profile next to the one already running, which wrote into the same log. It was stopped by process id; the
  first profile finished normally (exit 0). No registry row was written twice.
* **The positive control as it went.** The first quick run through the pipeline (`ctrl_beacon_quick/de_dust2`,
  06:02 to 06:22, validation split, selectors trained for one round) had the gain selector of that time 79 % worse
  than the rotation. A scratch diagnostic on the same stored observer then compared two scorer designs over three
  rounds (flat 63.6 % of the gap, slot-shared 69.7 %, follow the last sighting 74.7 %; raw scores). The diagnostic
  never wrote to the registry; its script and outputs were copied to `reports/review/diagnostics/` and its printed
  scores to `reports/results/selector_diagnostic_*.json` so that the numbers quoted in the protocol have a file
  behind them.
* **Inputs of the classical trackers, stated exactly.** The persistence rule reads the sightings in a purchased frame
  and nothing else. The transition filter also reads the camera player's region, position and view direction for its
  field-of-view model. Earlier drafts of the report said that both read sightings only.
* **Seed runs changed.** The two further training seeds on the development map now run the confirmatory command
  itself (all its observers, selectors and removal conditions), so every paired statement of the protocol gets a
  per-seed value there. The classical trackers do not depend on the seed and are not tuned again.
* **Superseded figure scripts removed.** `scripts/make_figures.py`, `scripts/make_report_figures.py` and
  `cs2ab/evaluation/plots.py` drew the first figures with matplotlib; every figure of the report is now drawn by
  `scripts/report_charts.py`. The three files were deleted and the list of drawing-only package files that the code
  identity skips was emptied.
* **Line endings.** Hand-written sources had ended up with mixed line endings (a patch helper wrote LF, the editor
  CRLF). All were normalised to LF before the freeze. This changes file hashes and the code identity, not the code.
* **Load check of the confirmatory maps (09:51).** With the code that was about to be frozen, the payload of every
  track a confirmatory run opens was assembled once on the CPU and its shape printed: the label tokens of the seven
  confirmatory maps, the control track of `de_dust2` and `de_mirage`, and the stored visual read-outs of `de_mirage`.
  No model, policy, baseline or score was computed. All ten loaded (64 regions each, 553,414 to 603,748 steps per
  map, five or six test matches per map, 37 in total).

### The freeze (09:53:40)

* Code identity `da134a736845498b`, 72 hashed source files, 34 hypotheses, no stored result on any confirmatory map
  or on the control track (`configs/protocol_freeze.json`, `reports/PROTOCOL.md`). The test suite passed before
  (165 passed, 7 skipped) and after (166 passed, 6 skipped; the test of the freeze record no longer skips).
* The four selector checkpoints of the development map that were trained before the freeze were moved to
  `models_before_freeze/`. A copy of the code as frozen is kept outside the repository.
* The three job queues were released at 09:54:56. Order: the first queue runs `de_mirage`, `de_ancient`, `de_nuke`,
  `de_inferno` and the control on `de_mirage`; the second re-evaluates the development map with the frozen code and
  then runs `de_anubis`, `de_cache`, `de_overpass` and the control on `de_dust2`; the third runs the visual track
  on the development map and waits for the visual addendum before it touches `de_mirage`.

### After the freeze: operations

* **Memory incident (10:35 to 10:48) and the pause of one development run.** Three jobs were running: the confirmatory
  run on `de_mirage`, the re-evaluation of the development map, and the visual run on the development map. The
  re-evaluation reached the two sighting-forecast selectors (`sight_new`, `sight_any`; development map only, not part
  of any confirmatory command). Their training set is one row per camera and step of the training split, collected
  again in each of three rounds and concatenated in main memory, which took that process to 31.5 GB of committed
  memory. Free memory fell to 0.1 GB of 32 GB and committed memory came within 0.7 GB of the machine's limit
  (57.8 GB) for about three minutes. No job failed. The visual run on the development map was stopped by hand at
  10:43:36, while it was training its third observer (`frame`); its stored rows and its two trained observers
  (`evgru`, `gru`) are kept and reused when it resumes, and the log of the first part is kept as
  `V_08_run_track.part1.out`. The confirmatory run was not touched; it was slowed by paging (its `evgru_noinit`
  took 1,030 s to train, about three times the usual).
* **At most two jobs at once from 10:45.** The first queue runs as before. The second and third queue now take
  turns through marker files (development re-evaluation, then the visual run on the development map, then the rest
  of the development analyses and `de_anubis`, then the visual run on `de_mirage`, then `de_cache`, `de_overpass`
  and the control on `de_dust2`). The second development seed and the three reduced-input visual tracks moved to
  the end of the first queue. Only the order of runs changed: no command and no file of the frozen code.
* **First confirmatory map finished (10:59).** `de_mirage` with label tokens: exit code 0, 3,887 s, 117 stored rows. The
  frozen analysis was run on it alone to exercise the pipeline on real rows (every verdict PENDING; integrity
  check clean).
* **Visual track on the development map finished (11:28).** Exit code 0 (first part 48 minutes until it was
  stopped, second part 34 minutes).
* **Visual addendum frozen (11:30:45).** `configs/visual_addendum.json`, `reports/PROTOCOL_VIS_DINO672_FULL.md`:
  35 statements for the visual track on `de_mirage`, the same code identity as the main freeze, no stored row of
  that track on that map. The candidate list was evaluated on the development map first
  (`reports/results/confirm_selftest_vis_dino672_full.json`): all 35 point estimates have the registered sign,
  30 are confirmed there by the addendum's rule and five are inconclusive. No direction of the main protocol had
  to be changed for video.
* **Order on the second lane changed (11:31).** The visual run on `de_mirage` now follows the development analyses
  directly and `de_anubis` comes after it, so that the visual result is available earlier. Commands unchanged.
* **Exploratory re-tuning with wider ranges (from 10:50).** `scripts/exploratory_edges.py`, added after the freeze,
  runs the frozen tuning code of the two classical trackers with the search ranges extended on both sides and
  stores the result under a separate experiment name. On `de_dust2` and `de_mirage` every pick is the same as with
  the frozen ranges (on `de_mirage` three picks of the persistence rule had been on an edge of the frozen grid).
* **Second confirmatory map finished (11:48).** `de_ancient`: exit code 0, 2,921 s, 117 stored rows, all written by
  the frozen code. No statistic was computed on it; from here on the frozen analysis is run once, when all seven
  maps are stored.
* **Eight stale rows on the development map, found and replaced (12:04 to 12:06).** A draft of the report listed
  the code identity of every stored row of `priv_full/de_dust2`: 164 came from the frozen code, seven from an
  earlier version (`071de8e2b79bf446`, written at 04:38) and one carried no identity at all. The seven were the
  evidence-removal rows of the two-frame rotation; the re-evaluation after the freeze had been run with
  `--budgets 1`, which leaves that trace out. The eighth was the test row of the gain selector at two frames per
  step: the job that retrained the two-frame selectors after the freeze (11:28 to 11:38) was started without
  `--reeval`, so it trained the new selector and then kept the stored row of the old one, which dated from before
  the dead-camera mask. The frozen command was run again for exactly these rows
  (`scripts/run_track.py --map de_dust2 --track priv_full --seeds 0 --patience 1500 --reeval --budgets 2 --stages
  selectors removal --selectors gain_h8 --ablations`, 118 s, log `refresh_k2_dust2.out`). Result: all 174 rows of
  the development map now carry the frozen identity. The seven removal rows came out identical to the last digit,
  so the earlier code and the frozen code agree on them, and two conditions that did not exist at 04:38
  (`intact_late`, `shuffle_early`) were added for that trace. The 27 removal rows of the other three traces, which
  the same command recomputes, also came out identical to the last digit, which is a check that evaluation is
  deterministic on this machine. The selector row changed: Brier 0.04161 (old selector, 1.65 useful frames per
  step) became 0.04130 (retrained selector, 1.91 useful frames per step), against 0.04125 for the rotation, so the
  two-frame comparison with the rotation reads +0.10 % [-0.21, +0.45] where the draft had +0.87 %. No confirmatory
  map is affected: their registries were empty before their runs and every row in them is new. The development
  analyses were run again afterwards.
* **Order of the last development runs changed (12:19).** The run of the second extra training seed on the
  development map moved from the end of the first lane to the end of the second, after the control on `de_dust2`,
  so that the two lanes finish at about the same time. Commands unchanged.
* **A figure of the regions added to the report (12:25 to 12:33).** `scripts/export_region_map.py` (new, outside the
  frozen code) writes `reports/results/region_map_de_dust2.json`: a 50-unit top-view grid of the cells in which
  players stood during live steps of the 30 training matches of the development map, each cell given to the region
  most of its positions belong to, and for each region and side the share of live steps at which the region holds a
  living opponent. It is an aggregate (no position, frame or label is stored), it is descriptive, and no hypothesis
  refers to it. The report draws it as its second figure; the chart function, six colour steps in the style sheet
  and the call in `scripts/report_text.py` were added for it.
* **Superseded scratch outputs moved out of `reports/` (12:33).** 84 files that no document, script or ledger row
  refers to were moved (not deleted) to the backup folder beside the data (`backups/stale_reports_1202`, with a
  list): three layout-check builds of the report, the figures of self-tests and smoke tests, the first demo
  renders and their stills, and the result files of the smoke tests and of the two rehearsals before the freeze.
  The rehearsals themselves stay recorded in this ledger. Among the moved files is the first, hand-made plot of
  the regions (`figures/regions_de_dust2.png`), a scatter of sampled training positions, which the aggregate
  figure above replaces in the report.
* **Third confirmatory map finished (12:35).** `de_nuke`: exit 0, 2,814 s, 117 stored rows, all written by the frozen
  code. No statistic computed.
* **Visual confirmatory run finished (12:47).** `vis_dino672_full/de_mirage`: exit 0, 3,741 s, 117 stored rows, all
  written by the frozen code and all after the addendum was frozen (11:30:45). The frozen analysis of the addendum
  (`scripts/confirm.py --track vis_dino672_full --addendum configs/visual_addendum.json`) was started at 12:48, once.
  The second lane went on to `de_anubis` at 12:47.
* **Report code for the visual section completed with its result in view (12:48 to 13:00).** The section had been
  written against rehearsal fixtures. Reading it with the real analysis showed display defects, all corrected in
  the report scripts (`report_visual.py`, `report_sections.py`, `report_summary.py`): a caption without the map
  name; a share printed as a fraction beside a bound in per cent; an open interval end printed as "n/a" (now "not
  reached", with the share of resamples); statements counted as 32 in one place and 35 in another; signed zeros;
  a frame rate that was already sufficient at the lowest rate tested printed without "≤". Three paragraphs that
  read the verdicts were added, each sentence conditional on the verdicts it cites. One sentence of an earlier
  draft ("selection came out as with label tokens") had no statement behind it and was removed, and the summary
  title was changed from "most of the value survives" to "more than half", which is what `V5` says. No number,
  rule or verdict is computed by these scripts; they print what `scripts/confirm.py` stored.
* **A second map figure added to the report (12:50 to 13:15).** `scripts/exploratory_region_skill.py` runs the
  stored main observer of `priv_full/de_dust2` (seed 0) once more on the five test matches under four
  configurations (the prior, no frame, one frame per step in rotation, all five feeds), calibrates as the
  reported tables do, and keeps the squared error per region and per side of the observing team. Its overall
  Brier scores equal the stored ones (0.04466, 0.04452, 0.04152, 0.04092), and the report prints the figure only
  if they do. It writes aggregates (`reports/results/exploratory_region_skill_priv_full_de_dust2.json`) and
  nothing into the registry. The first attempt ran with the GPU hidden and stopped while loading the checkpoint
  (the frozen loader restores a model to the device it was saved on); it was repeated as a 35-second GPU job
  beside the two confirmatory runs. The report draws the reduction of the Brier score against the prior region by
  region (development section, "Where on the map the frames help") and leaves a region as an outline when the
  bootstrap interval of its reduction is not above zero. Exploratory: added after the freeze, development map
  only, one training seed, 128 region-level intervals without correction. While the report code was written, a
  superseded draft of the patch was applied by mistake and replaced at once by the intended version (the four
  report scripts it touched were restored in memory first; no build was made in between).
* **Fourth confirmatory map finished (13:19).** `de_inferno`: exit 0, 2,648 s, 117 stored rows, all written by the
  frozen code. No statistic computed. The first lane went on to the positive control on `de_mirage`.
* **Fifth confirmatory map finished (13:32).** `de_anubis`: exit 0, 2,708 s, 117 stored rows, all written by the
  frozen code. No statistic computed. The second lane went on to `de_cache`.
* **Positive control on the second map finished (13:43).** `ctrl_beacon/de_mirage`: exit 0, 1,446 s, 36 stored rows,
  all written by the frozen code. No statistic computed. With it the first lane has finished its part of the
  confirmatory protocol (`de_mirage`, `de_ancient`, `de_nuke`, `de_inferno` and this control) and went on to the
  input variants of the development map (`priv_det`, `priv_self`, `state`).
* **Development-map analysis kept on one training seed (13:33 to 13:45).** `scripts/analyze.py` (not part of the
  frozen protocol) used to average every configuration over its stored training seeds. The two further seeds on
  `de_dust2` are trained for the configurations of the confirmatory command only, so seed means would have put
  tables built from three seeds next to tables built from one, and the development section would no longer have
  matched the confirmatory maps, which have one run each. The script now computes every table from one seed
  (`--seed`, default 0) and the rule-based references. Further seeds enter two blocks only: `seed_rows` (mean and
  standard deviation of each configuration over its seeds) and `protocol_contrasts` (the protocol's paired
  contrasts per seed and with seeds resampled). The change was made before a row of a second seed existed. A
  rehearsal with synthetic copies of the seed-0 rows tagged as seeds 1 and 2 (scratch only; nothing was written
  to the project or the registry) checked that the main tables stay those of seed 0 and that the two seed blocks
  are filled. The frozen `scripts/confirm.py` is unchanged: its development-map column pools all stored seeds,
  and the report says so in the caption of that column.
* **Third review: a draft of the report against its numbers (13:14 to 14:12).** A draft built from the files that
  existed then (visual track complete, development map with one seed, main confirmatory file covering one map)
  was given to a third independent automated reviewer with read-only access to the draft, the result files, the
  protocol documents, these notes, the earlier reviews and the plan, and no access to the registry. It traced
  roughly 2,600 numbers and found no table entry that differs from its result file. It listed 33 places where
  wording, a count or a disclosure was wrong or incomplete, most seriously the summary's sentence on the visual
  track ("more than half of the value survives", unqualified, for a statement whose interval clears its bound by
  0.13 points and has no per-match form). All 33 were acted on in the report scripts (`report_sections.py`,
  `report_summary.py`, `report_text.py`, `report_dev.py`, `report_extras.py`, `report_visual.py`); the record is
  `reports/review/REPORT_REVIEW.md`. Three changes go beyond wording and were made after the freeze, with the
  visual results known and before the pooled results of the main protocol existed: (1) a confirmed or refuted
  hypothesis is marked "narrowly" when the interval end that decides it lies closer to the bound than a tenth of
  the interval's width, which puts a number on the protocol's promise to say when a conclusion barely clears its
  bound (on the visual track this marks `V5`, `V9`, `V14`, `V27` and `V31`); (2) the visual headline now reads
  "about half of the improvement survives"; (3) two gates of the plan have two-part statuses in place of a
  single "met". The builder also counts a confirmatory map only when it enters a hypothesis and prints the
  continuation target as pending while the result file is incomplete. No number, rule or verdict was changed.
* **Input variants on the development map finished (13:54 to 14:08).** `priv_det/de_dust2` (exit 0, 641 s),
  `priv_self/de_dust2` (exit 0, 416 s) and `state/de_dust2` (exit 0, 435 s): 6 stored rows each, all written by
  the frozen code. They feed the table of input variants in the development section and nothing else. The first
  lane went on to the second further training seed on `de_dust2` (`--seeds 2`, started 14:08:25).
* **Per-region run repeated with its check stored (14:08:24 to 14:09:00).** `scripts/exploratory_region_skill.py`
  now writes, next to each overall Brier score it recomputes, the score stored in the registry for the same
  configuration, and the report draws the map figure only if the two agree to within 1e-6 (they agree to seven
  decimal places: 0.04466, 0.04452, 0.04152, 0.04092). The run was a 35-second GPU job started in the gap between
  the exploratory re-tuning of `de_inferno` and the next training job. That job (seed 2 on `de_dust2`) started
  one second after it, so the two overlapped for 35 seconds; no file of `priv_full/de_dust2` was written in that
  time (checked by modification time), and the run uses the rows of seed 0 and of the rule-based references
  only. Exploratory, as before.
* **Sixth confirmatory map finished (14:19).** `de_cache`: exit 0, 2,842 s, 117 stored rows, all written by the
  frozen code. No statistic computed. The second lane went on to `de_overpass`, the last confirmatory map.
* **Second further training seed on the development map finished (14:48).** `priv_full/de_dust2` with `--seeds 2`:
  exit 0, 2,392 s, 110 new rows (the configurations of the confirmatory command), all written by the frozen
  code; the experiment now holds 284 rows. No statistic computed: the development analysis is run once more
  when the third seed is stored. The exploratory re-tuning of `de_cache` finished at 14:39 (exit 0). The first
  lane went on to the reduced visual inputs on the development map (`vis_dino672_pool16`, `_emb`, `_cls`).
* **Seventh and last confirmatory map finished (15:06).** `de_overpass`: exit 0, 2,809 s, 117 stored rows, all written by the
  frozen code. No statistic computed. With it every confirmatory map of the label-token track holds its complete set of rows
  (seven maps, 117 rows each, one code identity). The second lane went on to the positive control on the development map; the
  first lane had finished two of the three reduced visual inputs on the development map (`vis_dino672_pool16` at 14:58, exit 0,
  584 s; `vis_dino672_emb` at 15:01, exit 0, 218 s; 6 rows each, frozen code) and was running the third.
* **Reduced visual inputs finished; the third training seed moved to the free lane (15:07–15:08).** `vis_dino672_cls` on
  the development map: exit 0, 347 s, 6 rows, frozen code. With `vis_dino672_pool16` and `vis_dino672_emb` (previous note) the
  three reduced inputs of the video observer are stored; no statistic computed. The first lane was then idle while the second
  still had the control and the third training seed of the development map (`--seeds 1`) in line. The seed job was moved to
  the first lane by hand (its two queue lines were marked as taken in the second lane's bookkeeping and appended, unchanged, to
  the first lane's queue) and started at 15:08:12, beside the control. Only the order and the lane of a development-map run
  changed: the command is the one queued before, no code changed, and at most two heavy jobs ran at a time as before.
* **Positive control on the development map and the last re-tuning finished (15:24–15:32).** `ctrl_beacon/de_dust2` with the
  frozen command: exit 0, 1,561 s, 36 stored rows, all written by the frozen code (the control on `de_mirage` holds the same 36
  rows since 13:43). No statistic computed; the frozen analysis reads both control maps when it is run. The exploratory
  re-tuning of the classical trackers with wider search ranges finished its seventh map (`de_overpass`, 15:24, exit 0), so
  all seven confirmatory maps are re-tuned. Still running: the third training seed of the development map.
* **Third training seed, early analyses, test suite and cost profile (15:33–15:47).** `priv_full/de_dust2` with `--seeds 1`:
  exit 0, 2,154 s, 110 new rows, frozen code; the experiment holds 394 rows (167 of seed 0, 110 each of seeds 1 and 2, 7
  rule-based). While it trained, three analyses that read nothing the job writes were run at 15:33 (exit 0 each):
  `retention.py --track priv_full` (stored replays of the seven confirmatory maps), `exploratory_edges.py --analyze` and
  `analyze.py` on the control of the development map. Their outputs were not opened before the frozen analysis had run. The
  test suite was run again on the frozen code at 15:35: 166 passed, 6 skipped (the frame-accounting test on the six maps
  without extracted frames). At 15:44 a read-only check found every completion marker, no non-zero exit code after the freeze,
  no running job, and each of the seven confirmatory maps with exactly 117 rows of the frozen code identity. The cost profile
  on raw video (`profile_cost.py --map de_dust2 --track vis_dino672_full`) ran from 15:44:43 to 15:46:44 with nothing else on
  the machine (408 MiB of GPU memory in use and 2 % utilisation at its start): exit 0.
* **The frozen confirmatory analysis, run once on the complete set (15:46:49–15:48:32).** `scripts/confirm.py`, exit 0, written
  to `reports/results/confirmatory_priv_full.json` (the earlier file of the partial run on `de_mirage` alone was copied to
  `E:\cs2_active_belief\backups\partial_results_1202\` before). Seven of seven maps, 37 test matches, 1,228 test episodes;
  integrity check passed (every row written after the freeze by the frozen code, no file of the package or of the two frozen
  scripts changed). All 34 registered statements came out as stated (31 hypotheses and 3 manipulation checks), none of them
  narrowly by the report's rule; three with six of the seven maps agreeing (`C2b-3`, `C3-2`, `C6-1`), all others with seven. The positive
  control passed on both control maps (recovered share 0.69 [0.67, 0.71] on `de_dust2` and 0.70 [0.68, 0.72] on `de_mirage`).
  The plan's continuation target was not met: the gain selector against the strongest adapted learned selector −0.44 %
  [−0.61, −0.27], against the rotation −0.06 % [−0.19, +0.07]; both intervals exclude a 5 % reduction. In the same minutes the
  development analyses were run once with all three training seeds stored (`analyze.py` on `priv_full/de_dust2` with the
  three input variants as references, and on `vis_dino672_full/de_dust2` with the label-token track and the three reduced
  visual inputs as references; exit 0 each). The only earlier run of the frozen analysis was the disclosed partial one at
  11:01, when `de_mirage` was the only finished map; it is not run again.
* **Exploratory paired contrast between the gain selector and the hand-written rule (15:52).** Added after the pooled results
  had been read. In the descriptive block of the frozen analysis the rule *follow the last sighting* stood at −0.23 %
  [−0.33, −0.12] against the rotation and the gain selector at −0.06 % [−0.19, +0.07]; two intervals against a common
  reference do not compare the two policies with each other. `scripts/exploratory_rule_vs_selector.py` (new file, not part of
  the frozen code) therefore computes the paired contrast from the stored rows of the seven confirmatory maps with the pooled
  bootstrap of the frozen analysis (2,000 replicates); run once, exit 0, written to
  `reports/results/exploratory_rule_vs_selector.json`. Gain selector relative to the rule (positive: the rule is better): Brier
  score +0.17 % [+0.03, +0.30], the rule better on 6 of 7 maps; log loss +0.19 % [+0.03, +0.35]; Brier score one second ahead
  +0.12 % [+0.0002, +0.2435]; log loss one second ahead +0.15 % [−0.01, +0.30]. Also stored: the rule against the scheduler
  port, −0.61 % [−0.78, −0.44]. The contrast carries no verdict; the report gives it as exploratory in the summary, in the
  selection section (with all four scores) and in the limitations.
* **Report text corrected after the pooled results had been read (15:55–16:07).** The first build of the report from the
  complete results was read against the stored numbers. Sentences that the results contradict: the paragraph on `C2d` said
  the recurrent state adds nothing measurable, although both intervals lie below zero (the direction is now read from the
  intervals: it adds 0.32 % and 0.57 %, inside the 1 % margin); the summary said neither port improved on the rotation,
  although both are worse; the summary drew from the positive control that the null result is no failure of the training,
  which the result of the hand-written rule does not allow in that form; the header counted 34 hypotheses instead of 31
  hypotheses and 3 manipulation checks. A labelling error found on the same pass: two rows of the table of reduced visual
  inputs were mislabelled (`vis_dino672_emb` is the read-out followed by the adapter's 128-d embedding, not the embedding
  alone; `vis_dino672_cls` is the class token of the frozen encoder without an adapter). Added: a paragraph on the
  hand-written rule with the exploratory contrast of the previous note; sentences that read the two tables of input variants
  (for the visual inputs with intervals turned from the stored direction, which is exact for a percentile interval) and the
  table of training seeds; in the limitations, the three-seed and confirmatory figures next to the one-seed figure that had
  motivated registering `C2d` as an equivalence, and the disclosure of these edits. Applied as two validated patches to
  `report_sections.py`, `report_summary.py`, `report_extras.py`, `report_dev.py` and `report_visual.py`. A scratch build
  after the first patch failed on a name clash the patch had introduced (a local variable named like a function); it was
  fixed before any report was written to `reports/`. No stored result, rule or verdict changed.
* **Final build of the report (16:08–16:12).** `scripts/build_report.py --png`, exit 0: `reports/REPORT.md`, `reports/report.html`,
  `reports/report_page.html`, 19 figures (38 PNG files, both themes), 32 tables. Three further edits of report scripts were
  made between the text corrections of the previous note and this build, each followed by a rebuild: the table of the plan's
  claim now also states the result of the hand-written rule (`report_summary.py`); the diagram of the decision step, which had
  no raster copy, is now rendered like the charts, so that every figure of the Markdown report has its image, as the answer
  to finding 32 of the third review says (`report_text.py`); and the disclosure of the edits made after the pooled results
  was completed (`report_summary.py`). Two figure files of an earlier build that no report references any more
  (`dev_retention_light.png`, `dev_retention_dark.png`: the development-map figure that the pooled figure replaces) were
  deleted from `reports/figures`. Checks on the built files: every figure caption of the Markdown report is preceded by an
  image line whose file exists in both themes; no local link and no path named in the text is missing on disk; no missing
  value is printed; the page has no horizontal overflow at a width of 456 px. The section *Findings* of `README.md` was then
  copied word for word from the report's summary, and the README's table of steps got a row for the exploratory contrast.
* **Last rebuild (16:15).** One more edit of a report script after the build of the previous note: a layout tag that only the
  host of `report_page.html` reads is no longer written into the standalone `report.html` (`report_doc.py`). Rebuilt with
  `scripts/build_report.py --png`, exit 0; `reports/REPORT.md` is byte-identical to the build before. The background helpers
  of the session (job queues, memory sampler) were stopped afterwards; no job was running.
* **Replication with two more training seeds on the confirmatory maps: specification, written before the first run (16:28).**
  The plan asks for three training seeds in the final comparison; the confirmatory maps have one (seed 0). To measure how
  much the registered results depend on the training run, every confirmatory map gets two further runs of the registered
  command (`cs2ab/protocol.py`, `CONFIRMATORY_COMMANDS`) with `--seeds 1` and `--seeds 2`, the seeds already used on the
  development map, and `--suffix _seedrep`: the rows go to the separate experiment `priv_full_seedrep/<map>`, and the
  registered rows in `priv_full/<map>` are neither read by these runs nor changed. A seed changes the initialisation and
  the batch order of every trained network (the observer, its six variants, the four learned selectors) and the random
  draws of the evidence-removal conditions; the prior, the classical trackers and the fixed policies have no seed (the
  first run on a map recomputes the prior and the tuned trackers, which also checks that they are reproduced). Frozen
  code, unchanged; two jobs at a time; seed 1 is run on all seven maps first, then seed 2.
  *Status.* Exploratory: the runs were decided after the registered results had been read, to probe them, and no
  registered verdict changes whatever they show. `scripts/confirm.py` is not run again.
  *Analysis, fixed now and run once when all fourteen runs have ended with exit code 0 and every run holds the same set
  of rows as the registered run of its map* (`scripts/exploratory_seed_replication.py`, written while the runs are in
  progress and tested on the development map only, where three seeds already exist):
  (1) each new seed alone: all 31 hypotheses and the 3 manipulation checks are evaluated with the functions of the frozen
  analysis (`evaluate` and `judge` of `scripts/confirm.py`: pooled hierarchical bootstrap over matches and rounds, 2,000
  replicates, and at least 6 of 7 maps agreeing), on the rows of that seed and the seedless rows. A registered verdict is
  called *replicated* if both new seeds, each analysed alone, give the same verdict. A hypothesis that one of them does
  not confirm is reported by name with its numbers, in the summary as well as in the section.
  (2) three seeds together (seed 0 from the registered rows): the same statistics on per-episode sums averaged over the
  three seeds; for the hypotheses that compare two pooled scores the interval additionally resamples the training seeds
  (`paired_difference` of the frozen analysis with one entry per seed, the draw shared by all maps); for the matched
  frame rates and the strata statistics the frozen functions take seed averages and the interval holds the trained
  models fixed. Reported next to it: the pooled estimate of every seed and the standard deviation of the three.
  (3) the two descriptive contrasts of the hand-written rule (against the rotation; the learned selector against the rule,
  on all four scores) and the continuation target, in the same two forms. "The rule beats the rotation" and "the rule is
  ahead of the learned selector" are called replicated if the interval of the registered form (trained models fixed)
  lies on the same side of zero in each new seed; otherwise the report says that the contrast depends on the training
  run, and its sentences about the rule are rewritten to say what was found.
  (4) not replicated: the positive control and the visual track (one seed each); the development map already has three.
  If the second new seed cannot be completed, the first is analysed alone in form (1), and the report says so.
* **Replication: what was prepared while the runs were under way (16:28–18:00), before any row of the new runs was analysed.**
  *Order of the runs.* The runs started at 16:28 in two lanes, one job each. The order differs from the specification note,
  which says seed 1 on all maps first: lane 1 runs `de_ancient`, `de_cache`, `de_mirage`, `de_overpass` with seed 1 and then
  `de_anubis`, `de_inferno`, `de_nuke` with seed 2; lane 2 runs `de_anubis`, `de_inferno`, `de_nuke` with seed 1 and then
  `de_ancient`, `de_cache`, `de_mirage`, `de_overpass` with seed 2. Lane 2 therefore starts its first seed-2 run while lane 1
  is still on its last seed-1 run. The analysis waits for all fourteen, so the order has no effect on it.
  *Code written blind.* The analysis script (`scripts/exploratory_seed_replication.py`) and a report module for its output
  (`scripts/report_replication.py`, with changes in `report_summary.py`, `report_sections.py` and `report_text.py`) were
  written in this time. The script was run by its self-test only: the development map, where three seeds already exist,
  output to a scratch file. The report module was laid out and proof-read on fabricated output files (the registered numbers
  plus noise, with outcomes constructed by hand: every statement repeated; some not; the hand-written rule ahead with every
  seed or not; the continuation target met or not). Those files and the reports built from them stayed in a scratch folder
  outside the project; none entered `reports/results` or `reports/`. Every sentence about the new runs is generated from the
  stored numbers, with a wording for each outcome, so that no sentence about them has to be composed after they are known.
  Without the output file of the analysis the report builds as before; a build made at 17:50 differs from the stored report
  of 16:15 in two lines: a clause of the development-map section (seed 0 is now called the seed of the registered run of
  every confirmatory map) and the list of source files changed since the freeze, which now names the two new scripts.
  *Independent review before the run (16:58–17:34).* Because the analysis is specified to run once, script and report module
  were given to an independent AI reviewer with read-only access, which was told not to open the new rows or the logs. It
  reported eleven findings, none of which would have stopped the run; ten were acted on by 18:00, the findings and the
  changes are in `reports/review/REPLICATION_REVIEW.md`. The changes that affect what is computed or when: the continuation
  target with all seeds now also gets the interval that resamples the training seeds (item 3 of the specification says "in
  the same two forms"; the first version of the script held the trained models fixed there); before the analysis starts, the
  script now also requires the validation scores of every seed, the registered episodes in every row and no row beyond the
  registered set, and it stops if any row was not written by the frozen code; it prints results only after the output file
  has been written and does not replace an existing output file. The eleventh finding, that the fallback for a single
  completed seed is not implemented as specified, was left open: it will be implemented before any analysis if a seed
  cannot be completed, and not otherwise.
  *Beyond the specification.* The output also holds two further contrasts (the gain selector against the rotation, which is
  the comparison of `C5-1`, and the rule against the scheduler port), every one-frame policy against the rotation with every
  seed, and the verdict that the registered rule would give the form with all seeds, for which the specification fixed the
  statistics and no verdict. The output file lists these under `not_in_the_specification` and the section marks them.
  *A lapse in keeping the runs unread.* At 16:57 a check of memory and disk also printed the last line of each lane's log,
  and with it the scores of one stored row per lane: the ablated observer `evframe` under the condition without observations
  (`s1__evframe__no_observation__k0e1`), on `de_ancient` and on `de_anubis`. The four numbers of each line were seen; they
  were compared with nothing, no code or text was changed because of them, and the logs were not opened again before the
  analysis.
* **Fifth review: the final text against the result files (17:55–18:27), and its corrections (19:20–19:30).** An
  independent AI reviewer with read-only access traced the report as built at 16:15 and the README against the stored
  result files: the summary, the confirmatory results, the table of the plan's gates and claim, the limitations and the
  README's findings. It was told not to open the rows of the further training runs, their logs or the ledger. It found no
  number, sign, interval, count or verdict that differs from its result file, and reported 18 ranked findings of wording
  and attribution. The two it ranked first: the first headline value and the first summary item presented the frames saved
  against a persistence tracker, a comparison between systems, as the saving of memory; and a summary sentence attributed
  to the evidence record a comparison that was made with the whole learned observer. All 18 were acted on in
  `scripts/report_summary.py`, `report_sections.py`, `report_text.py`, `report_replication.py` (the label "descriptive; no
  registered statement" in the sentences on the hand-written rule written from the further runs) and `report_charts.py`
  (two matched rates in the frontier figure), while the further training runs were still training, before their analysis
  was run and with none of their rows read; the findings and what was done for each are in
  `reports/review/FINAL_TEXT_REVIEW.md`. While the corrections were designed, the report's subtitle was found to be the
  plan's working headline, which the plan asks not to keep after a failed test when memory helps and selection does not;
  the subtitle is now chosen from the stored verdicts and reads "When persistent memory saves observations, and why
  adaptive camera choice adds little." No number, rule or verdict changed. The corrections were checked by a build without
  the output of the further training runs and by builds from two fabricated output files (the registered numbers plus
  noise), kept in a scratch folder outside the project together with the reports built from them, and by reading every
  changed sentence against the result files.
* **Replication: the fourteen runs (16:28–21:07).** All fourteen runs of the specification ended with exit code 0, in
  the two lanes and the order given in the previous note, each lane running its seven jobs back to back from 16:28; none
  was interrupted or repeated. Lane 1, seed 1: `de_ancient` (ended 17:11, 2,607 s), `de_cache` (17:52, 2,480 s),
  `de_mirage` (18:38, 2,749 s), `de_overpass` (19:21, 2,552 s); then seed 2: `de_anubis` (19:59, 2,284 s), `de_inferno`
  (20:33, 2,045 s), `de_nuke` (21:07, 2,030 s). Lane 2, seed 1: `de_anubis` (17:09, 2,487 s), `de_inferno` (17:50,
  2,472 s), `de_nuke` (18:29, 2,355 s); then seed 2: `de_ancient` (19:11, 2,497 s), `de_cache` (19:47, 2,145 s),
  `de_mirage` (20:25, 2,266 s), `de_overpass` (21:05, 2,395 s). Afterwards every experiment `priv_full_seedrep/<map>`
  held 227 stored rows, counted by file name: 110 for each new seed, as many as the registered run of the map holds for
  seed 0, and the 7 seedless rows; the seven experiments take under 1 GB beside the data. The runs were followed through
  the exit codes in the lanes' history files and the names of the stored rows only; no log and no score of these runs was
  opened before the analysis. No job was left running.
* **Replication: the analysis, run once (21:08–21:10).** `scripts/exploratory_seed_replication.py` in full mode on the CPU,
  started at 21:08:00, after all fourteen runs had ended with exit code 0; exit 0 at 21:10:24. Output
  `reports/results/exploratory_seed_replication.json` (aggregates only), printout in `logs/seedrep_analysis.out` beside the
  data. The checks it makes before computing anything passed: for both new seeds on all seven maps the 110 registered rows
  were present, with the registered episodes and the validation scores, and no row beyond the registered set; every row was
  written by the frozen code (`da134a736845498b`), between 16:37:12 and 21:07:09. The seedless rows that the first run on
  each map recomputed came out with the registered tuned parameters and episodes (largest difference of a test Brier score
  3.0e-11). Recomputed through the script's own path, seed 0 reproduces the registered results exactly: largest deviation of
  a point estimate or interval end 0, and every verdict, the continuation target and the two contrasts of the hand-written
  rule as registered. What it found: analysed alone by the registered rule, both new seeds gave the registered verdict for
  32 of the 34 statements (29 of 31 hypotheses, 3 of 3 manipulation checks). The two others are `C2d-1` and `C2d-2` (full
  memory against the evidence memory alone, equivalent within ±1 %): inconclusive with seed 1, where the pooled estimates
  lie inside the margin (−0.32 % [−0.59, −0.04] and −0.62 % [−0.90, −0.33]) but on two of the seven maps each the estimate
  does not (`de_ancient` and `de_inferno`; `de_ancient` and `de_overpass`), one map fewer than the rule requires; with seed 2
  both point estimates change sign (+0.31 % [+0.09, +0.54] and +0.04 % [−0.19, +0.27]). With the three seeds together every
  one of the 34 statements comes out as registered; the frames saved like for like (`C3-2`) are 1.47, 1.47 and 1.21
  frames/s with the three seeds and 1.37 [1.13, 1.66] together. The hand-written rule beats the rotation with every seed
  (−0.23 %, −0.24 %, −0.22 %); its lead over the gain selector is not repeated, because the interval of seed 2 includes zero
  (+0.17 % [+0.03, +0.30], +0.22 % [+0.08, +0.37], +0.09 % [−0.04, +0.23]), so by the reading fixed before the runs that
  lead depends on the training run. The continuation target is not met with any seed, nor with the three together. The
  report's sentences on these runs are written by the code completed before the analysis; no script that writes the report
  was changed after it. The analysis is not run again.
* **Final build after the replication (21:12–21:21).** `scripts/build_report.py --png`, exit 0, at 21:12 from the stored
  results, with no script that writes the report changed since 19:30: `reports/REPORT.md`, `reports/report.html`,
  `reports/report_page.html`, 20 figures (40 PNG files, both themes; new: `forest_seed_replication_priv_full`), 35 tables.
  New against the build of 16:15: the section *Two more training runs on every map*, the summary item on it, the sentences
  on the hand-written rule and on the positive control written from all training seeds, and the corrections of the fifth
  review. `reports/review/REPLICATION_REVIEW.md` got a closing section on the runs and the single analysis. `README.md` got
  a row for the replication in the table of steps, "the five reviews", a sentence each on the fourth and the fifth review,
  the disk taken by checkpoints and run registries (2 GB with the further runs, before 1 GB), and the section *Findings*
  copied again from the report's summary. A check written for this step and not kept in the project compared the built
  report, the README and the reviews with the stored replication and found them consistent; it also found the other result
  files, the freeze records and the registered rows unchanged since before the further runs (by hash, size and time). The
  replication section and the summary were looked at in a browser.

### Public release (2026-12-03)

* **Name.** The project is released as *CS2 Predicting Hidden Opponents with a Limited Budget of Teammate Frames*, in the
  repository `cs2-hidden-opponent-prediction`. The working name was *CS2 Active Belief*; the Python package keeps the name
  `cs2ab`, because renaming it would change the frozen code and its identity (`da134a736845498b`).
* **Text changed after the analysis of the further training runs had been read**, decided by the author for the release
  and disclosed in the report's limitations:
  * the title of the report (`scripts/report_sections.py`, `scripts/build_report.py`);
  * a qualifier on the direction of `C2d-1` and `C2d-2` in the memory section (`c2d_seed_qualifier` in
    `scripts/report_sections.py`). The registered paragraph says that the recurrent state adds a little to the evidence
    memory (both intervals below zero with seed 0). The further runs do not repeat that direction: with seed 2 the
    estimates are +0.31 % [+0.09, +0.54] and +0.04 % [−0.19, +0.27], and with the three seeds together −0.11 %
    [−0.48, +0.29] and −0.39 % [−0.74, +0.02]. The sentence is written from the stored replication; no number, rule or
    verdict changes, and no analysis was run again;
  * the wording that describes the five reviews, made uniform ("automated reviewer") in the report and in
    `reports/review/`;
  * references to the research plan's file name: the plan is a planning document that is not part of the public
    repository. The report states the plan's targets and gates where it uses them.
* **Files.** `reports/report_page.html` (a copy of the HTML report without the document wrapper, for an embedding host)
  is no longer written. In `reports/results/confirm_selftest_vis_dino672_full.json`, a self-test record and never a
  confirmatory result, the local scratch path of the addendum copy was replaced by a placeholder. In the literature
  table one sentence of the conventions was reworded. In this file, "the session record" became "the log of the edits".
  `scripts/report_png.py` now ignores a file that the headless browser still holds when its temporary profile is removed
  (the first rebuild stopped there).
* **Rebuild.** `scripts/build_report.py --png`, exit 0, at 18:37 from the stored results. Against the build of
  2026-12-02 21:12 the Markdown report differs in the title, the summary's reference to the plan, the `C2d` paragraph,
  the limitations (the list of changed source files and the disclosure above) and the description of the reviews; every
  table and figure value is unchanged.
* **Added for the release**: a short technical report (`paper/`), a project website (`site/`), a rewritten README,
  licence files and a manual GitHub Pages workflow. They summarise the report and add no result.
* **Release files and metadata.** `scripts/make_social_clip.py` made the square clip in `reports/demo/` with the stored
  visual-track models of the development map (one held-out round, a showcase pick by a fixed rule stated in its JSON
  file);
  `scripts/export_release_figures.py` copies the report's charts, without their title line, to `paper/figures/` and
  `site/assets/figures/`; `paper/build_pdf.py` prints the technical report to PDF. The website's clip, poster and link
  preview are made from that clip. The MIT copyright line now names James Liu instead of "The CS2 Active Belief
  authors", and `pyproject.toml` got the project's name in its description, the author, the project links and a
  `paper` extra (`pypdf`). None of this touches `cs2ab/`, from which the code identity is computed, so the identity of
  the frozen code (`da134a736845498b`) is unchanged. `LICENSES.md`, `CITATION.cff` and a credit note in each folder of
  media that show dataset frames were added; `DATA_NOTICE.md` lists those media.
* **Report rebuilt for its file list (19:23).** `scripts/build_report.py` (without `--png`, the figures are unchanged),
  exit 0, so that the report's list of source files that differ from the freeze record includes
  `scripts/export_release_figures.py` (20 files instead of 19). No other line of the report changed.
