# Adversarial review and what was done about it

The research plan asks for a separate reviewer to try to break the leakage tests before results are
reported. An independent automated reviewer (given the repository and the
derived data, no access to the authors' reasoning, and one instruction: break the guarantees or show
that the evaluation protocol is unsound) worked on the code as it stood after the first development
runs on `de_dust2` and before any result was written up. It delivered `tests/test_adversarial.py`:
27 tests, of which 12 were strict expected failures (properties the code did not have) and 15 were
attacks that did not succeed.

Its overall verdict on leakage: **no path was found by which unselected views, future frames, labels
or test data reach a deployable policy, the observer, calibration or training.** Its most serious
finding was not a leak in the code but a flaw in the study design, and it changed the design.

Every finding below was fixed before the protocol was frozen. The 12 expected-failure markers were
removed together with the fixes, so the reviewer's tests now pass and guard them (3 were restated
because the fix chosen differs from the one the original test assumed; the restated tests say so in
their docstrings). Test suite after the fixes: `pytest tests` gives 124 passed, 7 skipped (6 skips
are maps without extracted video frames, 1 is a ledger check that needs the freeze record).

## Findings

| # | Finding | Severity | What was done |
|---|---------|----------|---------------|
| 1 | **The test split of `de_dust2` was used as a development set.** 58 smoke evaluations had scored it, diagnostics had been run on it before design changes, and two selectors (`sight_new`, `sight_any`) were added after seeing its results. | Critical (design) | The study was restructured. `de_dust2` is now the **development map** and every number from it is reported as a development result. The claims are tested once, on **seven maps no model had touched**, under a protocol frozen beforehand (`cs2ab/protocol.py`, `configs/protocol_freeze.json` with the time and the hash of every source file). `run_track.py --quick` now scores validation, never test. |
| 2 | The sparse-rate stage raised an exception for the adapted Q-selectors (defined for one decision per step), which would have aborted the remaining stages of a run; the job runner ignored exit codes. | High (silent loss of results) | Policies declare `supports_sparse`; the stage skips those that are not defined at thinned rates and logs `sparse_skipped`. The guard that refuses to run them untrained at other rates stays. Exit codes of every queue line are recorded and checked; aborted runs are listed in `reports/ledger_notes.md`. |
| 3 | Acquisition cost was charged over every recorded step, including the 6–8 % of steps after the round's last scored step. | Medium (cost axis biased by a few percent) | Cost is reported over scored steps; the recorded totals are kept in separate fields. All development evaluations were recomputed (`--reeval`). |
| 4 | The comparison that defines success excluded the rotation baseline and picked the "strongest" learned baseline by its test score. | High (analysis) | The rotation is the primary reference in every selector comparison. The strongest adapted learned selector is chosen per map from raw **validation** scores (new stage `validation`). The plan's continuation target has to hold against both. |
| 5 | Intervals were conditional on the trained models, and with five test matches a percentile bootstrap cannot be trusted to cover at its nominal rate. | High (inference) | (a) With several seeds, seeds are resampled as an outer bootstrap level and per-seed sign agreement is reported. (b) A per-match Student interval is reported next to every bootstrap interval as a sensitivity check. (c) The confirmatory analysis pools 37 test matches of seven maps and adds an exact sign test over maps, which does not rely on the bootstrap at all. (d) The reviewer's coverage simulation was extended (`reports/results/interval_coverage_simulation.json`): the nominal 95 % interval covers a true zero 85–98 % of the time with 5 matches and 92–99 % with 37, depending on how much of the variance sits between matches. Development-map intervals are therefore labelled as indicative only. |
| 6 | Unequal effort between arms: the classical trackers were tuned for one acquisition setting and compared in three; early stopping differed between runs; the 2-second-window observer had a smaller training budget. | Medium | The persistence rule and the transition filter are tuned on validation separately for each acquisition setting they are compared in. One early-stopping rule (`--patience 1500`, best validation checkpoint) is used for every run made after the review; the seed-0 development observer was trained earlier for the full 6,000 steps with the same checkpoint rule and its best checkpoint is at step 2,000, which the patience rule would also have returned. The window observer is not part of the confirmatory protocol; see the note below the table. |
| 7 | The "matched" control of the evidence-removal experiment was drawn from frames that a sighting can never come from (death-camera frames, frames after the round), several times more often than chance. | High (the control was not matched) | Sightings and both controls are drawn from the same population: delivered frames of living players at scored steps. |
| 8 | Removal rows stored calibrated scores in the slot for raw scores. | Low | Raw and calibrated sums are stored separately. |
| 9 | The label source of the sighting forecaster was not covered by the deploy / training-only gates of the replay environment. | Medium (no leak found, but nothing prevented one) | Both label sources raise `PermissionError` in deploy mode. |
| 10 | The matched-cost statistic uses a running minimum over cost, so a "fold fewer frames" number can hide a target that is never reached. | Low (reporting) | The statistic is unchanged and documented; tables report the matched rate with its interval, whether the target was never reached or already met at the lowest rate, and the share of bootstrap replicates in which either happened. |
| 11 | The random baseline's schedule for an episode depended on which other episodes shared its batch. | Low | Random draws are a counter-based hash of (seed, episode, step). |
| 12 | Rows of a batch were sorted by episode length, so a row's position ranked a future quantity. No shipped policy read it. | Low (hygiene) | Rows are shuffled inside each length bucket with a fixed seed. |
| 13 | An unused option of the privileged-token builder filtered detections by a run length computed from frames that were never purchased. The reviewer also noted that the privileged token carries the camera player's health, flash and alive state, which a video frame without HUD does not show. | Low / disclosure | The option was removed. The report states what the privileged token contains; the `priv_det` track (detections only) and the visual track do not carry those fields. |
| 14 | The multi-map analysis script imported a name from the wrong module and listed the wrong maps. | Medium (would have failed at report time) | Replaced by `scripts/confirm.py`, which takes its maps and hypotheses from the frozen protocol. Every analysis script is imported by a test. |
| 15 | Provenance gaps: registry rows did not identify the code that produced them, contract relaxations of diagnostic policies were not stored with the row, a docstring misdescribed the joint stage, ledger appends were not serialised. | Low | Every row and ledger line carries a code identity (digest of the package sources) and a timestamp; relaxations are stored in the row; the ledger append is locked. |

**Note on finding 6, the window observer.** The 2-second-window observer re-encodes eight steps of five
cameras at every step and is several times more expensive to train than the recurrent observers. It
was trained with a third of the optimisation steps at half the batch size. It is reported on the
development map only, with its validation curve, as an ablation that did not get an equal budget; no
claim rests on it and it is not part of the confirmatory protocol.

## Guarantees the reviewer attacked without success

Each is a passing test in `tests/test_adversarial.py`.

* Frames bought after the last scored step cannot change any score.
* Outputs do not depend on the availability of cameras that were not queried: there is no free
  all-camera availability vector.
* Outputs do not depend on when the round ends (the end of a round is invisible to the policy).
* Sparse, gated and sequential policies are scored on the same cells as every other policy.
* Label generation and hindsight peeks stay gated inside the rollout loop (training episodes only,
  or an explicit diagnostic mode that is recorded with the result).
* Calibration reads validation labels and never test labels.
* Selector and observer training ignore everything in the test split: weights are bit-identical when
  the test split is replaced by noise.
* The sighting forecaster trains without the test split and deploys without labels.
* The prior and the transition filter are fitted on training rows only.
* The privileged token of a frame reads only that frame.
* Private visibility labels follow the per-episode relabelling of camera slots.
* The hierarchical bootstrap resamples whole matches, then whole rounds; the two sides of a round
  always stay together.
* No two matches share a round signature across splits (a duplicated demo would put one match into
  two splits).

## What the review did not cover, and what was done about it

* **The visual track was not executed by the reviewer** (its feature cache did not exist yet). The
  adapter's cross-fitting was checked by reading only. The contract tests run on any token store,
  and the visual store is built from per-frame features, so a frame's token cannot depend on another
  frame; the cross-fitting of the perception adapter is described in the report together with its
  held-out accuracy.
* **The run registry was not opened by the reviewer.** `scripts/confirm.py` checks that every stored
  row on a confirmatory map was written after the freeze by the frozen code and prints the result.
* **Player overlap between splits was not checked, and cannot be.** The release has no persistent
  player identifiers (`player_id` is the index of the point of view within a match), so the splits
  are by whole match and the same players or teams may appear in training and test matches. Results
  speak for unseen matches of the same population, not for unseen players.

## Changes of design that follow from the review

1. Development map versus confirmatory maps, with a frozen list of hypotheses and one decision rule
   (`reports/PROTOCOL.md`).
2. The rotation over cameras is the reference for every claim about selection.
3. Reference policies and "strongest baselines" are chosen on validation.
4. Every interval is accompanied by a statistic that does not depend on the bootstrap (per-match
   Student interval on one map, sign test over maps in the pooled analysis).
