# Second review: is the confirmatory list fair to both sides?

The first review (`ADVERSARIAL_REVIEW.md`) attacked the information contract and the evaluation code.
Before the protocol was frozen, a second independent automated reviewer (with
read-only access to the repository and the synthetic fixtures, no access to the authors' reasoning) was
given the draft list of confirmatory hypotheses and one question: which of these statements could come
out "confirmed" for a reason other than the one their text gives? It was asked to look for statements
that are true by construction, statements a broken system would also pass, baselines that are
handicapped, and statistics that can flip sign.

It ran five small CPU checks on the synthetic fixtures and changed nothing. Its report had two
blockers, seven findings to fix and one note. It also reported what it could not fault: directions and
bounds agreed between `cs2ab/protocol.py`, `scripts/confirm.py` and the hypothesis texts for every id,
and it found C2a-1, C2a-2, C6-1, C7-2 and C7-3 fair as written.

All of this happened **after** development-map results had been seen and **before** the freeze. No
confirmatory map had been scored. The changes below are therefore part of the frozen protocol, and they
are also choices made with knowledge of the development map; where a direction was set from a
development-map number, the number is given.

## Findings and what was done

| # | Finding | Severity | What was done |
|---|---------|----------|---------------|
| 1 | **The shuffled-order condition replaced the current frame too.** Each camera's frames were permuted over the whole round, so only 5.4 % of frames stayed at their own step and an observer *without memory* changed its output at 99.6 % of scored steps (reviewer's measurement on fixtures). "Shuffling hurts" was true of anything that reads its input and did not show that the observer uses *when* things were seen. | Blocker | The old statement became a manipulation check (M3) whose text says it shows nothing about memory. A new condition carries the claim (C7-5a, C7-5b): the frames of the first half of a round's scored steps change places among themselves, the second half is delivered as recorded, and only the second half is scored, against the intact run scored on the same steps. An observer without memory is unaffected by construction, and a test asserts it. |
| 2 | **Six statements counted one fact.** Given that all five feeds improve on the rotation by less than 5 %, no one-frame selector on the same observer can gain 5 %, so "the selector does not beat the rotation by 5 %" (three statements) and two more followed from C4-1. A selector that picks at random also passes "above −5 %". The protocol had no setting in which a selector *must* win. | Blocker | The learned-selection group was rewritten as statements that can fail in either direction: C5-1 is a two-sided equivalence (gain selector within ±1 % of the rotation), C5-2 and C5-3 say the gain selector beats each adapted prior-work selector, C5-4 says random coverage is worse than the rotation. A **positive control** (P1) was added to the frozen protocol: on a synthetic track over the real replays in which one feed at a time reports every living opponent, the gain selector must recover at least half of the gap between the rotation and all five feeds, on two maps, with the same training code and settings. If P1 fails, a null result in C5 says nothing about selection. |
| 3 | **The observer was trained for a mixture of schedules and judged as a ceiling.** It saw all five cameras at every step in 6.5 % of training episodes and one camera per step in 41 %; its checkpoint is chosen on a panel that is half rotation; it never saw a content-dependent schedule. This understates the all-five ceiling and the oracle and favours the rotation over every selector, by an unknown amount. | Should fix | Two specialists were added to every confirmatory run: copies of the trained observer fine-tuned and selected on one schedule (all five; one-frame rotation), kept only if they beat their starting weights on validation. C4-1b states the headroom claim between the two specialists. C4-1 and C5-1 now say "with the same observer" and "with the observer held fixed". Joint adaptation of observer and selector stays a development-map experiment. Specialists trained from scratch were tried first and were worse than the general observer in their own setting (they overfit within 500 steps), so they are reported on the development map only. |
| 4 | **The classical trackers were tuned less carefully than the learned side.** The persistence rule reads sightings only while the observer reads the whole token; its hit probability was fixed at 0.9; forgetting times stopped at 6 s; tuning used raw log loss while the verdict uses calibrated Brier; the filter gave a first sighting a probability of 0.63. | Should fix | Both trackers are tuned separately for every acquisition setting on the score they are judged by (validation Brier after recalibration, current occupancy plus forecast). The grid now covers forgetting times 0.75 to 24 s (3 to 96 steps) per head, hit probability 0.8 to 0.97, the weight of negative evidence 0.1 to 2.0 and the intensity of a sighting 0.1 to 3.5. For the probabilistic read-outs of the visual track the hit probability is searched from 0.05 to 0.97, the weight of negative evidence from 0.03 to 2.0 and a sighting threshold from 0.05 to 0.9, and the threshold is searched a second time at the chosen parameters (two quick runs on the validation split of the development map had put picks on the lower edge of narrower grids; with the final grid no pick lies on an edge). Every pick on the edge of its grid is stored with the row and printed in the report. The texts of C2c-1 and C3-1 say that the rule reads sightings only and that C3-1 compares two systems, not two memories. An input-matched run (observer fed detections only) is reported for the development map. |
| 5 | **Two differences in one comparison.** The main observer differs from the plain recurrent one by the evidence memory *and* by a hand-written persistence initialisation; the variant without that initialisation was not in the confirmatory run. | Should fix | `evgru_noinit` is trained on every confirmatory map. C2b-3 and C2b-4 test it against the plain recurrent observer, so the part of the gain that does not depend on the hand-written start has its own verdict. |
| 6 | **C1 compared against a camera that keeps being paid after its player died**, the defect class that had just been fixed for the learned selectors. | Should fix | The reference is now a single feed that moves to the next living teammate when its player dies. |
| 7 | **A ratio with a small denominator.** "The clairvoyant query recovers more than the whole gap" divided by the gap that C4-1 predicts is small; on a map where all five feeds score worse than the rotation the sign flips and a supporting map counts against. A second statement contradicted the first one's premise. | Should fix | C4-3 is a plain difference (clairvoyant one-frame query against all five feeds). The contradicting statement was deleted. |
| 8 | **Shares of a net difference.** Three statements divided a stratum's contribution by the difference over all strata, including cells without an opponent; offsetting strata can push such a share above 1. | Should fix | C6-1, C6-2, C7-6 and C7-7 are linear contrasts of stratum contributions (for example "damage on remembered opponents minus a quarter of the damage on all occupied cells is positive"), bootstrapped like every other difference. Shares are still printed, over occupied strata only, as description without a verdict. |
| 9 | **Two gaps in the dead-camera fix.** (a) Exploration during selector training was not masked: 41 of 945 purchases in the gain selector's training mixture went to cameras already known to be dead, while the Q-learning ports explored with the mask. (b) The penalty that implements the mask entered the range in which the adaptive-rate thresholds are searched; on fixtures all five target rates got the same threshold. | Should fix | (a) Exploration draws only among cameras not known to be dead. (b) Thresholds are searched in the range of predicted gains. Both have regression tests. |
| 10 | Notes. Equivalence within ±1 % rests on one training seed per map; early stopping from a persistence start may favour equivalence; two "hurts" statements were certain a priori; the evidence-removal conditions share the calibrator fitted on the intact run; the continuation target was reported as a point estimate. | Note | The two a-priori statements are manipulation checks (M1, M2) in a group that is not counted as a finding. Three training seeds are run on the development map and their spread is reported next to the ±1 % margin. The shared calibrator is kept on purpose (conditions then differ in delivered evidence only, and both arms of every retained-evidence comparison use it); raw scores are stored for every condition. The continuation target is reported with its interval. |

## The reviewer's measurements

* Whole-round shuffle: 5.4 % of frames stay at their own step; a memory-free observer's output changes at
  99.6 % of scored steps.
* Training mixture of the general observer: all five cameras at every step in 6.5 % of episodes, one camera
  per step in 41 %.
* Dead-camera mask at deployment: complete. Fifteen selector variants (budgets 1 and 2, thresholded,
  greedy and epsilon-greedy Q-policies, sequential) made no avoidable purchase of a dead camera.
* Exploration: 41 of 945 purchases in the gain selector's training mixture hit cameras known to be dead.
* Adaptive rates: on fixtures all five target rates received one threshold.

## What the changes showed on the development map

These numbers are from `de_dust2`, test split, before the freeze. They are the reason some directions
in the frozen list are what they are, and they are repeated in the experiment ledger. The development
map is re-evaluated under the frozen code; the report uses those values.

* **Selection.** With the dead-camera mask, masked exploration and a scorer that treats the five camera
  slots symmetrically, the gain selector scored 0.04151 against 0.04152 for the rotation
  (−0.01 %, interval −0.27 to +0.26 %). On validation the same selector had been 0.33 % better than the
  rotation; that difference did not carry over to the test matches. The first scorer design, a flat
  network over all slots, scored 0.04216 (+1.5 %) and is kept on every map as a descriptive row. The
  adapted MVSelect selector was 1.68 % worse than the rotation, the adapted camera scheduler 0.59 %
  worse, random coverage 0.52 % worse. This is why C5-1 is an equivalence and C5-2 to C5-4 have the
  directions they have.
* **Specialists.** Fine-tuning for all five feeds improved the all-five score by 0.44 % (interval −0.79 to
  −0.12 %); fine-tuning for the rotation changed the rotation score by −0.19 % (−0.48 to +0.10 %). The
  gap between the two specialists was 1.69 % (1.27 to 2.16 %), against 1.44 % with the general observer.
  The headroom for one-frame selection is therefore slightly larger than the general observer shows and
  still far below the 5 % target.
* **Attribution of the memory gain.** The main observer was 2.5 % (rotation) and 3.8 % (all five) better
  than the plain recurrent observer, and 0.5 % and 1.3 % better than its own variant without the
  hand-written start, so most of the gain did not come from the initialisation.
* **Positive control** (quick observer trained for 400 steps, validation split, before the freeze). In
  the first run through the pipeline the selectors were trained for one round: the gain selector of that
  time (flat scorer) scored 0.02264 against 0.01266 for the rotation, worse by 79 %; the adapted MVSelect
  selector was worse than the rotation as well, the adapted scheduler recovered 24 % of the gap to all
  five feeds, and the hand-written rule that follows the last sighting 71 %. A diagnostic on the same
  stored observer then trained both scorer designs for three rounds (scores before recalibration:
  rotation 0.01368, all five 0.00228). The flat scorer recovered 63.6 % of the gap, the slot-symmetric
  scorer 69.7 %, the hand-written rule 74.7 %. The learned selector finds most of a gain that exists by
  construction and remains below a simple heuristic there. The 50 % threshold of the frozen control was
  chosen after these runs had been seen. The control maps are trained with the full settings and scored
  on their test split only after the freeze. The diagnostic script and its outputs are in
  `reports/review/diagnostics/`; the first run is in the ledger (`ctrl_beacon_quick/de_dust2`).

## The hypothesis list before and after

Removed: the three "selector does not beat the rotation by 5 %" statements, the old C4-4, the ratio form
of C4-3, the share forms of C6-2, C7-6 and C7-7, and the whole-round shuffle as evidence about memory.
C7-1 and C7-4 moved to the manipulation checks.

Added: C2b-3, C2b-4 (memory gain without the hand-written start), C4-1b (headroom between
specialists), C5-1 to C5-4 in their new form, C7-5a and C7-5b (old frames in a shuffled order), M1 to M3,
and the positive control P1.

The frozen list has 31 statements in seven groups, three manipulation checks that are not counted, and the control.

## What the review did not resolve

* The ±1 % equivalence statements (C2d-1, C2d-2, C5-1) are tested with one training seed per confirmatory
  map. Seed-to-seed spread is measured on the development map only.
* The persistence rule reads sightings only and the filter sightings plus the camera player's pose; the
  learned observer reads the whole token (health and flash state of the camera player as well). C2c and
  C3-1 are comparisons between systems. The comparison in which the learned observer is given the
  sightings alone exists for the development map only.
* The observer is never trained on a content-dependent schedule in the confirmatory runs. C5 statements
  are about selection with the observer held fixed.
* On the control task the learned selector is below a hand-written rule. A stronger selector might find
  gains on the real task that this one does not; the selection-headroom group bounds how large they can be.

## Tests added with these changes

`tests/test_statistics.py`: contrasts compare contributions without dividing by a difference; a quarter
of the damage is a linear statement; every hypothesis kind has verdict cases; the protocol is well formed
(kinds, strata, ids, no reference to a handicapped baseline); every hypothesis and the control can be
computed from the stages, observers and selectors that their frozen commands run.

`tests/test_contract.py`: exploration never buys a camera known to be dead.

`tests/test_removal.py`: shuffling old frames leaves every later frame in place; shuffled old evidence
cannot change an observer without memory; every condition is scored on the same cells as its reference.

`tests/test_adversarial.py`, section "second review": the classical trackers are tuned on the score they
are judged by; the filter's sighting strength changes what a sighting adds and nothing else; adaptive
thresholds are searched in the range of predicted gains; the control of the selection machinery is
reported per map; a fine-tuned observer is never worse on validation than its starting weights.
