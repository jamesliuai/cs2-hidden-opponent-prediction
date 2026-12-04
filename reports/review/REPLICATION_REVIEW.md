# Fourth review: the analysis of the further training runs, before it ran

The first review (`ADVERSARIAL_REVIEW.md`) attacked the information contract and the evaluation code, the
second (`FAIRNESS_REVIEW.md`) the list of confirmatory hypotheses, the third (`REPORT_REVIEW.md`) the text
of the report. This fourth one concerns an analysis that had not been run yet.

After the registered results had been read, every confirmatory map was trained two more times with other
seeds (an exploratory replication; section *Two more training runs on every map* of the report). How those
runs would be analysed and read was written to the ledger before the first of them started
(`reports/ledger_notes.md`, the note "Replication with two more training seeds on the confirmatory maps:
specification, written before the first run"), and the analysis was to run once, when all fourteen runs
were stored. An analysis that runs once cannot be debugged on its results. The script
(`scripts/exploratory_seed_replication.py`) and the code that turns its output into report text
(`scripts/report_replication.py`) were therefore given to an independent automated reviewer while the runs
were still training.

**The reviewer.** A separate automated reviewer with read-only access to the project. It was given the two files, the
specification in the ledger, the frozen analysis code the script calls (`cs2ab/evaluation/analysis.py`,
`scripts/confirm.py`, `cs2ab/protocol.py`) and two examples of the output's shape: the script's self-test on
the development map and a fabricated seven-map file. It was told not to open the rows of the new runs or
their logs, not to run the script except as its self-test on the development map, to use no GPU, and to
change nothing in the project. It was asked four things: whether the script implements the specification
exactly; whether each statistic is what its label in the output says; whether a path that the self-test
cannot reach could crash or go silently wrong in the one run; and whether any sentence of the report code
could assert something the stored numbers do not support.

**When.** 2 December 2026, 16:58 to 17:34. The runs had started at 16:28; two of the fourteen had finished
when the review ended. Every change below was made within the half hour that followed, while twelve runs
were still to finish, and no row of the new runs had been analysed.

**Result.** Eleven findings, none of which would have stopped the run on its main path. In the reviewer's
words: "The statistics follow the ledger note with one deviation (item 1). Most findings are in what the
report says; item 2 is the one most likely to matter." Ten were acted on before the analysis ran. The
eleventh (item 3) concerns the case that only one of the two new seeds can be completed; it was left open
on purpose and is described below.

## Findings and what was done

The findings are in the reviewer's order and condensed.

| # | Finding | What was done |
|---|---------|---------------|
| 1 | **The continuation target with all seeds together deviates from the specification and is never reported.** The specification asks for the target "in both forms". The script computed the form with all seeds through the frozen function, whose pooled intervals hold the trained models fixed, where the specification's second form resamples the training seeds for comparisons of two pooled scores. The per-map intervals inside that block do resample seeds, so the block's name was wrong for them. The report printed the per-seed form only. | The script now adds, for both comparisons of the target, the pooled interval with matches, rounds and training seeds resampled; the choice of the strongest adapted learned selector per map (by validation score averaged over the seeds) is kept. The block is renamed and carries a note on which interval is which. The report gives the target with every seed alone and with all seeds together. |
| 2 | **The summary's sentence on the positive control ignores whether the rule's lead over the learned selector repeats.** It was chosen by one test (does the hand-written rule beat the rotation with every seed?) and then said that the training "did not find the small part that a hand-written rule found". With the rule ahead of the rotation in every seed but not ahead of the learned selector in every seed, the sentence would have been printed unqualified next to a paragraph saying that the lead depends on the training run. The reviewer called this the likeliest mixed outcome. | The sentence is now written from three stored contrasts per seed (rule against rotation, learned selector against rotation, learned selector against rule), with a wording for each combination, including the one the reviewer described. |
| 3 | **The fallback for a single new seed does not follow the specification.** The specification says that if the second new seed cannot be completed, the first is analysed alone in the first form and the report says so. Script and report would still have produced the form with all seeds, a title that says "two more", and a dozen ungrammatical singulars. | Not changed. The fallback applies only if a seed cannot be completed, and making it right means removing a form from the output and rewriting the section for that case. It was decided to do that work, before any analysis, only if the case arose. |
| 4 | **The validation scores are outside the completeness check.** A missing validation file would silently drop a map from the continuation target, or drop the paragraph. | The script now refuses to start unless the validation scores of every seed exist on every map. The report states the number of maps wherever a block of the target does not cover all of them. |
| 5 | **Three ways the one run could be lost.** (a) A line that prints progress would raise an error on a matched frame rate whose interval has an open end, after earlier result lines had been printed and before any file existed. (b) All result lines were printed before the output file was written, so any late error would have shown results without storing them. (c) Rows were compared by name, not by the episodes they cover. | (a) Guarded. (b) The script now prints statement identifiers only while it computes, writes the file, and prints results afterwards; it also refuses to replace an existing output file unless told to. (c) The episodes of every new row are compared with those of the registered row before the analysis starts. |
| 6 | **The check that the registered results are reproduced is weaker than its name.** Statements without a comparison counted as reproduced, a value missing on one side was skipped, the number of agreeing maps was not compared. | The check now requires the verdict and the number of agreeing maps to be equal, counts a value missing on one side as a failure, and extends to the continuation target and the two contrasts of the hand-written rule. The report says what was compared. |
| 7 | **Extra rows are tolerated.** "The same set of rows" was enforced for missing rows only. | The script now stops if a new run holds a row that the registered run does not. |
| 8 | **A contradiction in the report.** One sentence said "runs with the frozen code" unconditionally, another could say that not all rows were written by it. | The first sentence now depends on the same check. The script also refuses to start if any row was not written by the frozen code. |
| 9 | **Sentences that go wrong when a block of the output is missing** (empty brackets, counts that silently drop a statement). Not reachable with complete rows. | The report code treats an output file in which any statement lacks a block as absent and prints no section from it. |
| 10 | **Small items.** A matched frame rate that is an upper bound was printed without "≤"; "reproduced exactly" was said from the pooled score alone; "(seed 1 and 2)"; the figure's axis label did not fit the four statements about strata; a deviation was printed without a unit. | Each corrected: the mark is stored and printed, "exactly" needs the per-episode sums to be equal as well, the plural, a remark in the figure's caption on the four strata statements, and the unit. |
| 11 | **Additions beyond the specification** in a section whose introduction says the analysis was written down beforehand: two further contrasts, the table of every one-frame policy, and a verdict by the registered rule for the form with all seeds. "Not wrong; mark them as not pre-specified, or drop them." | Kept and marked. The output file lists them under `not_in_the_specification`; the section says so in the table's caption, in the title of the detail table and in the sentence on the verdicts of the form with all seeds. |

## What the reviewer verified

* **Each new seed alone** makes the same calls as the registered analysis: the frozen `evaluate` with
  2,000 replicates and the frozen `judge` with seven maps of which at least six must agree.
* **Seed 0 through the script's own path reproduces the registered file** with a deviation of exactly
  zero: all 34 point estimates, interval ends, verdicts and counts of agreeing maps, the continuation
  target and the four contrasts.
* **The interval that resamples seeds** equals an independent implementation to 1e-16 on a synthetic
  registry of seven maps and three seeds, including statements with a reference that has no seed: matches
  of all maps resampled together, rounds within a match, one draw of seeds per replicate shared by all
  maps, the two sides paired by seed.
* **Matched frame rates and strata statistics** use seed means with the trained models fixed, and are
  flagged as such in the output.
* **The label "trained models fixed"** is right at the pooled level: the interval equals a bootstrap on
  seed-mean sums.
* **The sentence that the hand-written policies choose the same frames with every seed** is supported by
  the code: the random policy has its own fixed seed, and the rule reads its cue from the purchased frame,
  not from a trained network.
* **The report code** read fabricated files correctly for every outcome the reviewer constructed: all
  statements repeated; statements inconclusive, refuted, or a matched rate not reached; the rule repeated
  and its lead not, and the reverse; the rule reversed; registered results not reproduced.

## What the review does not cover

The reviewer saw no row of the new runs, so it could not check the analysis on them; that is what the
checks inside the script are for, and the report prints their outcome. It did not review the frozen code,
which the earlier reviews cover. The changes made in response to the review were not reviewed again by a
second party. They were tested by the script's self-test on the development map and by building the report
from fabricated files for the outcomes named above; those files were kept outside `reports/results/` and
deleted afterwards.

## Afterwards: the runs and the single analysis

All fourteen runs ended with exit code 0, the last at 21:07, so the case of item 3 did not arise and its
fallback was never implemented. For each new seed every map then held the 110 registered rows, all written
by the frozen code. The analysis ran once, in full mode, from 21:08:00 to 21:10:24 on 2 December 2026, and
the checks it makes before computing anything passed. Seed 0 recomputed through the script's own path gave
the registered results with a largest deviation of exactly zero and every verdict reproduced; the seedless
rows that the new runs recomputed came out with the registered tuned parameters and episodes (test Brier
scores equal to within 3.0e-11). Both new seeds gave the registered verdict for 32 of the 34 statements; the
two others, `C2d-1` and `C2d-2`, were inconclusive with seed 1. The hand-written rule's advantage over the
rotation was repeated with every seed and its lead over the learned selector was not: the mixed outcome of
item 2. The report's section and `reports/results/exploratory_seed_replication.json` give the numbers. The
report's sentences on these results were written by the code reviewed here, with the changes listed above
and one label added after the fifth review (`FINAL_TEXT_REVIEW.md`), before the analysis; no script that
writes the report was changed after the analysis.
