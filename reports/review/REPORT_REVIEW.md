# Third review: the draft report against its numbers

The first review (`ADVERSARIAL_REVIEW.md`) attacked the information contract and the evaluation code, the
second (`FAIRNESS_REVIEW.md`) the list of confirmatory hypotheses. Both happened before the freeze. This
third one happened after it and is about the text: does the report say what its result files say, and
no more?

A draft of the report was given to a third independent automated reviewer (with
read-only access to the draft, the result files under `reports/results/`, the two protocol documents, the
ledger notes, the earlier reviews and the research plan; no access to the run registry and none to the
authors' reasoning). It was asked, in this order, for numbers that differ from their result file, wording
that claims more than its number supports, internal contradictions, post-hoc material that is not
disclosed as such, and text an outside reader could not follow. It was told to edit nothing and it edited
nothing.

**When.** 2 December 2026, 13:14 to 13:44. The draft was built from what existed then: the visual track
complete (its confirmatory analysis had run once, at 12:48), the development map complete with one
training seed, and the main confirmatory file covering one of seven maps. The reviewer was told to ignore
three known gaps (the pending main analysis, the cost section, figures not embedded in the Markdown
draft). The review and every change below were finished before the main confirmatory analysis was run.

**Result.** No number, sign, interval or count in any table differed from its result file. The reviewer
reports having traced roughly 2,600 numbers, among them the summary (about 25), the recordings section
(about 70), all 33 rows of the then partial main table (132 numbers), the visual track (pilot and adapter
tables, both contrast tables, three retention tables, and the 35 rows of its confirmatory table, whose
statement texts, rules and verdicts it found identical to `configs/visual_addendum.json`), and the tables
and figures of the development section. It found 33 places where the wording, a count or a disclosure
was wrong or incomplete. In its words the problems were "in wording, counting and disclosure, mostly in
the visual track's headline and gate".

All 33 were acted on. The changes are confined to the scripts that print the report
(`scripts/report_sections.py`, `report_summary.py`, `report_text.py`, `report_dev.py`,
`report_extras.py`, `report_visual.py`). No result file, no frozen file, no rule and no verdict was
changed, and none of these scripts computes a statistic that decides a hypothesis.

## Findings and what was done

The findings are in the reviewer's order, most severe first, and condensed. The quotations in the first
column are from the draft.

| # | Finding | What was done |
|---|---------|---------------|
| 1 | **Summary title "From pixels, more than half of the value survives" is unqualified.** `V5` is 0.582 [0.501, 0.666] against a bound of one half: the lower end clears the bound by 0.13 points, less than the reviewer's estimate of the Monte Carlo error of a percentile from 2,000 resamples. The statistic has no per-match interval. The bound was chosen after the development map had shown 0.72. With all five feeds the share is 0.469 [0.396, 0.532]. "Value" is the improvement over the prior, not the effect of memory. | Title is now "From pixels, about half of the improvement survives." The item, the gate and the reading of the visual table give the estimate with its interval and say three things next to it: the interval clears one half narrowly, the verdict rests on the bootstrap interval alone, and the bound was set after the development value of 72 % was known. The share with all five feeds is printed beside it. The bootstrap seed is fixed in the frozen code, so the stored interval is reproducible, but the reviewer's point stands: another seed could move the lower end across the bound. |
| 2 | "A verdict there needs two intervals to agree" is wrong for `V5`, `V18` and `V19`, which have no per-match form and are decided by the bootstrap interval alone. | The sentence now says "where the statistic has one" and names the three. Their verdict cells read "(bootstrap interval only)". |
| 3 | **Gate "Visual against visible tokens: MET"** follows mechanically from `V2`, `V3`, `V5`. `V3` confirmed means video is *worse* than tokens, so a cost was counted as support; `V4` and the all-five share were missing; "the one map with frames" should be "one confirmatory map". The plan's own text for this case names perception as the bottleneck. | The gate has no single status any more. It reads "beats the prior MET · evidence kept: about half, narrowly", and its note gives `V2`, `V5` with the caveats of finding 1, the all-five share, what perception costs (`V3`, `V4`) and the plan's sentence on this case. The caption explains two-part statuses. |
| 4 | "Of the 35 statements registered for video, 28 were confirmed" counts the three manipulation checks, which the main protocol does not count as findings, and several statements are not independent. | Counted separately everywhere: 32 hypotheses (26 confirmed, none refuted, 6 inconclusive) and 3 manipulation checks (2 confirmed, 1 inconclusive). The reading of the table says which statements depend on each other: `V20` and `V21` apply two rules to one statistic, `V10` to `V13` repeat `V2` (finding 7), and `V18` is met trivially. |
| 5 | **Undisclosed:** the frozen analysis of the main protocol was run on `de_mirage` alone at 10:59 and its statistics were read; the draft said every claim "was tested once". | New item in the limitations, "One confirmatory map was read before the others": what was run, when, what was read on that map and what was not read on the other six. The summary now says that the verdicts come from one analysis of the complete set and that the first finished map had been read on its own before that. |
| 6 | The three paragraphs that interpret the visual table, and the summary title, were written with the confirmatory result in view; the mechanism they propose is untested; "on video" generalises from one frozen encoder at one frame size on one map. | The paragraphs open by saying that they were written after the result was known and that the registered content is the table's rows. The mechanism is introduced as "one reading, which no run on video isolates". "With this encoder and at this frame size" was added. New limitations item: "The text was written and corrected with results in view." |
| 7 | "The learned observer beats both classical trackers … (`V10` to `V13`)" is misleading: on video neither tracker beats the prior, so the four statements restate `V2`. | Said in the reading, with the trackers' scores beside the prior's. |
| 8 | The sentence under the video retention figures was carried over from the label-token section and singles out the recurrent observer; on video the main observer's forecast hardly moves at a sighting either (0.179 in view against 0.224 never seen; 0.807 with label tokens). | Rewritten for video: the in-view figure next to the label-token figure, the figure with sightings withheld, the never-seen figure, and the plain statement that an opponent in view gets less than one never seen. Both figures were retitled from "how long a sighting stays in the belief" to "what a purchased sighting does to the belief". The sentence under the `de_mirage` figure says that it is descriptive and was added after the addendum was frozen. |
| 9 | "*More feeds do not help*" is overstated: true within ±1 % for the observer trained on a mixture of schedules (`V21`), but a copy fine-tuned for all five feeds gains 0.60 % (`V22`). The rotation specialist named in `V22` was not kept on this map. | Now "*More feeds add little*", with both statements and a note that the rotation specialist did not beat its starting weights, so the main observer stands in for it. |
| 10 | "Perception costs 3.33 %" may over-attribute: with no frame at all the video observer is already 0.60 % worse than the label-token observer on `de_mirage` (not on the development map). (Reviewer: unsure.) | The no-frame difference between the two trained observers is printed next to `V3` and `V4` for both maps. |
| 11 | Four sentences asserted things this build did not contain ("seed sensitivity is measured on the development map", runs with a reduced input "exist"). One training seed per confirmatory map departs from the plan's three and was not stated as a departure. | The sentences are now conditional on the result files present in the build. The limitations quote the plan's three seeds and say where this study has them. |
| 12 | Report builder: a map was counted once it had any stored row (one stray row made "2 held-out maps · 11 matches"); the prior was pooled over more maps than the other rows; the continuation target printed a final status from one map of seven. | The builder counts a map only when it enters a hypothesis, and prints the continuation target and the status that depends on it as pending while the result file is incomplete. The pooling itself is done by the frozen analysis script and was not touched; instead the single final run of that script was made only after a check that each of the seven maps holds its complete set of rows (117) written by the frozen code. |
| 13 | The limitations pointed to a passage on the exploratory re-tuning that did not exist, and said the integrity check lists every changed file while two checks listed different sets. | The sentence on the re-tuning is printed only together with its result. The list of files that differ from the freeze record is computed when the report is built and printed in the limitations; the integrity sentence of each analysis says that its own count was taken when that analysis ran. |
| 14 | "The first selectors looked worse than the rotation by more than they are" is false for two of six rows, and the retrained versions do not isolate the mask. | "Four of the six selectors moved towards the rotation and two moved away from it", naming the two with their numbers, and "every row is also a new training run". |
| 15 | "Resolution matters more than the number of tokens kept" is contradicted by the only two clean contrasts in the pilot table. | Reversed and derived from the table: keeping all patch tokens matters more than the size of the input at the sizes tested. |
| 16 | Gate "Clairvoyant query against round robin" did not give the comparison the gate names, and the plan's next conditional (oracle improves, learned selector does not: inspect) had no answer. | The row leads with the clairvoyant query against the rotation, marked as a descriptive contrast, then gives `C4-3` and `C4-1`, then the inspection the plan asks for (predicted against realised gains on validation matches, r = 0.00). Status: "in hindsight MET · causal headroom below the plan's 5 %". |
| 17 | The continuation target was paraphrased without its second branch and without saying that only one frame per step is tested on confirmatory maps; "no selector … could have met it" is contradicted by the clairvoyant query. | The plan's sentence is quoted in full. The callout says which branch and budget the protocol registered and where the rest was examined. "No selector that chooses before it sees could be expected to meet the target", with the clairvoyant query named as the exception that reads the labels. |
| 18 | "A learned selector that loses to a blind rotation on a task this plain has a defect" over-attributes: that first control run trained selectors for one round on code from before the dead-camera mask. | Added: the run was short and predates the mask, "so it shows that something was wrong and not how much". The diagnostic shares that follow are marked as point estimates without an interval. |
| 19 | "On both sides the bomb sites are among the places where the frames help most" is false in one of four cases. | Replaced by a sentence computed from the result file (which places are among the three with the largest reduction on both sides). |
| 20 | A table caption described a separately trained label-token observer as "the main observer when the evidence token of a frame is replaced". | Caption: "observers of the main design, each trained and tested with another input in place of the full visual token". |
| 21 | "9 learned selectors" while one figure shows a tenth. | "10 learned selectors of three families (9 at one frame per step, one more at two frames per step only)". |
| 22 | "The rule that every deployable policy now follows": three rule-based references pay for dead cameras by design. | "Every learned and adapted selector". |
| 23 | "14 to 24 % of their purchases" covers three of the six selectors in the table. | Computed over all six: "10 to 25 %". |
| 24 | "Performed as well as the main observer": it was slightly better (+0.36 % [+0.03, +0.72]). | Wording follows the interval; the number is printed. |
| 25 | An interval end of +0.004 % was printed as 0.00 under a rule "interval above 0". | An interval end that is not zero is never printed as zero; the interval gets more decimals. |
| 26 | "`V7`: the interval does not exclude the registered bound": its rule has no bound other than zero. | The reason given for an inconclusive verdict depends on the kind of rule ("includes zero", "reaches beyond the registered margin", "includes the registered bound"). |
| 27 | "In 85 to 98 % with 5 matches": noun missing. | "Of simulated trials". |
| 28 | "At every tested rate": five rates were tested and one lies outside the range where a comparison exists. | "At each of its four rates inside the range of the rotation's rates (1 further point lies outside it)". |
| 29 | Average precision in the perception pilot is computed on a sample with 15 % positives against about 2 % in play. | Said in the caption, with both rates. |
| 30 | Encoder time is not monotone in the number of tokens. (Reviewer: unsure.) | Not measured again. The caption says that two timings of the same encoder input differ by a factor of 2.6 and that the column gives an order of magnitude only. Cost is measured properly in the cost profile. |
| 31 | "Cells" had two meanings (grid squares and region × step). | Region × step is a "region-step" throughout; the map figure counts "squares drawn". The word remains in two registered statements, which are printed unchanged, and their table says what it means there. |
| 32 | Four figures had a caption but no image line. | A property of the Markdown draft, which was built without rendering. The released build renders every figure, and each has its image. |
| 33 | "Seven came out identical, the selector's row changed": no magnitude. | "Moved from +0.87 % to +0.10 % [−0.21, +0.45]". |

## What the review changed beyond wording

Three changes go further than a corrected sentence, and a reader should know that they were made after
the freeze, with the visual results known and before the pooled results of the main protocol existed.

* **Verdicts are marked "narrowly".** The protocol promised that "a conclusion that rests on one interval
  that barely clears its bound is said to do so" and gave no number. The report now marks a confirmed or
  refuted hypothesis as decided narrowly when the interval end that decides it lies closer to the bound
  than a tenth of the interval's width, taken over the bootstrap interval and, where the rule uses one,
  the Student-t interval. The threshold is a choice made after the freeze. It changes no verdict; it
  changes which verdicts carry a warning.
* **The visual headline was weakened**, from "more than half of the value survives" to "about half of
  the improvement survives". `V5` remains confirmed by the rule that was registered for it.
* **Two gates lost their single status** (findings 3 and 16) in favour of two-part statuses that name
  what was met and what was not.

## What the reviewer could not check

Its own list: anything held only in the run registry (code identities of stored rows, the exploratory
re-tuning, purchase shares), image files, the three known gaps, the descriptions of the two ported
papers and the dataset licence (no network access), two timing claims that match the ledger only, and
whether the bootstrap seed is fixed (it is: `seed=0` in `cs2ab/evaluation/analysis.py`, 2,000
resamples). No per-match interval exists for the retained shares, which is why `V5` rests on the
bootstrap interval alone.

The parts of the report that did not exist at the time of the review (the pooled results of the main
protocol on seven maps, the positive control, the cost profile, the three training seeds and the input
variants on the development map) were not seen by any reviewer. They are printed by the same scripts
from the files of the frozen analysis.
