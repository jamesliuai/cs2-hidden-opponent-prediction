# Fifth review: the final text against the result files

The first review (`ADVERSARIAL_REVIEW.md`) attacked the information contract and the evaluation code, the
second (`FAIRNESS_REVIEW.md`) the list of confirmatory hypotheses, the third (`REPORT_REVIEW.md`) a draft of
the report, and the fourth (`REPLICATION_REVIEW.md`) the analysis of the further training runs before it ran.
This fifth one traced the final text of the confirmatory results against the stored result files.

The third review had traced a draft written when the main confirmatory file covered one of the seven maps.
The pooled results of all seven maps arrived afterwards, and several paragraphs of the summary, the results,
the table of the plan's gates and claim and the limitations were written after that. Nobody independent had
traced that text.

**The reviewer.** A separate automated reviewer with read-only access to the project. It was given the report as built
at 16:15 (`reports/REPORT.md`) and the README, the result files in `reports/results/`, the freeze records
(`configs/protocol_freeze.json`, `configs/visual_addendum.json`), the hypothesis definitions and the verdict
rule in `cs2ab/protocol.py`, `reports/PROTOCOL.md`, `reports/ledger_notes.md` and the research plan
(a planning document that is not part of the public repository). It was asked to trace five parts: the summary, the section on the
confirmatory results, the table of the plan's gates and claim, the limitations, and the README's findings,
which are meant to copy the summary. It was asked five questions, in this order: (A) any number, sign,
interval end, count or verdict that differs from its result file; (B) wording that claims more than its number
supports, including anything presented as confirmed that is descriptive or exploratory; (C) internal
contradictions; (D) post-hoc or exploratory material that is not labelled where it is used; (E) statements an
outside reader could not follow or would misread. It was told not to open the rows of the further training
runs or their logs (everything under `E:\cs2_active_belief\`) and not to open `reports/ledger.jsonl` or
`reports/LEDGER.md`, which list raw scores of those runs; not to run any project script, to use no GPU, and to
change nothing in the project. The further training runs, which had no results yet, were out of scope.

**When.** 2 December 2026, about 17:55 to 18:27. Four of the fourteen further training runs had finished when
the review ended. The corrections were designed in the following hour and applied to the code that writes the
report between 19:20 and 19:30, while the runs were still training, before their analysis was run and with no
row of them read.

**Result.** In the reviewer's words: "no number, sign, interval, count or verdict in the five sections differs
from its result file. Every defect below is of kind B to E." It reported 18 ranked findings of wording and
attribution. All 18 led to changes in the text; for two of them (17 and 18) a part of the suggestion was not
taken, as the table says. One further correction, of the subtitle, was found while the corrections were
designed. None of the corrections changes a number, a rule or a verdict.

## Findings and what was done

The findings are in the reviewer's order and condensed. Every corrected sentence is generated from the stored
numbers and verdicts, with a wording for each outcome, so that the text stays right if a result file changes.

| # | Finding | What was done |
|---|---------|---------------|
| 1 | **The first headline value and the first summary item presented a comparison between systems as the saving of memory.** The headline value was 0.72 frames/s, 28 times fewer frames, to match a persistence tracker fed all five feeds; the body itself called that "a statement about the system and not about memory alone". At the rates around that match the observer is far worse than the tracker on opponents in view or just seen and makes up for it on opponents never seen. The like-for-like statement (`C3-2`) holds on 6 of 7 maps, and on video its counterpart (`V19`) stayed inconclusive. | The first headline value is now `C3-2`: 1.47 frames/s [1.17, 1.84] to match the same network without memory fed all five feeds, 14 times fewer, 6 of 7 maps, with the tracker comparison after it as "a different system". The summary item leads with the like-for-like match, names the tracker as a different system that reads less of each frame, states where the errors differ at the tested rates on either side of each match, and gives the verdict of `V19`. The paragraph on frames saved gives the same profiles with numbers and names `de_inferno` (6.09 frames/s, above the registered bound of 4). The frontier figure marks both matched rates. |
| 2 | **A comparison of the whole learned observer with two classical trackers was attributed to the explicit record.** The summary item "The kind of memory matters" said that the record lowered the Brier score by 4.25 to 6.57 % against trackers "that read the same sightings". `C2c-1` to `C2c-4` compare the whole observer, which reads more of each frame, and its whole advantage over the persistence rule lies on opponents never seen or long unseen. | The trackers have their own item, "The learned observer beats two classical trackers, as a system", which says that the trackers read less of each frame and that this is a comparison between systems, and gives the split by strata with all five feeds: better on opponents unseen for more than 2 s or never seen; the rule is better on opponents in view, on opponents seen within 2 s and on empty regions. The body gives the same split and points to the development map, where the learned observer given the sightings alone scored 2.6 to 3.5 % better than the trackers. |
| 3 | **"Most of the skill is context, not sightings" was not supported.** `C6-1` compares two summed contributions; per opponent the gain is far larger in view; with every sighting withheld the observer keeps about 62 % of its improvement over the prior (48 % with all five feeds), so "not sightings" says too much; the mechanism (the teammates' positions as context) was examined on the development map only. | The item is now "Much of the skill does not depend on sightings". It gives what remains with every sighting withheld (62 % and 48 %, descriptive), the summed statement of `C6-1` with the share of occupied region-steps that hold opponents never seen (72 %), the per-opponent scores (0.83 to 0.37 in view, 0.69 to 0.64 never seen), and the mechanism as one reading examined on the development map only. The same change was made in the body and in the table of the claim. |
| 4 | **Claim table and the gate of the visual track: statuses rested on label tokens alone, and the plan was quoted incompletely.** "Reduces the acquired visual information" and "explained by retained evidence" were marked confirmed from label-token hypotheses while their counterparts on video (`V19`, `V29`, `V30`) stayed inconclusive; the plan's sentence on perception for day 14 was paraphrased ("fails" became "falls behind", and "Describe that work as the new focus instead of claiming memory gains" was left out); "rather than static map priors" was marked confirmed with no registered statement behind it; the summary gave the number of inconclusive video statements without naming them. | The statuses now read "confirmed with label tokens", followed by the verdicts on video; the video statements on retained evidence are listed with estimate, Student-t interval and verdict. The plan's sentence is quoted in full, with how the report answers it: the visual system does not fail (it beats the prior, `V2`) but falls behind the label tokens, so the memory results are stated for label tokens and perception is named as what limits the system on video. "Rather than static map priors" is marked descriptive, with the rotation against the prior (−6.90 % [−7.43, −6.39]) and the share kept with sightings withheld. The summary and the gate name every statement that stayed inconclusive on video. |
| 5 | **"The start is not what the comparison above measures."** The hand-written start of the record accounts for about a third of `C2b-1` and two fifths of `C2b-2` (main observer against the same architecture trained from a random start: −0.87 % and −1.71 %, descriptive). | The paragraph now says that the start is part of the differences above and gives the two descriptive contrasts with their share of the advantage over the recurrent state alone (31 % and 38 %). |
| 6 | **The recurrent-only observer is a weak reference** (the reviewer was unsure whether to count this as a defect). With all five feeds it scores worse than the network without memory on all seven maps, gains nothing from five times the frames, and hardly reacts to opponents in view; 0.88 points of the 3.11 % of `C2a-2` fall on opponents in view at that step. | The body states this with the numbers and adds that the recurrent-only observer was tuned before the freeze, so the differences measure what the record adds to this recurrent state under this training. The summary's item on the kind of memory and the second headline value call it a weak reference as trained and give `C2a-2` against the network without memory. The 0.88 points in view follow `C2a-2` in the body. |
| 7 | **"74 % of the damage" had a net sum with a negative part as its denominator.** Withholding sightings slightly helps on opponents never seen, so a reader infers that 26 % falls elsewhere. | The three parts are given in units of the intact score (+1.96 %, +2.05 % and −1.24 % with all five feeds; +1.10 %, +1.31 % and −0.64 % on the rotation trace), with the remark that withholding sightings slightly helps on opponents never seen. 74 % is called the share of the net damage, a sum that includes that negative part, and the share of the damage on opponents in view or seen earlier is added (51 % and 54 %). |
| 8 | **The gates: *Met* was defined by the verdicts, "four gates" is not the plan's word, the plan's condition on oracle and learned selector had no status, and `C1` had no row in any table.** | The caption says that *Met* refers to the plan's criterion and that selection is not met because the continuation target was not met. The text says that the report groups the plan's conditions for day 14 into four gates. The second gate's status adds that the gain is not predicted from the permitted history (r = 0.00, development map). `C1` has its row, with its registered text, under the paragraph on the gate. |
| 9 | **The plan's target was misnamed** ("5 % better than the strongest baseline"), and "out of reach before any selector was trained" dropped "with this observer". | The summary now says that, with the observer held fixed, the registered form of the plan's target (a Brier score 5 % below that of the strongest adapted learned selector and of the rotation) was not to be expected of any selector that chooses before it sees. The paragraph on headroom and the third headline value say the same. |
| 10 | **Unregistered contrasts were used without a label:** the two ports and the hand-written rule against the rotation in the summary, and a table of policies that mixes registered and descriptive rows. The rule's advantage over the rotation is not established under log loss one second ahead. | "(descriptive; no registered statement)" was added for the ports and the rule in the summary, also in the sentences written from the further training runs. The table of policies has a column that names the registered statement or says "descriptive". The selection section states that under log loss one second ahead the rule's advantage over the rotation is not established (−0.07 % [−0.20, +0.06]). |
| 11 | **"Reading all five feeds instead of one is worth 1.63 %"** stood next to a gate in which all five feeds beat a single feed by 4.42 %. | "Instead of one frame per step in rotation". |
| 12 | **The retention curves were said to have been added after the freeze**, while the ledger notes and the freeze record place them before it, and "explains" was stronger than a descriptive curve allows. | "Added after the hypothesis list was final and before the freeze, and computed on these maps after their protocol runs; it illustrates the memory results above". |
| 13 | **"The list of 34 hypotheses"** against 31 hypotheses and 3 manipulation checks everywhere else. | "The list of 31 hypotheses and 3 manipulation checks", counted from the freeze record. |
| 14 | **"The recurrent state does add something to the evidence memory"** holds for the pooled Brier interval only: under log loss the interval of `C2d-1` includes zero, and 2 of 7 maps point the other way. | A sentence written from the stored secondary scores and the per-map estimates says so for `C2d-1`, and that `C2d-2` lies below zero under every score and on every map. |
| 15 | **An expectation was stated as a bound:** "which no selector that chooses before it sees can do", and "the measured headroom bounds how large they can be". The headroom holds with one fixed observer. | "Is not expected to do" and "the measured headroom limits what can be expected with this observer". |
| 16 | **Small obstacles.** The rows of one decomposition did not name their setting; absolute differences in log loss stood next to relative percentages; the check with wider tuning grids was attributed to "the frozen tuning code", although its script was added after the freeze, and the one pick it changed lies on the edge of the wider grid again. | The rows now read "Main observer vs persistence rule (all five feeds)"; "(absolute)" was added; the check is "a script added after the freeze that calls the frozen tuning routine", and the changed pick (`de_cache`, rotation at one frame per step, the persistence rule's probability of a fresh sighting from 0.97 to 0.995) is named, "again on the edge of the wider range". |
| 17 | **Summary omissions.** On the control task the hand-written rule recovered more of the gap than the trained selector on both maps (and the scheduler port as much on `de_dust2`), and one control map is the development map; seven hypotheses state the absence of a benefit or a limit; only the first branch of the continuation target, at one frame per step, was registered. | The summary's item on the control gives the rule's share (76 % against 69 and 70 %) and the scheduler port's on `de_dust2` (71 %), and says that `de_dust2` is the development map. The opening paragraph names the six hypotheses whose registered kind is an equivalence or a limit (`C2d-1`, `C2d-2` and `C5-1`; `C4-1`, `C4-1b` and `C4-2`). `C4-3`, which the reviewer also listed, states a gain, of a query that reads the label, and is not among them. The opening paragraph adds that the continuation target, which is not one of the hypotheses, was not met, and the selection item says that it was registered for its first branch at one frame per step. |
| 18 | **The README's findings copy the summary**, so findings 1, 2, 3, 9, 10 and 17 apply there too; the README does not introduce "the plan" and points to limitations it does not contain; the table of headline values is missing there. | The README's findings were copied again from the corrected summary. The summary now introduces "the research plan (a planning document that is not part of the public repository)" and says "the limitations of the report". The table of headline values stays in the report only. |
| – | **The subtitle** (not a finding of the reviewer; found while the corrections were designed). The report's subtitle was the plan's working headline, "Learning where to look to maintain a changing world state". For the case in which memory helps and selection does not, the plan names a revised contribution and asks that the original headline not be kept after a failed test. | The subtitle is now chosen from the stored verdicts: with memory confirmed (`C2b-1`, `C2b-2`, `C3-2`) and the continuation target not met it reads "When persistent memory saves observations, and why adaptive camera choice adds little." The section on the question says why, and the table of the gates quotes the plan's sentence. |

## What the reviewer verified

* **Summary:** about 45 numbers (the opening counts, the four headline values and all eight items, including
  the one on video).
* **Confirmatory results:** about 1,400 to 1,500 numbers: the count of verdicts; the integrity paragraph; the
  33 rows of hypotheses against `cs2ab/protocol.py` (text, pooled estimate, interval, rule, maps agreeing,
  verdict, development value); the per-map table; the tables of the figures; the table of tuned tracker
  parameters (9 of 21 settings on a grid edge, 1 of 21 changed by the wider grid); the table of policies; the
  positive control (shares recomputed); the continuation target; the tables of strata and of the
  decomposition (the sums reproduce −6.90 %, −1.63 % and −4.25 %, and the arithmetic of `C6`); the removal
  table; the retention table; the secondary scores (27 of 27 under three scores); the table of pooled scores;
  and every number in the prose.
* **Gates and claim:** about 30 numbers, among them r = 0.00 from the gain audit of the development map; the
  plan's wording on pages 3, 7, 8 and 10.
* **Limitations:** about 25 numbers and facts.
* **Re-derived:** the criterion for *narrowly* on all 34 statements (none is narrow; the smallest margin is
  `C7-5b`, at 0.37 interval widths); the coverage simulation; the sentence on the margin of `V5`; the freeze
  record, by the SHA-256 of all 72 hashed sources (everything under `cs2ab/`, `scripts/run_track.py` and
  `scripts/confirm.py` unchanged); the list of files changed after the freeze, against their file times.

## What the review does not cover

* Nothing under `E:\cs2_active_belief\` was opened, nor `reports/ledger.jsonl` or `reports/LEDGER.md`, as
  instructed. So the reviewer could not check that the stored result files reflect the registry rows, that
  every confirmatory map has one registered run with seed 0, or the timeline in the ledger notes.
* **Provenance of one exploratory script.** `reports/results/exploratory_rule_vs_selector.json` was written at
  15:52:43; `scripts/exploratory_rule_vs_selector.py` has creation and modification time 15:52:55, 12 seconds
  after its only run. Its present text matches the structure of the output, but what was changed in those
  12 seconds cannot be told from the files.
* The report scripts were edited after the reviewed build, first for the further training runs and then for
  these corrections, and the list of files changed after the freeze grew accordingly. That list in the
  limitations is computed from the source hashes when the report is built. The corrections were not reviewed
  again by a second party. They were checked by building the report without the output of the further
  training runs and from two fabricated output files (the registered numbers plus noise), and by reading every
  changed sentence against the result files; the fabricated files and the reports built from them were kept
  outside `reports/results/` and `reports/` and deleted afterwards.
* Figures, `reports/report.html` and `reports/results/test_suite.json` were not inspected. The plan was read
  as text extracted from the PDF, so the table on its page 10 was read in text order.
* The visual track and the development-map section were read only for contradictions with the five reviewed
  parts.
* "Reliable" in the plan's claim has no criterion in the plan or in the report. The scores matched in the
  frame-saving statements are 4.3 % and 5.5 % below the prior's (0.04041 and 0.03993 against 0.04224);
  whether that counts as reliable state estimation cannot be settled from the files. The claim is quoted as
  the plan wrote it.
