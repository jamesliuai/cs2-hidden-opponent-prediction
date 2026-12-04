# CS2 Predicting Hidden Opponents with a Limited Budget of Teammate Frames

When persistent memory saves observations, and why adaptive camera choice adds little.

31 hypotheses and 3 manipulation checks fixed in advance · 7 held-out maps · 37 matches · Protocol frozen 2026-12-02 · Two further training runs per map, added afterwards

## Summary

The method of the research plan (a planning document that is not part of the repository) was developed on one map. Its code, its hypotheses and the rule that decides each of them were then frozen, and the claims below were tested on 7 other maps (37 held-out matches), one registered training run per map, with privileged label tokens standing in for perception. The verdicts come from one analysis of the complete set; the results of the first finished map had been read on their own before that, as the limitations of the report describe. All 31 hypotheses came out as stated; none was refuted and none stayed inconclusive. Six of them state an equivalence or a limit, not a gain (`C2d-1`, `C2d-2` and `C5-1` an equivalence to within ±1 %; `C4-1`, `C4-1b` and `C4-2` a gain smaller than 5 %). The plan's continuation target, which is not one of the hypotheses, was not met, so the parts of the plan's gates and claim that rest on selection are not met.

| Result | Value | Detail |
|:---|---:|:---|
| enough for the observer with memory to match the same network without memory fed all five feeds | 1.47 frames/s | 14× fewer than the 20 frames/s it replaces · interval [1.17, 1.84] · 6/7 maps · to match a persistence tracker, a different system: 0.72 frames/s [0.54, 0.97] |
| Brier score with the evidence memory, against a recurrent state alone, both fed all five feeds | −4.4 % | 95 % interval [−4.8, −3.9] · 7/7 maps · a weak reference: the recurrent state alone scores worse than the same network without memory (0.04045 against 0.03993); the evidence memory against that network: −3.1 % [−3.5, −2.7] |
| all that complete information gains over taking turns at one frame per step | −1.6 % | registered target for a learned selector: −5 % against the rotation and the strongest adapted learned selector · interval [−1.9, −1.4] |
| learned gain selector against taking turns (negative: better) | −0.06 % | registered as an equivalence within ±1 % · interval [−0.19, +0.07] |

* **Memory saves frames.** With label tokens, the observer with memory matched the same network without memory fed all five feeds (20 frames per second) at 1.47 frames/s [1.17, 1.84], 14 times fewer frames (6 of 7 maps agree). It matched a persistence tracker fed all five feeds, a different system that reads less of each frame, at 0.72 frames/s [0.54, 0.97]. Equal scores hide different errors (at the tested rates on either side of each match): against the memoryless network it is worse on opponents in view, but better on opponents seen within the last 2 s or seen 2 to 8 s ago; against the tracker it is worse on opponents in view, seen within the last 2 s or seen 2 to 8 s ago, but better on opponents seen over 8 s ago or never seen in the round. On video the corresponding statement (`V19`) stayed inconclusive.
* **The kind of memory matters.** An explicit record of what was seen, where and how long ago lowered the Brier score by 2.76 to 4.36 % against a recurrent state alone (1.91 to 2.69 % when the record is learned from a random start). The recurrent state alone is a weak reference as trained: with all five feeds it scores worse than the same network without memory (on 7 of 7 maps), which the main observer in turn beats by 3.11 % [2.70, 3.53] (`C2a-2`).
* **The learned observer beats two classical trackers, as a system.** The learned observer as a whole scored 4.25 to 6.57 % better than two tuned classical trackers, which read less of each frame (a comparison between systems). With all five feeds its whole advantage over the persistence rule lies on opponents unseen for more than 2 s or never seen, in units of the rule's score: −5.24 % [−5.89, −4.56] on opponents never seen, −1.83 % [−2.04, −1.62] on opponents seen over 8 s ago and −0.60 % [−0.70, −0.49] on opponents seen 2 to 8 s ago. On opponents in view and on opponents seen within the last 2 s the rule is the better one (+0.14 % [+0.11, +0.18] and +0.65 % [+0.58, +0.74]), and on empty regions too (+2.62 % [+2.01, +3.18]).
* **Which camera is read hardly matters.** Reading all five feeds lowered the Brier score of taking turns by 1.63 % [1.41, 1.85], and lowered it by 1.94 % [1.71, 2.16] when each side had an observer fine-tuned for it. A selector that chooses before it sees cannot be expected to gain more than complete information does. So, with the observer held fixed, the registered form of the plan's target (a Brier score 5 % below that of the strongest adapted learned selector and of the rotation) was not to be expected of any such selector.
* **Learned selection matched taking turns and did not beat it.** The gain selector matched taking turns to within 1 % (−0.06 % [−0.19, +0.07]) and was better than the ports of two published selection methods by 0.44 to 1.84 %. Both ports were worse than taking turns (descriptive; no registered statement): +1.81 % [+1.57, +2.06] (MVSelect) and +0.38 % [+0.22, +0.55] (scheduler). A random choice of camera was worse than taking turns. One deployable policy did beat taking turns: a hand-written rule called *follow the last sighting*, by 0.23 % [0.12, 0.33] (descriptive; no registered statement), and did so again when every map was trained twice more with other seeds (by 0.24 % and 0.22 %). In an exploratory comparison it was ahead of the learned selector in the registered analysis, by 0.17 % [0.03, 0.30]; the further seeds do not repeat that lead throughout (+0.22 % [+0.08, +0.37] and +0.09 % [−0.04, +0.23], positive: the rule is better; all three seeds together +0.16 % [+0.03, +0.29]). The plan's continuation target, registered for its first branch at one frame per step, was not met.
* **The selector training finds a gain where one exists.** On a control task built on the same replays, in which one feed at a time reports every living opponent, the same training recovered 69 to 70 % of the gap between taking turns and reading all five feeds. The hand-written rule that follows the last sighting recovered more on both control maps (76 % against 69 and 70 %, point estimates), and so did the scheduler port on `de_dust2` (71 %); `de_dust2` is the development map. The training can therefore find a gain that is large. On the real task, where little is to be gained, a hand-written rule gained a little over taking turns with every training seed and the learned selector with none; compared directly, the two are not told apart with every seed.
* **Much of the skill does not depend on sightings.** With every purchased frame that showed an opponent withheld, the observer keeps 62 % of its improvement over the prior at one frame per step and 48 % with all five feeds (point estimates, descriptive); with no frame at all it reaches 7 % and 6 % of those improvements. Summed over the map, the observer fed one frame per step by taking turns improves on the prior more on opponents nobody has seen in the round, who make up 72 % of the region-steps that hold an opponent, than on opponents in view or seen within the last two seconds (`C6-1`); per opponent the gain is far larger in view (Brier score 0.83 to 0.37) than never seen (0.69 to 0.64). One reading, examined on the development map only, is that the teammates' own positions serve as context. The additional frames of complete information help mostly for opponents in view now or within the last two seconds (`C6-2`).
* **What was seen is retained and used.** Withholding the purchased frames that showed an opponent cost 4.76 % [4.29, 5.30] more than withholding the same number of time-matched frames without a sighting; more than a quarter of that damage fell on opponents that were out of view at that moment but had been seen earlier; and delivering old frames in a shuffled order made later predictions worse (+0.51 % [+0.28, +0.74] with all five feeds).
* **From pixels, about half of the improvement survives.** On the one confirmatory map with frames, an observer that reads the purchased frames through a frozen encoder lowered the Brier score of the prior by 4.30 % [3.26, 5.35] at one frame per step (`V2`) and kept 58.2 % [50.1, 66.6] of the improvement that label tokens of the same frames give (`V5`: its interval clears one half narrowly; the statistic has no per-match interval, so the verdict rests on the bootstrap interval alone; the bound of one half was set after the development map had shown 72 %); with all five feeds it kept 46.9 % [39.6, 53.2]. It scores 3.33 % [2.61, 4.08] worse than the same design fed label tokens at one frame per step and 5.36 % [4.48, 6.32] worse with all five feeds (`V3`, `V4`): with this encoder and frame size, perception is what limits the system. Of the 32 hypotheses registered for video, 26 were confirmed, none refuted and 6 stayed inconclusive; of the 3 manipulation checks, 2 were confirmed, none refuted and 1 stayed inconclusive (one confirmatory map, 5 held-out matches, no correction for the number of statements). Inconclusive on video: `V7` (memory vs no memory, all five feeds), `V8` (full memory vs recurrent state only, one frame per step), `V19` (frames per second to match the memoryless observer fed all five feeds), `V28` (random coverage vs rotation), `V29` (sightings withheld vs matched frames withheld, all five feeds), `V30` (sightings withheld vs matched frames withheld, one frame per step); among the manipulation checks, `VM1` (sightings withheld vs intact, all five feeds).
* **Two more training runs per map: 32 of 34 verdicts repeat.** The registered analysis rests on one training run per map. Afterwards every held-out map was trained twice more with other random seeds, an exploratory addition whose analysis was written down before those runs started. Analysed alone by the registered rule, both new seeds gave the registered verdict for 32 of the 34 statements. The others: `C2d-1` (full memory vs evidence memory only, one frame per step) was inconclusive with seed 1 (−0.32 % [−0.59, −0.04], 5 of 7 maps); `C2d-2` (full memory vs evidence memory only, all five feeds) was inconclusive with seed 1 (−0.62 % [−0.90, −0.33], 5 of 7 maps). Between the three seeds, the pooled estimates of the 32 statements that are relative differences vary with a standard deviation of 0.06 percentage points in the median; the seed matters most for `M2` (0.91) and `C2d-2` (0.37).

## The question

Five teammates see a Counter-Strike 2 round through five first-person cameras. A system that wants to keep track of the five opponents can run a vision model on all five feeds at every moment, or it can look at fewer frames and remember what they showed. The research plan behind this work asked for the second kind of system: a compact model that chooses which one or two of the five feeds to process at each step, keeps what it saw in memory, and reports the probability that each part of the map holds an opponent, now and one second ahead.

The plan named the claim such a system would have to earn: that it reduces the visual information needed for reliable state estimation under a strictly causal replay protocol, that its gains survive selection baselines built on history, and that they are explained by retained evidence and not by static map priors or by information leaking from views that were not selected. It named a possible continuation target for the learned camera selector, measured against the strongest adapted learned selector at one and at two frames per step: a Brier score at least 5 % lower without a worse log loss, or the same score with materially fewer frames. And it required the headline to change if the gates were not met.

The claim has two parts, and this report keeps them apart because they came out differently: what **memory** is worth (how few frames are enough when the observer remembers) and what **selection** is worth (whether choosing the camera well beats taking turns).

For the case in which memory helps and selection does not, the plan names a revised contribution, "a measured account of when persistent memory saves observations and why adaptive camera choice adds little", and asks that the original headline not be kept after a failed test. This report therefore does not carry the plan's working headline (*Learning where to look to maintain a changing world state*); its subtitle states the revised contribution.

## Task, data and the information contract

### Recordings

The data are the public CounterStrike dataset release (`ArnieRamesh/CounterStrike-Dataset`, pinned to one revision): 318 matches, 6,508 rounds and ten synchronized first-person recordings per round (1,209 hours of video) on 8 maps, with tick-level labels of every player's position and of which opponents are in each player's view. The release assigns whole matches to training, validation and test (233 / 43 / 42); no match is in two splits.

A recorded round does not change with what the observer chooses to look at. Two policies can therefore be compared on exactly the same evolving world, frame for frame, which a live game does not allow. The price is that the observer is passive: it selects among views that teammates produce for their own reasons and cannot turn a camera.

### One decision step

An **episode** is one round seen by one team. Time advances on a grid of four decision steps per second. At each step:

1. the policy names the camera slots it wants: one, two or all five (4, 8 or 20 frames per second);
2. the environment returns the current frame of those slots and nothing else, and charges every request, including a request to a camera whose player has died;
3. the observer writes the new frames into its memory and outputs, for each of 64 map regions, the probability that at least one living opponent stands in it now, and the same for one second ahead;
4. an evaluator that the models cannot reach scores the output against the recorded positions.

![One decision step and the wall around it](figures/decision_step_light.png)

**Figure 1. One decision step and the wall around it.** The policy chooses before it sees any current frame. Only the frames it paid for cross from the recorded round to the models; positions, visibility labels and the unselected frames stay on the private side and are read by the evaluator alone.

### What a policy may use

| Allowed | Never |
|:---|:---|
| Frames it bought at earlier steps, with their timestamps | Anything from a camera it did not pay for at this step, including whether that camera has a frame |
| Which slots it asked before, and how stale each slot is | Positions, visibility flags or any other label |
| Elapsed time, the map and the side | Anything from a later step |
| The answer *no frame* from a camera it paid for | A free look at the start of a round |

*Camera slots are a random permutation of the five teammates, redrawn for every episode, so a slot number carries no identity.*

### What is scored

Each map is divided into 64 regions fitted on player positions of the training matches only: clusters that respect the game's own named places, so that a region does not straddle a wall. A region's label at a step is 1 if at least one living opponent stands in it. The scores are the Brier score and the log loss over all regions and all live steps, for the current step and, as a separate task, for one second ahead. Every policy is scored on the same regions at the same steps (*region-steps* below). Probabilities are recalibrated with two parameters per output on validation rounds, never on test rounds, and uncertainty is computed over matches and rounds, not frames.

![The 64 regions of the development map, and where opponents usually are](figures/region_map_de_dust2_light.png)

**Figure 2. The 64 regions of the development map, and where opponents usually are.** `de_dust2` from above. Each region is shaded by the share of live steps at which at least one living opponent stands in it, separately for the two sides (from 0.2 % to 16.9 %). Training matches only: 30 matches, 1,254 episodes. The drawn area is every square of 50 game units in which players stood at least 6 times, each given to the region that most of those positions belong to; the gaps separate regions, and the names are the game's own place names. Resolved by elapsed time, this picture is the side-and-time prior, the reference predictor that uses no frame.

<details><summary>Table view</summary>

| Region | Squares drawn | Counter-Terrorists present | Terrorists present |
|:---|---:|---:|---:|
| A Ramp, part 1 of 2 | 47 | 11.9 % | 3.5 % |
| A Ramp, part 2 of 2 | 53 | 2.2 % | 1.1 % |
| B Doors, part 1 of 2 | 56 | 13.4 % | 1.1 % |
| B Doors, part 2 of 2 | 46 | 6.8 % | 1.2 % |
| Bombsite A, part 1 of 2 | 82 | 7.2 % | 6.2 % |
| Bombsite A, part 2 of 2 | 35 | 3.8 % | 2.0 % |
| Bombsite B, part 1 of 7 | 69 | 7.5 % | 2.0 % |
| Bombsite B, part 2 of 7 | 42 | 7.8 % | 1.4 % |
| Bombsite B, part 3 of 7 | 48 | 13.9 % | 3.8 % |
| Bombsite B, part 4 of 7 | 79 | 8.9 % | 5.0 % |
| Bombsite B, part 5 of 7 | 31 | 11.0 % | 0.7 % |
| Bombsite B, part 6 of 7 | 71 | 10.7 % | 2.9 % |
| Bombsite B, part 7 of 7 | 41 | 7.7 % | 3.9 % |
| CT Spawn, part 1 of 2 | 47 | 13.4 % | 0.8 % |
| CT Spawn, part 2 of 2 | 57 | 12.3 % | 0.6 % |
| Catwalk, part 1 of 2 | 35 | 1.2 % | 7.3 % |
| Catwalk, part 2 of 2 | 52 | 8.0 % | 12.0 % |
| Extended A, part 1 of 2 | 26 | 8.2 % | 4.3 % |
| Extended A, part 2 of 2 | 74 | 6.3 % | 4.3 % |
| Hole | 5 | 4.7 % | 0.8 % |
| Long A, part 1 of 4 | 60 | 12.9 % | 3.4 % |
| Long A, part 2 of 4 | 71 | 12.5 % | 2.8 % |
| Long A, part 3 of 4 | 57 | 14.4 % | 3.3 % |
| Long A, part 4 of 4 | 66 | 7.0 % | 3.0 % |
| Long Doors, part 1 of 5 | 30 | 3.6 % | 6.1 % |
| Long Doors, part 2 of 5 | 49 | 2.7 % | 10.5 % |
| Long Doors, part 3 of 5 | 55 | 5.7 % | 5.6 % |
| Long Doors, part 4 of 5 | 39 | 5.4 % | 6.2 % |
| Long Doors, part 5 of 5 | 75 | 5.2 % | 2.9 % |
| Lower Tunnel, part 1 of 2 | 38 | 2.2 % | 8.3 % |
| Lower Tunnel, part 2 of 2 | 31 | 3.1 % | 10.2 % |
| Mid Doors, part 1 of 4 | 59 | 14.0 % | 1.3 % |
| Mid Doors, part 2 of 4 | 40 | 8.6 % | 3.1 % |
| Mid Doors, part 3 of 4 | 47 | 14.0 % | 1.3 % |
| Mid Doors, part 4 of 4 | 32 | 7.5 % | 6.4 % |
| Middle, part 1 of 2 | 46 | 1.3 % | 4.5 % |
| Middle, part 2 of 2 | 35 | 3.3 % | 13.2 % |
| Outside Long, part 1 of 4 | 69 | 1.0 % | 11.0 % |
| Outside Long, part 2 of 4 | 63 | 0.3 % | 9.3 % |
| Outside Long, part 3 of 4 | 48 | 0.8 % | 7.5 % |
| Outside Long, part 4 of 4 | 61 | 0.2 % | 6.1 % |
| Outside Tunnel, part 1 of 2 | 115 | 0.4 % | 5.6 % |
| Outside Tunnel, part 2 of 2 | 113 | 0.3 % | 4.1 % |
| Pit | 76 | 6.1 % | 2.5 % |
| Short Stairs, part 1 of 2 | 38 | 9.5 % | 7.0 % |
| Short Stairs, part 2 of 2 | 22 | 5.5 % | 4.7 % |
| Side | 53 | 0.5 % | 1.9 % |
| T Ramp | 88 | 0.6 % | 1.0 % |
| T Spawn, part 1 of 4 | 169 | 0.5 % | 4.9 % |
| T Spawn, part 2 of 4 | 133 | 0.5 % | 4.6 % |
| T Spawn, part 3 of 4 | 100 | 0.3 % | 6.6 % |
| T Spawn, part 4 of 4 | 86 | 0.2 % | 5.1 % |
| Top of Mid, part 1 of 4 | 75 | 1.2 % | 8.1 % |
| Top of Mid, part 2 of 4 | 23 | 0.5 % | 8.5 % |
| Top of Mid, part 3 of 4 | 33 | 0.3 % | 7.9 % |
| Top of Mid, part 4 of 4 | 56 | 1.9 % | 11.9 % |
| Tunnel Stairs | 18 | 1.5 % | 7.5 % |
| Under A, part 1 of 3 | 8 | 7.2 % | 0.3 % |
| Under A, part 2 of 3 | 39 | 10.5 % | 0.4 % |
| Under A, part 3 of 3 | 51 | 13.4 % | 0.5 % |
| Upper Tunnel, part 1 of 4 | 21 | 1.6 % | 4.4 % |
| Upper Tunnel, part 2 of 4 | 68 | 1.6 % | 11.6 % |
| Upper Tunnel, part 3 of 4 | 46 | 0.8 % | 16.9 % |
| Upper Tunnel, part 4 of 4 | 41 | 1.2 % | 7.1 % |

</details>

### How rare direct evidence is

Two properties of the recordings shape every result below. First, a frame rarely shows an opponent: on the test matches a purchased frame shows one 1.4 to 2.2 % of the time, depending on the map, and at a given moment at least one of the five cameras shows one 4.8 to 7.4 % of the time. Second, most of what must be predicted has not been observed by anyone: 69 to 76 % of the occupied region-steps belong to opponents that no teammate has had in view so far in the round. The observer has to reason mostly from where its teammates are and how rounds usually unfold; a direct sighting is the exception.

| Map | Role in this study | Matches train / val / test | Episodes | A frame shows an opponent | Any of five frames shows one | Occupied region-steps never seen |
|:---|:---|:---|---:|---:|---:|---:|
| `de_ancient` | confirmatory: tokens | 33 / 6 / 6 | 1,876 | 2.1 % | 7.0 % | 73 % |
| `de_anubis` | confirmatory: tokens | 27 / 5 / 5 | 1,596 | 1.4 % | 4.8 % | 76 % |
| `de_cache` | confirmatory: tokens | 29 / 5 / 5 | 1,610 | 2.2 % | 7.3 % | 71 % |
| `de_dust2` | development | 30 / 5 / 5 | 1,608 | 2.0 % | 6.7 % | 70 % |
| `de_inferno` | confirmatory: tokens | 29 / 5 / 5 | 1,518 | 1.7 % | 5.6 % | 75 % |
| `de_mirage` | confirmatory: tokens and video | 29 / 6 / 5 | 1,758 | 2.1 % | 7.4 % | 70 % |
| `de_nuke` | confirmatory: tokens | 27 / 5 / 5 | 1,604 | 2.2 % | 6.9 % | 69 % |
| `de_overpass` | confirmatory: tokens | 29 / 6 / 6 | 1,446 | 1.9 % | 6.5 % | 71 % |

*Sighting rates and the never-seen share are computed on test matches from the label tables alone; no model is involved. These label statistics were computed for all maps before the protocol was frozen.*

The frames are first-person renders with the weapon model and no interface: no radar, no kill feed, no health bar. An opponent's position cannot be read off a screen element. The visibility labels are approximate by construction (projected body bounds against static map geometry and spherical smoke volumes), and many opponents that count as visible are a few pixels wide.

## Models and baselines

### Two definitions of what a frame contributes

**Privileged-token track (a diagnostic).** A purchased frame is replaced by what a perfect single-frame perception would report: the camera player's own region, position and heading, and how many opponents the annotation marks as visible in that frame, by region. Nothing about opponents outside the view enters. This track removes perception error and so isolates memory and selection. It is not a deployable system, and its token also carries the camera player's health, flash state and alive flag, which a frame without interface does not show.

**Visual track (the system).** A purchased frame is encoded by a frozen DINOv2 ViT-S/14 at 672 × 378 pixels. A small adapter, trained on training matches, turns the patch tokens into an evidence token of the same layout. The adapter is cross-fitted: the features of a training match always come from an adapter that never saw that match, so the observer is not trained on cleaner evidence than it meets at test time. Building this track needs every frame of a map (more than two million), so it exists for the development map and for one confirmatory map.

### The observer

The main observer has 1,509,392 parameters. At each step it receives, for each of the five slots, either the token of the purchased frame or a code for *not asked*, *no frame* or *withheld*, together with how long ago each slot was last bought, which slots are known to be dead, the elapsed time and the side. Two memories run in parallel:

* a **recurrent state** (a GRU with 384 units), which can carry context such as where the team is and how the round is developing;
* an **evidence memory**: for every region and for each of five time constants, from a fraction of a second to about a minute, the strongest sighting purchased so far, fading with time. It starts out as the classical *last seen* rule and is trained from there.

Two heads output the probabilities for now and for one second ahead. Training uses unweighted binary cross-entropy on training matches under randomly drawn camera schedules mixed with rotations; some purchased frames are withheld at random so that a missing frame is familiar to the model. The checkpoint with the best validation score is kept, with one early-stopping rule for every run. The ablations change the memory and nothing else: **recurrent state only**, **evidence memory only**, **no memory** (the same network sees the current step alone), and the main observer with its evidence memory **learned from a random initialisation** instead of the hand-written start.

The main observer is trained for a mixture of schedules, which could make it a poor reference for any single one. Two **specialists** check this: copies of the trained observer, fine-tuned and selected on one schedule only (all five feeds; the one-frame rotation). A specialist is kept only if it beats its starting weights on validation.

The recurrent-state-only observer was not left untuned. 12 configurations of it (64 to 384 units, dropout 0.1 to 0.5, weight decay, learning rate, input dropout, training schedule, with and without the prior offset) were compared on the validation matches of the development map; the best reached a validation loss of 0.3017, against 0.2951 for the main observer at a comparable training budget, and is the configuration used throughout (`reports/results/observer_sweeps_de_dust2.json`).

### Reference predictors without learning of a memory

* **Side-and-time prior**: occupancy by map, side and elapsed time, from training rounds. It uses no frame.
* **Persistence rule**: the classical *last seen* tracker. A region in which a purchased frame showed an opponent stays marked and fades towards the prior. The probability it gives a fresh sighting and one forgetting time per output are tuned on validation.
* **Transition filter**: a discrete filter over the expected number of opponents per region, with region-to-region transition probabilities, a death hazard and a field-of-view detection model estimated from training rounds. The weight of negative evidence and the strength of a sighting are tuned on validation.

Both trackers are tuned on the score they are judged by (Brier score after recalibration, current occupancy plus forecast), separately for every acquisition setting they are compared in, and every pick on the edge of its search grid is reported. On the visual track, where a sighting is a probability from the perception adapter, both also get a tuned threshold above which a region counts as sighted. The persistence rule reads the sightings in a purchased frame and nothing else. The transition filter also reads where the camera player stands and looks, which its field-of-view model needs. The learned observer reads the whole token, which in addition holds the camera player's health and flash state.

### Ways of choosing the camera

*Rules.* A **rotation over living teammates** (each step the slot that has waited longest, skipping slots known to be dead) is the reference for every statement about selection. The others are a rotation over all five slots, a random slot, one fixed feed, one feed that is replaced by the next living teammate's when its player dies, and *follow the last sighting*: prefer the slot whose last purchased frame showed opponents, with a staleness bonus so that every camera is eventually polled again.

*Learned from permitted history.* All of them feed the same frozen observer. Like the rotation, none of them asks a camera again once it has answered that it has no frame: within a round such a camera never returns (checked on every map), so the rule costs a selector nothing. The rule was added before the freeze: the first selectors trained on the development map did not have it and spent 10 to 25 % of their purchases on cameras without a frame, against 2 % for the rotation, which would have confounded the choice of camera with wasted purchases. Those first results are kept in the development section.

* **Gain selector (the proposed method).** On training rounds the replay is branched at sampled steps: for every candidate camera the rollout continues for eight steps, and the realised loss with that camera's frame is compared with the loss without it. A small network learns to predict this gain from the history before the query (the observer's memory and the bookkeeping of past queries), and the camera with the highest predicted gain is bought. The network scores every camera slot with the same weights, from that slot's own history and a summary of the rest, because slot numbers carry no identity. Gains are re-collected three times on the histories the selector itself produces, and the round with the best validation score is kept. The first design, one network over all five slots at once, learned more slowly on a control task and is reported as a descriptive row.
* **MVSelect port.** MVSelect (Hou, Gould and Zheng) learns view selection by Q-learning from the cameras chosen so far and the features of the views already acquired, for one static instant. It has no time axis, so the port conditions on the frames bought at the previous step and bootstraps across steps.
* **Scheduler port.** Sharma, Anand and Kaul (WACV 2022) schedule cameras for tracking one target from a state without pixels: the camera of the last sighting, the time since, and the recent picks, with a re-acquisition reward. The port keeps state, network and reward shape; the reward reads the dataset's visibility labels on training rounds, as the original reads the ground-truth camera.

Both ports depart from their originals where the setting forces it (fitted Q iteration on logged rollouts, hyper-parameters the papers do not state); the departures are listed in `cs2ab/baselines/prior_work.py` and `reports/literature/evidence_table.md`.

*Hindsight diagnostics (not deployable).* The **visibility oracle** buys the camera whose current frame shows the most opponents. The **clairvoyant one-step query** buys the camera whose frame gives the lowest loss at this step, read from the labels. Both were built to bound what selection could deliver.

*A control task for the selector training.* If selection turned out not to matter on the real task, that would say little unless the same training can find a gain where one exists. A control track keeps the replays and replaces what the frames report: at every step one feed, the beacon, reports all living opponents, and the beacon moves to another feed every few seconds. Which camera is asked then matters by construction, and the structure is visible in the permitted history. The control is not a model of the game.

## Study design: one map to develop on, seven to test on

All design work happened on one map, `de_dust2`: observer variants, selector variants, diagnostics and the first full runs. Its test matches were scored many times along the way, and two selector variants were added after their results had been seen. An independent adversarial review (see below) pointed out that numbers from that map can therefore not count as tests. The study was restructured. `de_dust2` is the **development map**; the claims are tested on the **seven other maps**, on which no occupancy model, policy or diagnostic had been run before the freeze.

A second review then examined the hypothesis list itself, before it was frozen: which statements could come out *confirmed* for a reason other than the one their text gives? It found statements that followed from other statements, a comparison against a handicapped reference, ratios with a small denominator and an evidence-removal condition that did not test what it claimed. The list was rewritten. Statements that are true by construction were moved to a group of *manipulation checks* that is not counted, and a positive control for the selector training was added to the protocol.

Before any run on those maps, the list of 31 hypotheses and 3 manipulation checks, the exact command each map gets and the decision rule were written into code and frozen on 2026-12-02 at 09:53:40 (code identity `da134a736845498b`, a digest of the package sources that every stored result row carries). The analysis evaluates exactly that list. Results from the development map and every analysis added afterwards are labelled *development* or *exploratory* and decide nothing.

### Decision rule

For each hypothesis the statistic is pooled over the test matches of the seven maps. Its 95 % interval comes from a hierarchical bootstrap that resamples matches and then rounds within a match (2,000 replicates); the two teams' views of a round always stay together. A hypothesis is **CONFIRMED** when the interval satisfies the stated rule and at least six of the seven maps agree in direction, **REFUTED** when the interval lies entirely on the other side, and **INCONCLUSIVE** otherwise.

* **No adjustment for multiplicity.** Each hypothesis gets its own 95 % interval. The hypotheses are grouped by claim and read as a pattern. The protocol promises to say so when a conclusion rests on an interval that barely clears its bound, and gives no number. This report marks a verdict *narrowly* when the interval end that decides it lies closer to the bound than a tenth of the interval's width; that threshold was set after the freeze.
* **One training run per map.** The bootstrap holds the trained models fixed, so the intervals describe sampling variation of the test data given these models, not variation over training seeds. Seed sensitivity is measured on the development map and enters no verdict. Two further training runs per map were added after the registered analysis and are reported as an exploratory replication (section *Two more training runs on every map*); they enter no verdict.
* **Per-map intervals are descriptive.** In a simulation with the structure of this study the nominal 95 % interval covered a true zero difference in 85 to 98 % of simulated trials with 5 matches; 92 to 99 % of simulated trials with 37 matches, depending on how the variance splits between matches and rounds. Verdicts therefore rest on the pooled interval and the count of agreeing maps.

## Confirmatory results

Privileged-token track, 7 maps (`de_ancient`, `de_anubis`, `de_cache`, `de_inferno`, `de_mirage`, `de_nuke`, `de_overpass`), 37 test matches, 1,228 episodes, one run per map with the frozen command. Differences are relative differences in Brier score for current occupancy unless stated otherwise; the last part of this section repeats the tests with log loss and with both scores for one second ahead. Every number in this section comes from that one registered run per map; what two further training runs per map give is reported in the section *Two more training runs on every map*.

Integrity check of the stored rows against the freeze record: every confirmatory row was written after the freeze by the frozen code. No file of the package and neither of the two scripts that produce and analyse the rows has changed since the freeze. When the analysis ran, 13 other files had changed or been added since the freeze, none of which writes a row of the protocol (report builders, analysis and exploratory scripts); the limitations list the files as they stand in this build.

| Claim | Hypotheses | Confirmed | Refuted | Inconclusive |
|:---|---:|---:|---:|---:|
| Evidence gate | 1 | 1 |  |  |
| Memory | 12 | 12 |  |  |
| Frame efficiency | 2 | 2 |  |  |
| Selection headroom | 4 | 4 |  |  |
| Learned selection | 4 | 4 |  |  |
| Source of the skill | 2 | 2 |  |  |
| Retained evidence | 6 | 6 |  |  |
| **All findings** | **31** | **31** | **0** | **0** |
| *Manipulation checks (not counted)* | 3 | 3 |  |  |

*Verdicts of the hypotheses that were fixed before any model ran on the confirmatory maps. A hypothesis can be the statement that something does *not* help; *confirmed* then means the absence of a benefit was established. Manipulation checks state outcomes that follow from how a condition is built; they show that an intervention took effect and are not counted as findings. In the tables below a verdict is marked *narrowly* when the end of the interval that decides it lies closer to the bound than a tenth of the interval's width.*

### The gate: is one view enough?

Before asking how to choose a camera, the plan asks whether more than one view helps at all. It does. Fed all five feeds, the main observer's Brier score differs from the same observer watching a single feed (one teammate's camera, replaced by the next living teammate's when that player dies) by −4.42 % [−4.80, −4.05] (`C1`). The task is not solved by a single view, so the comparison between buying everything and buying little is worth making.

| ID | Statement fixed before the runs | Pooled | 95 % interval | Rule | Maps | Verdict | Dev. map |
|:---|:---|---:|---:|:---|:---:|:---|---:|
| `C1` | Five feeds beat a single feed (one teammate's camera, replaced by the next teammate's when that player dies): the task is not solved by a single view. | −4.42 % | [−4.80, −4.05] | interval below 0 | 7/7 | **CONFIRMED** | −4.44 % |

*The gate hypothesis. *Dev. map* is the same statistic on the development map, for comparison only. The frozen analysis computes it from all 3 training seeds stored for that map (seed means); the section on the development map shows one seed, so its numbers differ slightly.*

### Memory: what remembering is worth

**Against no memory.** The same network without any memory sees only the frames of the current step. With one frame per step in rotation the main observer differs from it by −3.42 % [−3.81, −3.02] (`C2a-1`); with all five feeds, by −3.11 % [−3.53, −2.70] (`C2a-2`). Of the 3.11 % with all five feeds, 0.88 percentage points (28 % [25, 32] of the difference) fall on opponents in view at that step, where nothing has to be remembered.

**Which memory.** The main observer has two memories: a recurrent state, and an explicit record of what each camera last showed and how long ago. Removing the record and keeping the recurrent state changes the score by −2.76 % [−3.17, −2.36] (`C2b-1`) at one frame per step and −4.36 % [−4.83, −3.94] (`C2b-2`) with all five feeds (negative: the full observer is better). The recurrent state alone is a weak reference as trained: with all five feeds it scores worse than the same network without memory (0.04045 against 0.03993, on 7 of 7 maps), five times the frames do not improve it (0.04044 at one frame per step), and on opponents in view its Brier score is 0.68, against 0.39 without memory and 0.07 for the main observer. It was tuned before the freeze (see the methods), so these differences measure what the record adds to this recurrent state under this training.

The record is not learned from nothing: it starts out as the classical *last seen* rule and is trained from there. To separate the memory from that hand-written start, the same architecture was also trained from a random initialisation. Against the recurrent state alone it differs by −1.91 % [−2.36, −1.46] (`C2b-3`) at one frame per step and −2.69 % [−3.17, −2.19] (`C2b-4`) with all five feeds. The record helps without the hand-written start. The start is nevertheless part of the differences above: against the same architecture trained from a random start the main observer stands at −0.87 % [−1.29, −0.51] at one frame per step and −1.71 % [−2.18, −1.28] with all five feeds, which is 31 % and 38 % of its advantage over the recurrent state alone (descriptive).

The converse was stated as an equivalence: adding the recurrent state to the record should change the score by less than 1 % in either direction. Observed: −0.32 % [−0.56, −0.09] (`C2d-1`) and −0.57 % [−0.76, −0.37] (`C2d-2`). Both lie inside the margin, and both intervals lie below zero: the recurrent state does add something to the evidence memory, 0.32 % at one frame per step and 0.57 % with all five feeds. This holds for the Brier score and the pooled estimates: for `C2d-1` the interval includes zero under log loss now and log loss one second ahead, and 2 of 7 maps point the other way; `C2d-2` lies below zero under every score and on every map. The protocol had declared a difference of less than 1 % too small to matter before the runs; by that standard the simpler observer, which keeps only the record of what was seen, would have done as well. Two further training runs per map, added after these results had been read (exploratory; section *Two more training runs on every map*), do not repeat this direction. With seed 2 the full observer stands at +0.31 % [+0.09, +0.54] against the evidence memory alone at one frame per step and at +0.04 % [−0.19, +0.27] with all five feeds (positive: the observer without the recurrent state is the better one); with the three seeds together the differences are −0.11 % [−0.48, +0.29] and −0.39 % [−0.74, +0.02]. In every run both intervals lie inside the ±1 % margin; what changes between runs is the direction. Whether the recurrent state adds anything to the record depends on the training run. This qualifier was added after the analysis of the further runs had been read (see the limitations).

**Against classical trackers.** Both classical trackers remember: the persistence rule keeps the last sighting, the transition filter propagates it. The rule reads the sightings in a purchased frame's token and nothing else; the filter also reads the camera player's position and view direction; the learned observer reads the whole token, which holds the player's health and flash state as well. These are comparisons between systems. Each tracker was tuned on validation, on the reported score, separately for every setting it is compared in. In 9 of the 21 tuned settings at least one parameter was chosen at the edge of its search grid (table below). Against the persistence rule the main observer differs by −4.41 % [−4.84, −3.95] (`C2c-1`) at one frame per step and −4.25 % [−4.74, −3.78] (`C2c-2`) with all five feeds; against the transition filter by −6.07 % [−6.51, −5.62] (`C2c-3`) and −6.57 % [−7.10, −6.06] (`C2c-4`). With all five feeds its whole advantage over the persistence rule lies on opponents unseen for more than 2 s or never seen, in units of the rule's score: −5.24 % [−5.89, −4.56] on opponents never seen, −1.83 % [−2.04, −1.62] on opponents seen over 8 s ago and −0.60 % [−0.70, −0.49] on opponents seen 2 to 8 s ago. On opponents in view and on opponents seen within the last 2 s the rule is the better one (+0.14 % [+0.11, +0.18] and +0.65 % [+0.58, +0.74]), and on empty regions too (+2.62 % [+2.01, +3.18]). A like-for-like comparison, in which the learned observer is given the sightings alone, exists for the development map only (section *What the observer is given*): there it scored 2.6 to 3.5 % better than the trackers.

**Exploratory check of the tuning (added after the freeze).** A pick on the edge of a search grid raises the question whether a wider grid would have made the tracker stronger. The tuning of both trackers was therefore repeated on 7 confirmatory maps with every search range extended on both sides, by a script added after the freeze that calls the frozen tuning routine (`scripts/exploratory_edges.py`). 1 of the 21 tuned settings ended on a different pick: on `de_cache` (rotation, one frame per step) the persistence rule's probability of a fresh sighting moved from 0.97 to 0.995, again on the edge of the wider range. Against the re-tuned trackers the main observer differs by −4.41 % [−4.84, −3.95] against the persistence rule, one frame per step; −6.07 % [−6.51, −5.62] against the transition filter, one frame per step; −4.25 % [−4.74, −3.78] against the persistence rule, all five feeds; −6.57 % [−7.10, −6.06] against the transition filter, all five feeds. None of the four differences moves by as much as 0.01 percentage points. This check carries no verdict.

![What the memory is worth: each comparison on the same frames](figures/forest_memory_confirmatory_priv_full_light.png)

**Figure 3. What the memory is worth: each comparison on the same frames.** Relative difference in Brier score (current occupancy), pooled over the confirmatory maps; bars are 95 % hierarchical-bootstrap intervals, small grey dots the individual maps. The dashed lines mark the ±1 % margin of the equivalence hypotheses C2d.

<details><summary>Table view</summary>

| Hypothesis | Pooled | 95 % interval | Maps agreeing | Verdict |
|:---|---:|---:|---:|---:|
| C2a-1 Memory vs no memory, one frame per step | −3.42 % | [−3.81, −3.02] | 7/7 | Confirmed |
| C2a-2 Memory vs no memory, all five feeds | −3.11 % | [−3.53, −2.70] | 7/7 | Confirmed |
| C2b-1 Full memory vs recurrent state only, one frame per step | −2.76 % | [−3.17, −2.36] | 7/7 | Confirmed |
| C2b-2 Full memory vs recurrent state only, all five feeds | −4.36 % | [−4.83, −3.94] | 7/7 | Confirmed |
| C2b-3 Evidence memory without its hand-written start vs recurrent state only, one frame per step | −1.91 % | [−2.36, −1.46] | 6/7 | Confirmed |
| C2b-4 Evidence memory without its hand-written start vs recurrent state only, all five feeds | −2.69 % | [−3.17, −2.19] | 7/7 | Confirmed |
| C2c-1 Learned observer vs persistence rule, one frame per step | −4.41 % | [−4.84, −3.95] | 7/7 | Confirmed |
| C2c-2 Learned observer vs persistence rule, all five feeds | −4.25 % | [−4.74, −3.78] | 7/7 | Confirmed |
| C2c-3 Learned observer vs transition filter, one frame per step | −6.07 % | [−6.51, −5.62] | 7/7 | Confirmed |
| C2c-4 Learned observer vs transition filter, all five feeds | −6.57 % | [−7.10, −6.06] | 7/7 | Confirmed |
| C2d-1 Full memory vs evidence memory only, one frame per step | −0.32 % | [−0.56, −0.09] | 7/7 | Confirmed |
| C2d-2 Full memory vs evidence memory only, all five feeds | −0.57 % | [−0.76, −0.37] | 7/7 | Confirmed |

</details>

**Frames saved.** The plan's central quantity is how much visual information can be left unprocessed. The main observer on a rotation was run at decreasing frame rates, down to one frame every eight seconds. The like-for-like reference is its own memoryless version fed all five feeds (20 frames per second), whose score it reaches at 1.47 frames/s [1.17, 1.84] (`C3-2`): 14 times fewer frames for the same pooled score. It matches the persistence rule that receives all five feeds at 0.72 frames/s [0.54, 0.97] (`C3-1`), 28 times fewer. The two systems differ in more than their memory (the rule reads sightings only), so this is a statement about the system and not about memory alone. Map by map, matching its memoryless version holds on 6 of 7 maps: on `de_inferno` it needs 6.09 frames/s [2.90, 10.12], above the registered bound of 4 frames/s. Equal pooled scores do not mean equal errors. Stratum by stratum, at the tested rates on either side of each match (a stratum counts as better or worse only where both rates differ from the reference by more than 0.01 in Brier score, in the same direction): against its memoryless version the observer is worse on opponents in view (0.52 to 0.64 against 0.39), but better on opponents seen within the last 2 s (0.60 to 0.67 against 0.71) or seen 2 to 8 s ago (0.70 to 0.73 against 0.74); against the persistence rule the observer is worse on opponents in view (0.64 to 0.72 against 0.02), seen within the last 2 s (0.67 to 0.73 against 0.25) or seen 2 to 8 s ago (0.73 to 0.76 against 0.71), but better on opponents seen over 8 s ago (0.79 to 0.81 against 0.86) or never seen in the round (0.65 against 0.70).

![Accuracy against frames purchased: the main observer on a rotation, from one frame every 8 s to all five feeds](figures/frontier_confirmatory_priv_full_light.png)

**Figure 4. Accuracy against frames purchased: the main observer on a rotation, from one frame every 8 s to all five feeds.** Blue line: the main observer fed a rotation at decreasing frame rates, then two frames per step (8 frames/s) and all five feeds (20 frames/s). Dashed levels: alternatives fed all five feeds. The drop lines mark the frame rates at which the main observer matches its own memoryless version fed all five feeds (like for like) at 1.47 frames/s and the persistence rule that sees everything (a comparison between systems) at 0.72 frames/s.

<details><summary>Table view</summary>

| Frames per second / reference | Brier score, current occupancy |
|:---|---:|
| 0.131 | 0.04144 |
| 0.256 | 0.04107 |
| 0.506 | 0.04064 |
| 1.01 | 0.04019 |
| 2 | 0.03972 |
| 4 | 0.03933 |
| 8 | 0.03902 |
| 20 | 0.03869 |
| Side-and-time prior, no frames | 0.04224 |
| Persistence rule, all five feeds | 0.04041 |
| Recurrent state only, all five feeds | 0.04045 |
| No memory, all five feeds | 0.03993 |

</details>

| ID | Statement fixed before the runs | Pooled | 95 % interval | Rule | Maps | Verdict | Dev. map |
|:---|:---|---:|---:|:---|:---:|:---|---:|
| `C2a-1` | With one frame per step in rotation, the observer with memory beats the same network without any memory. | −3.42 % | [−3.81, −3.02] | interval below 0 | 7/7 | **CONFIRMED** | −3.89 % |
| `C2a-2` | With all five feeds, the observer with memory beats the same network without any memory. | −3.11 % | [−3.53, −2.70] | interval below 0 | 7/7 | **CONFIRMED** | −3.32 % |
| `C2b-1` | One frame per step: the evidence memory, started as a persistence rule, adds to a plain recurrent state. | −2.76 % | [−3.17, −2.36] | interval below 0 | 7/7 | **CONFIRMED** | −2.63 % |
| `C2b-2` | All five feeds: the evidence memory, started as a persistence rule, adds to a plain recurrent state. | −4.36 % | [−4.83, −3.94] | interval below 0 | 7/7 | **CONFIRMED** | −4.00 % |
| `C2b-3` | One frame per step: the evidence memory still adds to a plain recurrent state when it is learned from a random initialisation instead of being started as a persistence rule. | −1.91 % | [−2.36, −1.46] | interval below 0 | 6/7 | **CONFIRMED** | −1.90 % |
| `C2b-4` | All five feeds: the evidence memory still adds to a plain recurrent state when it is learned from a random initialisation. | −2.69 % | [−3.17, −2.19] | interval below 0 | 7/7 | **CONFIRMED** | −2.49 % |
| `C2d-1` | One frame per step: adding a recurrent state to the evidence memory changes the score by less than 1 % in either direction. | −0.32 % | [−0.56, −0.09] | interval inside ±1 % | 7/7 | **CONFIRMED** | +0.08 % |
| `C2d-2` | All five feeds: adding a recurrent state to the evidence memory changes the score by less than 1 % in either direction. | −0.57 % | [−0.76, −0.37] | interval inside ±1 % | 7/7 | **CONFIRMED** | +0.08 % |
| `C2c-1` | One frame per step: the learned observer beats the tuned persistence rule. (The rule reads the sightings in a frame's token; the observer reads the whole token.) | −4.41 % | [−4.84, −3.95] | interval below 0 | 7/7 | **CONFIRMED** | −4.52 % |
| `C2c-2` | All five feeds: the learned observer beats the tuned persistence rule. | −4.25 % | [−4.74, −3.78] | interval below 0 | 7/7 | **CONFIRMED** | −4.19 % |
| `C2c-3` | One frame per step: the learned observer beats the tuned transition filter. | −6.07 % | [−6.51, −5.62] | interval below 0 | 7/7 | **CONFIRMED** | −4.50 % |
| `C2c-4` | All five feeds: the learned observer beats the tuned transition filter. | −6.57 % | [−7.10, −6.06] | interval below 0 | 7/7 | **CONFIRMED** | −4.88 % |
| `C3-1` | The learned observer matches the persistence rule fed all five feeds (20 frames/s) with at most 4 frames/s: five times fewer. The comparison is between two systems, not two memories: the rule uses sightings only. | 0.72 frames/s | [0.54, 0.97] | interval ≤ 4 frames/s | 7/7 | **CONFIRMED** | 0.66 |
| `C3-2` | The observer with memory matches the memoryless observer fed all five feeds (20 frames/s) with at most 4 frames/s. | 1.47 frames/s | [1.17, 1.84] | interval ≤ 4 frames/s | 6/7 | **CONFIRMED** | 1.16 |

*Memory and frame-efficiency hypotheses. *Dev. map* is the same statistic on the development map, for comparison only. The frozen analysis computes it from all 3 training seeds stored for that map (seed means); the section on the development map shows one seed, so its numbers differ slightly.*

<details><summary>Tuned parameters of the classical trackers (table)</summary>

| Map | Setting | Persistence: forgetting time, now / forecast | Persistence: fresh sighting | Filter: weight of negative evidence | Filter: strength of a sighting | Picks on the edge of the search grid |
|:---|:---|:---|---:|---:|---:|:---|
| `de_ancient` | all five feeds | 3 s / 3 s | 0.9 | 0.2 | 0.25 | none |
| `de_ancient` | rotation, one frame per step | 3 s / 3 s | 0.9 | 0.35 | 0.5 | none |
| `de_ancient` | rotation, two frames per step | 3 s / 3 s | 0.9 | 0.35 | 0.5 | none |
| `de_anubis` | all five feeds | 3 s / 3 s | 0.8 | 0.2 | 0.25 | persistence: probability of a fresh sighting |
| `de_anubis` | rotation, one frame per step | 3 s / 3 s | 0.9 | 0.5 | 0.5 | none |
| `de_anubis` | rotation, two frames per step | 3 s / 3 s | 0.8 | 0.5 | 0.5 | persistence: probability of a fresh sighting |
| `de_cache` | all five feeds | 3 s / 3 s | 0.97 | 0.2 | 0.25 | persistence: probability of a fresh sighting |
| `de_cache` | rotation, one frame per step | 3 s / 3 s | 0.97 | 0.7 | 1 | persistence: probability of a fresh sighting |
| `de_cache` | rotation, two frames per step | 3 s / 3 s | 0.97 | 0.35 | 0.5 | persistence: probability of a fresh sighting |
| `de_inferno` | all five feeds | 3 s / 3 s | 0.9 | 0.2 | 0.25 | none |
| `de_inferno` | rotation, one frame per step | 3 s / 3 s | 0.9 | 0.5 | 0.5 | none |
| `de_inferno` | rotation, two frames per step | 3 s / 3 s | 0.9 | 0.5 | 0.5 | none |
| `de_mirage` | all five feeds | 3 s / 6 s | 0.8 | 0.2 | 0.25 | persistence: probability of a fresh sighting |
| `de_mirage` | rotation, one frame per step | 6 s / 6 s | 0.8 | 0.5 | 0.5 | persistence: probability of a fresh sighting |
| `de_mirage` | rotation, two frames per step | 3 s / 3 s | 0.97 | 0.5 | 0.5 | persistence: probability of a fresh sighting |
| `de_nuke` | all five feeds | 3 s / 3 s | 0.9 | 0.2 | 0.25 | none |
| `de_nuke` | rotation, one frame per step | 3 s / 3 s | 0.9 | 1 | 1 | none |
| `de_nuke` | rotation, two frames per step | 3 s / 3 s | 0.9 | 0.5 | 0.5 | none |
| `de_overpass` | all five feeds | 3 s / 3 s | 0.9 | 0.2 | 0.25 | none |
| `de_overpass` | rotation, one frame per step | 3 s / 3 s | 0.97 | 0.5 | 0.5 | persistence: probability of a fresh sighting |
| `de_overpass` | rotation, two frames per step | 3 s / 3 s | 0.9 | 0.5 | 0.5 | none |

</details>

### Selection: how much is there to gain

**Headroom.** A selector that buys one frame per step cannot be expected to know more than an observer that buys all five. With the same observer, the whole benefit of complete information over a plain rotation is −1.63 % [−1.85, −1.41] (`C4-1`). The plan's target for a learned selector, as registered a Brier score 5 % below that of the strongest adapted learned selector and of the rotation, is larger than what five times the frames deliver over the rotation.

That comparison asks one observer, trained on a mixture of schedules, to serve both settings, which could understate what complete information is worth. Two copies of the observer were therefore fine-tuned, one for all five feeds and one for the rotation, each kept only where it beat its starting weights on validation. The headroom stays below the target when each side gets its own observer: −1.94 % [−2.16, −1.71] (`C4-1b`).

The visibility oracle, which always buys the frame that shows the most opponents, differs from the rotation by −1.70 % [−1.90, −1.51] (`C4-2`). The clairvoyant one-step query picks, among the five candidate frames, the one after which the realised loss is lowest. Buying one frame per step, it differs from the observer that reads all five by −6.41 % [−6.65, −6.17] (`C4-3`). It beats complete information, which a selector that chooses before it sees is not expected to do: its choice is conditioned on the label and passes label information to the score. It is a diagnostic of that side channel and not a bound for a deployable selector.

### Selection: what the learned selectors deliver

**The gain selector against the rotation.** With the observer held fixed, the gain selector chooses one camera per step from the observer's memory and the bookkeeping of past queries. On these maps the two are equivalent to within 1 %: −0.06 % [−0.19, +0.07] (`C5-1`); a negative value means the selector is better.

**Against the adapted selectors from prior work.** The gain selector differs from the MVSelect port by −1.84 % [−2.12, −1.58] (`C5-2`) and from the scheduler port by −0.44 % [−0.61, −0.27] (`C5-3`) (negative: the gain selector is better). Against the rotation the MVSelect port stands at +1.81 % [+1.57, +2.06] and the scheduler port at +0.38 % [+0.22, +0.55] (positive: worse than the rotation; descriptive contrasts with no registered statement).

**Coverage.** Asking a random living camera instead of taking turns changes the score by +0.40 % [+0.25, +0.55] (`C5-4`). Regular coverage is worth something, and a selector has to do at least as well as that before it can add anything.

**A hand-written rule.** *Follow the last sighting* prefers the feed whose last purchased frame showed an opponent, the more so the fresher that frame, with a bonus for feeds that have waited long. Against the rotation it stands at −0.23 % [−0.33, −0.12]: it is better than taking turns in the registered run, the only one of the 9 deployable one-frame policies compared with the rotation by the frozen analysis whose interval lies below zero. The gain is small: reading all five feeds instead of one frame per step in rotation is worth 1.63 % on the same scale. The protocol registers no statement on this rule, so the contrast is descriptive. In the exploratory paired comparison described next, its advantage over the rotation is not established under log loss one second ahead (−0.07 % [−0.20, +0.06]: the interval includes zero). Two intervals against a common reference do not compare two policies with each other, so the paired contrast was computed after the pooled results had been read (`scripts/exploratory_rule_vs_selector.py`; exploratory, no verdict): the gain selector's Brier score is +0.17 % [+0.03, +0.30] relative to the rule's, so in the registered run the learned selector is worse than the hand-written rule (the rule is the better one on 6 of 7 maps). Under the other scores the same contrast is +0.19 % [+0.03, +0.35] (log loss); +0.12 % [+0.0002, +0.2435] (Brier score one second ahead); +0.15 % [−0.01, +0.30] (log loss one second ahead). The interval lies on the same side of zero for 2 of these 3 scores: the difference is small, and it is not established under every score. Each map was later trained twice more with other seeds (section *Two more training runs on every map*, exploratory). Against the rotation the rule stands at −0.24 % [−0.35, −0.14] and −0.22 % [−0.34, −0.11] with those seeds, and the gain selector at +0.22 % [+0.08, +0.37] and +0.09 % [−0.04, +0.23] relative to the rule. With all seeds together and the training seeds resampled, the two contrasts are −0.23 % [−0.34, −0.13] and +0.16 % [+0.03, +0.29]. By the reading fixed before these runs, the rule's advantage over the rotation is repeated with every training seed; its lead over the learned selector is not, and depends on the training run.

![Which camera to buy: every policy at one frame per step against the plain rotation](figures/forest_selection_confirmatory_priv_full_light.png)

**Figure 5. Which camera to buy: every policy at one frame per step against the plain rotation.** Relative difference in Brier score against the rotation over living teammates (4 frames/s), same observer. The dashed line marks the −5 % of the plan's continuation target. Hollow markers are hindsight diagnostics that read hidden state and are not deployable. The last column of the table names the registered statement where a row is one; the other rows are descriptive contrasts of the frozen analysis.

<details><summary>Table view</summary>

| Policy | vs rotation | 95 % interval | Frames delivered per step | Registered statement |
|:---|---:|---:|---:|---:|
| All five feeds (20 frames/s), same observer | −1.63 % | [−1.85, −1.41] |  | `C4-1` |
| All five feeds against the rotation, each with its fine-tuned observer | −1.94 % | [−2.16, −1.71] |  | `C4-1b` |
| Gain selector (ours) | −0.06 % | [−0.19, +0.07] | 0.99 | `C5-1` |
| Gain selector, first scorer design | +0.77 % | [+0.61, +0.94] | 0.99 | descriptive |
| MVSelect port | +1.81 % | [+1.57, +2.06] | 0.99 | descriptive |
| Scheduler port (Sharma et al.) | +0.38 % | [+0.22, +0.55] | 0.99 | descriptive |
| Follow the last sighting | −0.23 % | [−0.33, −0.12] | 0.99 | descriptive |
| Random living teammate | +0.40 % | [+0.25, +0.55] | 0.99 | `C5-4` |
| Rotation over all five slots, dead ones included | +0.26 % | [+0.11, +0.41] | 0.77 | descriptive |
| One feed, next teammate when its player dies | +2.92 % | [+2.60, +3.25] | 0.99 | descriptive |
| One fixed feed | +3.79 % | [+3.43, +4.14] | 0.78 | descriptive |
| Visibility oracle: the feed that shows most opponents | −1.70 % | [−1.90, −1.51] | 0.99 | `C4-2` |
| Clairvoyant one-step query | −7.94 % | [−8.23, −7.63] | 0.82 | descriptive |

</details>

> **Positive control of the selection machinery** A null result for selection is only informative if the selector training can find a gain where one exists. The control replaces the frames by a synthetic signal on the same replays: one feed at a time reports every living opponent, and the reporting feed moves every few seconds. Registered: On the control task the gain selector recovers more than half of the gap between the rotation and all five feeds (the interval of the recovered share lies above 0.5 on each control map). `de_dust2`: rotation 0.00911, all five feeds 0.00037; the gain selector recovers 0.69 [0.67, 0.71] of the gap (point estimates for comparison: first scorer design 0.45, follow the last sighting 0.76, MVSelect port −0.60, scheduler port 0.71). `de_mirage`: rotation 0.00782, all five feeds 0.00023; the gain selector recovers 0.70 [0.68, 0.72] of the gap (point estimates for comparison: first scorer design 0.45, follow the last sighting 0.76, MVSelect port −0.85, scheduler port 0.66). **PASSED**

> **The plan's continuation target** The plan names it a possible continuation target for the comparison with the strongest adapted learned selector at one and at two frames per step: "at least a 5% reduction in Brier loss on validation, without worse log loss, or the same score with materially fewer observations", and calls it an investigator-selected usefulness threshold, not a predicted result. The protocol registered the first branch at one frame per step and decides it on test matches. Two frames per step, and the second branch (the same score from materially fewer frames), were examined on the development map only; see *Every selector that was built* and *When to look* there. Registered: Gain selector at least 5 % better (Brier) than the strongest adapted learned selector and than the rotation, log loss not worse. The strongest adapted learned selector was chosen per map by validation score (scheduler port (re-acquisition reward) on 7 maps). Against that selector the gain selector's Brier score differs by −0.44 % [−0.61, −0.27], log loss by −0.00091 (absolute). The interval excludes a 5 % reduction. Against the rotation the gain selector's Brier score differs by −0.06 % [−0.19, +0.07], log loss by +0.00003 (absolute). The interval excludes a 5 % reduction. Complete information itself gains less than 5 % over the rotation (`C4-1`), so no selector that chooses before it sees could be expected to meet the target with this observer. Only the clairvoyant query, which reads the labels, gains that much (−7.94 % [−8.23, −7.63] against the rotation). The target is the plan's own criterion and is reported as such. **NOT MET**

| ID | Statement fixed before the runs | Pooled | 95 % interval | Rule | Maps | Verdict | Dev. map |
|:---|:---|---:|---:|:---|:---:|:---|---:|
| `C4-1` | With the same observer, complete information (all five feeds) improves on a one-frame rotation by less than the 5 % target. | −1.63 % | [−1.85, −1.41] | interval above −5 % | 7/7 | **CONFIRMED** | −1.36 % |
| `C4-1b` | With one copy of the observer fine-tuned for all five feeds and another fine-tuned for the one-frame rotation, complete information still improves on the rotation by less than the 5 % target: the small headroom is not produced by asking one general observer to serve both settings. | −1.94 % | [−2.16, −1.71] | interval above −5 % | 7/7 | **CONFIRMED** | −1.66 % |
| `C4-2` | A hindsight oracle that always buys a frame showing an opponent improves on the rotation by less than the 5 % target. | −1.70 % | [−1.90, −1.51] | interval above −5 % | 7/7 | **CONFIRMED** | −1.57 % |
| `C4-3` | The one-step clairvoyant query, which buys one frame per step, scores better than all five feeds: it picks frames by the realised outcome, so it is not a bound on what a deployable selector can deliver. | −6.41 % | [−6.65, −6.17] | interval below 0 | 7/7 | **CONFIRMED** | −6.41 % |
| `C5-1` | With the observer held fixed, the gain selector, which chooses one camera per step from the observer's memory, scores within 1 % of the fixed rotation in either direction. | −0.06 % | [−0.19, +0.07] | interval inside ±1 % | 7/7 | **CONFIRMED** | +0.12 % |
| `C5-2` | The gain selector beats the adapted MVSelect selector (Q-learning view selection, conditioned on the previous step's frames). | −1.84 % | [−2.12, −1.58] | interval below 0 | 7/7 | **CONFIRMED** | −2.13 % |
| `C5-3` | The gain selector beats the adapted camera scheduler of Sharma et al. (Q-learning on last-sighting bookkeeping with a re-acquisition reward). | −0.44 % | [−0.61, −0.27] | interval below 0 | 7/7 | **CONFIRMED** | −0.31 % |
| `C5-4` | Asking a random living camera at every step is worse than asking the living cameras in turn. | +0.40 % | [+0.25, +0.55] | interval above 0 | 7/7 | **CONFIRMED** | +0.53 % |

*Selection hypotheses.*

### Where the skill comes from

The pooled score mixes region-steps of very different kinds. Each occupied region-step was assigned to a stratum by how recently *any* of the five teammates had that opponent in view, a reference that does not depend on which frames a policy bought. A difference between two configurations then splits into the parts that fall on each stratum, and the hypotheses compare those parts directly.

![Where the error sits: occupied regions by how recently any teammate saw the opponent there](figures/strata_confirmatory_priv_full_light.png)

**Figure 6. Where the error sits: occupied regions by how recently any teammate saw the opponent there.** Brier score restricted to region-steps that hold a living opponent, split by the time since any of the five teammates last had that opponent in view (a fixed reference that does not depend on the frames a policy bought). A score of 1 means the region was called empty with certainty.

<details><summary>Table view</summary>

| Configuration | In view now | Seen within 2 s | Seen 2 to 8 s ago | Seen over 8 s ago | Never seen this round |
|:---|---:|---:|---:|---:|---:|
| Prior, no frames | 0.829 | 0.823 | 0.833 | 0.856 | 0.695 |
| Rotation, 4 frames/s | 0.371 | 0.524 | 0.668 | 0.777 | 0.642 |
| All five, 20 frames/s | 0.072 | 0.396 | 0.634 | 0.767 | 0.643 |
| Clairvoyant query, 4 frames/s | 0.101 | 0.289 | 0.555 | 0.727 | 0.593 |

</details>

Summed over the map, the rotation improves on the prior more on opponents that no teammate has seen in the round than on opponents in view now or within the last two seconds: the difference between the two parts is −2.05 % [−2.68, −1.41] (`C6-1`) of the prior's score. In units of the prior's score, the rotation changes the total by −6.90 %, the part on opponents no teammate has seen in the round by −4.54 % and the part on opponents in view now or within the last two seconds by −2.49 %. This is a statement about sums. Opponents never seen hold 72 % of the region-steps that hold an opponent and receive 47 % of the rotation's improvement on occupied region-steps; per opponent the gain is far larger in view (Brier score 0.829 with the prior, 0.371 with the rotation) than never seen (0.695 and 0.642). Much of the skill does not depend on sightings: with every purchased frame that showed an opponent withheld (next section), the observer keeps 62 % of its improvement over the prior at one frame per step and 48 % with all five feeds (point estimates of descriptive contrasts); with no frame at all it reaches 7 % and 6 % of those improvements. That the teammates' own positions serve as context is one reading of this; it was examined on the development map only (section *What the observer is given*).

The additional sixteen frames per second of complete information act on recent sightings: what they add is larger on opponents in view now or seen within two seconds than on all other opponents together (difference −1.05 % [−1.31, −0.78] (`C6-2`) of the rotation's score). In units of the rotation's score, the extra feeds change the part on opponents in view now or within two seconds by −1.44 % and the part on all other opponents together by −0.39 %.

![Where each difference comes from](figures/decomposition_confirmatory_priv_full_light.png)

**Figure 7. Where each difference comes from.** Each panel splits one relative difference in pooled Brier score into the strata of region-steps it falls on. The bars of a panel add up to its total; a negative bar is an improvement on that stratum, a positive bar a deterioration. Whiskers are 95 % bootstrap intervals.

<details><summary>Table view</summary>

| Difference: stratum | Part of the relative difference | 95 % interval | Share of all region-steps |
|:---|---:|---:|---:|
| Rotation vs prior: In view now | −1.19 % | [−1.32, −1.08] | 0.11 % |
| Rotation vs prior: Seen within 2 s | −1.30 % | [−1.43, −1.17] | 0.18 % |
| Rotation vs prior: Seen 2 to 8 s ago | −1.21 % | [−1.32, −1.09] | 0.31 % |
| Rotation vs prior: Seen over 8 s ago | −1.50 % | [−1.69, −1.32] | 0.80 % |
| Rotation vs prior: Never seen this round | −4.54 % | [−5.11, −3.96] | 3.64 % |
| Rotation vs prior: Empty regions | +2.83 % | [+2.32, +3.28] | 94.96 % |
| All five vs rotation: In view now | −0.84 % | [−0.90, −0.78] | 0.11 % |
| All five vs rotation: Seen within 2 s | −0.60 % | [−0.67, −0.53] | 0.18 % |
| All five vs rotation: Seen 2 to 8 s ago | −0.27 % | [−0.33, −0.22] | 0.31 % |
| All five vs rotation: Seen over 8 s ago | −0.20 % | [−0.28, −0.12] | 0.80 % |
| All five vs rotation: Never seen this round | +0.08 % | [−0.09, +0.24] | 3.64 % |
| All five vs rotation: Empty regions | +0.20 % | [+0.01, +0.38] | 94.96 % |
| Main observer vs persistence rule (all five feeds): In view now | +0.14 % | [+0.11, +0.18] | 0.11 % |
| Main observer vs persistence rule (all five feeds): Seen within 2 s | +0.65 % | [+0.58, +0.74] | 0.18 % |
| Main observer vs persistence rule (all five feeds): Seen 2 to 8 s ago | −0.60 % | [−0.70, −0.49] | 0.31 % |
| Main observer vs persistence rule (all five feeds): Seen over 8 s ago | −1.83 % | [−2.04, −1.62] | 0.80 % |
| Main observer vs persistence rule (all five feeds): Never seen this round | −5.24 % | [−5.89, −4.56] | 3.64 % |
| Main observer vs persistence rule (all five feeds): Empty regions | +2.62 % | [+2.01, +3.18] | 94.96 % |

</details>

| ID | Statement fixed before the runs | Pooled | 95 % interval | Rule | Maps | Verdict | Dev. map |
|:---|:---|---:|---:|:---|:---:|:---|---:|
| `C6-1` | The rotation improves on the prior more on opponents no teammate has seen in the round than on opponents in view now or within the last two seconds. | −2.05 % | [−2.68, −1.41] | interval below 0 | 6/7 | **CONFIRMED** | −2.10 % |
| `C6-2` | What the four extra feeds add over the rotation is larger on opponents in view now or within the last two seconds than on all other opponents together. | −1.05 % | [−1.31, −0.78] | interval below 0 | 7/7 | **CONFIRMED** | −1.41 % |

*Hypotheses on the source of the improvements. The statistic is a weighted sum of the strata's parts of the pooled Brier difference, relative to the score of the configuration the difference is taken against.*

### Retained evidence: does the observer use what it saw?

The plan requires the gains to be explained by retained evidence. The test replays the frames a policy bought, with one intervention, and leaves the purchase times and the cost untouched.

**Sightings against matched frames.** Withholding every purchased frame that showed an opponent is compared with withholding the same number of purchased frames that showed none, drawn from the same population and as close in time as possible. With all five feeds the Brier score after withholding the sightings differs from the score after withholding the matched frames by +4.76 % [+4.29, +5.30] (`C7-2`); on the rotation trace, by +2.80 % [+2.50, +3.15] (`C7-3`). Withholding the matched frames alone leaves the score where it was (−0.02 % with all five feeds and −0.01 % on the rotation trace).

**Where the damage falls.** If the observer used only what is in view at the moment, withholding sightings would hurt on opponents currently in view and nowhere else. The registered statement is that more than a quarter of the damage on region-steps holding an opponent falls on opponents that are out of every teammate's view at that step but were seen earlier. The damage on those opponents, minus a quarter of the damage on all occupied region-steps, is +1.35 % [+1.14, +1.59] (`C7-6`) of the intact score with all five feeds and +0.87 % [+0.72, +1.02] (`C7-7`) on the rotation trace (positive: more than a quarter). As point estimates in units of the intact score, the damage is +1.96 % on opponents in view, +2.05 % on opponents seen earlier and −1.24 % on opponents never seen with all five feeds, and +1.10 %, +1.31 % and −0.64 % on the rotation trace. Withholding sightings slightly helps on opponents never seen. The part on opponents seen earlier is 74 % of the net damage on occupied region-steps in both settings, a sum that includes that negative part, and 51 % and 54 % of the damage on opponents in view or seen earlier. That part of the score is what the memory had kept.

**Order of old evidence.** In this condition the frames of the first half of a round change places among themselves, the second half is delivered as recorded, and only the second half is scored, against the intact replay scored on the same steps. An observer without memory is unaffected by construction, so a change shows that the observer uses when things were seen and not only what was seen. The order of old evidence matters: +0.51 % [+0.28, +0.74] (`C7-5a`) with all five feeds and +0.24 % [+0.10, +0.38] (`C7-5b`) on the rotation trace.

**Manipulation checks.** Three outcomes follow from how the conditions are built. They were registered only to show that the interventions took effect and are not counted as findings: withholding sightings hurts (+4.75 % [+4.28, +5.30], `M1`), clearing the memory every two seconds hurts (+10.47 % [+9.64, +11.34], `M2`), and delivering every frame at another frame's time hurts (+10.90 % [+10.08, +11.68], `M3`). The last two put the observer into states it never met in training, so their size mixes the loss of evidence with distribution shift; the matched removal above is the clean test.

![Evidence removal on fixed traces](figures/removal_confirmatory_priv_full_light.png)

**Figure 8. Evidence removal on fixed traces.** The frames each policy bought are replayed to the observer with one intervention. Withholding the frames that showed an opponent is compared with withholding the same number of frames that did not, drawn from the same episodes. *Old frames in shuffled order* permutes the frames of the first half of a round among themselves and scores the second half only, against the intact replay scored on the same steps. Clearing the memory and moving every frame to another frame's time also put the observer in states it never met in training, so those bars mix the loss of evidence with distribution shift.

<details><summary>Table view</summary>

| Trace: intervention | Change in Brier score | 95 % interval | Frames withheld (test split, all maps) |
|:---|---:|---:|---:|
| Rotation, one frame per step: Sightings withheld | +2.78 % | [+2.49, +3.14] | 8,887 |
| Rotation, one frame per step: Same number of other frames withheld | −0.01 % | [−0.0249, −0.0002] | 8,887 |
| Rotation, one frame per step: Random frames withheld | +0.06 % | [+0.03, +0.09] | 8,887 |
| Rotation, one frame per step: Old frames in shuffled order (later steps scored) | +0.24 % | [+0.10, +0.38] |  |
| Rotation, one frame per step: Memory cleared every 8 s | +7.53 % | [+6.28, +8.70] |  |
| Rotation, one frame per step: Memory cleared every 2 s | +11.08 % | [+10.27, +11.95] |  |
| Rotation, one frame per step: Every frame at another frame's time | +6.95 % | [+6.29, +7.60] |  |
| All five feeds: Sightings withheld | +4.75 % | [+4.28, +5.30] | 28,117 |
| All five feeds: Same number of other frames withheld | −0.02 % | [−0.028, −0.003] | 28,117 |
| All five feeds: Random frames withheld | +0.04 % | [+0.02, +0.05] | 28,117 |
| All five feeds: Old frames in shuffled order (later steps scored) | +0.51 % | [+0.28, +0.74] |  |
| All five feeds: Memory cleared every 8 s | +6.75 % | [+5.99, +7.50] |  |
| All five feeds: Memory cleared every 2 s | +10.47 % | [+9.64, +11.34] |  |
| All five feeds: Every frame at another frame's time | +10.90 % | [+10.08, +11.68] |  |

</details>

| ID | Statement fixed before the runs | Pooled | 95 % interval | Rule | Maps | Verdict | Dev. map |
|:---|:---|---:|---:|:---|:---:|:---|---:|
| `C7-2` | All five feeds: withholding the purchased frames that show an opponent hurts more than withholding equally many time-matched frames that show no opponent. | +4.76 % | [+4.29, +5.30] | interval above 0 | 7/7 | **CONFIRMED** | +4.62 % |
| `C7-3` | One frame per step: withholding sightings hurts more than withholding matched frames without a sighting. | +2.80 % | [+2.50, +3.15] | interval above 0 | 7/7 | **CONFIRMED** | +2.85 % |
| `C7-5a` | All five feeds: when the frames of the first half of a round reach the observer in a shuffled order and the second half is delivered as recorded, the score on the second half gets worse. The observer uses when things were seen, not only what was seen. (An observer without memory is unaffected by construction.) | +0.51 % | [+0.28, +0.74] | interval above 0 | 7/7 | **CONFIRMED** | +1.95 % |
| `C7-5b` | One frame per step: the same manipulation makes the score on the second half of a round worse. | +0.24 % | [+0.10, +0.38] | interval above 0 | 7/7 | **CONFIRMED** | +0.64 % |
| `C7-6` | All five feeds: of the damage that withholding sightings does on cells holding an opponent, more than a quarter falls on opponents that are out of every teammate's view at that moment but were seen earlier, i.e. on what the memory had retained. | +1.35 % | [+1.14, +1.59] | interval above 0 | 7/7 | **CONFIRMED** | +1.30 % |
| `C7-7` | One frame per step: of the damage that withholding sightings does on cells holding an opponent, more than a quarter falls on opponents that are out of every teammate's view at that moment but were seen earlier. | +0.87 % | [+0.72, +1.02] | interval above 0 | 7/7 | **CONFIRMED** | +0.88 % |

*Retained-evidence hypotheses. A *cell* in a registered statement is what the rest of this report calls a region-step.*

| ID | Statement fixed before the runs | Pooled | 95 % interval | Rule | Maps | Verdict | Dev. map |
|:---|:---|---:|---:|:---|:---:|:---|---:|
| `M1` | All five feeds: withholding the purchased frames that show an opponent hurts. | +4.75 % | [+4.28, +5.30] | interval above 0 | 7/7 | **CONFIRMED** | +4.58 % |
| `M2` | All five feeds: clearing the memory every two seconds hurts. | +10.47 % | [+9.64, +11.34] | interval above 0 | 7/7 | **CONFIRMED** | +10.79 % |
| `M3` | All five feeds: delivering every frame of a round at another frame's time hurts. The frame of the current step is replaced too, so this says nothing about memory. | +10.90 % | [+10.08, +11.68] | interval above 0 | 7/7 | **CONFIRMED** | +10.94 % |

*Manipulation checks (not counted as findings).*

![Confirmatory maps: how long a sighting stays in the belief](figures/conf_retention_light.png)

**Figure 9. Confirmatory maps: how long a sighting stays in the belief.** Mean probability the observer puts on the region an opponent is really in, grouped by how long ago that opponent last appeared on a frame the policy bought (rotation over living teammates, one frame per step; 37 test matches of 7 maps, thin lines: single maps). Whiskers are 95 % intervals over matches and rounds. The last column holds opponents that never appeared on a purchased frame. The table view adds the main observer with its memory cleared every two seconds. Descriptive; no hypothesis refers to this figure.

<details><summary>Table view</summary>

| Time since last purchased sighting | Opponent-steps | Main observer | Recurrent state only | Main observer, sightings withheld | Main observer, memory cleared every 2 s |
|:---|---:|---:|---:|---:|---:|
| in view now | 9,720 | 0.849 [0.831, 0.865] | 0.179 [0.168, 0.191] | 0.128 [0.120, 0.137] | 0.797 [0.769, 0.822] |
| 0.25 s | 6,623 | 0.576 [0.554, 0.596] | 0.183 [0.173, 0.194] | 0.135 [0.128, 0.144] | 0.453 [0.425, 0.479] |
| 0.5–0.75 s | 9,576 | 0.498 [0.476, 0.518] | 0.181 [0.171, 0.192] | 0.142 [0.135, 0.150] | 0.328 [0.304, 0.348] |
| 1–1.75 s | 14,105 | 0.389 [0.372, 0.406] | 0.179 [0.168, 0.189] | 0.157 [0.149, 0.165] | 0.196 [0.179, 0.212] |
| 2–3.75 s | 21,781 | 0.284 [0.270, 0.297] | 0.175 [0.165, 0.184] | 0.160 [0.152, 0.169] | 0.126 [0.116, 0.137] |
| 4–7.75 s | 32,214 | 0.215 [0.203, 0.227] | 0.167 [0.158, 0.176] | 0.158 [0.150, 0.166] | 0.105 [0.096, 0.114] |
| 8–15.75 s | 43,368 | 0.165 [0.153, 0.176] | 0.153 [0.144, 0.163] | 0.147 [0.138, 0.156] | 0.095 [0.087, 0.103] |
| 16–31.75 s | 51,324 | 0.129 [0.117, 0.141] | 0.131 [0.121, 0.143] | 0.127 [0.117, 0.138] | 0.088 [0.079, 0.097] |
| 32 s or more | 42,762 | 0.102 [0.090, 0.115] | 0.106 [0.093, 0.121] | 0.106 [0.094, 0.119] | 0.077 [0.068, 0.086] |
| never seen | 1,218,932 | 0.268 [0.260, 0.276] | 0.254 [0.247, 0.262] | 0.269 [0.261, 0.277] | 0.194 [0.179, 0.208] |

</details>

The same stored replays show the memory directly. At the step an opponent is on a purchased frame the main observer puts 0.85 on the right region; a quarter of a second later 0.58, after one to two seconds 0.39, after four to eight seconds 0.22, and for opponents it has never been shown 0.27. The observer with a recurrent state only puts 0.18 on the right region at the step of the sighting itself and 0.25 on opponents it has never been shown: its forecast hardly moves when an opponent is in view. This is a description of the trained models, added after the hypothesis list was final and before the freeze, and computed on these maps after their protocol runs; it illustrates the memory results above and carries no verdict of its own.

### The same hypotheses under the secondary metrics

The verdicts use the Brier score for current occupancy. The table repeats the interval test for the 27 hypotheses whose pooled interval satisfies its rule under that metric, with each of the three other scores in its place. A hypothesis listed as an exception is one whose conclusion depends on the metric. The 4 hypotheses on strata are defined for the primary metric only and are left out, as are the manipulation checks.

| Metric | Pooled interval still satisfies the rule | Exceptions (estimate under that metric) |
|:---|---:|:---|
| Log loss, current occupancy | 27 of 27 | none |
| Brier score, one second ahead | 27 of 27 | none |
| Log loss, one second ahead | 27 of 27 | none |

<details><summary>Every hypothesis on every map (table)</summary>

| ID | `de_ancient` | `de_anubis` | `de_cache` | `de_inferno` | `de_mirage` | `de_nuke` | `de_overpass` | Pooled | Maps agreeing |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `C1` | −4.21 % | −4.16 % | −5.15 % | −4.87 % | −4.19 % | −4.45 % | −3.92 % | −4.42 % | 7/7 |
| `C2a-1` | −2.57 % | −3.78 % | −4.78 % | −1.89 % | −3.77 % | −3.53 % | −3.66 % | −3.42 % | 7/7 |
| `C2a-2` | −1.95 % | −3.21 % | −4.17 % | −1.59 % | −3.70 % | −3.92 % | −3.30 % | −3.11 % | 7/7 |
| `C2b-1` | −2.41 % | −3.04 % | −3.08 % | −0.96 % | −3.13 % | −3.57 % | −3.17 % | −2.76 % | 7/7 |
| `C2b-2` | −3.86 % | −4.50 % | −4.40 % | −2.96 % | −4.89 % | −5.26 % | −4.66 % | −4.36 % | 7/7 |
| `C2b-3` | −2.74 % | −2.64 % | −2.08 % | −0.83 % | −2.38 % | −2.74 % | +0.15 % | −1.91 % | 6/7 |
| `C2b-4` | −3.36 % | −3.55 % | −3.01 % | −1.74 % | −3.23 % | −3.64 % | −0.24 % | −2.69 % | 7/7 |
| `C2d-1` | −0.13 % | −0.75 % | −0.91 % | +0.46 % | −0.20 % | +0.18 % | −0.93 % | −0.32 % | 7/7 |
| `C2d-2` | −0.40 % | −0.78 % | −0.71 % | −0.39 % | −0.84 % | −0.04 % | −0.87 % | −0.57 % | 7/7 |
| `C2c-1` | −3.73 % | −5.13 % | −5.32 % | −4.35 % | −4.51 % | −3.74 % | −4.03 % | −4.41 % | 7/7 |
| `C2c-2` | −3.51 % | −4.84 % | −4.97 % | −4.83 % | −4.25 % | −3.62 % | −3.70 % | −4.25 % | 7/7 |
| `C2c-3` | −5.43 % | −5.91 % | −6.76 % | −6.20 % | −6.09 % | −6.13 % | −5.98 % | −6.07 % | 7/7 |
| `C2c-4` | −5.76 % | −5.85 % | −7.37 % | −7.22 % | −6.50 % | −6.99 % | −6.31 % | −6.57 % | 7/7 |
| `C3-1` | 1.09 | 0.23 | 0.67 | 0.50 | 1.02 | 1.47 | 0.77 | 0.72 frames/s | 7/7 |
| `C3-2` | 3.10 | 0.66 | 0.93 | 6.09 | 1.39 | 1.27 | 0.97 | 1.47 frames/s | 6/7 |
| `C4-1` | −1.64 % | −0.99 % | −1.71 % | −1.97 % | −1.92 % | −1.84 % | −1.33 % | −1.63 % | 7/7 |
| `C4-1b` | −1.93 % | −1.27 % | −2.01 % | −2.04 % | −2.28 % | −2.18 % | −1.87 % | −1.94 % | 7/7 |
| `C4-2` | −1.59 % | −1.13 % | −2.18 % | −1.61 % | −1.95 % | −1.93 % | −1.57 % | −1.70 % | 7/7 |
| `C4-3` | −6.24 % | −6.62 % | −6.28 % | −6.31 % | −6.58 % | −6.92 % | −5.92 % | −6.41 % | 7/7 |
| `C5-1` | −0.04 % | +0.13 % | −0.31 % | −0.24 % | −0.11 % | −0.06 % | +0.19 % | −0.06 % | 7/7 |
| `C5-2` | −1.84 % | −1.64 % | −2.82 % | −1.91 % | −1.93 % | −1.36 % | −1.40 % | −1.84 % | 7/7 |
| `C5-3` | −0.47 % | −0.36 % | −0.58 % | −0.42 % | −0.51 % | −0.71 % | −0.06 % | −0.44 % | 7/7 |
| `C5-4` | +0.30 % | +0.51 % | +0.35 % | +0.25 % | +0.41 % | +0.27 % | +0.69 % | +0.40 % | 7/7 |
| `C6-1` | −1.95 % | −3.95 % | −2.82 % | −2.80 % | −1.42 % | +0.11 % | −1.33 % | −2.05 % | 6/7 |
| `C6-2` | −1.14 % | −0.68 % | −1.71 % | −0.12 % | −1.38 % | −1.21 % | −1.18 % | −1.05 % | 7/7 |
| `C7-2` | +4.16 % | +3.36 % | +6.40 % | +3.83 % | +5.29 % | +5.73 % | +4.78 % | +4.76 % | 7/7 |
| `C7-3` | +2.38 % | +2.02 % | +3.88 % | +2.38 % | +2.86 % | +3.26 % | +2.90 % | +2.80 % | 7/7 |
| `C7-5a` | +0.28 % | +0.99 % | +0.12 % | +1.08 % | +0.51 % | +0.38 % | +0.15 % | +0.51 % | 7/7 |
| `C7-5b` | +0.16 % | +0.24 % | +0.16 % | +0.21 % | +0.44 % | +0.44 % | +0.01 % | +0.24 % | 7/7 |
| `C7-6` | +0.81 % | +0.99 % | +2.42 % | +0.98 % | +1.73 % | +0.97 % | +1.65 % | +1.35 % | 7/7 |
| `C7-7` | +0.60 % | +0.61 % | +1.55 % | +0.63 % | +1.12 % | +0.59 % | +1.04 % | +0.87 % | 7/7 |
| `M1` | +4.12 % | +3.35 % | +6.40 % | +3.80 % | +5.28 % | +5.71 % | +4.79 % | +4.75 % | 7/7 |
| `M2` | +10.99 % | +13.20 % | +10.37 % | +11.75 % | +7.86 % | +10.76 % | +8.01 % | +10.47 % | 7/7 |
| `M3` | +10.59 % | +10.87 % | +10.04 % | +13.01 % | +10.03 % | +12.32 % | +9.27 % | +10.90 % | 7/7 |

</details>

Point estimates of every hypothesis on each confirmatory map, in the units of its pooled statistic (per cent for relative differences, frames per second for the two frame-efficiency statements). A map has five or six test matches, so a single cell is a noisy estimate; the verdicts rest on the pooled interval and on how many maps agree in direction.

<details><summary>All pooled scores (table)</summary>

| Configuration | Frames/s bought | Brier now | Log loss now | Brier +1 s | Log loss +1 s | Frames delivered per step |
|:---|---:|---:|---:|---:|---:|---:|
| Side-and-time prior (no frames) | 0 | 0.04224 | 0.16086 | 0.04282 | 0.16298 | 0.00 |
| Main observer, no frames | 0 | 0.04204 | 0.16036 | 0.04256 | 0.16234 | 0.00 |
| Main observer, one fixed feed | 4 | 0.04082 | 0.15295 | 0.04156 | 0.15572 | 0.78 |
| Main observer, one feed, switch when its player dies | 4 | 0.04048 | 0.15109 | 0.04132 | 0.15423 | 0.99 |
| Main observer, random living teammate | 4 | 0.03948 | 0.14492 | 0.04044 | 0.14847 | 0.99 |
| Main observer, follow the last sighting | 4 | 0.03924 | 0.14389 | 0.04028 | 0.14769 | 0.99 |
| Main observer, rotation over living teammates | 4 | 0.03933 | 0.14413 | 0.04032 | 0.14779 | 0.99 |
| Main observer, rotation over living teammates, two frames per step | 8 | 0.03902 | 0.14301 | 0.04017 | 0.14714 | 1.90 |
| Main observer, all five feeds | 20 | 0.03869 | 0.14162 | 0.03998 | 0.14620 | 3.85 |
| Main observer, visibility oracle (hindsight) | 4 | 0.03866 | 0.14185 | 0.03997 | 0.14647 | 0.99 |
| Main observer, clairvoyant one-step query (hindsight) | 4 | 0.03621 | 0.13351 | 0.03772 | 0.13859 | 0.82 |
| Main observer, gain selector | 4 | 0.03930 | 0.14416 | 0.04033 | 0.14791 | 0.99 |
| Main observer, gain selector, first scorer design | 4 | 0.03963 | 0.14578 | 0.04056 | 0.14922 | 0.99 |
| Main observer, MVSelect port | 4 | 0.04004 | 0.14817 | 0.04092 | 0.15145 | 0.99 |
| Main observer, scheduler port (re-acquisition reward) | 4 | 0.03948 | 0.14508 | 0.04046 | 0.14867 | 0.99 |
| Main observer fine-tuned for all five feeds, all five feeds | 20 | 0.03853 | 0.14106 | 0.03986 | 0.14574 | 3.85 |
| Main observer fine-tuned for the rotation, rotation over living teammates | 4 | 0.03929 | 0.14392 | 0.04028 | 0.14757 | 0.99 |
| Evidence memory only, rotation over living teammates | 4 | 0.03946 | 0.14442 | 0.04047 | 0.14813 | 0.99 |
| Evidence memory only, all five feeds | 20 | 0.03891 | 0.14246 | 0.04020 | 0.14700 | 3.85 |
| Main observer without the hand-written memory start, rotation over living teammates | 4 | 0.03967 | 0.14534 | 0.04047 | 0.14840 | 0.99 |
| Main observer without the hand-written memory start, all five feeds | 20 | 0.03936 | 0.14388 | 0.04026 | 0.14730 | 3.85 |
| Recurrent state only, rotation over living teammates | 4 | 0.04044 | 0.14857 | 0.04101 | 0.15089 | 0.99 |
| Recurrent state only, all five feeds | 20 | 0.04045 | 0.14844 | 0.04103 | 0.15081 | 3.85 |
| No memory, rotation over living teammates | 4 | 0.04072 | 0.15202 | 0.04137 | 0.15445 | 0.99 |
| No memory, all five feeds | 20 | 0.03993 | 0.14724 | 0.04073 | 0.15013 | 3.85 |
| Persistence rule, rotation over living teammates | 4 | 0.04114 | 0.15667 | 0.04224 | 0.16047 | 0.99 |
| Persistence rule, all five feeds | 20 | 0.04041 | 0.15405 | 0.04182 | 0.15882 | 3.85 |
| Transition filter, rotation over living teammates | 4 | 0.04187 | 0.15692 | 0.04278 | 0.16040 | 0.99 |
| Transition filter, all five feeds | 20 | 0.04141 | 0.15398 | 0.04245 | 0.15803 | 3.85 |
| Main observer, rotation over living teammates, every 32 steps | 0.13 | 0.04144 | 0.15617 | 0.04199 | 0.15839 | 0.03 |
| Main observer, rotation over living teammates, every 16 steps | 0.26 | 0.04107 | 0.15373 | 0.04165 | 0.15608 | 0.06 |
| Main observer, rotation over living teammates, every 8 steps | 0.51 | 0.04064 | 0.15088 | 0.04127 | 0.15343 | 0.12 |
| Main observer, rotation over living teammates, every 4 steps | 1.01 | 0.04019 | 0.14834 | 0.04090 | 0.15115 | 0.24 |
| Main observer, rotation over living teammates, every 2 steps | 2 | 0.03972 | 0.14588 | 0.04055 | 0.14906 | 0.49 |

</details>

Pooled scores of every configuration that enters a hypothesis.

## Two more training runs on every map

**EXPLORATORY** The protocol gave every confirmatory map one training run, with seed 0. The intervals of the registered analysis resample matches and rounds while the trained models stay fixed: they say how far the test data carry, and nothing about what another training run would have produced. The plan asks for three training seeds for the final comparison. After the registered results had been read, the registered command was therefore run again on every confirmatory map with two other seeds (1 and 2): 14 runs with the frozen code, their rows stored apart from the registered ones. A seed changes the initialisation and the batch order of every trained network (the observer, its six variants and the four learned selectors) and the random draws of the evidence-removal conditions. The prior and the classical trackers have no seed. The hand-written policies (rotation, random choice, fixed feed, follow the last sighting) choose the same frames with every seed; only the observer that reads those frames was trained again. Below, *seed 1* and *seed 2* each stand for seven runs, one per map; *seed 0* is the registered set.

How these runs would be analysed and read was written to the ledger before the first of them started (`reports/ledger_notes.md`), and the analysis was run once, when all of them were stored (`scripts/exploratory_seed_replication.py`). Because the runs were decided with the registered results in view, they are an exploratory replication: no registered verdict changes, whatever they show.

**Each new seed alone.** Every statement was evaluated again on the rows of one new seed with the functions of the frozen analysis: the pooled interval over the seven maps, and at least six of them agreeing. A registered verdict counts as repeated when both new seeds give it. Analysed alone by the registered rule, both new seeds gave the registered verdict for 32 of the 34 statements. The others: `C2d-1` (Full memory vs evidence memory only, one frame per step): seed 0 (registered) −0.32 % [−0.56, −0.09], confirmed; seed 1 −0.32 % [−0.59, −0.04], 5 of 7 maps, inconclusive; seed 2 +0.31 % [+0.09, +0.54], 7 of 7 maps, confirmed; `C2d-2` (Full memory vs evidence memory only, all five feeds): seed 0 (registered) −0.57 % [−0.76, −0.37], confirmed; seed 1 −0.62 % [−0.90, −0.33], 5 of 7 maps, inconclusive; seed 2 +0.04 % [−0.19, +0.27], 7 of 7 maps, confirmed.

**All seeds together.** For the figure and the table below, the per-episode scores of the three training runs of every map were averaged, and the bootstrap resamples the training seeds along with matches and rounds; for the matched frame rates and the strata statistics it holds the trained models fixed. The specification fixed the statistics of this form and no verdict for it. Read by the registered rule all the same, these intervals give the registered verdict for all 34 statements. Between the three seeds, the pooled estimates of the 32 statements that are relative differences vary with a standard deviation of 0.06 percentage points in the median; the seed matters most for `M2` (0.91) and `C2d-2` (0.37). The sign of the estimate differs between seeds for `C2d-1` and `C2d-2`.

Three of the statements claim equivalence within ±1 %, a margin that a shift between training runs could have crossed. Their estimates with seeds 0, 1 and 2: `C2d-1` −0.32 %, −0.32 % and +0.31 % (not confirmed with every seed); `C2d-2` −0.57 %, −0.62 % and +0.04 % (not confirmed with every seed); `C5-1` −0.06 %, −0.02 % and −0.13 %. The registered rule does not confirm each of them with every seed alone.

![Three training runs per map: each statement with all seeds together and with every seed alone](figures/forest_seed_replication_priv_full_light.png)

**Figure 10. Three training runs per map: each statement with all seeds together and with every seed alone.** Large marker and bar: the estimate from the three seeds together with its 95 % interval, which resamples matches, rounds and training seeds (strata statistics: trained models fixed). Small grey dots: the pooled estimate of each seed alone. The mark at the right is the verdict the registered rule would give the seeds together, followed by the number of seeds that alone give the registered verdict. The dashed lines are the bounds the registered statements use (−5 % for the headroom, ±1 % for equivalence). Manipulation checks and the two matched frame rates are in the table only. For `C6-1`, `C6-2`, `C7-6` and `C7-7` the value is the weighted sum of strata contributions that the statement registers, with the sign the statement defines. Exploratory.

<details><summary>Table view</summary>

| Statement | All seeds | 95 % interval | Each seed alone | SD |
|:---|---:|---:|---:|---:|
| C1 All five feeds vs a single feed | −4.31 % | [−4.67, −3.95] | −4.42 %, −4.21 %, −4.29 % | 0.11 % |
| C2a-1 Memory vs no memory, one frame per step | −3.46 % | [−3.80, −3.12] | −3.42 %, −3.44 %, −3.52 % | 0.06 % |
| C2a-2 Memory vs no memory, all five feeds | −3.20 % | [−3.63, −2.78] | −3.11 %, −3.07 %, −3.40 % | 0.18 % |
| C2b-1 Full memory vs recurrent state only, one frame per step | −2.89 % | [−3.29, −2.50] | −2.76 %, −2.89 %, −3.02 % | 0.13 % |
| C2b-2 Full memory vs recurrent state only, all five feeds | −4.44 % | [−4.90, −4.01] | −4.36 %, −4.40 %, −4.57 % | 0.11 % |
| C2b-3 Evidence memory without its hand-written start vs recurrent state only, one frame per step | −1.96 % | [−2.28, −1.63] | −1.91 %, −2.04 %, −1.93 % | 0.07 % |
| C2b-4 Evidence memory without its hand-written start vs recurrent state only, all five feeds | −2.62 % | [−3.00, −2.24] | −2.69 %, −2.61 %, −2.56 % | 0.07 % |
| C2d-1 Full memory vs evidence memory only, one frame per step | −0.11 % | [−0.48, +0.29] | −0.32 %, −0.32 %, +0.31 % | 0.37 % |
| C2d-2 Full memory vs evidence memory only, all five feeds | −0.39 % | [−0.74, +0.02] | −0.57 %, −0.62 %, +0.04 % | 0.37 % |
| C2c-1 Learned observer vs persistence rule, one frame per step | −4.42 % | [−4.83, −4.00] | −4.41 %, −4.40 %, −4.45 % | 0.03 % |
| C2c-2 Learned observer vs persistence rule, all five feeds | −4.29 % | [−4.73, −3.85] | −4.25 %, −4.28 %, −4.35 % | 0.05 % |
| C2c-3 Learned observer vs transition filter, one frame per step | −6.08 % | [−6.50, −5.66] | −6.07 %, −6.06 %, −6.11 % | 0.03 % |
| C2c-4 Learned observer vs transition filter, all five feeds | −6.61 % | [−7.11, −6.12] | −6.57 %, −6.59 %, −6.66 % | 0.05 % |
| C4-1 All five feeds vs rotation, one frame per step | −1.66 % | [−1.86, −1.46] | −1.63 %, −1.67 %, −1.68 % | 0.03 % |
| C4-1b All five feeds vs rotation, each with an observer fine-tuned for it | −1.96 % | [−2.18, −1.74] | −1.94 %, −1.91 %, −2.02 % | 0.06 % |
| C4-2 Visibility oracle vs rotation | −1.75 % | [−1.94, −1.55] | −1.70 %, −1.79 %, −1.77 % | 0.04 % |
| C4-3 Clairvoyant one-frame query vs all five feeds | −6.28 % | [−6.53, −5.98] | −6.41 %, −6.27 %, −6.14 % | 0.14 % |
| C5-1 Gain selector vs rotation | −0.07 % | [−0.19, +0.05] | −0.06 %, −0.02 %, −0.13 % | 0.05 % |
| C5-2 Gain selector vs adapted MVSelect | −1.78 % | [−2.01, −1.54] | −1.84 %, −1.76 %, −1.74 % | 0.05 % |
| C5-3 Gain selector vs adapted camera scheduler | −0.41 % | [−0.56, −0.26] | −0.44 %, −0.31 %, −0.47 % | 0.09 % |
| C5-4 Random coverage vs rotation | +0.40 % | [+0.27, +0.54] | +0.40 %, +0.40 %, +0.41 % | 0.00 % |
| C6-1 Rotation vs prior: opponents never seen against opponents seen within 2 s | −2.04 % | [−2.64, −1.40] | −2.05 %, −2.06 %, −2.00 % | 0.03 % |
| C6-2 All five vs rotation: opponents seen within 2 s against all other opponents | −1.16 % | [−1.40, −0.94] | −1.05 %, −1.17 %, −1.27 % | 0.11 % |
| C7-2 Sightings withheld vs matched frames withheld, all five feeds | +4.81 % | [+4.35, +5.35] | +4.76 %, +4.86 %, +4.81 % | 0.05 % |
| C7-3 Sightings withheld vs matched frames withheld, one frame per step | +2.83 % | [+2.52, +3.18] | +2.80 %, +2.86 %, +2.82 % | 0.03 % |
| C7-5a Old frames in a shuffled order, all five feeds | +0.35 % | [+0.16, +0.57] | +0.51 %, +0.34 %, +0.19 % | 0.16 % |
| C7-5b Old frames in a shuffled order, one frame per step | +0.22 % | [+0.09, +0.33] | +0.24 %, +0.23 %, +0.17 % | 0.04 % |
| C7-6 Damage on opponents out of view, sightings withheld, all five feeds | +1.50 % | [+1.32, +1.70] | +1.35 %, +1.52 %, +1.61 % | 0.13 % |
| C7-7 Damage on opponents out of view, sightings withheld, one frame per step | +0.95 % | [+0.83, +1.09] | +0.87 %, +0.98 %, +1.01 % | 0.07 % |

</details>

| ID | Comparison | Seed 0 (registered) | Seed 1 | Seed 2 | All seeds | 95 % interval | SD | Verdict of each seed alone |
|:---|:---|---:|---:|---:|---:|---:|---:|:---|
| `C1` | All five feeds vs a single feed | −4.42 % | −4.21 % | −4.29 % | −4.31 % | [−4.67, −3.95] | 0.11 % | **CONFIRMED** with every seed |
| `C2a-1` | Memory vs no memory, one frame per step | −3.42 % | −3.44 % | −3.52 % | −3.46 % | [−3.80, −3.12] | 0.06 % | **CONFIRMED** with every seed |
| `C2a-2` | Memory vs no memory, all five feeds | −3.11 % | −3.07 % | −3.40 % | −3.20 % | [−3.63, −2.78] | 0.18 % | **CONFIRMED** with every seed |
| `C2b-1` | Full memory vs recurrent state only, one frame per step | −2.76 % | −2.89 % | −3.02 % | −2.89 % | [−3.29, −2.50] | 0.13 % | **CONFIRMED** with every seed |
| `C2b-2` | Full memory vs recurrent state only, all five feeds | −4.36 % | −4.40 % | −4.57 % | −4.44 % | [−4.90, −4.01] | 0.11 % | **CONFIRMED** with every seed |
| `C2b-3` | Evidence memory without its hand-written start vs recurrent state only, one frame per step | −1.91 % | −2.04 % | −1.93 % | −1.96 % | [−2.28, −1.63] | 0.07 % | **CONFIRMED** with every seed |
| `C2b-4` | Evidence memory without its hand-written start vs recurrent state only, all five feeds | −2.69 % | −2.61 % | −2.56 % | −2.62 % | [−3.00, −2.24] | 0.07 % | **CONFIRMED** with every seed |
| `C2d-1` | Full memory vs evidence memory only, one frame per step | −0.32 % | −0.32 % | +0.31 % | −0.11 % | [−0.48, +0.29] | 0.37 % | seed 0 confirmed · seed 1 inconclusive · seed 2 confirmed |
| `C2d-2` | Full memory vs evidence memory only, all five feeds | −0.57 % | −0.62 % | +0.04 % | −0.39 % | [−0.74, +0.02] | 0.37 % | seed 0 confirmed · seed 1 inconclusive · seed 2 confirmed |
| `C2c-1` | Learned observer vs persistence rule, one frame per step | −4.41 % | −4.40 % | −4.45 % | −4.42 % | [−4.83, −4.00] | 0.03 % | **CONFIRMED** with every seed |
| `C2c-2` | Learned observer vs persistence rule, all five feeds | −4.25 % | −4.28 % | −4.35 % | −4.29 % | [−4.73, −3.85] | 0.05 % | **CONFIRMED** with every seed |
| `C2c-3` | Learned observer vs transition filter, one frame per step | −6.07 % | −6.06 % | −6.11 % | −6.08 % | [−6.50, −5.66] | 0.03 % | **CONFIRMED** with every seed |
| `C2c-4` | Learned observer vs transition filter, all five feeds | −6.57 % | −6.59 % | −6.66 % | −6.61 % | [−7.11, −6.12] | 0.05 % | **CONFIRMED** with every seed |
| `C3-1` | Frames per second to match the persistence rule fed all five feeds | 0.72 frames/s | 0.66 frames/s | 0.65 frames/s | 0.68 frames/s | [0.51, 0.90] † | 0.04 frames/s | **CONFIRMED** with every seed |
| `C3-2` | Frames per second to match the memoryless observer fed all five feeds | 1.47 frames/s | 1.47 frames/s | 1.21 frames/s | 1.37 frames/s | [1.13, 1.66] † | 0.15 frames/s | **CONFIRMED** with every seed |
| `C4-1` | All five feeds vs rotation, one frame per step | −1.63 % | −1.67 % | −1.68 % | −1.66 % | [−1.86, −1.46] | 0.03 % | **CONFIRMED** with every seed |
| `C4-1b` | All five feeds vs rotation, each with an observer fine-tuned for it | −1.94 % | −1.91 % | −2.02 % | −1.96 % | [−2.18, −1.74] | 0.06 % | **CONFIRMED** with every seed |
| `C4-2` | Visibility oracle vs rotation | −1.70 % | −1.79 % | −1.77 % | −1.75 % | [−1.94, −1.55] | 0.04 % | **CONFIRMED** with every seed |
| `C4-3` | Clairvoyant one-frame query vs all five feeds | −6.41 % | −6.27 % | −6.14 % | −6.28 % | [−6.53, −5.98] | 0.14 % | **CONFIRMED** with every seed |
| `C5-1` | Gain selector vs rotation | −0.06 % | −0.02 % | −0.13 % | −0.07 % | [−0.19, +0.05] | 0.05 % | **CONFIRMED** with every seed |
| `C5-2` | Gain selector vs adapted MVSelect | −1.84 % | −1.76 % | −1.74 % | −1.78 % | [−2.01, −1.54] | 0.05 % | **CONFIRMED** with every seed |
| `C5-3` | Gain selector vs adapted camera scheduler | −0.44 % | −0.31 % | −0.47 % | −0.41 % | [−0.56, −0.26] | 0.09 % | **CONFIRMED** with every seed |
| `C5-4` | Random coverage vs rotation | +0.40 % | +0.40 % | +0.41 % | +0.40 % | [+0.27, +0.54] | 0.00 % | **CONFIRMED** with every seed |
| `C6-1` | Rotation vs prior: opponents never seen against opponents seen within 2 s | −2.05 % | −2.06 % | −2.00 % | −2.04 % | [−2.64, −1.40] † | 0.03 % | **CONFIRMED** with every seed |
| `C6-2` | All five vs rotation: opponents seen within 2 s against all other opponents | −1.05 % | −1.17 % | −1.27 % | −1.16 % | [−1.40, −0.94] † | 0.11 % | **CONFIRMED** with every seed |
| `C7-2` | Sightings withheld vs matched frames withheld, all five feeds | +4.76 % | +4.86 % | +4.81 % | +4.81 % | [+4.35, +5.35] | 0.05 % | **CONFIRMED** with every seed |
| `C7-3` | Sightings withheld vs matched frames withheld, one frame per step | +2.80 % | +2.86 % | +2.82 % | +2.83 % | [+2.52, +3.18] | 0.03 % | **CONFIRMED** with every seed |
| `C7-5a` | Old frames in a shuffled order, all five feeds | +0.51 % | +0.34 % | +0.19 % | +0.35 % | [+0.16, +0.57] | 0.16 % | **CONFIRMED** with every seed |
| `C7-5b` | Old frames in a shuffled order, one frame per step | +0.24 % | +0.23 % | +0.17 % | +0.22 % | [+0.09, +0.33] | 0.04 % | **CONFIRMED** with every seed |
| `C7-6` | Damage on opponents out of view, sightings withheld, all five feeds | +1.35 % | +1.52 % | +1.61 % | +1.50 % | [+1.32, +1.70] † | 0.13 % | **CONFIRMED** with every seed |
| `C7-7` | Damage on opponents out of view, sightings withheld, one frame per step | +0.87 % | +0.98 % | +1.01 % | +0.95 % | [+0.83, +1.09] † | 0.07 % | **CONFIRMED** with every seed |
| `M1` | Sightings withheld vs intact, all five feeds | +4.75 % | +4.84 % | +4.80 % | +4.80 % | [+4.33, +5.34] | 0.05 % | **CONFIRMED** with every seed |
| `M2` | Memory cleared every 2 s vs intact, all five feeds | +10.47 % | +9.50 % | +8.65 % | +9.54 % | [+8.27, +10.72] | 0.91 % | **CONFIRMED** with every seed |
| `M3` | All frames in a shuffled order vs intact, all five feeds | +10.90 % | +10.54 % | +10.49 % | +10.64 % | [+9.87, +11.37] | 0.22 % | **CONFIRMED** with every seed |

*Every registered statement with three training runs per confirmatory map. Seed 0 is the registered one; each seed's column holds its estimate pooled over the maps, and the last column the verdict the registered rule gives each seed alone. *All seeds*: per-episode scores averaged over the seeds, with an interval that resamples matches, rounds and training seeds († matched frame rates and strata statistics: the trained models are held fixed). *SD*: standard deviation of the seeds' pooled estimates. Exploratory; the registered verdicts are those of the confirmatory section.*

**The hand-written rule.** In the registered run the rule that follows the last sighting beat the rotation, and an exploratory contrast put it ahead of the learned selector. Both statements rested on one training run per map and on small differences. Before the new runs started it was fixed that each statement counts as repeated only if the interval of every seed alone lies on the same side of zero. By the reading fixed before these runs, the rule's advantage over the rotation is repeated with every training seed; its lead over the learned selector is not, and depends on the training run. Under the other scores the gain selector stands, with all seeds together, at +0.21 % [+0.06, +0.38] (log loss), +0.11 % [−0.01, +0.23] (Brier score one second ahead), +0.16 % [+0.02, +0.32] (log loss one second ahead) relative to the rule.

| Contrast (Brier score, one frame per step) | Seed 0 (registered) | Seed 1 | Seed 2 | All seeds, seeds resampled | SD |
|:---|---:|---:|---:|---:|---:|
| Hand-written rule against the rotation | −0.23 % [−0.33, −0.12] | −0.24 % [−0.35, −0.14] | −0.22 % [−0.34, −0.11] | −0.23 % [−0.34, −0.13] | 0.01 % |
| Gain selector against the hand-written rule | +0.17 % [+0.03, +0.30] | +0.22 % [+0.08, +0.37] | +0.09 % [−0.04, +0.23] | +0.16 % [+0.03, +0.29] | 0.06 % |
| Gain selector against the rotation (the comparison of `C5-1`) | −0.06 % [−0.19, +0.07] | −0.02 % [−0.15, +0.11] | −0.13 % [−0.27, +0.01] | −0.07 % [−0.19, +0.05] | 0.05 % |
| Hand-written rule against the scheduler port | −0.61 % [−0.78, −0.44] | −0.53 % [−0.69, −0.38] | −0.57 % [−0.73, −0.42] | −0.57 % [−0.71, −0.43] | 0.04 % |

*The contrasts of the hand-written rule with every training seed: relative difference of the pooled Brier score with its 95 % interval, the trained models held fixed within a seed. Negative: the first-named policy is better. Descriptive and exploratory; the protocol registers no statement on the rule. The last two rows were not named in the specification and are shown for context.*

<details><summary>Every one-frame policy against the rotation, with every training seed (table; not named in the specification, shown for context)</summary>

| Policy | Seed 0 (registered) | Seed 1 | Seed 2 | All seeds | 95 % interval, seeds resampled | SD |
|:---|---:|---:|---:|---:|---:|---:|
| Gain selector | −0.06 % | −0.02 % | −0.13 % | −0.07 % | [−0.19, +0.05] | 0.05 % |
| Gain selector, first scorer design | +0.77 % | +0.72 % | +0.66 % | +0.72 % | [+0.57, +0.87] | 0.06 % |
| MVSelect port | +1.81 % | +1.77 % | +1.64 % | +1.74 % | [+1.50, +1.97] | 0.09 % |
| Scheduler port (Sharma et al.) | +0.38 % | +0.29 % | +0.35 % | +0.34 % | [+0.21, +0.48] | 0.05 % |
| Follow the last sighting (hand-written) | −0.23 % | −0.24 % | −0.22 % | −0.23 % | [−0.34, −0.13] | 0.01 % |
| Random living teammate | +0.40 % | +0.40 % | +0.41 % | +0.40 % | [+0.27, +0.54] | 0.00 % |
| Rotation over all five slots, dead ones included | +0.26 % | +0.28 % | +0.33 % | +0.29 % | [+0.16, +0.44] | 0.04 % |
| One feed, next teammate when its player dies | +2.92 % | +2.66 % | +2.73 % | +2.77 % | [+2.45, +3.10] | 0.14 % |
| One fixed feed | +3.79 % | +3.52 % | +3.63 % | +3.65 % | [+3.29, +4.01] | 0.14 % |
| Visibility oracle (hindsight) | −1.70 % | −1.79 % | −1.77 % | −1.75 % | [−1.94, −1.55] | 0.04 % |
| Clairvoyant one-step query (hindsight) | −7.94 % | −7.83 % | −7.72 % | −7.83 % | [−8.12, −7.52] | 0.11 % |

</details>

**The continuation target.** The plan's continuation target (5 % better than the strongest adapted learned selector and than the rotation, log loss not worse) was not met with any seed. Gain selector against the strongest adapted learned selector: seed 0 −0.44 % [−0.61, −0.27]; seed 1 −0.31 % [−0.48, −0.15]; seed 2 −0.47 % [−0.65, −0.31]. Against the rotation: seed 0 −0.06 % [−0.19, +0.07]; seed 1 −0.02 % [−0.15, +0.11]; seed 2 −0.13 % [−0.27, +0.01]. With all seeds together (the strongest baseline chosen per map by its validation score averaged over the seeds; training seeds resampled): −0.41 % [−0.56, −0.26] against the strongest adapted learned selector and −0.07 % [−0.19, +0.05] against the rotation; in this form the target is not met.

**Checks.** Each of the 14 new runs stores, for its seed, the same 110 rows as the registered run of its map, all written by the frozen code (identity `da134a736845498b`), between 2026-12-02 16:37:12 and 2026-12-02 21:07:09. The prior and the tuned classical trackers have no seed. The new runs recomputed them, tuning included, and chose the registered parameters; their test Brier scores agree with the registered ones to within 3.0e-11. The analysis uses the registered rows. Recomputed by the replication script, seed 0 gives the registered estimates and interval ends (the statements, the continuation target and the two contrasts of the hand-written rule) exactly and every registered verdict.

**What this does not cover.** The positive control and the visual track were not trained again and rest on one run each. The new runs share the training data, the test matches and every design choice with the registered ones, so they measure the luck of initialisation and batch order and nothing else. Three seeds are few: the seed level of the intervals above rests on three draws, and a standard deviation of three values is itself uncertain.

## The visual track: the same task from pixels

Everything above replaced a purchased frame by labels of what it shows. This section replaces the labels by the frame itself: 448 × 252 JPEG frames of the player's view without interface, upsampled to 672 × 378 and read by a frozen DINOv2 ViT-S/14 and a small adapter that was trained on the map's training matches. Observers, selectors, budgets, splits and scores are unchanged. Frames exist for two maps: the development map, where this track was built, and one confirmatory map, where a separate list of hypotheses was fixed before any observer or policy was run on its frames.

### How well a single frame can be read

| Input of the frozen encoder | Opponent visible: AUROC | Average precision | Recall at 1 % false alarms | Recall at 5 % | Opponent's region, top 1 | Own region, top 1 | Encoder, ms per frame |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 224 × 224, 16 pooled tokens | 0.839 | 0.533 | 18 % | 38 % | 22 % | 81 % | 0.4 |
| 448 × 252, 16 pooled tokens | 0.853 | 0.566 | 20 % | 42 % | 22 % | 81 % | 1.0 |
| 448 × 252, all 576 patch tokens | 0.892 | 0.646 | 24 % | 53 % | 21 % | 80 % | 2.5 |
| 448 × 252 upsampled to 672 × 378, all 1,296 patch tokens (used) | 0.903 | 0.691 | 31 % | 59 % | 21 % | 80 % | 2.3 |
| frames stored at 896 × 504, all 2,304 patch tokens | 0.918 | 0.729 | 38 % | 63 % | 28 % | 82 % | 4.7 |

*Perception pilot on six `de_dust2` matches: a small adapter on the frozen DINOv2 ViT-S/14 was trained on 53,184 frames and scored on 2,184 held-out frames with a visible opponent and 12,000 without. The first four score columns ask whether a frame shows an opponent at all; *opponent's region* asks whether the region of a visible opponent is ranked first among the 64. The held-out sample is enriched: 15 % of its frames show an opponent, against 2.0 % of the frames in play on this map, so the average precision is higher than a detector would reach on frames as they come; AUROC and the recall columns do not depend on that mix. Encoder time is per frame in batches on the RTX 4070 Ti, without decoding; it was measured once per variant inside the pilot's own loop, and two variants with the same encoder input differ by a factor of 2.6, so the column gives an order of magnitude and no more. The cost section times the pipeline that was used.*

Keeping all patch tokens matters more than the size of the input at the sizes tested (AUROC 0.839 to 0.853 for the larger input with 16 pooled tokens, 0.853 to 0.892 for all patch tokens of the same input), and no tested variant reads a frame as the labels do: opponents are small, often partly hidden, and the encoder was not trained for this game. The variant used upsamples the stored frame to 672 × 378 pixels. Storing frames at twice the side length reads better still (last row), at four times the storage for more than two million frames per map, which this machine could not hold for two maps.

| Frames | Opponent visible: AUROC | Recall at 1 % false alarms | Recall at 5 % | Opponent's region, top 1 | Top 5 | Own region, top 1 | Median heading error |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `de_dust2`, training matches (cross-fitted) | 0.928 | 41 % | 68 % | 36 % | 78 % | 88 % | 6.0° |
| `de_dust2`, validation matches | 0.928 | 38 % | 67 % | 38 % | 81 % | 88 % | 6.0° |
| `de_mirage`, training matches (cross-fitted) | 0.927 | 38 % | 67 % | 35 % | 78 % | 85 % | 6.7° |
| `de_mirage`, validation matches | 0.926 | 35 % | 66 % | 34 % | 79 % | 85 % | 6.8° |

*Quality of the adapters that produce the evidence tokens of the visual track (mean of the two folds). Training matches are scored by the adapter that did not see them, which is also how their cached features were made. The label tokens of the privileged track are correct by construction on every one of these columns.*

### Development map

| Contrast (relative difference in Brier score) | Video frames | Label tokens |
|:---|---:|---:|
| **Evidence** |  |  |
| One frame per step vs the prior | −5.03 % [−6.39, −3.82] | −7.03 % [−8.59, −5.68] |
| All five feeds vs the prior | −4.95 % [−6.30, −3.81] | −8.36 % [−9.99, −6.99] |
| All five feeds vs the rotation | +0.08 % [−0.24, +0.39] | −1.44 % [−1.86, −1.06] |
| **Memory** |  |  |
| Main observer vs no memory, rotation | −2.48 % [−3.31, −1.83] | −3.79 % [−4.70, −3.06] |
| Main observer vs no memory, all five | −0.76 % [−1.42, −0.09] | −3.22 % [−3.95, −2.50] |
| Main observer vs recurrent state only, rotation | −1.10 % [−1.69, −0.55] | −2.54 % [−3.20, −1.89] |
| Main observer vs evidence memory only, rotation | −0.40 % [−0.79, +0.02] | +0.36 % [+0.03, +0.72] |
| Main observer vs persistence rule, rotation | −4.87 % [−6.20, −3.74] | −4.40 % [−5.81, −3.10] |
| Main observer vs transition filter, rotation | −4.32 % [−5.36, −3.40] | −4.38 % [−5.48, −3.31] |
| **Selection, one frame per step** |  |  |
| Gain selector vs the rotation | −0.04 % [−0.28, +0.21] | −0.01 % [−0.29, +0.26] |
| MVSelect port vs the rotation | +1.23 % [+0.65, +1.91] | +2.25 % [+1.64, +2.94] |
| Scheduler port vs the rotation | +0.18 % [−0.08, +0.38] | +0.39 % [+0.08, +0.69] |
| Follow the last sighting vs the rotation | +0.01 % [−0.16, +0.18] | −0.12 % [−0.31, +0.06] |
| Visibility oracle vs the rotation (hindsight) | −0.22 % [−0.45, +0.01] | −1.71 % [−2.19, −1.34] |
| Clairvoyant query vs the rotation (hindsight) | −8.41 % [−9.06, −7.78] | −7.64 % [−8.35, −6.97] |
| **Evidence removal** |  |  |
| Sightings withheld vs intact, rotation | +0.30 % [+0.17, +0.47] | +2.93 % [+2.46, +3.50] |
| Matched frames withheld vs intact, rotation | −0.02 % [−0.048, +0.005] | −0.04 % [−0.07, −0.02] |
| Sightings withheld vs intact, all five | +0.29 % [+0.15, +0.47] | +4.76 % [+3.94, +5.75] |
| Old frames in shuffled order vs intact, all five (later steps scored) | +0.70 % [+0.30, +1.20] | +4.37 % [+3.28, +5.58] |
| Memory cleared every 2 s vs intact, all five | +8.11 % [+7.16, +9.24] | +19.11 % [+17.44, +21.04] |

*`de_dust2`, test split: the same contrasts on the visual track and on the privileged-token track, each with its own trained observer and selectors. Negative: the first-named configuration is better. Development results: the visual track was designed on this map.*

Of the improvement over the prior that label tokens give, video frames keep 72 % with one frame per step (Brier 0.04241 from frames, 0.04152 from label tokens, 0.04466 for the prior) and 59 % with all five feeds (Brier 0.04245 from frames, 0.04092 from label tokens, 0.04466 for the prior).

| Input of the observer | Rotation, 4 frames/s | Rotation, 8 frames/s | All five, 20 frames/s |
|:---|---:|---:|---:|
| Privileged token (labels of the camera player and of visible opponents) | 0.04152 (−2.11 %) | 0.04125 (−2.72 %) | 0.04092 (−3.59 %) |
| Video frame, adapter read-out of 16 pooled tokens | 0.04241 (−0.01 %) | 0.04238 (−0.08 %) | 0.04246 (+0.02 %) |
| Video frame, read-out followed by the adapter's 128-d embedding | 0.04299 (+1.37 %) | 0.04299 (+1.36 %) | 0.04298 (+1.25 %) |
| Video frame, class token of the frozen encoder (no adapter) | 0.04332 (+2.13 %) | 0.04331 (+2.13 %) | 0.04334 (+2.11 %) |

*Development map: Brier score of observers of the main design, each trained and tested with another input in place of the full visual token; same test episodes and acquisition (in brackets: relative to the full visual token; positive means the other input is worse).*

At one frame per step the observer fed the read-out of sixteen pooled tokens cannot be told apart from the one fed the read-out of the full patch grid (−0.01 % [−0.54, +0.44]), although the pooled adapter is the weaker detector on single frames (recall at 1 % false positives on validation frames: 25 to 26 % against 35 to 40 %). Appending the adapter's embedding to the read-out made the observer worse (+1.37 % [+0.93, +1.88]). The class token of the frozen encoder, passed to the observer as it is (no adapter, so no perception labels), is worse (+2.13 % [+1.38, +3.00]); it keeps 60 % of the improvement over the prior that the full read-out gives (0.04332 against 0.04241; prior 0.04466). So a weaker detector of single frames costs the observer nothing measurable, and more than half of the gain needs no perception adapter at all. Both observations fit the label-token result that an observer given the camera player's own state and no opponent field keeps 74 % of the improvement: a frame pays mostly as context. Every observer in this table was trained once, so the differences between its rows carry the uncertainty of a training run in addition to the intervals given here.

![Development map, video frames: what a purchased sighting does to the belief](figures/dev_retention_visual_light.png)

**Figure 11. Development map, video frames: what a purchased sighting does to the belief.** Mean probability the observer puts on the region an opponent is really in, grouped by how long ago that opponent last appeared on a frame the policy bought (rotation over living teammates, one frame per step; 5 test matches). Whiskers are 95 % intervals over matches and rounds. The last column holds opponents that never appeared on a purchased frame. The table view adds the main observer with its memory cleared every two seconds. Descriptive; no hypothesis refers to this figure.

<details><summary>Table view</summary>

| Time since last purchased sighting | Opponent-steps | Main observer | Recurrent state only | Main observer, sightings withheld | Main observer, memory cleared every 2 s |
|:---|---:|---:|---:|---:|---:|
| in view now | 1,495 | 0.179 [0.145, 0.219] | 0.132 [0.111, 0.160] | 0.140 [0.117, 0.170] | 0.183 [0.150, 0.221] |
| 0.25 s | 1,041 | 0.168 [0.141, 0.206] | 0.131 [0.111, 0.158] | 0.141 [0.120, 0.172] | 0.172 [0.143, 0.206] |
| 0.5–0.75 s | 1,476 | 0.183 [0.152, 0.226] | 0.139 [0.117, 0.168] | 0.157 [0.131, 0.195] | 0.178 [0.150, 0.214] |
| 1–1.75 s | 2,120 | 0.182 [0.152, 0.221] | 0.137 [0.116, 0.163] | 0.162 [0.135, 0.199] | 0.164 [0.143, 0.189] |
| 2–3.75 s | 3,159 | 0.185 [0.152, 0.225] | 0.142 [0.118, 0.169] | 0.172 [0.140, 0.211] | 0.154 [0.129, 0.183] |
| 4–7.75 s | 4,582 | 0.190 [0.163, 0.219] | 0.150 [0.126, 0.178] | 0.182 [0.156, 0.211] | 0.144 [0.125, 0.164] |
| 8–15.75 s | 6,180 | 0.188 [0.162, 0.220] | 0.162 [0.131, 0.203] | 0.185 [0.160, 0.215] | 0.141 [0.123, 0.159] |
| 16–31.75 s | 7,492 | 0.148 [0.127, 0.169] | 0.136 [0.105, 0.169] | 0.147 [0.127, 0.168] | 0.118 [0.098, 0.137] |
| 32 s or more | 7,174 | 0.120 [0.093, 0.151] | 0.110 [0.093, 0.134] | 0.118 [0.091, 0.148] | 0.104 [0.080, 0.134] |
| never seen | 169,482 | 0.224 [0.212, 0.235] | 0.208 [0.197, 0.218] | 0.223 [0.212, 0.234] | 0.187 [0.177, 0.197] |

</details>

At the step an opponent is on a purchased frame the main observer puts 0.179 on the right region, where label tokens give 0.807. With the frames that show an opponent withheld the figure is 0.140, so the read-out of a sighting adds about 0.04. Opponents that never appeared on a purchased frame get 0.224 (0.228 with label tokens): more than an opponent in view gets even with its sighting. The context predicts the places of unseen opponents better than the places of opponents in view, and what the adapter reads from a frame does not make up the difference. Four to eight seconds after a sighting the main observer puts 0.190 on the right region.

### Confirmatory map

| ID | Statement fixed before the run | Estimate | Bootstrap 95 % interval | Student-t interval over matches | Rule | Verdict |
|:---|:---|---:|---:|---:|:---|:---|
| `V1` | On video, five feeds beat a single feed (one teammate's camera, replaced by the next teammate's when that player dies). | −2.34 % | [−3.17, −1.39] | [−3.52, −1.19] | interval below 0 | **CONFIRMED** |
| `V2` | On video, one frame per step in rotation beats the time-dependent prior, which sees nothing: the read-outs of the perception adapter carry usable evidence on a map the observer's design was not developed on. | −4.30 % | [−5.35, −3.26] | [−5.46, −3.18] | interval below 0 | **CONFIRMED** |
| `V3` | One frame per step: the observer fed the adapter's read-outs of a frame scores worse than the same observer design fed the label tokens of the same frame. Perception costs accuracy. | +3.33 % | [+2.61, +4.08] | [+2.65, +4.04] | interval above 0 | **CONFIRMED** |
| `V4` | All five feeds: the observer fed the adapter's read-outs scores worse than the same observer design fed label tokens. | +5.36 % | [+4.48, +6.32] | [+4.62, +6.19] | interval above 0 | **CONFIRMED** |
| `V5` | One frame per step: video keeps more than half of the improvement over the prior that label tokens of the same frames deliver. | 58.2 % | [50.1, 66.6] | none for this statistic | interval above 50 % | **CONFIRMED** narrowly (bootstrap interval only) |
| `V6` | On video, with one frame per step in rotation, the observer with memory beats the same network without any memory. | −1.30 % | [−2.00, −0.69] | [−1.87, −0.73] | interval below 0 | **CONFIRMED** |
| `V7` | On video, with all five feeds, the observer with memory beats the same network without any memory. | 0.00 % | [−0.55, +0.53] | [−0.33, +0.35] | interval below 0 | **INCONCLUSIVE** |
| `V8` | On video, one frame per step: the evidence memory, started as a persistence rule, adds to a plain recurrent state. | −0.90 % | [−1.71, −0.17] | [−1.97, +0.09] | interval below 0 | **INCONCLUSIVE** |
| `V9` | On video, all five feeds: the evidence memory, started as a persistence rule, adds to a plain recurrent state. | −0.78 % | [−1.49, −0.12] | [−1.44, −0.17] | interval below 0 | **CONFIRMED** narrowly |
| `V10` | On video, one frame per step: the learned observer beats the persistence rule tuned on the same read-outs. | −4.25 % | [−5.28, −3.26] | [−5.43, −3.13] | interval below 0 | **CONFIRMED** |
| `V11` | On video, all five feeds: the learned observer beats the tuned persistence rule. | −4.32 % | [−5.22, −3.42] | [−5.25, −3.41] | interval below 0 | **CONFIRMED** |
| `V12` | On video, one frame per step: the learned observer beats the transition filter tuned on the same read-outs. | −5.90 % | [−7.00, −4.77] | [−7.36, −4.50] | interval below 0 | **CONFIRMED** |
| `V13` | On video, all five feeds: the learned observer beats the tuned transition filter. | −5.91 % | [−7.00, −4.78] | [−7.30, −4.58] | interval below 0 | **CONFIRMED** |
| `V14` | On video, one frame per step: the evidence memory still adds to a plain recurrent state when it is learned from a random initialisation instead of being started as a persistence rule. | −1.38 % | [−2.34, −0.66] | [−2.68, −0.20] | interval below 0 | **CONFIRMED** narrowly |
| `V15` | On video, all five feeds: the evidence memory still adds to a plain recurrent state when it is learned from a random initialisation. | −1.20 % | [−1.97, −0.47] | [−2.06, −0.42] | interval below 0 | **CONFIRMED** |
| `V16` | On video, one frame per step: adding a recurrent state to the evidence memory changes the score by less than 1 % in either direction. | +0.11 % | [−0.40, +0.62] | [−0.40, +0.65] | interval inside ±1 % | **CONFIRMED** |
| `V17` | On video, all five feeds: adding a recurrent state to the evidence memory changes the score by less than 1 % in either direction. | +0.10 % | [−0.40, +0.64] | [−0.41, +0.65] | interval inside ±1 % | **CONFIRMED** |
| `V18` | On video, the learned observer matches the persistence rule fed all five feeds (20 frames/s) with at most 4 frames/s. | ≤ 0.13 frames/s | [0.13, 0.13] | none for this statistic | interval ≤ 4 frames/s | **CONFIRMED** (bootstrap interval only) |
| `V19` | On video, the observer with memory matches the memoryless observer fed all five feeds (20 frames/s) with at most 4 frames/s: memory replaces at least four of every five frames. | 3.86 frames/s | [0.96, not reached] | none for this statistic | interval ≤ 4 frames/s | **INCONCLUSIVE** |
| `V20` | On video, with the same observer, all five feeds improve on a one-frame rotation by less than the 5 % target. | 0.00 % | [−0.35, +0.39] | [−0.34, +0.35] | interval above −5 % | **CONFIRMED** |
| `V21` | On video, with the same observer, all five feeds and a one-frame rotation score within 1 % of each other: the four extra feeds add nothing the observer can use. | 0.00 % | [−0.35, +0.39] | [−0.34, +0.35] | interval inside ±1 % | **CONFIRMED** |
| `V22` | On video, with one copy of the observer fine-tuned for all five feeds and another fine-tuned for the one-frame rotation, all five feeds still improve on the rotation by less than the 5 % target. | −0.60 % | [−1.03, −0.18] | [−1.02, −0.15] | interval above −5 % | **CONFIRMED** |
| `V23` | On video, a hindsight oracle that always buys a frame showing an opponent improves on the rotation by less than the 5 % target. | −0.08 % | [−0.31, +0.14] | [−0.37, +0.21] | interval above −5 % | **CONFIRMED** |
| `V24` | On video, the one-step clairvoyant query, which buys one frame per step, scores better than all five feeds. | −9.28 % | [−10.00, −8.60] | [−9.99, −8.56] | interval below 0 | **CONFIRMED** |
| `V25` | On video, with the observer held fixed, the gain selector scores within 1 % of the fixed rotation in either direction. | 0.00 % | [−0.27, +0.26] | [−0.36, +0.34] | interval inside ±1 % | **CONFIRMED** |
| `V26` | On video, the gain selector beats the adapted MVSelect selector. | −1.29 % | [−1.80, −0.79] | [−1.94, −0.69] | interval below 0 | **CONFIRMED** |
| `V27` | On video, the gain selector beats the adapted camera scheduler of Sharma et al. | −0.28 % | [−0.53, −0.04] | [−0.51, −0.03] | interval below 0 | **CONFIRMED** narrowly |
| `V28` | On video, asking a random living camera at every step is worse than asking the living cameras in turn. | +0.27 % | [+0.03, +0.54] | [−0.02, +0.59] | interval above 0 | **INCONCLUSIVE** |
| `V29` | On video, all five feeds: withholding the purchased frames that show an opponent hurts more than withholding equally many time-matched frames that show no opponent. | +0.18 % | [+0.03, +0.35] | [−0.01, +0.37] | interval above 0 | **INCONCLUSIVE** |
| `V30` | On video, one frame per step: withholding sightings hurts more than withholding matched frames without a sighting. | +0.10 % | [+0.004, +0.200] | [−0.01, +0.20] | interval above 0 | **INCONCLUSIVE** |
| `V31` | On video, all five feeds: when the frames of the first half of a round reach the observer in a shuffled order and the second half is delivered as recorded, the score on the second half gets worse. | +0.72 % | [+0.16, +1.29] | [+0.10, +1.30] | interval above 0 | **CONFIRMED** narrowly |
| `V32` | On video, one frame per step: the same manipulation makes the score on the second half of a round worse. | +0.65 % | [+0.25, +1.11] | [+0.21, +1.08] | interval above 0 | **CONFIRMED** |
| `VM1` | On video, all five feeds: withholding the purchased frames that show an opponent hurts. | +0.16 % | [+0.02, +0.32] | [−0.02, +0.33] | interval above 0 | **INCONCLUSIVE** |
| `VM2` | On video, all five feeds: clearing the memory every two seconds hurts. | +6.34 % | [+5.51, +7.32] | [+5.45, +7.32] | interval above 0 | **CONFIRMED** |
| `VM3` | On video, all five feeds: delivering every frame of a round at another frame's time hurts. | +3.91 % | [+3.26, +4.58] | [+3.60, +4.21] | interval above 0 | **CONFIRMED** |

*Visual track on `de_mirage`: the hypotheses of the addendum (`reports/PROTOCOL_VIS_DINO672_FULL.md`). The list was frozen at 2026-12-02T11:30:45 (code identity `da134a736845498b`), before any observer, policy or selector had been run on this map's frames. The perception adapter of the map had been trained by then and its detection scores on validation frames were known. With one map and a handful of test matches a verdict needs the bootstrap interval and, where the statistic has one, the per-match Student-t interval to agree. `V5`, `V18`, `V19` have no per-match form and are decided by the bootstrap interval alone, which with so few matches is too narrow (see the decision rule). *Narrowly*: the interval end that decides the verdict lies closer to the bound than a tenth of the interval's width. *Not reached* as the end of an interval: no tested frame rate was enough in part of the bootstrap resamples (38 % for `V19`). A rate written with ≤ was already enough at the lowest rate tested (`V18`).*

| Contrast (relative difference in Brier score) | Video frames | Label tokens |
|:---|---:|---:|
| **Evidence** |  |  |
| One frame per step vs the prior | −4.30 % [−5.35, −3.26] | −7.38 % [−8.53, −6.25] |
| All five feeds vs the prior | −4.29 % [−5.26, −3.33] | −9.16 % [−10.46, −7.98] |
| All five feeds vs the rotation | 0.00 % [−0.35, +0.39] | −1.92 % [−2.30, −1.56] |
| **Memory** |  |  |
| Main observer vs no memory, rotation | −1.30 % [−2.00, −0.69] | −3.77 % [−4.44, −3.13] |
| Main observer vs no memory, all five | 0.00 % [−0.55, +0.53] | −3.70 % [−4.45, −2.99] |
| Main observer vs recurrent state only, rotation | −0.90 % [−1.71, −0.17] | −3.13 % [−4.48, −1.93] |
| Main observer vs evidence memory only, rotation | +0.11 % [−0.40, +0.62] | −0.20 % [−0.69, +0.30] |
| Main observer vs persistence rule, rotation | −4.25 % [−5.28, −3.26] | −4.51 % [−5.57, −3.54] |
| Main observer vs transition filter, rotation | −5.90 % [−7.00, −4.77] | −6.09 % [−7.31, −4.95] |
| **Selection, one frame per step** |  |  |
| Gain selector vs the rotation | 0.00 % [−0.27, +0.26] | −0.11 % [−0.45, +0.19] |
| MVSelect port vs the rotation | +1.30 % [+0.83, +1.83] | +1.86 % [+1.40, +2.34] |
| Scheduler port vs the rotation | +0.28 % [−0.02, +0.61] | +0.41 % [−0.03, +0.82] |
| Follow the last sighting vs the rotation | +0.05 % [−0.09, +0.17] | −0.08 % [−0.29, +0.13] |
| Visibility oracle vs the rotation (hindsight) | −0.08 % [−0.31, +0.14] | −1.95 % [−2.38, −1.57] |
| Clairvoyant query vs the rotation (hindsight) | −9.28 % [−9.89, −8.71] | −8.38 % [−9.06, −7.78] |
| **Evidence removal** |  |  |
| Sightings withheld vs intact, rotation | +0.13 % [+0.05, +0.22] | +2.88 % [+2.36, +3.52] |
| Matched frames withheld vs intact, rotation | +0.04 % [−0.001, +0.083] | +0.02 % [+0.0004, +0.0535] |
| Sightings withheld vs intact, all five | +0.16 % [+0.02, +0.32] | +5.28 % [+4.45, +6.37] |
| Old frames in shuffled order vs intact, all five (later steps scored) | +0.72 % [+0.16, +1.29] | +0.51 % [+0.22, +0.83] |
| Memory cleared every 2 s vs intact, all five | +6.34 % [+5.51, +7.32] | +7.86 % [+6.69, +9.26] |

*`de_mirage`, test split: the same contrasts on the visual track and on the privileged-token track, each with its own trained observer and selectors. Negative: the first-named configuration is better. The label-token column is this map's run of the main protocol.*

Of the improvement over the prior that label tokens give, video frames keep 58 % with one frame per step (Brier 0.04171 from frames, 0.04037 from label tokens, 0.04358 for the prior) and 47 % with all five feeds (Brier 0.04171 from frames, 0.03959 from label tokens, 0.04358 for the prior).

The three paragraphs that follow read this table. They were written after the result was known; what was registered is the table's rows. Of the 32 hypotheses registered for video, 26 were confirmed, none refuted and 6 stayed inconclusive; of the 3 manipulation checks, 2 were confirmed, none refuted and 1 stayed inconclusive. The statements are not independent of each other: `V20` and `V21` apply two rules to one statistic; `V10` to `V13` compare with trackers that do not improve on the prior on video, so they repeat `V2`; `V18` is met at the lowest rate tested because the rule it refers to scores no better than the prior. Read through the frozen encoder, one frame per step lowers the Brier score of the prior by 4.30 % [3.26, 5.35] on a map the method was not developed on (`V2`). The learned observer scores 4.25 to 5.91 % better than the two classical trackers tuned on the same read-outs (`V10` to `V13`), but on video neither tracker improves on the prior by as much as 0.2 % (persistence rule 0.04357 and 0.04360, transition filter 0.04433 and 0.04433, prior 0.04358), so these four statements add little to `V2`. Memory helps where frames are scarce: at one frame per step the observer with memory scores 1.30 % [0.69, 2.00] better than the same network without any (`V6`); with all five feeds the difference is 0.00 % [−0.55, +0.53] (`V7`, inconclusive).

Three things are weaker on video than with label tokens, with this encoder and at this frame size. *Perception costs accuracy*: the observer fed frames scores 3.33 % [2.61, 4.08] worse than the same design fed label tokens at one frame per step and 5.36 % [4.48, 6.32] worse with all five feeds (`V3`, `V4`); video keeps 58.2 % [50.1, 66.6] of the improvement over the prior that label tokens of the same frames give (`V5`; registered: more than half; its interval clears one half narrowly; the statistic has no per-match interval, so the verdict rests on the bootstrap interval alone; the bound of one half was set after the development map had shown 72 %), and 46.9 % [39.6, 53.2] with all five feeds. The two observers were trained separately and differ before any frame is read: without frames, the one trained on video scores +0.60 % [+0.29, +0.95] against the one trained on label tokens (−0.09 % [−0.185, +0.002] on the development map), so a part of `V3` and `V4` of that size is a difference between two trained models and not the cost of reading a frame. *More feeds add little*: with one observer, all five feeds and the one-frame rotation score within 1 % of each other (0.00 % [−0.35, +0.39], `V21`); a copy of the observer fine-tuned for all five feeds differs from the rotation by −0.60 % [−1.03, −0.18] (`V22`; the copy fine-tuned for the rotation did not beat its starting weights on validation, so that side is the main observer itself); the same contrast with label tokens is −1.92 % [−2.30, −1.56]. *Sightings carry little*: withholding every purchased frame that shows an opponent changes the score by +0.16 % [+0.02, +0.32] with all five feeds (`VM1`, inconclusive), against +5.28 % [+4.45, +6.37] with label tokens, and by +0.13 % [+0.05, +0.22] at one frame per step. The two statements that set this against withholding as many frames without an opponent: +0.18 % [+0.03, +0.35], `V29`, inconclusive; +0.10 % [+0.004, +0.200], `V30`, inconclusive. The observer improves on the prior by almost as much without the frames that show an opponent as with them. One reading, which no run on video isolates: the frames help mainly through what they say about the camera player (where a teammate stands and looks, which the adapter reads far more reliably than it detects opponents) and through what they show to be empty.

With the observer held fixed, the learned gain selector and the rotation are equivalent within 1 % (0.00 % [−0.27, +0.26], `V25`); the selector scores 1.29 % [0.79, 1.80] better than the MVSelect port and 0.28 % [0.04, 0.53] better than the scheduler port (`V26`; `V27`, confirmed narrowly), and the plan's target of a Brier score 5 % below the strongest learned baseline is not met. A hindsight oracle that always buys a frame showing an opponent changes the score by −0.08 % [−0.31, +0.14] against the rotation (`V23`). The two statements about frame rates need care on this map. The persistence rule fed all five feeds scores 0.04360, against 0.04358 for the prior, so the learned observer matches it at the lowest rate tested, one frame every eight seconds (`V18`): on video this comparison says more about the rule than about memory. Against its own memoryless version fed all five feeds the estimate is 3.86 frames/s [0.96, not reached] (`V19`, inconclusive). Why the 7 statements stayed inconclusive: `V7`: the interval includes zero; `V8`, `V28`, `V29`, `V30`, `VM1`: the bootstrap interval satisfies the rule, the Student-t interval over the matches does not; `V19`: no tested frame rate was enough in 38 % of the resamples.

![Confirmatory map, video frames: what a purchased sighting does to the belief](figures/conf_retention_visual_light.png)

**Figure 12. Confirmatory map, video frames: what a purchased sighting does to the belief.** Mean probability the observer puts on the region an opponent is really in, grouped by how long ago that opponent last appeared on a frame the policy bought (rotation over living teammates, one frame per step; 5 test matches). Whiskers are 95 % intervals over matches and rounds. The last column holds opponents that never appeared on a purchased frame. The table view adds the main observer with its memory cleared every two seconds. Descriptive; no hypothesis refers to this figure.

<details><summary>Table view</summary>

| Time since last purchased sighting | Opponent-steps | Main observer | Recurrent state only | Main observer, sightings withheld | Main observer, memory cleared every 2 s |
|:---|---:|---:|---:|---:|---:|
| in view now | 1,520 | 0.163 [0.133, 0.194] | 0.136 [0.116, 0.155] | 0.137 [0.118, 0.155] | 0.141 [0.111, 0.170] |
| 0.25 s | 1,046 | 0.158 [0.132, 0.184] | 0.138 [0.116, 0.159] | 0.141 [0.120, 0.162] | 0.133 [0.106, 0.162] |
| 0.5–0.75 s | 1,556 | 0.162 [0.140, 0.186] | 0.144 [0.124, 0.163] | 0.149 [0.130, 0.170] | 0.136 [0.114, 0.158] |
| 1–1.75 s | 2,341 | 0.163 [0.146, 0.180] | 0.145 [0.126, 0.162] | 0.155 [0.140, 0.173] | 0.134 [0.116, 0.153] |
| 2–3.75 s | 3,456 | 0.159 [0.143, 0.177] | 0.144 [0.126, 0.159] | 0.157 [0.142, 0.175] | 0.125 [0.107, 0.144] |
| 4–7.75 s | 5,077 | 0.155 [0.141, 0.170] | 0.140 [0.125, 0.155] | 0.154 [0.140, 0.171] | 0.117 [0.104, 0.133] |
| 8–15.75 s | 6,548 | 0.148 [0.129, 0.167] | 0.131 [0.113, 0.148] | 0.149 [0.129, 0.168] | 0.109 [0.094, 0.124] |
| 16–31.75 s | 7,142 | 0.117 [0.096, 0.142] | 0.109 [0.090, 0.128] | 0.118 [0.097, 0.141] | 0.094 [0.076, 0.115] |
| 32 s or more | 5,740 | 0.095 [0.064, 0.127] | 0.088 [0.064, 0.115] | 0.095 [0.064, 0.127] | 0.083 [0.068, 0.103] |
| never seen | 167,205 | 0.246 [0.228, 0.269] | 0.236 [0.219, 0.257] | 0.246 [0.228, 0.269] | 0.212 [0.196, 0.233] |

</details>

At the step an opponent is on a purchased frame the main observer puts 0.163 on the right region, where label tokens give 0.874. With the frames that show an opponent withheld the figure is 0.137, so the read-out of a sighting adds about 0.03. Opponents that never appeared on a purchased frame get 0.246 (0.260 with label tokens): more than an opponent in view gets even with its sighting. The context predicts the places of unseen opponents better than the places of opponents in view, and what the adapter reads from a frame does not make up the difference. Four to eight seconds after a sighting the main observer puts 0.155 on the right region. Descriptive, like the figure: added after the addendum was frozen.

## What a decision costs on raw video

The experiments above ran on cached features. To price the pipeline as it would run, one held-out round of a `de_dust2` test match was decoded from the original recordings (10 clips, 1280 × 720, h264, 3.0 Mbit/s per clip) and both observing teams were run one decision at a time: decode, resize to 448 × 252, JPEG, frozen encoder (22.1 M parameters), adapter (439,943), observer (1,510,928), selector. Times are wall-clock with the GPU synchronised, on the NVIDIA GeForce RTX 4070 Ti.

![Time per decision by acquisition policy](figures/cost_per_decision_light.png)

**Figure 13. Time per decision by acquisition policy.** Closed loop from decoded frames on one held-out round (636 decisions per policy). Decoding is not included; it is listed in the next table.

<details><summary>Table view</summary>

| Policy | Frames/s bought | Encoder calls/s | Select ms | Encode ms | Observe ms | Total ms per decision | p90 | GPU ms per second of play | Share of real time | Peak model memory, MB |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rotation, one frame per step | 4.0 | 3.7 | 0.18 | 5.32 | 2.07 | 7.88 | 8.64 | 32 | 3.2 % | 117 |
| Gain selector, one frame per step | 4.0 | 3.7 | 1.08 | 5.69 | 2.28 | 9.40 | 10.69 | 38 | 3.8 % | 117 |
| Rotation, two frames per step | 8.0 | 7.4 | 0.19 | 6.90 | 2.11 | 9.58 | 10.46 | 38 | 3.8 % | 133 |
| All five feeds | 20.0 | 15.4 | 0.10 | 10.17 | 2.32 | 13.35 | 16.20 | 53 | 5.3 % | 178 |

</details>

One frame per step costs 7.9 ms of GPU time per decision and all five feeds 13.3 ms: 1.7 times as much for 4.2 times the encoder calls, because the observer step and the fixed overhead of a forward pass do not shrink with the number of frames. At four decisions per second both run far inside real time on this GPU (3.2 % and 5.3 % of it), so on one desktop GPU the saving is a saving in throughput per GPU, not a condition for running at all.

| Component | Median ms | Note |
|:---|---:|:---|
| Video decode, per source frame (one CPU thread) | 1.78 | 32 source frames per second and stream |
| Video decode, one stream in real time | 6 % of a core | five streams run in parallel on five cores |
| Resize to 448 × 252, per kept frame | 3.79 | CPU |
| JPEG round trip, per kept frame | 0.74 | CPU; mirrors the stored frames |
| Encoder and adapter, 1 frame | 5.82 | encoder alone 5.39 ms |
| Encoder and adapter, 2 frames | 7.35 | encoder alone 7.05 ms |
| Encoder and adapter, 5 frames | 12.27 | encoder alone 11.87 ms |
| Observer step | 1.84 | one decision, batch of one episode |
| Selector score (gain selector, one frame per step) | 0.85 |  |
| Frame upload to the GPU | 0.05 |  |

*Component costs on this machine. Decode times are per frame of the original video; the grid keeps every eighth frame.*

**What selection does not save.** The recordings have a key frame every 187 frames on average, so a frame of a stream that was not being decoded cannot be fetched without decoding back to the last key frame. A system that may ask for any camera at the next step has to keep all five decoders running (28 % of one core in total on this machine) or accept that delay. The cost axis of this report counts frames given to the encoder; decoding is a separate, roughly constant cost that the choice of camera does not reduce.

**Agreement with the cached features.** The evidence tokens computed from the decoded video differ from the cached ones by 1.1 × 10⁻⁶ on average in their largest component (99th percentile 1.9 × 10⁻⁶, maximum 0.002; 2,455 frames), which is the size of the cache's 16-bit rounding. On the fixed schedules both pipelines buy the same frames, and their beliefs differ by 0.0018 in log-odds on average and by at most 0.02. The gain selector made the same choice at 100.00 % of its decisions. After a different choice the two runs are shown different frames, so their beliefs can part: the largest difference was 0.02 in log-odds, the 99th percentile 0.0075.

## The plan's gates and claim, part by part

For the fourteenth day the plan names five conditions and what to do under each; this report groups the plan's day-14 conditions into four gates. The plan also wrote out the claim the work would have to earn. Both are answered here from the confirmatory results; the hypotheses named in the last column carry the numbers.

| Gate | Result on the confirmatory maps | Status | Hypotheses |
|:---|:---|:---|:---|
| All five feeds against a single feed | All five feeds lower the Brier score of a single feed by 4.42 % [4.05, 4.80]. | **MET** | `C1` |
| Clairvoyant query against round robin; oracle against learned selector | Buying one frame per step, the clairvoyant one-step query scores −7.94 % [−8.23, −7.63] against the rotation (a descriptive contrast: the protocol registers no statement on it). It scores 6.41 % [6.17, 6.65] better than reading all five feeds (`C4-3`). Its choice is conditioned on the label; where it beats complete information it shows that the choice of frame can carry label information, not that a causal selector has room. The causal headroom is what all five feeds add over the rotation: −1.63 % [−1.85, −1.41] (`C4-1`). The plan asks for an inspection where an oracle improves and a learned selector does not: on validation matches of the development map the selector's predicted gains correlate with the realised ones at r = 0.00, so this selector does not predict the gain from the permitted history (the audit is in the development section). | in hindsight **MET** · causal headroom below the plan's 5 % · gain not predicted from the permitted history (r = 0.00, development map) | `C4-3`, `C4-1` |
| Visual against visible tokens | On the one confirmatory map with frames, the temporal model beats the prior: one frame per step lowers its Brier score by 4.30 % [3.26, 5.35] (`V2`). The representation preserves part of the evidence: video keeps 58.2 % [50.1, 66.6] of the improvement that label tokens of the same frames give (`V5`: its interval clears one half narrowly; the statistic has no per-match interval, so the verdict rests on the bootstrap interval alone; the bound of one half was set after the development map had shown 72 %), and 46.9 % [39.6, 53.2] with all five feeds. It scores 3.33 % [2.61, 4.08] worse than the same design fed label tokens at one frame per step and 5.36 % [4.48, 6.32] worse with all five feeds (`V3`, `V4`). The plan's text for day 14 names this case: "If the visual system fails while the visible-token diagnostic succeeds, the bottleneck is perception. Increase effective resolution, retain patch tokens, or train a small detection/region head from audited labels. Describe that work as the new focus instead of claiming memory gains." Here the visual system does not fail (it beats the prior, `V2`) but falls behind the label tokens. This report states its memory results for label tokens and names perception as what limits the system on video, where the memory statements `V7`, `V8` and `V19` were not confirmed. Of the 32 hypotheses registered for video, 26 were confirmed, none refuted and 6 stayed inconclusive; of the 3 manipulation checks, 2 were confirmed, none refuted and 1 stayed inconclusive. Inconclusive on video: `V7` (memory vs no memory, all five feeds), `V8` (full memory vs recurrent state only, one frame per step), `V19` (frames per second to match the memoryless observer fed all five feeds), `V28` (random coverage vs rotation), `V29` (sightings withheld vs matched frames withheld, all five feeds), `V30` (sightings withheld vs matched frames withheld, one frame per step); among the manipulation checks, `VM1` (sightings withheld vs intact, all five feeds). | beats the prior **MET** · evidence kept: about half, narrowly | `V2` to `V5` (addendum) |
| Memory against selection | Memory: −4.36 % to −2.76 % against a recurrent state, −6.57 % to −4.25 % against classical trackers. Selection: gain selector against the rotation −0.06 % [−0.19, +0.07]. The plan's text for day 14 names this case: "If memory helps but selection does not, the evidence-retention study can still become a useful project. The honest revised contribution would be a measured account of when persistent memory saves observations and why adaptive camera choice adds little. Do not keep the original headline after a failed test." The subtitle of this report states that contribution, and the plan's working headline is not kept. | memory **MET** selection **NOT MET** | `C2`, `C5`, `T` |

*The plan's day-14 conditions, grouped into four gates. *Met* refers to the plan's criterion, not to the verdicts of the hypotheses behind a gate, several of which state that something does not help; selection is *not met* because the plan's continuation target `T` was not met. Where a gate has several parts the status names each, in words where the result is mixed.*

| Part of the claim | What the confirmatory runs show | Status |
|:---|:---|:---|
| reduces the acquired visual information needed for reliable state estimation | With label tokens it matches its own memoryless version fed all five feeds at 1.47 frames/s [1.17, 1.84] (like for like) and the all-feeds persistence tracker, a different system, at 0.72 frames/s [0.54, 0.97]. On video, matching the memoryless observer fed all five feeds (`V19`) came out inconclusive (3.86 frames/s [0.96, not reached]); matching the persistence rule (`V18`) was confirmed at the lowest rate tested only because on video that rule, fed all five feeds, scores no better than the prior (0.04360 against 0.04358). | **CONFIRMED** with label tokens · on video `V18` confirmed; `V19` inconclusive |
| under a strictly causal replay protocol | The replay environment enforces the contract and the tests in the section on leakage pass; an independent adversarial review found no leak in the scored path. | see checks |
| its gains survive history-based selection baselines | The gains are gains of memory. The learned selector adds next to nothing to them: it matches the rotation to within 1 % and does not beat it. One history-based baseline, the hand-written rule that follows the last sighting, does beat the rotation with every training seed (by 0.23 % [0.12, 0.33] in the registered run; descriptive). Its lead over the learned selector in the registered run (0.17 % [0.03, 0.30], exploratory) is not repeated with every further seed. | **NOT MET** |
| explained by retained evidence | Withholding sightings against withholding matched frames: +4.76 % [+4.29, +5.30]. Damage on opponents out of view but seen earlier, minus a quarter of the damage on all occupied region-steps: +1.35 % [+1.14, +1.59]. Old frames in a shuffled order: +0.51 % [+0.28, +0.74] on later predictions. Sightings are used and retained, and they explain part of the gain: with every one withheld the observer still keeps 62 % of its improvement over the prior at one frame per step (descriptive). On video: `V29` sightings withheld vs matched frames withheld, all five feeds: +0.18 % [+0.03, +0.35], Student-t [−0.01, +0.37], inconclusive; `V30` sightings withheld vs matched frames withheld, one frame per step: +0.10 % [+0.004, +0.200], Student-t [−0.01, +0.20], inconclusive; `V31` old frames in a shuffled order, all five feeds: +0.72 % [+0.16, +1.29], Student-t [+0.10, +1.30], confirmed; `V32` old frames in a shuffled order, one frame per step: +0.65 % [+0.25, +1.11], Student-t [+0.21, +1.08], confirmed. | **CONFIRMED** with label tokens · on video `V29`, `V30` inconclusive; `V31`, `V32` confirmed |
| rather than static map priors | Every score is compared with a side-and-time prior fitted on training matches; no registered statement of the main protocol tests this part of the claim. Descriptively, one frame per step in rotation scores −6.90 % [−7.43, −6.39] against the prior; with every purchased frame that showed an opponent withheld the observer keeps 62 % of its improvement over the prior (48 % with all five feeds). `C6-1` uses the prior only to split that improvement by strata: summed over the map, more of it falls on opponents never seen, who hold 72 % of the region-steps with an opponent (−2.05 % [−2.68, −1.41]). | descriptive |
| or unselected-view leakage | Unselected frames never reach the policy or the observer; deleting, perturbing or permuting them leaves every output unchanged (tests). | see checks |

*The claim the plan asked the work to earn, split into its parts.*

## Development map in detail

Everything in this section was run on `de_dust2` only (5 test matches, 174 episodes). The method was designed on this map and its test split was scored repeatedly along the way, so these numbers describe design decisions and carry no verdict. They are here because they cover what one run per confirmatory map could not: more selectors, a second frame budget, further memory variants, training seeds and the diagnostics that explain the results. All 394 stored evaluations behind this section were written by the frozen code (`da134a736845498b`). All tables here use the models of training seed 0, the seed of the registered run of every confirmatory map. Two further seeds were trained for the configurations of the confirmatory command; they enter the subsection on training seeds and nothing else.

### Every selector that was built

![Development map, one frame per step: every selector that was built, against the rotation](figures/dev_selectors_k1_light.png)

**Figure 14. Development map, one frame per step: every selector that was built, against the rotation.** `de_dust2` test split, relative difference in Brier score against the rotation over living teammates (4 frames/s), same observer. Intervals resample matches and rounds of this one map. Hollow markers read hidden state.

<details><summary>Table view</summary>

| Policy | Brier vs rotation | 95 % interval | Log loss vs rotation |
|:---|---:|---:|---:|
| All five feeds (20 frames/s) | −1.44 % | [−1.86, −1.06] | −1.47 % [−1.98, −1.03] |
| Gain selector (ours) | −0.01 % | [−0.29, +0.26] | +0.08 % [−0.32, +0.46] |
| Gain selector, first scorer design | +1.54 % | [+1.12, +2.00] | +2.19 % [+1.62, +2.78] |
| Gain selector, one-step labels | +0.01 % | [−0.34, +0.35] | +0.13 % [−0.41, +0.56] |
| Gain selector without the observer's memory as input | +0.15 % | [−0.19, +0.43] | +0.23 % [−0.21, +0.60] |
| Sighting forecaster: new sightings | +1.27 % | [+0.61, +1.97] | +2.07 % [+1.20, +3.04] |
| Sighting forecaster: any sighting | +1.30 % | [+0.81, +1.81] | +2.12 % [+1.49, +2.75] |
| MVSelect port, stale views | +2.25 % | [+1.64, +2.94] | +3.47 % [+2.53, +4.43] |
| Scheduler port, re-acquisition reward | +0.39 % | [+0.08, +0.69] | +0.52 % [+0.11, +0.90] |
| Scheduler port, belief reward | +1.15 % | [+0.74, +1.57] | +1.59 % [+1.07, +2.09] |
| Follow the last sighting | −0.12 % | [−0.31, +0.06] | −0.09 % [−0.37, +0.17] |
| Random living teammate | +0.52 % | [+0.15, +0.88] | +0.70 % [+0.20, +1.19] |
| Rotation over all five slots | +0.47 % | [+0.05, +0.87] | +0.68 % [+0.01, +1.29] |
| Random slot | +0.88 % | [+0.39, +1.44] | +1.28 % [+0.49, +2.17] |
| One feed, switch when its player dies | +3.07 % | [+1.97, +4.39] | +5.21 % [+3.62, +7.02] |
| One fixed feed | +4.01 % | [+3.09, +5.18] | +6.87 % [+5.53, +8.51] |
| Visibility oracle | −1.71 % | [−2.19, −1.34] | −1.70 % [−2.27, −1.22] |
| Clairvoyant one-step query | −7.64 % | [−8.35, −6.97] | −7.28 % [−8.22, −6.30] |

</details>

10 learned selectors of three families were trained on this map (9 at one frame per step, one more at two frames per step only): predictors of the counterfactual gain (variants with one-step and eight-step labels, with and without the observer's memory as input, and with two designs of the scoring network); forecasters of the next sighting; and ports of two published selection methods. The confirmatory runs carried four of them.

![Development map, two frames per step: every selector that was built, against the rotation](figures/dev_selectors_k2_light.png)

**Figure 15. Development map, two frames per step: every selector that was built, against the rotation.** `de_dust2` test split, relative difference in Brier score against the rotation over living teammates (8 frames/s), same observer. Intervals resample matches and rounds of this one map. Hollow markers read hidden state.

<details><summary>Table view</summary>

| Policy | Brier vs rotation | 95 % interval | Log loss vs rotation |
|:---|---:|---:|---:|
| All five feeds (20 frames/s) | −0.80 % | [−1.15, −0.41] | −0.81 % [−1.24, −0.34] |
| Gain selector (ours) | +0.10 % | [−0.21, +0.45] | +0.21 % [−0.21, +0.65] |
| MVSelect port, stale views | +1.38 % | [+0.88, +1.95] | +1.79 % [+1.16, +2.47] |
| MVSelect port, sequential | +0.02 % | [−0.21, +0.25] | +0.01 % [−0.31, +0.31] |
| Scheduler port, re-acquisition reward | +0.13 % | [−0.07, +0.34] | +0.17 % [−0.14, +0.48] |
| Follow the last sighting | −0.09 % | [−0.30, +0.12] | −0.08 % [−0.29, +0.13] |
| Random living teammate | +0.22 % | [−0.001, +0.473] | +0.32 % [+0.003, +0.686] |
| Rotation over all five slots | +0.23 % | [−0.04, +0.57] | +0.33 % [−0.13, +0.84] |
| Random slot | +0.49 % | [+0.08, +1.02] | +0.75 % [+0.07, +1.48] |
| Visibility oracle | −0.85 % | [−1.12, −0.61] | −0.82 % [−1.11, −0.57] |
| Clairvoyant one-step query | −6.98 % | [−7.56, −6.39] | −6.74 % [−7.46, −5.93] |

</details>

| Selector, one frame per step | First version: purchases without a frame | Brier vs rotation | With the mask: purchases without a frame | Brier vs rotation |
|:---|---:|---:|---:|---:|
| Gain selector | 14.2 % | +1.15 % [+0.77, +1.54] | 1.8 % | −0.01 % [−0.29, +0.26] |
| MVSelect port | 20.0 % | +1.68 % [+1.24, +2.14] | 1.6 % | +2.25 % [+1.64, +2.94] |
| Scheduler port (re-acquisition reward) | 23.5 % | +0.59 % [+0.24, +0.96] | 1.8 % | +0.39 % [+0.08, +0.69] |
| Gain selector, one-step labels | 10.7 % | +1.28 % [+0.79, +1.83] | 1.8 % | +0.01 % [−0.34, +0.35] |
| Gain selector without observer memory | 10.4 % | +0.25 % [−0.11, +0.76] | 1.8 % | +0.15 % [−0.19, +0.43] |
| Scheduler port (belief reward) | 24.7 % | +0.82 % [+0.41, +1.25] | 1.7 % | +1.15 % [+0.74, +1.57] |

*Development map: the learned selectors as first trained, when they were free to ask a camera again after it had answered that it has no frame, and retrained with the rule that every learned and adapted selector now follows. A purchase without a frame is charged like any other; the rotation makes 1.8 % of its purchases that way, one per teammate death.*

The first selectors were built without the rule. Retrained with it, four of the six selectors moved towards the rotation and two moved away from it (MVSelect port: +1.68 % to +2.25 %; Scheduler port (belief reward): +0.82 % to +1.15 %). Every row is also a new training run, so a change mixes the effect of the rule with the variation between runs. The rule was added to every learned and adapted selector before the protocol was frozen; the confirmatory maps only ever saw the masked versions.

### What one more frame is worth

![Development map: what one more frame is worth, by what it turns out to show](figures/dev_gain_audit_light.png)

**Figure 16. Development map: what one more frame is worth, by what it turns out to show.** `de_dust2` validation matches, 12,128 sampled decision steps under the rotation. For every candidate camera the frozen observer was run forward with and without that frame; the gain is the loss saved. Categories use hidden labels and exist for this audit only. Whiskers: ±1.96 standard errors over candidates (not clustered by match).

<details><summary>Table view</summary>

| What the candidate frame turns out to be | Share of candidates | Mean gain, 0.25 s | Share negative | Mean gain, 2 s | Share negative |
|:---|---:|---:|---:|---:|---:|
| Shows an opponent the belief does not place | 0.9 % | +0.9223 | 10 % | +2.3996 | 22 % |
| Shows only opponents the belief already places | 0.6 % | +0.1790 | 29 % | +0.4332 | 32 % |
| Shows no opponent | 73.7 % | −0.0076 | 53 % | −0.0041 | 52 % |
| Player gone, not yet known to the policy | 0.4 % | +0.0163 | 41 % | +0.2066 | 42 % |
| Player already known to be gone | 24.3 % | +0.0051 | 44 % | +0.0379 | 43 % |

</details>

Averaged over all candidates a frame is worth +0.0322; the frame the rotation picks +0.0291; the best candidate in hindsight +0.5384. The trained gain selector's pick is worth +0.0251. Its predicted gains correlate with the realised ones at r = 0.00 (rank correlation −0.03), and 1.8 % of its picks show an opponent the belief does not place, against 0.9 % of all candidates. On training matches, where the labels are made and the observer was fitted, the same averages are +0.0557 over all candidates and +0.5779 for the best in hindsight, so the labels are not the same as what held-out matches give. (Units: training loss, 2 s horizon, validation matches.)

### What the policies look at

![Development map, one frame per step: catching more sightings against forecasting better](figures/dev_coverage_k1_light.png)

**Figure 17. Development map, one frame per step: catching more sightings against forecasting better.** `de_dust2` test split. A sighting event is a maximal run of steps during which one opponent is visible to at least one living teammate. Horizontal position: the share of events a policy catches. Vertical position: its Brier score against the rotation, same observer. Hollow markers read hidden state. Whiskers are 95 % intervals over matches and rounds.

<details><summary>Table view</summary>

| Policy | Events caught | Events of 1 s or more caught | Visible opponents seen within 1 s | Frames that show an opponent | Changes camera | Stays after a sighting | Brier vs rotation |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Rotation | 58.9 % [55.5, 62.1] | 94.5 % [90.4, 98.2] | 61.2 % [57.3, 64.2] | 2.6 % [2.1, 3.2] | 94 % [92, 96] | 16 % [11, 21] | 0.00 % |
| Random living teammate | 50.8 % [47.3, 54.4] | 79.7 % [71.3, 85.9] | 53.7 % [48.9, 57.8] | 2.5 % [2.0, 3.1] | 69 % [67, 72] | 44 % [40, 49] | +0.52 % |
| Follow the last sighting | 57.3 % [54.0, 60.7] | 93.1 % [88.7, 97.2] | 62.4 % [58.3, 65.9] | 3.9 % [3.1, 4.6] | 90 % [88, 92] | 100 % [100, 100] | −0.12 % |
| One feed, switch on death | 38.2 % [33.6, 44.5] | 47.9 % [40.5, 56.6] | 39.9 % [35.8, 45.1] | 2.6 % [2.1, 3.1] | 1 % [0.4, 0.6] | 100 % [100, 100] | +3.07 % |
| Gain selector | 59.1 % [55.9, 62.6] | 93.8 % [90.2, 96.8] | 62.0 % [57.8, 66.4] | 3.1 % [2.5, 3.7] | 92 % [90, 94] | 34 % [28, 41] | −0.01 % |
| Gain selector, first scorer design | 45.0 % [41.2, 48.7] | 66.2 % [57.3, 73.9] | 47.3 % [43.7, 50.8] | 2.3 % [1.9, 2.9] | 55 % [52, 57] | 52 % [43, 60] | +1.54 % |
| Gain selector, one-step labels | 57.0 % [53.7, 60.4] | 86.2 % [82.0, 91.2] | 59.5 % [55.9, 62.8] | 3.8 % [3.0, 4.5] | 83 % [80, 85] | 100 % [100, 100] | +0.01 % |
| Gain selector without memory input | 56.0 % [52.4, 59.0] | 95.2 % [90.3, 97.7] | 59.4 % [54.0, 63.5] | 2.5 % [2.0, 3.0] | 94 % [91, 95] | 16 % [12, 22] | +0.15 % |
| Sighting forecaster, new | 46.8 % [42.3, 52.5] | 62.8 % [55.3, 72.6] | 48.0 % [43.2, 53.2] | 2.5 % [2.0, 3.0] | 59 % [55, 63] | 51 % [44, 58] | +1.27 % |
| Sighting forecaster, any | 46.7 % [42.1, 51.4] | 58.6 % [51.6, 66.2] | 47.9 % [44.1, 52.4] | 3.0 % [2.5, 3.6] | 55 % [51, 58] | 99 % [98, 100] | +1.30 % |
| MVSelect port, stale | 39.5 % [35.8, 43.2] | 47.2 % [39.7, 54.8] | 40.4 % [36.2, 44.2] | 2.4 % [1.9, 2.9] | 9 % [8, 11] | 84 % [81, 87] | +2.25 % |
| Scheduler port, re-acquisition | 52.8 % [49.3, 56.1] | 77.6 % [69.7, 84.1] | 54.8 % [51.0, 58.8] | 3.2 % [2.6, 3.9] | 67 % [64, 69] | 85 % [83, 87] | +0.39 % |
| Scheduler port, belief | 48.3 % [44.5, 51.8] | 67.9 % [58.7, 75.8] | 51.5 % [46.9, 55.8] | 2.7 % [2.1, 3.3] | 67 % [65, 69] | 59 % [55, 63] | +1.15 % |
| Visibility oracle | 99.1 % [98.4, 99.6] | 100.0 % [100.0, 100.0] | 99.3 % [98.9, 99.7] | 6.8 % [5.7, 8.0] | 89 % [87, 91] | 50 % [47, 53] | −1.71 % |
| Clairvoyant query | 83.3 % [80.3, 86.1] | 90.3 % [84.5, 95.1] | 85.9 % [82.3, 89.3] | 5.9 % [4.9, 7.0] | 40 % [38, 42] | 52 % [50, 54] | −7.64 % |
| All five feeds (20 frames/s) | 100.0 % [100.0, 100.0] | 100.0 % [100.0, 100.0] | 100.0 % [100.0, 100.0] | 2.0 % [1.6, 2.4] |  |  | −1.44 % |

</details>

### Where on the map the frames help

The registry keeps each score as a sum over the 64 regions. To see where on the map the frames help, the stored observer was run once more on the test matches and its squared error kept region by region (`scripts/exploratory_region_skill.py`). The Brier scores of that run equal the stored ones (0.04152 with one frame per step and 0.04092 with all five feeds). The analysis was added after the freeze; no registered statement refers to it.

![Where on the map one frame per step beats the prior](figures/region_skill_de_dust2_light.png)

**Figure 18. Where on the map one frame per step beats the prior.** The regions of `de_dust2` again, now shaded by how far the main observer with one frame per step in rotation lowers the Brier score of the side-and-time prior in each region (label tokens; the 5 test matches, 87 episodes per side). A region is left as an outline when the 95 % interval of its reduction, from resampling matches and rounds, is not above zero; 27 of 64 regions are filled on the left and 31 on the right, and 1 region lies below zero with the whole interval. Exploratory: computed after the freeze, with no correction for the number of regions, and with so few matches such intervals are somewhat too narrow. The table view gives the reduction per named place, also with all five feeds.

<details><summary>Table view</summary>

| Place | Regions | Locating the Counter-Terrorists, one frame per step | Locating the Counter-Terrorists, all five feeds | Locating the Terrorists, one frame per step | Locating the Terrorists, all five feeds |
|:---|---:|---:|---:|---:|---:|
| A Ramp | 2 | 14.9 % [5.6, 21.3] | 15.3 % [6.4, 22.6] | 19.5 % [−10.2, 36.7] | 19.4 % [−11.3, 38.6] |
| B Doors | 2 | 4.9 % [2.5, 7.2] | 5.3 % [2.7, 8.2] | 8.2 % [−10.9, 19.4] | 6.4 % [−57.0, 19.3] |
| Bombsite A | 2 | 11.3 % [5.7, 18.1] | 11.2 % [5.2, 19.3] | 29.5 % [20.0, 38.1] | 31.5 % [20.2, 41.3] |
| Bombsite B | 7 | 5.3 % [3.0, 7.4] | 5.8 % [3.8, 7.7] | 26.4 % [17.1, 34.5] | 31.5 % [20.8, 38.8] |
| CT Spawn | 2 | 6.4 % [4.1, 8.8] | 7.8 % [5.3, 10.3] | 0.4 % [−1.6, 4.3] | −0.9 % [−15.2, 3.7] |
| Catwalk | 2 | 6.7 % [2.0, 10.6] | 11.5 % [6.0, 16.4] | 9.6 % [0.1, 17.6] | 11.3 % [1.5, 19.1] |
| Extended A | 2 | 7.0 % [3.2, 11.4] | 8.1 % [4.1, 12.9] | 21.0 % [13.2, 28.7] | 25.2 % [16.6, 33.0] |
| Hole | 1 | 4.5 % [0.3, 8.7] | 5.4 % [0.0, 11.1] | 9.5 % [−11.5, 17.6] | 11.7 % [−27.0, 19.3] |
| Long A | 4 | 6.2 % [4.1, 8.9] | 8.2 % [5.6, 12.2] | 18.0 % [9.4, 27.0] | 20.4 % [11.6, 29.2] |
| Long Doors | 5 | 0.2 % [−2.8, 2.7] | 2.1 % [−1.1, 5.5] | 6.7 % [3.6, 10.7] | 6.4 % [3.1, 9.9] |
| Lower Tunnel | 2 | 3.3 % [0.2, 7.2] | 6.1 % [0.6, 11.3] | 8.7 % [4.7, 12.6] | 9.8 % [5.4, 14.3] |
| Mid Doors | 4 | 2.7 % [1.1, 4.0] | 3.9 % [2.0, 5.7] | 9.7 % [6.0, 13.4] | 14.0 % [7.6, 19.8] |
| Middle | 2 | 6.0 % [2.8, 9.4] | 10.4 % [6.0, 15.7] | 11.7 % [6.3, 17.2] | 11.8 % [6.5, 16.8] |
| Outside Long | 4 | −0.5 % [−1.9, 0.2] | −0.1 % [−2.8, 1.7] | 2.1 % [0.1, 3.7] | 2.4 % [0.0, 4.3] |
| Outside Tunnel | 2 | 0.8 % [−26.0, 2.4] | 1.0 % [−71.7, 5.7] | 5.5 % [2.0, 8.3] | 4.3 % [0.3, 7.7] |
| Pit | 1 | 6.7 % [−2.0, 13.2] | 7.8 % [0.2, 20.7] | 3.0 % [below −100, 30.5] | 11.2 % [below −100, 41.8] |
| Short Stairs | 2 | 1.4 % [−2.4, 7.1] | 3.9 % [0.2, 9.3] | 8.5 % [2.0, 15.2] | 9.2 % [2.0, 16.6] |
| Side | 1 | 0.9 % [below −100, 3.1] | −0.8 % [below −100, 7.4] | 11.8 % [−35.8, 23.9] | 8.3 % [−48.2, 19.1] |
| T Ramp | 1 | 3.9 % [−27.8, 28.5] | 2.3 % [−87.0, 40.8] | 5.0 % [−3.1, 11.7] | 3.0 % [−11.2, 10.4] |
| T Spawn | 4 | 3.4 % [−26.2, 9.0] | 5.9 % [below −100, 17.3] | 1.2 % [−1.2, 4.0] | 1.4 % [−1.0, 4.3] |
| Top of Mid | 4 | 3.6 % [−0.2, 7.8] | 8.9 % [−0.6, 17.6] | 5.2 % [2.2, 8.9] | 7.5 % [4.2, 11.8] |
| Tunnel Stairs | 1 | 2.5 % [0.1, 5.7] | 3.7 % [0.4, 7.3] | 3.0 % [0.0, 5.4] | 2.0 % [−3.2, 5.3] |
| Under A | 3 | 7.2 % [5.3, 9.4] | 7.8 % [6.2, 9.6] | 3.0 % [0.9, 8.6] | 6.9 % [0.1, 14.0] |
| Upper Tunnel | 4 | 3.5 % [1.5, 6.7] | 6.0 % [3.0, 10.3] | 4.4 % [0.5, 8.2] | 5.7 % [0.4, 10.5] |

</details>

For locating the Counter-Terrorists the reduction is largest at A Ramp (14.9 % [5.6, 21.3]), Bombsite A (11.3 % [5.7, 18.1]) and Under A (7.2 % [5.3, 9.4]); at Outside Long, Long Doors, Top of Mid and Short Stairs its interval is less than ten points wide and includes zero. For locating the Terrorists the reduction is largest at Bombsite A (29.5 % [20.0, 38.1]), Bombsite B (26.4 % [17.1, 34.5]) and Extended A (21.0 % [13.2, 28.7]); at T Spawn, Tunnel Stairs and CT Spawn its interval is less than ten points wide and includes zero. Summed over all regions the reduction is 5.3 % [4.3, 6.4] for locating the Counter-Terrorists and 9.0 % [6.9, 11.7] for locating the Terrorists. Without any frame the same observer stays within 0.5 % of the prior on both sides, so nearly all of the reduction comes from the purchased frames. Bombsite A is among the three places with the largest reduction on both sides.

### A control task where selection must matter

On the real task no selector beats the rotation by much. That could mean selection has little to offer there, or that the selector training does not work. The control separates the two. It keeps the replays and changes what the frames report: at every step one teammate feed reports every living opponent and the other feeds report none, and the informative feed changes every three seconds on average. A policy that finds that feed and stays on it does far better than a rotation.

| Policy, one frame per step | Brier vs rotation | 95 % interval | Share of the rotation-to-all-five gap recovered |
|:---|---:|---:|---:|
| All five feeds (20 frames/s) | −89.34 % | [−91.11, −87.10] | 100 % by definition |
| Gain selector as first built (one network over all slots) | +78.86 % | [+72.07, +85.70] | −88 % [−96, −81] |
| MVSelect port, stale views | +91.54 % | [+81.33, +103.26] | −102 % [−117, −90] |
| Scheduler port, re-acquisition reward | −21.79 % | [−25.05, −18.01] | 24 % [20, 28] |
| Follow the last sighting | −63.53 % | [−64.74, −62.21] | 71 % [70, 73] |
| Random living teammate | +22.51 % | [+20.36, +24.57] | −25 % [−27, −23] |
| Visibility oracle (hindsight) | −89.21 % | [−91.00, −86.95] | 100 % [100, 100] |
| Clairvoyant query (hindsight) | −87.64 % | [−89.46, −85.40] | 98 % [98, 99] |

*Positive control on `de_dust2`, first quick run, before the freeze (validation matches, observer trained for 400 steps, selectors for one round). The last column is the share of the difference between the rotation and all five feeds that a policy recovers; a negative share means the policy is worse than the rotation.*

In that first run the gain selector scored 79 % worse than the rotation, while the hand-written rule that follows the last sighting recovered 71 % of the gap between the rotation and all five feeds. A learned selector that loses to a blind rotation on a task this plain has a defect, and finding such defects is what the control is for. The run was short (an observer trained for 400 steps, selectors for one round of gain collection) and predates the rule against asking a dead camera again, so it shows that something was wrong and not how much.

A diagnostic on the same stored observer trained two designs of the scoring network for three rounds each (validation matches, scores before recalibration: rotation 0.01368, all five feeds 0.00228). The first design, one network over the concatenated slots, went from 0.02245 after one round to 0.00643 after three, 63.6 % of the gap. A network that scores every camera slot with the same weights reached 0.00701 after one round and 0.00573 after three, 69.7 % of the gap, and became the gain selector of the study. The hand-written rule recovered 74.7 %. These shares are point estimates on validation matches; no interval was computed for them. The threshold of the frozen control, one half of the gap, was set with these numbers known. The script and its output are in `reports/review/diagnostics/`.

| Policy, one frame per step | Brier vs rotation | 95 % interval | Share of the rotation-to-all-five gap recovered |
|:---|---:|---:|---:|
| All five feeds (20 frames/s) | −95.99 % | [−97.52, −93.99] | 100 % by definition |
| Gain selector | −66.44 % | [−69.05, −63.69] | 69 % [67, 71] |
| Gain selector, first scorer design | −43.18 % | [−47.00, −39.20] | 45 % [41, 49] |
| MVSelect port, stale views | +57.70 % | [+50.28, +64.86] | −60 % [−68, −52] |
| Scheduler port, re-acquisition reward | −67.84 % | [−70.80, −65.29] | 71 % [69, 73] |
| Follow the last sighting | −73.01 % | [−75.71, −70.18] | 76 % [74, 78] |
| Random living teammate | +28.62 % | [+23.14, +34.13] | −30 % [−35, −24] |
| Visibility oracle (hindsight) | −96.16 % | [−97.79, −94.05] | 100 % [100, 101] |
| Clairvoyant query (hindsight) | −95.64 % | [−97.22, −93.55] | 100 % [99, 100] |

*Positive control on `de_dust2`, run under the frozen protocol (test matches, full training). The last column is the share of the difference between the rotation and all five feeds that a policy recovers; a negative share means the policy is worse than the rotation.*

The verdict of the control, on this map and on a second one, is given with the confirmatory results.

### When to look

![Development map: choosing when to look, against looking at a fixed rate](figures/dev_timing_light.png)

**Figure 19. Development map: choosing when to look, against looking at a fixed rate.** `de_dust2` test split, same observer. Blue: the rotation over living teammates at fixed rates. The other lines are placed at the frame rate they actually used. A point below the blue line at the same rate would mean that timing or selection saved frames.

<details><summary>Table view</summary>

| Policy | Frames/s bought | Brier now | vs rotation at the same rate |
|:---|---:|---:|---:|
| Rotation, every 32 steps | 0.13 | 0.04373 |  |
| Rotation, every 16 steps | 0.26 | 0.04334 |  |
| Rotation, every 8 steps | 0.51 | 0.04287 |  |
| Rotation, every 4 steps | 1.01 | 0.04243 |  |
| Rotation, every 2 steps | 2.00 | 0.04194 |  |
| Rotation, 1 per step | 4.00 | 0.04152 |  |
| Rotation, 2 per step | 8.00 | 0.04125 |  |
| Gain selector, queries only when its predicted gain is high | 0.13 | 0.04378 |  |
| Gain selector, queries only when its predicted gain is high | 0.24 | 0.04351 | +0.30 % |
| Gain selector, queries only when its predicted gain is high | 0.49 | 0.04300 | +0.26 % |
| Gain selector, queries only when its predicted gain is high | 0.95 | 0.04258 | +0.27 % |
| Gain selector, queries only when its predicted gain is high | 1.89 | 0.04215 | +0.41 % |
| Gain selector at a fixed lower rate | 0.51 | 0.04281 | −0.15 % |
| Gain selector at a fixed lower rate | 1.01 | 0.04246 | +0.08 % |
| Gain selector at a fixed lower rate | 2.00 | 0.04192 | −0.05 % |
| Follow the last sighting at a fixed lower rate | 0.51 | 0.04287 | −0.01 % |
| Follow the last sighting at a fixed lower rate | 1.01 | 0.04244 | +0.03 % |
| Follow the last sighting at a fixed lower rate | 2.00 | 0.04191 | −0.07 % |
| All five feeds at once, less often | 1.03 | 0.04269 | +0.66 % |
| All five feeds at once, less often | 4.03 | 0.04183 | +0.76 % |

</details>

Reading the figure against the blue line, with each alternative compared at the frame rate it actually used (log-linear interpolation of the rotation's scores): Gain selector, queries only when its predicted gain is high: worse than the rotation at the same frame rate, at each of its four rates inside the range of the rotation's rates (1 further point lies outside it): +0.26 % to +0.41 %. Gain selector at a fixed lower rate: on both sides of the rotation at the same frame rate, at each of its three rates inside the range of the rotation's rates: −0.15 % to +0.08 %. Follow the last sighting at a fixed lower rate: on both sides of the rotation at the same frame rate, at each of its three rates inside the range of the rotation's rates: −0.07 % to +0.03 %. All five feeds at once, less often: worse than the rotation at the same frame rate, at each of its two rates inside the range of the rotation's rates: +0.66 % to +0.76 %. These comparisons are descriptive; they have no interval and were run on the development map only.

### Memory variants

| Main observer against | Rotation, 4 frames/s | Rotation, 8 frames/s | All five, 20 frames/s | Rotation, 0.5 frames/s | No frames |
|:---|---:|---:|---:|---:|---:|
| Recurrent state only | −2.54 % [−3.20, −1.89] | −3.04 % [−3.82, −2.34] | −3.83 % [−4.58, −3.15] | −0.25 % [−0.90, +0.36] | −0.13 % [−0.31, +0.01] |
| Evidence memory only | +0.36 % [+0.03, +0.72] | +0.34 % [−0.07, +0.73] | +0.23 % [−0.22, +0.69] | +0.24 % [−0.01, +0.49] | +0.27 % [+0.17, +0.40] |
| No memory | −3.79 % [−4.70, −3.06] | −3.38 % [−4.17, −2.72] | −3.22 % [−3.95, −2.50] | −2.76 % [−4.04, −1.68] | +0.21 % [+0.06, +0.39] |
| Recurrent over the last 2 s only | −3.36 % [−4.11, −2.70] | −3.79 % [−4.61, −3.04] | −4.33 % [−5.16, −3.62] | −2.22 % [−3.27, −1.28] | −0.29 % [−0.40, −0.17] |
| Main observer, memory learned from a random start | −0.46 % [−0.87, −0.04] | −0.73 % [−1.18, −0.29] | −1.32 % [−1.90, −0.79] | +0.20 % [−0.07, +0.46] | +0.16 % [+0.07, +0.25] |

*Development map: relative difference in Brier score of the main observer against each alternative memory, fed the same frames (negative: main observer better). Brackets are 95 % intervals over matches and rounds of this map.*

The observer that is recurrent over the last two seconds only trains more than ten times slower per step than the others. It received a third of the training steps at half the batch size, and its best validation step was its last one, so its row may overstate its error. It was run on this map only and no hypothesis refers to it.

| Specialist | Scored on | Specialist, Brier | Main observer, Brier | Main observer against specialist | 95 % interval |
|:---|:---|---:|---:|---:|---:|
| Fine-tuned for the one-frame rotation | Rotation, 4 frames/s | 0.04144 | 0.04152 | +0.19 % | [−0.11, +0.48] |
| Fine-tuned for all five feeds | All five, 20 frames/s | 0.04074 | 0.04092 | +0.44 % | [+0.10, +0.80] |
| Trained from scratch for the one-frame rotation | Rotation, 4 frames/s | 0.04212 | 0.04152 | −1.42 % | [−2.01, −0.88] |
| Trained from scratch for all five feeds | All five, 20 frames/s | 0.04116 | 0.04092 | −0.56 % | [−1.22, −0.01] |

*Development map: the main observer was trained on a mixture of acquisition schedules; each specialist saw one schedule and is scored on that schedule. Positive: the specialist is better. The fine-tuned specialists start from the main observer's weights and are kept only if they beat them on validation; the others were trained from scratch on their schedule.*

### What the observer is given

The privileged token of a purchased frame holds two kinds of information: where the camera player stands and looks, with that player's health and flash state, and the regions of the opponents visible in the frame. The main observer was retrained with each kind alone, and with a perfect sensor that returns the true current occupancy in every purchased frame. A second comparison sets the observer that reads the sightings alone against the classical trackers on the same purchased frames; for the persistence rule, which reads nothing else, this is the like-for-like comparison.

| Input of the observer | Rotation, 4 frames/s | Rotation, 8 frames/s | All five, 20 frames/s |
|:---|---:|---:|---:|
| Detections only (regions of visible opponents) | 0.04230 (+1.87 %) | 0.04181 (+1.34 %) | 0.04148 (+1.35 %) |
| Own state only (no opponent fields) | 0.04234 (+1.97 %) | 0.04239 (+2.75 %) | 0.04243 (+3.69 %) |
| Perfect sensor: the true current occupancy in every purchased frame | 0.00035 (−99.17 %) | 0.00025 (−99.39 %) | 0.00025 (−99.38 %) |

*Development map: Brier score of observers of the main design, each trained and tested with another input, on the same test episodes and acquisition (in brackets: relative to the observer that reads the privileged token; positive means the other input is worse).*

| Observer given sightings only, against | Rotation, 4 frames/s | Rotation, 8 frames/s | All five, 20 frames/s |
|:---|---:|---:|---:|
| Persistence rule (reads the same sightings) | −2.62 % [−3.46, −1.81] | −2.86 % [−3.68, −2.06] | −2.84 % [−3.79, −1.91] |
| Transition filter (also reads the camera player's pose) | −2.60 % [−3.36, −1.88] | −3.07 % [−3.90, −2.31] | −3.54 % [−4.38, −2.70] |

*Development map: the main observer retrained on a token that holds the regions of the opponents visible in the frame and nothing else, against the classical trackers on the same purchased frames. Relative difference in Brier score; negative: the learned observer is better. Brackets are 95 % intervals over matches and rounds.*

Measured against the prior (0.04466) at one frame per step, the observer that is given the camera player's own state and no opponent field keeps 74 % of the improvement the full token gives, and the observer given the sightings alone 75 %; with all five feeds the shares are 60 % and 85 %. Each kind of information alone recovers most of the improvement at one frame per step, and the two shares add up to more than the whole: to a large part the camera player's own state and the sightings stand in for each other. The shares are point estimates from one training run of each observer. The perfect sensor is a check of the machinery: handed the true occupancy in the purchased frame, the observer's error all but vanishes (0.00035). Given the sightings alone, the learned observer still beats both classical trackers on the same frames, by 2.6 to 3.5 %: its advantage over them is not only an advantage of input.

### Training seeds

| Configuration | Seeds | Brier now, mean | SD over seeds | Log loss now, mean | SD over seeds |
|:---|---:|---:|---:|---:|---:|
| Main observer, rotation over living teammates | 3 | 0.04147 | 0.00005 | 0.15025 | 0.00018 |
| Main observer, rotation over living teammates, two frames per step | 3 | 0.04120 | 0.00006 | 0.14919 | 0.00023 |
| Main observer, all five feeds | 3 | 0.04090 | 0.00002 | 0.14811 | 0.00011 |
| Main observer, gain selector | 3 | 0.04152 | 0.00006 | 0.15057 | 0.00012 |
| Recurrent state only, rotation over living teammates | 3 | 0.04259 | 0.00006 | 0.15511 | 0.00051 |
| Recurrent state only, all five feeds | 3 | 0.04261 | 0.00006 | 0.15522 | 0.00040 |
| Evidence memory only, rotation over living teammates | 3 | 0.04143 | 0.00013 | 0.15025 | 0.00052 |
| Evidence memory only, all five feeds | 3 | 0.04087 | 0.00009 | 0.14805 | 0.00038 |
| Main observer without the hand-written memory start, rotation over living teammates | 3 | 0.04178 | 0.00009 | 0.15135 | 0.00034 |
| Main observer without the hand-written memory start, all five feeds | 3 | 0.04155 | 0.00009 | 0.15015 | 0.00029 |
| Main observer fine-tuned for the rotation, rotation over living teammates | 3 | 0.04144 | 0.00001 | 0.15013 | 0.00007 |
| Main observer fine-tuned for all five feeds, all five feeds | 3 | 0.04075 | 0.00006 | 0.14762 | 0.00028 |

*Development map, training seeds 0, 1, 2: the spread of the test score over independently trained observers (and selectors).*

| Statement | Comparison | All seeds | 95 % interval | Per seed | SD over seeds | Same sign in every seed |
|:---|:---|---:|---:|:---|---:|:---|
| `C1` | All five feeds vs a single feed | −4.44 % | [−5.78, −3.30] | −4.37 %, −4.62 %, −4.33 % | 0.16 % | yes |
| `C2a-1` | Memory vs no memory, one frame per step | −3.89 % | [−4.80, −3.18] | −3.79 %, −3.93 %, −3.96 % | 0.09 % | yes |
| `C2a-2` | Memory vs no memory, all five feeds | −3.32 % | [−4.09, −2.57] | −3.22 %, −3.26 %, −3.48 % | 0.14 % | yes |
| `C2b-1` | Full memory vs recurrent state only, one frame per step | −2.63 % | [−3.29, −2.01] | −2.54 %, −2.57 %, −2.79 % | 0.13 % | yes |
| `C2b-2` | Full memory vs recurrent state only, all five feeds | −4.00 % | [−4.80, −3.35] | −3.82 %, −4.04 %, −4.15 % | 0.17 % | yes |
| `C2b-3` | Evidence memory without its hand-written start vs recurrent state only, one frame per step | −1.90 % | [−2.41, −1.36] | −2.09 %, −1.83 %, −1.78 % | 0.17 % | yes |
| `C2b-4` | Evidence memory without its hand-written start vs recurrent state only, all five feeds | −2.49 % | [−3.18, −1.87] | −2.54 %, −2.26 %, −2.69 % | 0.22 % | yes |
| `C2d-1` | Full memory vs evidence memory only, one frame per step | +0.08 % | [−0.35, +0.52] | +0.36 %, −0.37 %, +0.26 % | 0.40 % | no |
| `C2d-2` | Full memory vs evidence memory only, all five feeds | +0.08 % | [−0.35, +0.56] | +0.23 %, −0.22 %, +0.22 % | 0.26 % | no |
| `C2c-1` | Learned observer vs persistence rule, one frame per step | −4.52 % | [−5.90, −3.29] | −4.40 %, −4.61 %, −4.56 % | 0.11 % | yes |
| `C2c-2` | Learned observer vs persistence rule, all five feeds | −4.19 % | [−5.57, −2.99] | −4.14 %, −4.24 %, −4.20 % | 0.05 % | yes |
| `C2c-3` | Learned observer vs transition filter, one frame per step | −4.50 % | [−5.58, −3.46] | −4.38 %, −4.59 %, −4.54 % | 0.11 % | yes |
| `C2c-4` | Learned observer vs transition filter, all five feeds | −4.88 % | [−5.96, −3.94] | −4.83 %, −4.93 %, −4.88 % | 0.05 % | yes |
| `C4-1` | All five feeds vs rotation, one frame per step | −1.36 % | [−1.83, −0.96] | −1.44 %, −1.33 %, −1.33 % | 0.06 % | yes |
| `C4-1b` | All five feeds vs rotation, each with an observer fine-tuned for it | −1.66 % | [−2.19, −1.21] | −1.69 %, −1.51 %, −1.79 % | 0.14 % | yes |
| `C4-2` | Visibility oracle vs rotation | −1.57 % | [−2.01, −1.20] | −1.71 %, −1.41 %, −1.59 % | 0.15 % | yes |
| `C4-3` | Clairvoyant one-frame query vs all five feeds | −6.41 % | [−6.99, −5.81] | −6.30 %, −6.26 %, −6.67 % | 0.22 % | yes |
| `C5-1` | Gain selector vs rotation | +0.12 % | [−0.13, +0.46] | −0.01 %, +0.08 %, +0.30 % | 0.16 % | no |
| `C5-2` | Gain selector vs adapted MVSelect | −2.13 % | [−2.81, −1.54] | −2.22 %, −2.15 %, −2.02 % | 0.10 % | yes |
| `C5-3` | Gain selector vs adapted camera scheduler | −0.31 % | [−0.65, +0.06] | −0.40 %, −0.43 %, −0.09 % | 0.19 % | yes |
| `C5-4` | Random coverage vs rotation | +0.53 % | [+0.25, +0.83] | +0.52 %, +0.55 %, +0.52 % | 0.02 % | yes |
| `C7-2` | Sightings withheld vs matched frames withheld, all five feeds | +4.62 % | [+3.83, +5.56] | +4.82 %, +4.50 %, +4.55 % | 0.17 % | yes |
| `C7-3` | Sightings withheld vs matched frames withheld, one frame per step | +2.85 % | [+2.36, +3.41] | +2.98 %, +2.76 %, +2.81 % | 0.11 % | yes |
| `C7-5a` | Old frames in a shuffled order, all five feeds | +1.95 % | [+0.47, +4.19] | +4.38 %, +0.77 %, +0.69 % | 2.11 % | yes |
| `C7-5b` | Old frames in a shuffled order, one frame per step | +0.64 % | [+0.29, +1.16] | +0.73 %, +0.48 %, +0.72 % | 0.14 % | yes |
| `M1` | Sightings withheld vs intact, all five feeds | +4.58 % | [+3.80, +5.51] | +4.76 %, +4.47 %, +4.51 % | 0.16 % | yes |
| `M2` | Memory cleared every 2 s vs intact, all five feeds | +10.79 % | [+5.31, +18.65] | +19.12 %, +5.04 %, +8.22 % | 7.39 % | yes |
| `M3` | All frames in a shuffled order vs intact, all five feeds | +10.94 % | [+8.69, +13.16] | +11.18 %, +10.70 %, +10.93 % | 0.24 % | yes |

*Development map: the paired statements of the protocol, recomputed with every training seed. Relative difference in Brier score; the interval resamples matches, rounds and seeds. The same measurement on the confirmatory maps is in the section *Two more training runs on every map*.*

The equivalence statements are the ones that a single training seed could decide by chance. On this map: `C2d-1` (margin ±1 %): standard deviation over seeds 0.40 %, largest difference of a single seed 0.37 %; `C2d-2` (margin ±1 %): standard deviation over seeds 0.26 %, largest difference of a single seed 0.23 %; `C5-1` (margin ±1 %): standard deviation over seeds 0.16 %, largest difference of a single seed 0.30 %.

For 26 of the 28 statements the standard deviation over seeds is at most 0.40 %. The size of `C7-5a` (+0.69 % to +4.38 %) and of `M2` (+5.04 % to +19.12 %) depends on the training run. These conditions feed the observer a replay it never met in training (old frames in a shuffled order, a memory that is cleared every two seconds), and how badly a trained observer takes that differs from run to run, although the direction does not.

### Evidence removal, including the plain recurrent observer

| Trace | Sightings withheld | Matched frames withheld | Memory cleared every 2 s | Every frame at another frame's time | Old frames in shuffled order |
|:---|---:|---:|---:|---:|---:|
| Main observer, rotation | +2.93 % [+2.46, +3.50] | −0.04 % [−0.07, −0.02] | +19.40 % [+18.45, +20.44] | +7.17 % [+5.01, +9.36] | +0.72 % [+0.22, +1.19] |
| Main observer, all five | +4.76 % [+3.94, +5.75] | −0.06 % [−0.10, −0.03] | +19.11 % [+17.44, +21.04] | +11.18 % [+8.84, +13.59] | +4.37 % [+3.28, +5.58] |
| Main observer, gain selector | +2.94 % [+2.47, +3.52] | −0.02 % [−0.0424, +0.0002] | +19.30 % [+18.26, +20.44] | +7.09 % [+5.00, +9.20] | +0.76 % [+0.34, +1.27] |
| Recurrent state only, rotation | +1.11 % [+0.67, +1.57] | −0.07 % [−0.15, −0.02] | +8.49 % [+7.68, +9.42] | +4.98 % [+3.43, +6.71] | +0.95 % [+0.01, +2.11] |
| Recurrent state only, all five | +1.01 % [+0.56, +1.53] | −0.11 % [−0.20, −0.03] | +8.47 % [+7.54, +9.42] | +5.33 % [+3.54, +7.28] | +1.73 % [+0.51, +3.06] |

*Development map: change in Brier score against the intact trace when evidence is removed from the frames a policy bought. In the last column the frames of the first half of a round are permuted among themselves and only the second half is scored, against the intact trace scored on the same steps.*

### Adapting observer and selector together

| Joint adaptation, one frame per step | Brier | Reference | Relative difference | 95 % interval |
|:---|---:|---:|---:|---:|
| Fine-tuned observer with the original selector, against the frozen pair | 0.04143 | 0.04151 | −0.20 % | [−0.72, +0.37] |
| Fine-tuned observer with a refitted selector, against the frozen pair | 0.04156 | 0.04151 | +0.10 % | [−0.67, +0.85] |
| Fine-tuned observer under the rotation, against the frozen observer under the rotation | 0.04150 | 0.04152 | −0.05 % | [−0.57, +0.50] |

*Development map: the observer fine-tuned on the gain selector's own acquisition traces, then the selector refitted on the fine-tuned observer. Negative: the adapted system is better than the reference.*

### Calibration

| Configuration | Brier raw | Brier calibrated | Log loss raw | Log loss calibrated | Slope | Offset |
|:---|---:|---:|---:|---:|---:|---:|
| Main observer, rotation | 0.04166 | 0.04152 | 0.15136 | 0.15046 | 0.85 | −0.27 |
| Main observer, all five feeds | 0.04112 | 0.04092 | 0.14963 | 0.14824 | 0.84 | −0.27 |
| Main observer, gain selector | 0.04165 | 0.04151 | 0.15152 | 0.15058 | 0.85 | −0.27 |
| Persistence rule, all five feeds | 0.04281 | 0.04269 | 0.16285 | 0.16245 | 1.02 | −0.16 |
| Side-and-time prior | 0.04469 | 0.04466 | 0.17005 | 0.16998 | 0.99 | −0.13 |

*Development map: test scores before and after the two-parameter logistic calibration fitted on validation matches (slope and offset on the logit). A slope below 1 means the raw forecasts were over-confident.*

![Development map: reliability of the forecasts](figures/dev_reliability_light.png)

**Figure 20. Development map: reliability of the forecasts.** Test split, main observer under the rotation, 3,396,480 region-steps, grouped by forecast in bins of equal width in log-odds; a calibrated forecaster lies on the diagonal. The base rate of an occupied region is 5.2 %, so most of the mass sits at the lower left.

<details><summary>Table view</summary>

| Configuration | Base rate | ECE now, raw | ECE now, calibrated | ECE +1 s, raw | ECE +1 s, calibrated |
|:---|---:|---:|---:|---:|---:|
| Side-and-time prior | 5.22 % | 0.408 % | 0.181 % | 0.421 % | 0.195 % |
| Main observer, rotation | 5.22 % | 0.674 % | 0.142 % | 0.708 % | 0.134 % |
| Main observer, rotation, two frames per step | 5.22 % | 0.754 % | 0.142 % | 0.793 % | 0.127 % |
| Main observer, all five feeds | 5.22 % | 0.815 % | 0.188 % | 0.861 % | 0.190 % |
| Main observer, gain selector | 5.22 % | 0.668 % | 0.118 % | 0.690 % | 0.113 % |

</details>

| Slot-permutation check | Brier | Reference | Relative difference | 95 % interval |
|:---|---:|---:|---:|---:|
| Gain selector, camera slots relabelled (first relabelling) | 0.04147 | 0.04151 | −0.11 % | [−0.47, +0.25] |
| Gain selector, camera slots relabelled (second relabelling) | 0.04153 | 0.04151 | +0.04 % | [−0.35, +0.42] |
| Rotation over living teammates, camera slots relabelled (first relabelling) | 0.04154 | 0.04152 | +0.05 % | [−0.39, +0.41] |
| Rotation over living teammates, camera slots relabelled (second relabelling) | 0.04158 | 0.04152 | +0.15 % | [−0.09, +0.38] |

*Development map: the same policy and observer with the five camera slots relabelled at random within each episode, against the original order. A difference would mean something depends on a camera's fixed identity.*

## Limitations and disclosures

* **One registered training run per confirmatory map; two more were added afterwards.** The verdicts of this report come from one run per map with seed 0. Their intervals resample test matches and rounds with the trained models held fixed, so they describe the test data and not the variation between training runs. The plan asks for three training seeds for the final comparison. Two further runs per map were made, but only after the registered results had been read: they are an exploratory replication, analysed by a specification written before they started, and they change no verdict (section *Two more training runs on every map*). Analysed alone by the registered rule, both new seeds gave the registered verdict for 32 of the 34 statements. The others: `C2d-1` (full memory vs evidence memory only, one frame per step) was inconclusive with seed 1 (−0.32 % [−0.59, −0.04], 5 of 7 maps); `C2d-2` (full memory vs evidence memory only, all five feeds) was inconclusive with seed 1 (−0.62 % [−0.90, −0.33], 5 of 7 maps). Three seeds are few: an interval that resamples them is coarse at that level, which is why every seed's own estimate is shown next to it. The control task and the visual track rest on one training run each.
* **The development map is not evidence.** `de_dust2` was used to design the method and its test split was scored many times. Its numbers are shown for comparison and for analyses that were run nowhere else; none of them carries a verdict.
* **What was known about the confirmatory maps before the freeze.** Label-table statistics that involve no model (how often a frame shows an opponent, how long sightings last, what a rotation would catch, whether a camera that stopped delivering frames ever delivers again) had been computed on all eight maps. No occupancy model, policy or diagnostic had been run on the seven confirmatory maps. One model had touched one of them: the perception adapter of the visual track for `de_mirage` was trained on that map's training matches, its detection metrics on validation matches were printed, and it was applied to every frame of that map (which uses no label), before the freeze. It plays no part in the privileged-token track, and the visual hypotheses were frozen separately afterwards.
* **The hypothesis list was rewritten with development results in view.** A second independent review, before the freeze, found statements that followed from other statements, a comparison against a handicapped reference, statistics that divide by a small difference and an evidence-removal condition that did not test what its text said. The list was rewritten, the directions of the learned-selection statements were set from development-map numbers, the selector's network was replaced after a positive control, the search grid of the classical trackers was widened three times (and twice more for the read-outs of the visual track), and fine-tuned specialist observers were added. All of this preceded the freeze and none of it used a confirmatory map; it is listed in `reports/review/FAIRNESS_REVIEW.md` and in the ledger.
* **Other choices made after looking at development results.** The evidence memory, the early-stopping rule and the sighting-forecast selectors were added during development. The observer with the evidence memory alone performed slightly better than the main observer on the development map (the main observer's Brier score is +0.36 % [+0.03, +0.72] relative to it at one frame per step); the main observer was kept as designed and the comparison was registered as an equivalence hypothesis. That figure comes from the one training seed that existed when the choice was made; with 3 seeds the difference on the development map is +0.08 % [−0.35, +0.52], and on the confirmatory maps the main observer was the better of the two, by 0.32 % and 0.57 %. The threshold of the positive control (half of the available gain) was chosen after a short control run on the development map had been seen.
* **Rehearsals before the freeze.** Every command the frozen code had to run later (the confirmatory run, the control, the visual pipeline, the analyses) was run once on the development map with a short training budget and scored on validation matches only, to find defects before the code was fixed. Those runs are not results. One of them led to a change: on video the search ranges of the classical trackers ended on a lower edge, and they were extended.
* **The learned selector is below a hand-written rule on the control task; on the real task that depends on the training run.** On the control task, the share of the gap between rotation and all five feeds recovered by the gain selector against *follow the last sighting*: `de_dust2`: 0.69 against 0.76; `de_mirage`: 0.70 against 0.76. On the real task the rule stands at −0.23 % [−0.33, −0.12] against the rotation and the gain selector at −0.06 % [−0.19, +0.07]; compared directly (exploratory), the gain selector is +0.17 % [+0.03, +0.30] relative to the rule. Those are the numbers of the registered run. With the further training runs and the reading fixed before they started, the rule's advantage over the rotation is repeated with every training seed; its lead over the learned selector is not, and depends on the training run. A stronger selector might find gains on the real task that this one does not; the measured headroom limits what can be expected with this observer.
* **The visual hypotheses were fixed with more in view than the main ones.** The addendum for the visual track was frozen after the main protocol had been run with label tokens on the same confirmatory map, and after the complete visual run on the development map. Its record lists what was known (`reports/PROTOCOL_VIS_DINO672_FULL.md`): every result on the development map, the label-token scores of the confirmatory map, and the detection quality of that map's perception adapter on validation frames. No observer, tracker, selector or diagnostic had been run on that map's frames. It is one map with a handful of test matches, no correction for the number of statements is applied, and a verdict there is weaker evidence than a verdict of the main protocol.
* **What happened after the freeze.** No file of the frozen code changed. One run was interrupted: the visual run on the development map was stopped by hand when another development job exhausted the machine's memory, and resumed from its stored rows and trained observers; from then on two jobs ran at a time instead of three and the order of the remaining runs changed. One analysis was added: a re-tuning of the classical trackers with wider search ranges (`scripts/exploratory_edges.py`), reported as exploratory in the memory section. A second analysis was added after the pooled results of the seven maps had been read: the paired contrast between the gain selector and the hand-written rule that follows the last sighting (`scripts/exploratory_rule_vs_selector.py`), reported as exploratory in the selection section. Two figures of the development map were added as well: its regions with how often each holds an opponent in training matches, and, from one more run of the stored observer on the test matches, where the frames lower the Brier score (`scripts/export_region_map.py` and `scripts/exploratory_region_skill.py`); both are descriptive. Last, every confirmatory map was trained two more times by the registered command with other seeds, after the registered results had been read (`scripts/exploratory_seed_replication.py`; section *Two more training runs on every map*): an exploratory replication whose analysis and reading were written to the ledger before the first of those runs started. The script of that analysis and the code that writes its section were completed while the runs were under way, tested on the development map and on placeholder numbers that never entered the result files, and reviewed independently (`reports/review/REPLICATION_REVIEW.md`); the review led to corrections before the analysis was run, and the analysis ran once, when every run was stored. What the section shows beyond the written specification is marked there. During the runs, a look at their progress displayed the scores of one stored row on each of two maps (an ablated observer that is given no frames); nothing was compared with them and nothing was changed because of them. The frozen analysis was not run again. On the development map, eight stored rows of the two-frame budget still dated from before the freeze, one of them from a selector that had since been retrained; they were found from the code identity every row carries and recomputed with the frozen command (seven came out identical; the row of the gain selector at two frames per step changed, and its comparison with the rotation moved from +0.87 % to +0.10 % [−0.21, +0.45]). No row of a confirmatory map was affected. The script that analyses the development map (`scripts/analyze.py`, not part of the frozen code) was changed once, before the further training seeds of that map were stored: its tables use one training seed, and the other seeds enter the seed tables only. The scripts that write this report were edited after the freeze. When this report was built, 20 source files differed from the freeze record or had been added after it, none of them part of the frozen code: `scripts/analyze.py`, `scripts/build_report.py`, `scripts/exploratory_edges.py`, `scripts/exploratory_region_skill.py`, `scripts/exploratory_rule_vs_selector.py`, `scripts/exploratory_seed_replication.py`, `scripts/export_region_map.py`, `scripts/export_release_figures.py`, `scripts/make_social_clip.py`, `scripts/report_charts.py`, `scripts/report_cost.py`, `scripts/report_dev.py`, `scripts/report_doc.py`, `scripts/report_extras.py`, `scripts/report_png.py`, `scripts/report_replication.py`, `scripts/report_sections.py`, `scripts/report_summary.py`, `scripts/report_text.py`, `scripts/report_visual.py`.
* **One confirmatory map was read before the others.** The frozen analysis was run on `de_mirage` alone when that map had finished, about an hour after the freeze, and its statistics were read: they are the label-token side of the visual addendum, whose record lists them, and the label-token column of the visual section. The development analysis was later run on the same rows for that column. Of the other six maps only row counts, code identities and exit codes were looked at until all seven were stored, apart from training and validation lines in the log of the run on `de_ancient`, which the addendum's record lists; then the frozen analysis was run on the complete set. The exploratory re-tuning ran on each map after that map's protocol run; its picks on `de_mirage` were read at once, everything else when all maps were stored. No code and no hypothesis of the main protocol changed in between.
* **The text was written and corrected with results in view.** The paragraphs that read the visual verdicts were completed after those verdicts were known, and an independent review of a draft of this report (`reports/review/REPORT_REVIEW.md`) led to changes in wording, in how verdicts are counted and in what is disclosed. The rule that marks a verdict as *narrowly* decided (the deciding interval end within a tenth of the interval's width of the bound) was also set after the freeze, with the visual results known and before the pooled results of the seven maps existed; the protocol promises the remark and gives no number. After the pooled results of the seven maps had been read, the text was corrected where it no longer matched them (the recurrent state does add a little to the evidence memory; both ports are worse than the rotation; what the positive control shows); the result of the hand-written rule was added to the summary, the selection section and the table of the claim, with the exploratory contrast named above; the labels of two reduced visual inputs were corrected; the sentences that read the tables of input variants and of training seeds were written; and the diagram of the decision step was given a rendered image for the Markdown report. None of this changes a number, a rule or a verdict. The sentences on the hand-written rule (summary, selection section, table of the claim) and on the positive control, and the limitation on training runs, are written from all training seeds; the code that words them for each outcome the further runs could have was completed before their results were read. The registered numbers and verdicts stayed as they were. A fifth independent review compared the final text with the result files (`reports/review/FINAL_TEXT_REVIEW.md`). It found no number, sign, interval, count or verdict that differs from its result file, and 18 places where the wording or an attribution said more than the results or named a comparison imprecisely. They were corrected before the analysis of the further training runs was run, together with the subtitle, which had kept the plan's working headline; none of these corrections changes a number, a rule or a verdict. After the analysis of the further training runs had been read, the text was changed once more, on 2026-12-03, for the public release: the title (now *CS2 Predicting Hidden Opponents with a Limited Budget of Teammate Frames*; the working name was *CS2 Active Belief*), a qualifier in the memory section on the direction of `C2d-1` and `C2d-2`, which the further runs do not repeat, the wording that describes the reviews, and the references to the research plan, a planning document that is not part of the public repository. None of these changes alters a number, a rule or a verdict.
* **Selection was tested with the observer held fixed.** The selectors feed an observer that was trained on a mixture of schedules and never on a schedule that depends on what was seen. Joint adaptation of observer and selector was tried on the development map only.
* **Classical trackers read less than the learned observer.** The persistence rule uses the sightings in a purchased frame, the transition filter the sightings and the camera player's pose; the learned observer reads the whole token. Comparisons with them are comparisons between systems. A comparison in which the learned observer is given the sightings alone exists for the development map only.
* **Privileged tokens are an upper reference for perception.** The label tokens carry the region of each opponent annotated visible in the frame, together with the camera player's own position, heading, health, flash state and alive flag. Health is not shown anywhere in the released frames, so the tokens contain something a frame does not. Results on that track say what memory and selection are worth when perception is perfect; the visual track says how much survives a frozen encoder on small frames.
* **Checkpoints of the development map.** Its seed-0 observers were trained before the fixes that followed the first review. The fixes concern evaluation, cost accounting, tuning and provenance, not the training objective, and the frozen early-stopping rule selects the same checkpoint of the main observer; all evaluations of these checkpoints were recomputed and all selectors retrained with the frozen code. Everything on the confirmatory maps was trained and scored with the frozen code.
* **Frames are small.** Video was reduced from 1280 × 720 to 448 × 252 and stored as JPEG before encoding. Opponents are often a few pixels wide at that size.
* **One data release.** All matches come from one public release of professional-level play on eight maps. Player identities are not part of the tables used here, so overlap of players between training and test matches cannot be measured; whole matches never cross a split.
* **Adapted baselines are ports.** The two published selection methods were re-implemented for this task from their papers, with the changes listed in the literature notes; they are not their authors' code and were not tuned by their authors.
* **The scored quantity is coarse.** Occupancy of 64 regions per map at four steps per second, now and one second ahead. Nothing here tests finer localisation, identity of individual opponents or longer forecasts.
* **A test file was rebuilt.** Before the freeze a failed patch emptied one test file. The project was not under version control; the file was rebuilt from the log of the edits, checked against earlier outputs, and is part of the frozen suite. The ledger notes describe the incident.

## Checks against leakage

The contract is enforced by the replay environment and guarded by tests that attack it. The guarantees, each a passing test:

* outputs do not change when the frames of unselected cameras, or their availability, are replaced by noise;
* outputs at a step do not change when everything after that step is replaced, and do not depend on when the round ends;
* a deployable policy that reaches for labels or for all current frames raises an error; label generation is confined to training rounds;
* observer and selector weights are bit-identical when the test split is replaced by noise before training;
* calibration reads validation labels and never test labels; regions, prior and filter are fitted on training matches only;
* the privileged token of a frame reads only that frame; private labels follow the per-episode relabelling of camera slots;
* the bootstrap resamples whole matches, then whole rounds; no round signature occurs in two splits (a duplicated demo would put one match into two splits).

The suite ran with 166 tests passing and 0 failing (6 skipped: no extracted frames for this map), against code identity `da134a736845498b`. That is the frozen code.

### Independent adversarial review

The plan asks for a separate reviewer to try to break the leakage tests before results are reported. An independent automated reviewer was given the repository and the derived data, none of the authors' reasoning, and one instruction: break the guarantees or show that the evaluation is unsound. It delivered 27 tests. Twelve demonstrated real defects; fifteen were attacks that failed.

It found no path by which unselected views, future frames, labels or test data reach a deployable policy, the observer, calibration or training. Its most serious finding concerned the design and not the code: the test split of the development map had been used for development. That finding produced the confirmatory design of this study. Among the other findings, four changed numbers and were fixed before the freeze:

* frames were charged over steps after the last scored step of a round, which biased the cost axis by a few percent;
* the *matched* control of the evidence-removal experiment was drawn from frames that a sighting can never come from; sightings and controls are now drawn from the same population;
* the classical trackers had been tuned for one acquisition setting and compared in three; they are now tuned for each;
* the strongest baseline had been picked by its test score; it is now picked on validation, and the rotation is the reference for every claim about selection.

### Second review: fairness of the hypothesis list

A second independent automated reviewer, with read-only access, was asked which of the draft hypotheses could be confirmed for the wrong reason. It reported two blockers and seven further findings. The blockers: the shuffled-order condition also replaced the frame of the current step, so an observer without any memory failed it as well; and six statements about selection counted one fact, with no setting in the protocol where a selector had to win. Among the others: the observer serves as its own ceiling although it was trained for a mixture of schedules; the classical trackers were tuned on a narrower grid and a different score than they were judged by; the gate compared against a camera that keeps being paid after its player died; and exploration during selector training still bought cameras known to be dead. Every finding was addressed before the freeze, and the changes were made with development-map results in view. The findings, the reviewer's measurements and what the review left open are in `reports/review/FAIRNESS_REVIEW.md`.

Every evaluation in this report was computed after the fixes of these two reviews; the development-map section states which code version wrote its rows. The full list of the first review's fifteen findings, its fifteen failed attacks and what it did not cover is in `reports/review/ADVERSARIAL_REVIEW.md`.

### Third review: the draft report against its numbers

A third independent automated reviewer, again with read-only access, was given a draft of this report and the stored result files, and asked where the text says more than the numbers do. It found no table entry that differs from its source. It found 33 places where the wording, a count or a disclosure was wrong or incomplete; the most serious was the summary's sentence on the visual track, which stated without qualification a result that rests on one interval end. The findings, and what was changed for each, are in `reports/review/REPORT_REVIEW.md`. The review changed text, counts and disclosures; it changed no number, rule or verdict.

### Fourth review: the analysis of the further training runs, before it ran

The analysis of the further training runs was specified to run once. Before it ran, while those runs were still training, a fourth independent automated reviewer with read-only access was given the analysis script, the code that writes its section and the written specification. It was asked for deviations from the specification, for statistics that are not what their labels say, for paths that could fail in the one run, and for sentences that the stored numbers might not support. It was not given the rows of the new runs. It reported eleven findings, none of which would have stopped the run. The two with most consequence: with all seeds together, the continuation target lacked the interval that the specification asks for and was not reported; and the summary's sentence on the positive control ignored whether the rule's lead over the learned selector repeats. Ten findings were acted on before the analysis was run; the eleventh concerns the case that only one further seed could be completed, which did not arise. The findings, and what was changed for each, are in `reports/review/REPLICATION_REVIEW.md`.

### Fifth review: the final text against the result files

Once the confirmatory results on all seven maps had been written up, a fifth independent automated reviewer with read-only access was given the built report and the stored result files and asked to trace the summary, the confirmatory results, the plan's gates and claim, the limitations and the README's findings against them: for numbers that differ from their result file, wording that claims more than its number supports, internal contradictions, post-hoc material used without a label, and statements an outside reader would misread. It was told not to open the rows of the further training runs, their logs or the ledger. It found no number, sign, interval, count or verdict that differs from its result file, and reported 18 findings of wording and attribution. The two it ranked first: the summary presented the frames saved against a persistence tracker, a comparison between systems, as the saving of memory, and it attributed to the evidence record a comparison that was made with the whole learned observer. All 18 led to changes in the text, made before the analysis of the further training runs was run. The subtitle, which had kept the plan's working headline, was replaced at the same time (section *The question*). None of these changes alters a number, a rule or a verdict. The findings, and what was done for each, are in `reports/review/FINAL_TEXT_REVIEW.md`.

## Reproducing the results

The repository holds code, manifests and metrics. It redistributes no frame and no label of the dataset; the adapter downloads what it needs at the pinned revision and records the size and hash of every file it reads.

| Path | Content |
|:---|:---|
| `cs2ab/data_adapter/` | pinned hub access, 4 Hz episode tables, training-only regions, frame stores, feature caches |
| `cs2ab/replay/` | the budgeted replay environment (the contract), observation payloads |
| `cs2ab/models/` | observer, perception adapter, gain selector, training |
| `cs2ab/baselines/` | prior, persistence rule, transition filter, schedules, ports of MVSelect and of the scheduler of Sharma et al. |
| `cs2ab/evaluation/` | rollouts, proper scores, strata, bootstrap, evidence removal, run registry |
| `cs2ab/protocol.py` | the frozen hypotheses and the decision rule |
| `configs/` | freeze records with source hashes, provenance of every downloaded file |
| `tests/` | contract, data integrity, statistics, evidence removal, the reviewer's adversarial tests |
| `reports/` | this report, the protocol, the audit, the review, the ledger of every run including failed ones |

```
python scripts/audit_pinned.py                       # release counts and schema at the pinned revision
python scripts/fetch_labels.py --maps de_inferno      # label tables of one map
python scripts/build_map.py --maps de_inferno         # 4 Hz episode tables and training-only regions
python scripts/freeze_protocol.py                     # refuses if a confirmatory map already has results
python scripts/run_track.py --map de_inferno --track priv_full --seeds 0 --patience 1500 --stages classical observers policies memory selectors validation removal --ablations gru frame evframe evgru_noinit evgru_all5_ft evgru_rr1_ft --budgets 1 --selectors gain_h8 gain_h8_mlp mvselect_stale sharma_reacquire
python scripts/run_track.py --map de_dust2 --track ctrl_beacon --seeds 0 --patience 1500 --stages classical observers policies selectors validation --ablations --budgets 1 --selectors gain_h8 gain_h8_mlp mvselect_stale sharma_reacquire
python scripts/confirm.py                             # verdicts for the frozen hypotheses, with the integrity check
python scripts/run_track.py --map de_inferno --track priv_full --seeds 1 --patience 1500 --stages classical observers policies memory selectors validation removal --ablations gru frame evframe evgru_noinit evgru_all5_ft evgru_rr1_ft --budgets 1 --selectors gain_h8 gain_h8_mlp mvselect_stale sharma_reacquire --suffix _seedrep   # a further training run (exploratory)
python scripts/exploratory_seed_replication.py    # the registered statements with every training run
python scripts/build_report.py --png                  # this report
python -m pytest tests                                # contract, leakage and statistics tests
```

**Demo.** `reports/demo/demo_de_dust2_vis_dino672_full_gain_h8_k1.mp4` replays two held-out rounds of the development map on the visual track for one minute each: the five teammate feeds, the one frame the gain selector buys at each decision, the belief over the 64 regions, and the opponents' true positions, which the model never receives. The rounds were chosen by a rule fixed in the script, not by eye: the round with the median score among held-out rounds and the round at the 90th percentile of the loss. A typical round (median score among held-out rounds): Brier score 41.9 × 10⁻³ for the model against 44.2 × 10⁻³ for the prior over the minute shown (240 frames bought in 240 decisions); a hard round (90th percentile of the loss): Brier score 63.4 × 10⁻³ for the model against 64.2 × 10⁻³ for the prior over the minute shown (240 frames bought in 240 decisions). The video and its stills contain frames of the dataset (CC BY-NC 4.0, game assets by Valve); they are for non-commercial use and are not embedded in this report.
