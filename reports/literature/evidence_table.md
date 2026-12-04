# Literature evidence table

Date: 2026-12-02. Every string in double quotes is a verbatim excerpt of fewer than 25 words (in practice fewer than 15), copied from text fetched on this date. Every entry was checked against the fetched text.

## Conventions

- **Verified** = stated in fetched text; a short quote anchors it. **Inference** = my reading, not stated by the source.
- Quote normalisation only: math-italic glyphs written as plain letters, spacing around math symbols normalised, typographic quotes and dashes written in ASCII, markdown markers and PDF line-break hyphens removed.
- Numbers, identifiers and code lines outside double quotes were read from the same fetched text; code is shown in code font.
- Tags: [v1] arXiv HTML version 1; [abs] arXiv listing page; [CVPR] CVPR 2024 PDF; [PDF p.N] page N of the fetched PDF; [README], [docs], [code] files on the repository default branch; [page] web page.
- Fetch status values: full text; partial (named passages plus keyword scan); abstract only; search summary only; failed.
- Our setting, for comparison: a passive team observer buys k of 5 teammate camera frames per 4 Hz step (k = 1, 2 or 5) with no preview of unselected current frames, keeps recurrent memory, and outputs calibrated probabilities that each of 64 map regions holds a living opponent now and 1 s ahead. Selection policies are compared on identical recorded rounds.

## At a glance

Cells marked (inf.) are inferences. Plain No, None and n/a cells record that the fetched text describes no such component; they are readings, not quoted statements. Other cells are backed by the per-source sections.

| # | Source | Domain and task | Chooses cameras? | Sees unselected current views before choosing? | Memory over time | Belief over hidden agents | Calibration assessed |
|---|---|---|---|---|---|---|---|
| 1 | X-Ego / CECL | CS2 Mirage; enemy and teammate location nowcast from POV video | No policy; POV subset rule not described (inf.) | n/a | None across clips (inf.) | Multi-label over 23 named places | No (inf.) |
| 2 | MVSelect | Multi-view classification and detection at one instant | Learned Q-network; T-1 picks after a random first view | No | None | No | No |
| 3 | Sharma et al. | Single-target tracking in a camera network | Learned DQN; one camera or none per step | No; state holds no image content (inf.) | Latent of last 20 picks; time since last seen | No (one known target) | No |
| 4 | DirCast | Dota 2 live directing and commentary | Learned hold-or-switch gate plus pointer | Yes: all ten feeds at low resolution plus game-state tokens | Streaming context; low-res views expire after 8 s | No | No |
| 5 | CrossView | Multi-camera video QA benchmark | No; best camera is a question type | All cameras given | n/a | No | No |
| 6 | ActiveWAM | Robot manipulation with a pan/tilt head | Continuous head motion incl. stay | n/a (one camera) | Short history window; no recurrent visual state | No | No |
| 7 | LogitScore (unreviewed) | CS2 replays; belief over hidden opponents | No | n/a | Not stated | Categorical over a 64 x 64 grid per hidden living opponent | Yes (out of fold; NLL) |
| 8 | CS2 HWM | Single-POV CS2 latent world model | No | n/a | Causal sequence model over a match | No (own position and zone) | No |
| 9 | CounterStrike-25K | Dataset; world-model and policy demonstrations | No | n/a | n/a | No | No |
| 10 | Kuration SDK | Data curation for CS world models | No | n/a | n/a | No | No |
| 11 | DINOv2 | Image backbone | n/a | n/a | n/a | n/a | n/a |

---

## 1. X-Ego / CECL (Wang, Hans, Ustun)

- URLs fetched: https://arxiv.org/html/2510.19150v1 ; https://arxiv.org/abs/2510.19150 (v1 only, submitted 22 Oct 2025) ; https://raw.githubusercontent.com/HATS-ICT/x-ego/main/README.md ; https://raw.githubusercontent.com/HATS-ICT/x-ego/main/doc/tasks.md ; https://raw.githubusercontent.com/HATS-ICT/x-ego/main/doc/architecture.md ; https://api.github.com/repos/HATS-ICT/x-ego
- Fetch status: full text (paper v1). Repository README and two docs read in full; source code not read.

**Verified facts**

1. Data [v1]: "45 curated professional-level matches spanning 1011 rounds", about 124 hours, 720p at 30 FPS, one map: "all played on the de_mirage map".
2. Tasks [v1]: Teammate and Enemy Location Nowcast, multi-label over named places. "The de_mirage map contains 23 distinct locations"; a label bit says "whether at least one agent occupies the corresponding location".
3. Full-strength play only [v1]: "we only use video segments where all 10 players are alive".
4. Input and leakage control [v1]: "temporal sampling at 4 FPS over 5-second windows"; "We mask out the top-left corner of all videos" (the minimap).
5. Model [v1]: "All video encoders are kept frozen during training"; frame features combined by "mean pooling frame-level representations"; the multi-POV aggregator "is concatenation plus two-layer MLP". Encoders: SigLIP, DINOv2, ViViT, VideoMAE.
6. Number of POVs [v1]: "a subset of N agents's visual embeddings is selected"; CECL gives "substantial performance gains when only 1-2 agent POVs are available".
7. Metrics and effect size [v1]: subset accuracy, Hamming distance, micro and macro F1; binary cross-entropy loss; 70:15:15 split by rounds. Table 2, Enemy Location Nowcast subset accuracy: frozen DINOv2 with linear probe 13.47, CECL (DINOv2) 14.60 (+1.13); micro F1 49.77 versus 50.54.
8. Repository, main branch [README, docs]: last push 2026-11-14 and MIT licence per GitHub API. Downstream probes cover "one of ~39 tactical prediction tasks" with a nowcast or forecast type, the latter defined as "predict a future state at horizon Ns"; task identifiers include `enemy_location_0s`, `enemy_location_5s`, `enemy_location_10s`, `enemy_location_20s`. The probe head "is a single nn.Linear". Place vocabularies: Mirage 23, Dust2 24, Inferno 24. Contrastive batching: "Dead agents are never padded."

Verified absences in the v1 text (keyword scan): no occurrence of calibrat, forecast, budget, recurrent, LSTM or GRU; memory occurs once, about GPU memory.

**Inference**

- The rule for choosing which N POVs are used is not described; no learned or heuristic selection policy is evaluated.
- Each prediction uses one 5 s clip; nothing is carried between clips, so there is no recurrent belief state.
- The paper reports thresholded metrics only (the repository adds AUROC); calibration is not assessed.
- The repository lists enemy-location forecast tasks at 5, 10 and 20 s from a per-clip linear probe. I saw no results for them and did not confirm how many POVs they use.
- The repository's `dinov2` option is `facebook/dinov2-base` (not the ViT-S/14 checkpoint of section 11). Its docs cover three maps and a variable number of alive teammates per sample, so it has moved beyond paper v1; newer results may exist that I have not seen.

**What this means for our claims.** Do not claim novelty for: predicting opponent locations from teammates' first-person CS2 video; evaluating with 1 to 5 POVs; multi-label region-occupancy targets over map places; frozen DINOv2 features with light heads; masking the minimap; or framing enemy location as nowcast versus forecast (the repository lists forecast horizons). Still different in our setting: a per-step purchase budget with no preview and an explicit selection policy; recurrent memory across steps; rounds with deaths (living-opponent targets) instead of all-ten-alive segments; calibrated probabilities scored with proper scoring rules; a 1 s horizon; and policy comparison on identical recorded rounds.

---

## 2. MVSelect (Hou, Gould, Zheng)

- URLs fetched: https://github.com/hou-yz/MVSelect ; https://arxiv.org/abs/2303.06145 (v1 only, 10 Mar 2023) ; https://arxiv.org/html/2303.06145v1 ; https://openaccess.thecvf.com/content/CVPR2024/papers/Hou_Learning_to_Select_Views_for_Efficient_Multi-View_Understanding_CVPR_2024_paper.pdf (pp. 20135-20144) ; raw files on `main`: `README.md`, `main.py`, `src/trainer.py`, `src/trainer_mvcnn.py`, `src/models/mvselect.py`, `src/models/multiview_base.py`, `src/models/mvcnn.py`, `src/models/mvdet.py` ; https://api.github.com/repos/hou-yz/MVSelect (licence field null; last push 2024-10-03)
- Fetch status: full text (arXiv v1, CVPR 2024 version, and the listed code files). Supplementary material not located.

**Verified facts**

1. Budget and first view: "selective view planning uses a total of T < N camera views" [CVPR]; defaults "T = 2 views for multi-view classification and T = 3 views for detection" [CVPR]. The first view is not learned: "Starting from a random initial view" [v1, CVPR]; results are "averaged using all N views as the initial view" [v1].
2. No preview [CVPR]: "it is impossible to know what is in the not-selected camera views"; "the system only looks at selected cameras".
3. State and action [CVPR]: Eq. 6 gives s_cam = sum of one-hots of chosen cameras and s_obs = element-wise max of their features; it uses "the extracted features to represent the observations rather than the RGB camera views"; "MVSelect takes the next camera view" as the action.
4. Reward: zero before the last step, "all other rewards are set as zero" [CVPR]. Last step: "classification accuracy or the inverse of the BEV loss (Eq. 5) as reward" [v1]; the CVPR version uses MODA for detection (Eq. 7). A change-in-task-loss reward "does not show any significant advantages over the current design" [CVPR, Table 4].
5. Learning [CVPR]: "We adopt Q-learning [38] for training MVSelect."; TD target (Eq. 8), then "calculate the loss using the L2 distance"; "the future reward discount factor γ = 0.99"; "the exploration ratio ϵ to gradually decrease from 0.95 to 0.05 during training".
6. Results, Table 2 [CVPR] (ModelNet40 12 / 20 views at T = 2; Wildtrack / MultiviewX MODA at T = 3): all N views 94.5 / 96.5 and 90.0 / 93.0; random 71.5 / 48.1 and 74.9 / 76.2; best fixed policy from validation 85.1 / 69.5 and 79.5 / 78.0; MVSelect with fixed task network 88.2 / 79.6 and 80.0 / 78.7; with joint training 94.3 / 94.4 and 88.6 / 88.1. The reference baseline is "the best policy on the validation set".
7. Limitation [CVPR]: for detection the policy "tends to select the same camera for a given initial view" because "it is not aware of the situation outside of the FoV coverage".
8. Code at repository HEAD [code]: reward line `reward = (self.last_loss - task_loss).detach()` with `self.last_loss = 0` at the top of every `rollout`; the terminal-reward lines are commented out. Loss `F.smooth_l1_loss((value * action).sum(1), reward + self.args.gamma * next_value)` with `next_value` from an EMA copy (`update_ema_variables(model, ema_model, alpha=0.99)`). Schedule `get_eps_thres(epoch, total_epochs, eps_start=0.9, eps_end=0.05)` (cosine). Exploration `action = torch.randint(N, [B], device=feat.device)`.

**Inference**

- At HEAD the reward equals minus the task loss after every pick (dense). That is neither the papers' terminal reward nor a true loss difference. I cannot tell which code state produced the published numbers.
- The papers do not mention a target network or replay (no keyword hits in either version); HEAD uses an EMA target and no replay buffer.
- Exploration at HEAD draws one random number per forward call, so a whole batch explores together, and samples uniformly over all N cameras, so it can re-pick a camera already selected.
- `--steps` counts picks after the initial camera; the README command `--step 2` on Wildtrack matches the paper's T = 3.
- The training code extracts features of all N views (`get_feat`) and then masks them; only the aggregate of already-selected views reaches the selector.
- One time instant per instance: nothing is carried between instances, so there is no temporal memory.

**What this means for our claims.** Do not claim novelty for: learned sequential camera selection under a view budget where unselected views are unseen; a Q-learning selector whose state is the features and identities of views already acquired; joint training of selector and task network; or comparing against random selection, fixed policies and oracles. Still different: MVSelect selects within a single instant with a random first view, has no memory across time, no per-step recurring budget, no moving cameras, and no probabilistic or calibrated output. Its own detection result (a near-static policy given the first view) is a caution for any port to scenes where the informative view depends on unseen content.

---

## 3. Sharma, Anand, Kaul (WACV 2022)

- URLs fetched: https://openaccess.thecvf.com/content/WACV2022/papers/Sharma_Intelligent_Camera_Selection_Decisions_for_Target_Tracking_in_a_Camera_WACV_2022_paper.pdf (WebFetch returned HTTP 403; the same URL was then downloaded with curl, 1,141,829 bytes, 10 pages, pp. 3388-3397, and read as text) ; https://openaccess.thecvf.com/content/WACV2022/html/Sharma_Intelligent_Camera_Selection_Decisions_for_Target_Tracking_in_a_Camera_WACV_2022_paper.html (abstract page; it offers pdf and bibtex only)
- Fetch status: full text of the main paper. The supplementary document it cites was not found.

**Verified facts**

1. Problem: camera selection for tracking via "state-representation learning with a reinforcement learning based policy", modelled as "a finite horizon discounted sum reward problem".
2. State: "The final state is given by the set" s_t = (c, b, Δb, τ, h_t). "c is the camera index (encoded by a one-hot vector)", b is the bounding box, τ counts "the timesteps elapsed since the last time the target was observed", and h_t is "a history ht of past actions (camera selections) as part of the state vector".
3. Action: cameras 0..N-1 plus one more; "an action C× is included as a 'null camera'", chosen "to indicate that no Re-ID queries need to be made".
4. Reward (Eq. 1): +1 if a_t = y_t and τ > 20; +0.5 if a_t = y_t and τ ≤ 20; 0.01 if a_t = y_t = C×; -1 otherwise. "at is the action taken and yt is the ground truth camera". The 20 comes from occlusion length: "so we threshold this at 20 frames".
5. What happens after choosing: Re-ID checks "whether the target is present in the selected camera frame"; if found, "then the location (c, b) is updated"; if not, τ grows and "the last policy decision is appended to the history ht".
6. Policy network and learning: "three fully-connected layers with size (2048,1024,256) and ReLu activation function"; output size is "the number of actions (N + 1) with linear activation"; "We use the MSE loss and Adam optimizer"; "We used the epsilon-greedy exploration strategy [26] during training"; replay: "we segregated the replay buffer into three buffers".
7. History encoder: "an LSTM-based autoencoder to learn a fixed-vector representation for this sequence of past actions", "trained separately from the policy network"; "We choose final sequence length to be 20 for all further experiments".
8. Scope and results: "our method is single target multi-camera tracking approach". Datasets: NLPR MCT Set 1-4 (3, 3, 4, 5 cameras), DukeMTMC (8), CityFlow S04 (25) and S05 (19), WNMF (15); "All datasets were used at 10 FPS and WNMF at 5 FPS." Table 2 precision / F1, Ours versus nStep: Duke 0.91 / 0.91 versus 0.49 / 0.55; CityFlow-S05 0.82 / 0.81 versus 0.40 / 0.40; S04 0.84 / 0.84 versus 0.45 / 0.48. Baseline: "Exhaustive queries all cameras at all times."

Not stated anywhere in the main paper (keyword scan): learning rate, batch size, epsilon values, buffer sizes, any target network, the discount used for Q-learning (0.9 appears only for the semi-supervised reward), and the autoencoder latent size.

**Inference**

- The policy never sees image content of any candidate camera before choosing: its state is the last known camera and box, box change, elapsed time and encoded pick history. Pixels of the chosen camera are examined only afterwards, by Re-ID.
- Eq. 1's pairing of values and conditions was reconstructed from garbled PDF text extraction by order; it agrees with the surrounding prose but was not checked against the rendered equation.
- Eq. 3 as printed uses Q(s_{t+1}, a | θ_t) for the prediction term; probably a typo for Q(s_t, a_t | θ_t).
- First-layer input size is not given, so the parameter count cannot be completed: 2,362,624 + 2048 x (input size) + 257 x (number of actions), from the stated layer widths.

**What this means for our claims.** Do not claim novelty for: reinforcement-learned camera scheduling over time where only one camera is queried per step and the others stay unseen; states built from time since last sighting and an encoded history of past picks; or comparison against exhaustive and neighbour-camera querying. Still different: Sharma et al. track one target whose initial location is given, reward agreement with a ground-truth camera label, keep no visual memory and no belief, allow a null action, and evaluate with precision, F1 and the percentage of camera handovers detected (PCH). Our task is occupancy belief over several hidden adversaries with a fixed purchase budget and calibrated outputs.

---

## 4. DirCast (Gao et al.)

- URLs fetched: https://arxiv.org/html/2610.31734v1 ; https://arxiv.org/abs/2610.31734 (v1 only, submitted 22 Oct 2026)
- Fetch status: full text of the main paper; appendix read through keyword passages only. Code repository (https://github.com/ZixianGao/DirCast-code) not read.

**Verified facts**

1. Task and domain: the model "must both direct and commentate from the past alone"; data are "27 professional Dota 2 matches with a camera for every hero". Not Counter-Strike.
2. All feeds are previewed each second: "Every second it scans all cameras at low resolution"; only then it "reads the chosen camera at high resolution before it speaks".
3. Game state is an input: every feed is "each paired with a token that encodes the hero's game state", which carries "the hero's health, recent damage and the enemies around it".
4. Memory: "The model's memory is the program it has produced."; "low-resolution views expire after W = 8 seconds".
5. Supervision is imitation of a human director: "the pointer learns which camera the human chose at every cut".
6. Scale: it "fine-tunes Qwen3-VL-8B [2] with LoRA for three epochs on eight H100 GPUs"; inputs are "the ten feeds at 128 pixels and the on-air feed at 288 pixels"; split "20 matches for training, 3 for calibration and 4 for testing".
7. Results: "a Top-1 of 26.95 and an Any-visible of 41.81" against 25.43 and 36.11 for the action rule, its strongest baseline; "GPT-5 reaches a Top-1 of only 13.53". Table 4 Top-1: full 27.00, without state tokens 22.59, without the hold-or-switch pointer 21.65.

**Inference**

- The selection policy has preview: it sees the current content of every unselected feed (at low resolution) and privileged game state, including nearby enemies, before choosing.
- The budget is on high-resolution tokens and context length, not on which feeds may be looked at.
- The target is agreement with a human broadcast director, not estimation of hidden state; no belief or calibration is involved.

**What this means for our claims.** Do not claim novelty for: learned per-second selection among ten synchronized esports player feeds; a stay-or-switch factorisation; or streaming memory with expiring views. Still different: DirCast previews every feed and reads game state, imitates human cuts in Dota 2, and uses an 8B-parameter video-language model. Our observer has no preview and no game state, and is judged by the accuracy and calibration of a hidden-opponent belief.

---

## 5. CrossView (Shah et al.)

- URLs fetched: https://utaustin-swarmlab.github.io/CrossView/ ; https://arxiv.org/html/2608.15539v1 (16 Aug 2026)
- Fetch status: project page full text. arXiv HTML partial: abstract, task definitions, Section 4.1, Section 5.1, and a keyword scan of the rest.

**Verified facts**

1. Scope: "a multi-camera video question-answering benchmark" [page] spanning autonomous driving, security surveillance, egocentric/exocentric video and robotics [v1 abstract]; 6,000 questions "split evenly across the six categories at 1,000 each" [page], drawn from MEVA (2,250), nuScenes (1,750), Ego-Exo4D (1,250) and AgiBot (750).
2. Requirement [page]: each question needs "integrating evidence across multiple synchronized camera views"; answers are derived from a scene graph, so "it is correct by construction".
3. Best-camera task [v1]: the model must "identify the most informative perspective for a given event".
4. Evaluation protocol [v1]: frames from every camera are supplied; "frames are drawn independently from each camera" (16 frames per camera for the Qwen, GPT and Gemma models; 8 or 4 for InternVL).
5. Findings: "counting and best-camera selection, are the hardest everywhere" [page]; "no single camera reliably substitutes for the full camera set", described as "a deficit that better camera selection alone cannot overcome" [v1, Section 5.1].

Verified absence [v1, keyword scan of the full HTML text]: no occurrence of game, games, Counter-Strike or esports.

**Inference**

- Best-camera selection here is a multiple-choice question answered with every camera in view; there is no sequential policy, budget, memory or hidden-agent belief.

**What this means for our claims.** Do not claim novelty for the general observation that integrating synchronized cameras is hard for current models or that choosing the most informative camera is a recognised task. Still different: CrossView is an evaluation benchmark for vision-language models with all views available; it has no acquisition cost, no temporal belief and no games.

---

## 6. ActiveWAM (Wu, Ge, Li)

- URLs fetched: https://arxiv.org/abs/2610.01698 ; https://arxiv.org/html/2610.01698v1 (1 Oct 2026, cs.RO)
- Fetch status: full text.

**Verified facts**

1. Formulation: active vision for world-action models (the paper's title), cast as "an evidence-aware retain-acquire problem".
2. Sensor: "a single RGB camera on a two-DoF pan/tilt head at fixed focal length".
3. Staying is an action: "Zero head motion is a valid stay action".
4. No recurrent visual memory: the evidence summary is recomputed "without carrying a recurrent visual state between decisions".
5. No explicit value-of-information computation at run time: "no online inversion, candidate ranking, or information-gain computation".
6. Input: "The policy receives nine RGB frames at 240×320 resolution."
7. Results: TAVIS out-of-distribution success improves "by up to 17.0 percentage points"; RoboTwin-AV ablation (Table 3) full model 80.3 clean / 53.3 compound, without history 73.7 / 34.0.
8. Stated limits: "short history window, and prescribed stage switching".

**Inference**

- The action is continuous steering of one physical camera, not a choice among existing cameras, and the objective is manipulation success, not state estimation.

**What this means for our claims.** Do not claim novelty for framing active vision as a choice between retaining current evidence and acquiring new evidence, or for including a stay action. Still different: discrete purchase among five independently moving cameras, recurrent belief memory (which ActiveWAM explicitly lacks), adversarial hidden agents and calibrated outputs.

---

## 7. LogitScore, Coordination, Not Occlusion Alone (unreviewed)

- URLs fetched: https://logitscore.com/research-preview (WebFetch returned only the page title; rendered in a browser and read in full) ; https://logitscore.com/buddy (full) ; https://api.github.com/users/logitscore/repos and https://huggingface.co/api/models?author=logitscore (both returned empty lists)
- Fetch status: the two web summary pages, full text. The paper itself: failed (not linked, not public; a title search found no copy).

**Verified facts**

1. Status and title [page]: "AAMAS 2027 · in review"; subtitle "When Cross-Entity Information Helps Estimate Hidden Agents". Published entries on the page carry a paper link; this entry does not.
2. Data [page]: Counter-Strike 2 replays, "28 held-out matches, 6.97M scored targets"; "Replays log engine visibility and the full server-side state."
3. Formulation [page]: "The observer is a team."; each hidden living opponent is "scored as a categorical distribution over a 64 × 64 grid".
4. Calibration [page]: "Calibration is fitted out of fold", with a prior floor.
5. Observability [page]: the observing team knows its own configuration and "opponents are known to be alive but mostly unlocated".
6. Headline numbers [page], median error in cells / NLL in nats: uniform 43.3 / 8.32; occupancy prior 36 / 7.51; last-seen heuristic 32.3 / 7.29; relational calibrated model 6.4 / 5.32. Attribution: "Source: AAMAS 2027 submission, Table 1." Evaluation is leave-one-match-out; attention beats DeepSets pooling by 0.251 nats in 28 of 28 matches.
7. Where the gain is [page]: 86% of targets have no sighting; the gain over last-seen memory "reverses only on sightings under two seconds old" (-0.557 nats at 0-2 s; +2.217 never seen; +0.194 to +0.721 beyond 2 s).
8. Generalisation and use [page]: unseen map 25.1 cells versus 6.4 within-map, and "the failure is calibration, not localisation"; for attack-site forecasting the belief "lifts AUC from 0.691 with last-seen memory to 0.872".

**Inference**

- Inputs appear to be replay-derived state and engine visibility, not rendered video; the pages mention no video encoder.
- No camera selection, observation budget or purchase decision is mentioned.
- The belief is a per-opponent categorical distribution over 4,096 cells at the current time; our target is per-region occupancy over 64 regions, now and 1 s ahead. The site forecast is a downstream classifier, not a short-horizon occupancy forecast.
- All numbers are self-reported on a company page for a submission under review.

**What this means for our claims.** This is the closest prior work to our belief formulation. Do not claim novelty for: a team-observer formulation of hidden-opponent estimation in CS2; calibrated probabilistic beliefs scored by log loss; last-seen and occupancy-prior baselines; analysis by time since last sighting; or the finding that cross-map failure is a calibration failure. Still different, as far as the pages show: our input is purchased POV video rather than replay state, observation is budgeted with no preview, the comparison of interest is between camera-selection policies, and we forecast occupancy 1 s ahead. Any wording about first calibrated belief over hidden CS2 opponents must be dropped or narrowed to video input under an acquisition budget.

---

## 8. CS2 HWM model card (cbctr/cs2-hwm-scale300)

- URLs fetched: https://huggingface.co/cbctr/cs2-hwm-scale300 ; https://huggingface.co/cbctr/cs2-hwm-scale300/raw/main/README.md
- Fetch status: full text of the model card. No paper; linked code (https://github.com/cristibctr/HWM-CS2) not read.

**Verified facts**

1. What it is: a causal "action-conditioned latent world model over frozen V-JEPA2 embeddings" of single-POV CS2 play; encoder `facebook/vjepa2-vitl-fpc64-256`.
2. Training data: 300 matches of RekaAI/CS2-10k (Mirage and Dust2), "6.94M one-second windows at 0.5s stride".
3. Input contract: "the encoder sees POV pixels with no HUD, radar, or parsed game state"; positions and actions are targets, "never as inference inputs".
4. Size: "the world model (12.25M params)".
5. Latent MSE, model versus persistence: 0.279 / 0.417 at 0.5 s; 0.436 / 0.765 at 1 s; 0.976 / 1.893 at 30 s. At 30 s "it is close to a mean predictor there"; action share of headroom falls from 24.4% at 0.5 s to 11.6% at 1 s and about zero at 30 s.
6. Honest negative result: on moved cases "beats_transition_prior is false everywhere"; scaling 100 to 300 matches "narrowed that gap but did not close it".
7. Terminology and terms: sequences span a whole match "so the belief state can carry cross-round context"; front matter `license: other`; "that dataset's terms apply upstream".

Verified absence: no occurrence of enemy, opponent or teammate in the card.

**Inference**

- It models one player's own future latent, position and zone; it does not estimate other players and has no multi-camera component.
- The card uses the phrase belief state for a sequence model's context, so that term alone does not distinguish our work.
- Its training set appears to be the one that the CounterStrike-25K paper says "was subsequently removed following a takedown notice from Valve"; reproducibility of this model is therefore doubtful.

**What this means for our claims.** Do not claim novelty for: frozen-video-encoder world models on CS2 POV video; a screen-only inference contract; or reporting against trivial baselines such as persistence and a zone-transition prior. Still different: multi-POV selection, opponent occupancy and calibration. Borrow its practice of testing against a transition prior and of measuring whether the model's advantage survives beyond short horizons.

---

## 9. CounterStrike-25K (Ramesh)

- URLs fetched: https://arnieramesh.com/counterstrike/paper/counterstrike-25k.pdf (WebFetch failed on size; downloaded with curl, 33,358,338 bytes, and read as text) ; https://arxiv.org/abs/2612.01376 (submitted 1 Dec 2026; comments say accepted at the NeurIPS 2026 Evaluations and Datasets Track, 27 pages) ; https://arxiv.org/html/2612.01376v1 ; https://raw.githubusercontent.com/AnirudhhRamesh/CounterStrike-Dataset/main/README.md
- Fetch status: full text of the paper (arXiv HTML; the PDF text matches on every passage checked). README: full text. Hugging Face dataset card and the repository's `scripts/README.md` not read.

**Verified facts**

1. Scale and availability: "~25,000 player-view hours of professional Counter-Strike 2 gameplay"; about 1,250 hours "with all ten first-person views available simultaneously" [abs]. The README release table marks CounterStrike-0.1K (137.62 POV-hours) and CounterStrike-1K (8 maps, 318 matches, 6,508 rounds, 1,208.91 POV-hours) as uploaded, and CounterStrike-10K and CounterStrike-25K as in progress pending a storage grant, with source demo files provided. Nesting: `recon ⊂ 1k ⊂ 25k`.
2. Clips and annotations: each clip covers the player's time alive plus "an additional 1.5 seconds of footage after death"; the pipeline generates "bounding boxes and player-visibility annotations" [v1]. README: a round is released "only when all 10 POVs pass automated media and label QA"; `visibility.parquet` holds per-frame 2D player bounding boxes with LOS and smoke flags.
3. Action-conditioning experiment [PDF p.9]: "we train a 44.83M-parameter model on CounterStrike-1K", "using 168 × 308 images at 8 Hz" (MIRA). Control: "actions from the same player slot in another round". Over 69 held-out rounds and 690 views, "recorded actions reduce motion prediction error by 14.2%"; metric "optical-flow endpoint error", recorded 0.0352 versus shuffled 0.0411 (Table 5).
4. Synchronized versus mismatched views [PDF pp.9-10]: "three pairs of ten-player models with matched initialization"; the mismatched model gets pairs from different rounds, "preserving the correct actions for each view". Loss is lower "with an average reduction of 0.482%", but the experiment "does not establish a reliable benefit from synchronization".
5. Policy experiment [PDF p.10]: fine-tunes "the released Open Pixel2Play 600M model" at 640 x 360 and 16 Hz; the policy "records no damage, kills or bomb plants".
6. Label alignment, Appendix B.2 [PDF p.14]: demos are 64 tick, video 32 FPS, so "each video frame covers two demo ticks". Actions: "we combine the two ticks following the frame", where "a button is pressed if either tick records it, and mouse movements are summed". States: "we take the player state at the frame's tick, without interpolation". "Any inputs after death are set to zero."
7. Tick origin, B.2 and B.3 [PDF pp.14-15]: "Capture does not always begin at the exact requested tick."; the pipeline records "the actual first captured tick, frame0_tick, in each clip's metadata", "ensuring each frame has one matching action and state row". The words odd, even and parity do not occur in the paper text or in the README. README layout: per-clip `actions.npy` and `states.npy` are frame-aligned; match-level `actions.parquet`, `states.parquet` and `events.parquet` are 64 Hz per tick.
8. Terms and splits: "distributed under CC BY-NC 4.0, to the extent of our rights" [PDF p.10]; rounds and POVs of a match "remain in the same split" [v1]. README: "Match-disjoint splits (default 80% / 10% / 10%, seed 42)"; video 1280×720 at 32 FPS with "no HUD/UI/panorama, viewmodel enabled"; metadata fields `frame0_tick`, `frames`, `fps`, `frame_tick_stride`; `actions.npy` carries a frame-aligned `tick`; game assets "remain Valve's property".

**Inference**

- One 4 Hz step is 8 frames or 16 ticks. The paper's own 8 Hz model aggregates controls "over four-frame intervals to align the original 32 Hz controls", which is the analogous operation.
- The now label for a purchased frame should be read from that frame's state row; the 1 s-ahead label is the row 32 frames later. Because clips run 1.5 s past death, living status must come from state fields, not from clip existence.
- Presumably frame i sits at tick `frame0_tick + i * frame_tick_stride`; if `frame0_tick` is odd, every frame tick of that clip is odd. Cross-POV joins should therefore use the recorded per-frame `tick`, not the frame index or an assumed even tick. This is not stated in the paper or README and should be checked on data.
- The paper contains no opponent-localisation, belief or camera-selection experiment (opponent and enemy occur only in the game description and the encoding-quality appendix).
- `visibility.parquet` looks like the natural source for an opponent-visible signal (detector training, or the reward of a Sharma-style baseline). The exact meaning of its LOS and smoke flags was not checked.
- Two CounterStrike-1K versions exist: the paper says the original release had 1,490 hours across 7 maps, and the README lists the current `1k` release with 8 maps. Record which one the project uses.

**What this means for our claims.** Do not claim novelty for the dataset, the ten-POV synchronisation, frame-aligned labels or match-disjoint splits, and do not cite the dataset paper as evidence that synchronized views help: its own test did not establish that. Still open, and ours to show: that synchronized teammate views support a downstream inference task (hidden-opponent occupancy), and how acquisition policy changes it. Constraints to honour: CC BY-NC 4.0; state at the frame's tick; `frame0_tick` alignment; and name the release actually used, because the README marks the 10K and 25K releases as not yet uploaded.

---

## 10. Kuration SDK (Desai et al., AIntropy AI)

- URLs fetched: https://arxiv.org/abs/2610.09305 ; https://arxiv.org/html/2610.09305v1 (7 Oct 2026; CC BY-SA 4.0)
- Fetch status: full text.

**Verified facts**

1. Main claim: "qualitative playability does not correspond with metrics such as FVD, LPIPS, and JEDi".
2. Data: "server-side-captured Counter-Strike 2 (CS2) gameplay from a data partner", matched to DIAMOND's CS:GO corpus (de_dust2, 16 fps); baseline trained "on 8,635 raw CS2 episodes".
3. Diagnosis: visual shift per action "differed by 1.4-2.1× across the two datasets"; the pixel_shift metric measures "the optical-flow displacement following every uninterrupted key press".
4. Stated limits: "Raters were the authors themselves and were not blinded"; results come from "one map, one architecture (DIAMOND), and one game family".

Verified absence (keyword scan): no occurrence of multi-view, synchronized, opponent, enemy, 25K or CounterStrike-.

**Inference**

- Single-POV generative world modelling and data curation; no overlap with selection, belief or calibration. Its CS2 data come from a data partner, not from CounterStrike-25K.

**What this means for our claims.** Nothing here limits our claims. It supports two practices: check action-to-observation consistency of the data before trusting a model, and do not let a generic similarity metric stand in for the task metric.

---

## 11. DINOv2 model card

- URLs fetched: https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md (WebFetch returned HTTP 503) ; https://raw.githubusercontent.com/facebookresearch/dinov2/main/MODEL_CARD.md (full text) ; https://raw.githubusercontent.com/facebookresearch/dinov2/main/README.md (licence and model-table lines)
- Fetch status: full text (model card); partial (README).

**Verified facts**

1. ViT-S/14: "ViT-S (21M params): Patch size 14, embedding dimension 384, 6 heads, MLP FFN". The README table also lists ViT-S/14 distilled at 21 M.
2. Licence [model card]: "License: Apache License 2.0". README: "DINOv2 code and model weights are released under the Apache License 2.0."
3. Tokens: a 224x224 image gives "1 class token + 256 patch tokens", optionally 4 register tokens.
4. Input size: larger images are accepted if their sides are "multiples of the patch size (14)"; otherwise the model will "crop to the closest smaller multiple of the patch size".
5. Provenance: "Training data: LVD-142M (see paper)"; ViT-S/B/L are distilled from ViT-g.
6. Other models in the same repository have other terms: some weights are "released under the FAIR Noncommercial Research License" (XRay-DINO, Cell-DINO).

**Inference**

- Our 16:9 frames must be resized or cropped to multiples of 14 (for example 224 x 392 gives 16 x 28 patches).
- The Apache licence covers the backbone only; the dataset's CC BY-NC 4.0 terms still govern anything trained on it.

**What this means for our claims.** A frozen DINOv2 encoder is a standard choice and already used for CS2 POV video by X-Ego; it is not a contribution. State the exact checkpoint (ViT-S/14, 21M parameters, 384-d, with or without registers) and its licence.

---

## 12. Other related work found by targeted search

Queries run (WebSearch, US-only). Six further queries served only to locate the given MVSelect and Sharma sources and are not listed.

- `"Coordination, Not Occlusion Alone" "Hidden Agents" Counter-Strike 2 belief`
- `Counter-Strike CS2 OR CS:GO predict enemy opponent positions partial observability demo data belief model paper`
- `budgeted camera selection recurrent memory belief occupancy multi-camera video reinforcement learning "without observing" unselected views`
- `active view selection multi-agent egocentric video hidden agent position belief esports first-person streams selection policy 2026`
- `"Counter-Strike" "enemy position" OR "opponent location" prediction neural network hidden players fog of war esports arXiv 2025 2026`
- `learned sensor OR camera scheduling POMDP recurrent belief "which camera to query" multi-camera tracking deep reinforcement learning budget per time step`
- `Durst "Learning to Move Like Professional Counter-Strike Players" MLMove transformer team movement model CSKnow arXiv 2408.13934`
- `automatic observer camera selection esports Counter-Strike OR "CS2" OR "CS:GO" spectator POV switching learned model paper`
- `Hladky Bulitko predicting opponent positions first-person shooter Counter-Strike hidden semi-Markov particle filter`

| Work | Link | Read depth | Anchor | Relevance |
|---|---|---|---|---|
| Natarajan, Hoang, Low, Kankanhalli (ICDSC 2012) | https://arxiv.org/abs/1209.4275 | abstract only | "maintaining a belief over the targets' states" | POMDP coordination and control of active cameras that improves a belief over targets not always observed; shown on real PTZ cameras. Old prior art for choosing camera actions to improve a belief. Surveillance; a planning model, not a learned video model (inf.). |
| Synnaeve et al., StarCraft Defogger (2018) | https://arxiv.org/abs/1812.00054 | abstract only | "state estimation and future state prediction from previous, partial observations" | Hidden-state nowcast and forecast in StarCraft: Brood War with convolutional and recurrent networks; applied to enemy unit prediction. No camera selection. |
| Ye et al., GrAMMI (2023) | https://arxiv.org/abs/2306.11168 | abstract only | "predict the current and future states of an adversarial opponent" | Current and future state of a hidden adversary, scored by log-likelihood, in simulated pursuit-evasion. No camera selection. |
| Hladky and Bulitko (CIG 2008); Hladky MSc thesis (2009) | https://era.library.ualberta.ca/items/85d65107-ed06-4745-9e67-ff3392bad546 | search summary only (landing page returned HTTP 403) | none: document not read | Per search summaries: hidden semi-Markov models and particle filters for opponent positions in Counter-Strike: Source. Likely the earliest opponent-position work in Counter-Strike (inf.). |
| Beaulac and Larribe (2018) | https://arxiv.org/abs/1802.03417 | abstract only | "estimates the unknown position of a mobile target" | Hidden Markov model for real-time location of a hidden agent in a video game. |
| Cheng, Wang, Fragkiadaki (NeurIPS 2018) | https://arxiv.org/abs/1811.01292 | abstract only | "Combined with active view selection policies" | Recurrent 3D feature memory built from multiple views, combined with learned active view selection. Not games; no hidden agents. |
| Majumder et al., LangView (CVPR 2025) | https://arxiv.org/abs/2411.08753 | abstract only | "returns the best viewpoint to watch at each timestep" | Per-timestep best-view selection from a full multi-view video, so all views are seen. |
| Zhang et al., MultiView-Bench and ViewNavigator (2026) | https://arxiv.org/abs/2607.08970 | abstract only | "under a six-image cap matching the fixed-view baseline" | Active viewpoint selection with evidence fusion for vision-language models under an image budget; 3D scene understanding. |
| Chen, Lu, Tian, Little (WACV 2019) | https://arxiv.org/abs/1809.02854 | abstract only | "from multiple candidate cameras for soccer broadcast" | Predicts the on-air camera among candidate views for soccer broadcast, learned from broadcast video. |
| Sharma, Anand, Kaul, n-step DQN (2020) | https://arxiv.org/abs/2004.09632 | abstract only | "selects a camera for making a re-identification query" | Predecessor of source 3 (the nStep baseline). |
| Sharma et al. (ICAPS 2019) | https://ojs.aaai.org/index.php/ICAPS/article/view/3522 | search summary only | none: document not read | Earlier predecessor of source 3 (the CamSel baseline). |
| Durst et al., MLMove / CSKnow (2024) | https://arxiv.org/abs/2408.13934 | abstract only | "a transformer-based movement model that generates human-like team movement" | CS:GO team-movement generation trained on 123 hours of professional traces; a possible motion prior, not belief estimation. |
| Xenopoulos and Silva, ESTA (2022) | https://arxiv.org/abs/2209.09861 | abstract only | "1,558 game logs from professional Counter-Strike tournaments" | Trajectory and action dataset without video. |
| Wang, Ustun, McGroarty, DECOY (2025) | https://arxiv.org/abs/2509.06355 | abstract only | "using only movement decisions as tactical positioning" | Discretised CS:GO simulator for planning research. |
| Mehlman et al. (2026) | https://arxiv.org/abs/2611.24858 | abstract only | "An allocentric belief network trained on witness behavior" | Communication-free coordination through a learned shared belief about team state; not about hidden opponents, no camera selection. |
| GIST StarCraft automatic observer (Expert Systems with Applications) | https://cilab.gist.ac.kr/hp/wp-content/uploads/publications/international_journal/2023/ESWA_AO.pdf | search summary only | none: document not read | Learned spectator viewport from human observers; StarCraft. |
| LHM.gg Scout AI (commercial CS2 observer) | https://lhm.gg/features/scout-ai | search summary only | none: page not read | Product page; no technical paper surfaced. |
| Dota 2 camera-position study | https://qmro.qmul.ac.uk/xmlui/bitstream/123456789/77822/2/Perez%20What%20Are%20You%202021%20Accepted.pdf | search summary only | none: document not read | Team-fight prediction from player camera positions. |

Also touched: https://arxiv.org/abs/2602.20804 (abstract read; judged not relevant) and https://ojs.aaai.org/index.php/AAAI-SS/article/view/42516 (bot-protection page; not read and not bypassed).

Result of the search: I found no work that combines per-step budgeted purchase of camera frames with no preview, recurrent memory, and calibrated occupancy belief over hidden opponents from POV video, in CS2 or elsewhere. This is an absence in a small search, not evidence of absence.

---

## 13. Baseline adaptation notes

### 13.1 MVSelect

**Original, verified**

- Task and datasets [CVPR]: multi-view classification with MVCNN on ModelNet40 (12 and 20 views) and ScanObjectNN (12 views); multi-view pedestrian detection with MVDet on Wildtrack (7 views) and MultiviewX (6 views). ResNet-18 feature extractor.
- What the selector observes at decision time: only what has already been acquired at the same instant. No preview of candidates: "it is impossible to know what is in the not-selected camera views" [CVPR]. State (Eq. 6): s_cam, the multi-hot of chosen cameras, and s_obs, the element-wise max of the chosen views' feature maps; the state "maintains the same dimensionality across different time steps" [CVPR].
- Action space: the index of the next camera among N; at test time the highest-value action. In code, already-selected cameras are masked in the greedy branch: `torch.argmax(action_value + (cam_candidate.float() - 1) * 1e3, dim=-1)`.
- Reward: papers, terminal only (item 4 of section 2). Code HEAD, minus task loss at every pick (item 8 of section 2, and inference there).
- Learning algorithm [CVPR]: Q-learning with a TD target and L2 loss; γ = 0.99; ε-greedy from 0.95 to 0.05, as in Algorithm 1: "adopt a random action, or else choose the action with highest value". Optimiser and schedule: "We train all networks for 10 epochs using the Adam optimizer"; "The MVSelect module is trained using a learning rate of" 1e-4. Code defaults [code]: `--gamma` 0.99, `args.select_lr = 1e-4`, `--weight_decay` 1e-4, `--epochs` 10.
- Frozen versus joint [CVPR, README]: both are reported. Joint training means "decrease the learning rate for the task network to 1/5 of its original value" (code: `args.lr /= 5` under `if args.steps:`). Selector-only training is `python main.py --step 2 --base_lr 0 --other_lr 0`; with steps > 0 the script first loads a pretrained task network without the selector weights.
- Architecture [CVPR, code]: two branches. Camera branch: "D-dimensional learnable camera embeddings" where the model "sums over the selected embeddings", then Linear + ReLU. Feature branch: one convolution + ReLU, then a global max over spatial positions. The two are added and a linear layer outputs N action values: "By combining the two hidden vectors, the controller network outputs" the action value. Code: `CamSelect(dataset.num_cam, base_dim, 1, aggregation)` with `base_dim = 512` for MVCNN; `CamSelect(dataset.num_cam, hidden_dim, 3, aggregation)` with `hidden_dim=128` for MVDet.
- Size: Table 3 [CVPR] reports selector FLOPs of 530.4k (ModelNet40, 12 views), 1.1M (20 views), 3.2G (Wildtrack) and 2.9G (MultiviewX). Parameter counts are not reported.
- Number of views and sequencing: T = 2 (classification) or T = 3 (detection) in total, one camera per step; the first is random, the remaining T-1 are chosen one at a time, each after the state is updated with the previous pick. With a fixed task network the gain from extra views is slower: "The performance increases up to a total of T = 5 views" [CVPR]. In code every camera is tried as the initial one (`for init_cam in range(N):`).

**Original, inference**

- Selector parameter counts from the layer shapes in `mvselect.py`: 525,312 + 1,538 N for MVCNN (543,768 at N = 12; 556,072 at N = 20; 537,612 at N = 12 without the unused `action_head`) and 164,096 + 386 N for MVDet (166,798 on Wildtrack; 166,412 on MultiviewX).
- The method has no notion of time: an episode is T picks on one static instance.

**Proposed adaptation to our no-preview setting (inference throughout)**

MVSelect is already no-preview, so that property carries over unchanged. The mismatch is that it always holds at least one current view before it chooses, and it has no time axis. Two ports follow; only the first is faithful.

- Port A, within-step, k = 2 (faithful).
  1. At each 4 Hz step the first purchase is not learned: uniform random during training; at evaluation report the mean over all five first cameras, as the paper averages over initial views, or pair it with a fixed rule and say so.
  2. State after the first purchase: one-hot of that camera plus the encoder feature of the purchased frame (Eq. 6 with t = 1).
  3. Q-network unchanged: 5 learnable camera embeddings of width D, summed over selected cameras, Linear + ReLU; feature branch with one layer + ReLU and a global max; sum; Linear to 5 action values; mask cameras already bought.
  4. Reward: terminal, the task score of the belief output after both frames are integrated at that step. For a probabilistic task the analogue of the v1 detection reward is the negative task loss (mean log loss over 64 regions, now and 1 s ahead).
  5. Learning: Q-learning, ε from 0.95 to 0.05, L2 loss, Adam, selector learning rate 1e-4. With one learned pick per step the TD target reduces to the reward, as in the paper's T = 2 case, so γ is inactive.
  6. Run both regimes: belief network frozen, and joint training with the belief network's learning rate divided by 5.
- Port B, temporal extension for k = 1 (a deviation; report it under a different name such as MVSelect-style Q-selector on stale glances).
  1. There is no current view to condition on. Replace the initial glance by what the observer already holds: s_cam = cameras bought at the previous step, s_obs = max over the features of those frames (one step stale), or alternatively the recurrent memory readout.
  2. Episode = one round; reward at each step = the task score at that step; TD bootstrap across steps with γ = 0.99.
  3. Everything else as in Port A.
- k = 5 buys every camera and corresponds to the paper's all-N reference, not to a selector.
- Paper versus code: use the papers' algorithm as the primary variant (terminal reward, L2 loss, ε 0.95 to 0.05). Run the HEAD variant (minus task loss per pick, smooth L1, EMA target with α = 0.99, cosine ε from 0.9) as a sensitivity check and state which one each number comes from.
- Exploration: mask already-bought cameras when exploring. HEAD does not, but the paper's formulation uses distinct views.
- Reference baseline to add: the analogue of the paper's best fixed policy from validation (best fixed second camera for each first camera). The authors report a near-static learned policy on detection; this baseline shows whether the learned selector is instance-aware in our data.
- Moving cameras: MVSelect's camera embedding encodes a fixed viewpoint. Here a camera is a teammate slot that moves, so the embedding encodes only slot identity. Adding teammate pose to the camera branch is a further deviation and is admissible only if pose is free to the observer.
- Size with 384-d features, N = 5 and a 1x1 feature layer: 2 x (384 x 384 + 384) + 5 x 384 + (384 x 5 + 5) = 299,525 parameters.

### 13.2 Sharma et al.

**Original, verified**

- Task and datasets: single-target tracking across a camera network, deciding where to run re-identification. NLPR MCT Set 1-4, DukeMTMC, CityFlow S04 and S05, WNMF. The starting point is given: "the initial location (bounding box) of the target in a given camera frame".
- What the policy observes at decision time: s_t = (c, b, Δb, τ, h_t) only (items 2 and 5 of section 3). No pixels of any candidate camera. The policy picks a camera "where the target is expected to reappear at the next time instant", and only then is that camera's frame examined.
- Action space: N cameras plus the null camera; one action per time step.
- Reward: Eq. 1 (item 4 of section 3), which needs the ground-truth camera at every step. Semi-supervised variant: "The reward is given after skipping a few frames."; back-filled with "discount factor γ = 0.9"; final setting "a frame-skip value of 5 for all datasets", so that "the annotation cost is reduced by 5 times".
- Learning algorithm: deep Q-learning with MSE loss, Adam, ε-greedy and experience replay. Replay is stratified: "we segregated the replay buffer into three buffers" (null-action, positive-reward and negative-reward experiences) and "sampled the experiences uniformly from all replay buffers". There is no task network; the policy is the whole model.
- Architecture: fully connected 2048-1024-256 with ReLU and N + 1 linear outputs. History encoder: LSTM autoencoder over one-hot picks, "trained using the cross-entropy loss"; "The latent vector is the encoder's last layer cell state at time T."; length 20. Table 3 (NLPR-Set4): the percentage of camera handovers detected (PCH) is 53.6 without the autoencoder and 64 with it at length 20.
- Number of views and sequencing: at most one camera per time step, sequential over time. Multiple targets are handled outside the policy: "we run multiple parallel pipeline of our method".

**Original, inference**

- Not given: ε schedule, learning rate, batch size, buffer capacity, target network, Q-learning discount, latent size (section 3). Any port must choose these and report them as its own.
- Model size: about 2.36M parameters plus 2048 per input dimension (section 3).

**Proposed adaptation to our no-preview setting (inference throughout)**

The original is no-preview and pixel-free, so the faithful port is a state-only scheduler. It measures how far bookkeeping variables alone can take camera choice, and sits between least-recently-viewed and a learned visual selector.

1. Decisions: one DQN decision per purchased frame, so k decisions per 4 Hz step with the pick history updated in between and already-bought cameras masked. The original makes one decision per step.
2. State, with no pixels: c = one-hot of the teammate camera whose purchased frame most recently showed a living opponent (zeros before the first sighting of a round); τ = steps since that sighting; h_t = autoencoder latent of the last 20 picks. b and Δb exist only if a detector on purchased frames supplies a box; otherwise drop them and say so.
3. Target-found signal: the original uses re-identification on the chosen frame. Here it must be an opponent-visible detector applied to the purchased frame. The dataset's visibility annotations may train that detector and define the training reward, but must not be read at test time.
4. Action space: under a fixed budget the null action has no meaning; remove it (5 actions). Keep it only in a variant where the observer may spend less than k, where it measures frames saved.
5. Reward, same shape as Eq. 1, with y_t replaced by the set of teammate cameras that currently show a living opponent: +1 if the chosen camera is in the set and τ > 8 steps (2 s at 4 Hz, matching 20 frames at 10 FPS); +0.5 if in the set and τ ≤ 8; +0.01 if the set is empty; -1 otherwise. This needs visibility labels for all five cameras during training, as the original needs the ground-truth camera. The semi-supervised variant gives the reward every fifth step with γ = 0.9 back-fill.
6. Learning: DQN with MSE loss, Adam, ε-greedy, three replay buffers sampled uniformly (empty-set, positive, negative), network 2048-1024-256, autoencoder trained separately and frozen.
7. Multi-target mismatch: the original follows one target per pipeline. Collapsing all opponents into any-opponent-visible is the simplest team-level reading; parallel per-opponent pipelines cannot share a budget of k frames.
8. Interpretation caveat: this baseline optimises looking where an opponent is visible. That differs from looking where the belief improves most, because an empty frame also informs occupancy. A second variant that swaps only the reward for the task loss separates the effect of the state from the effect of the reward.

---

## 14. Claim boundaries (inference, consolidated)

- Not new: opponent-location prediction from teammates' CS2 POV video with 1 to 5 views (source 1); no-preview learned view selection under a budget (source 2); learned camera scheduling over time from pick history and time since last sighting (source 3); learned selection among ten esports feeds (source 4); team-observer calibrated belief over hidden CS2 opponents with last-seen baselines (source 7, unreviewed); belief-driven control of active cameras in general (Natarajan et al., abstract only); hidden-enemy nowcast and forecast in games (Defogger, GrAMMI, abstracts only).
- Not found in anything I read: the combination of a per-step purchase budget, no preview, recurrent memory and calibrated occupancy belief over hidden opponents from POV video, with selection policies compared on identical recorded rounds.
- Safest phrasing of the contribution: a replay environment and matched-round comparison that isolates the value of camera-selection policy for hidden-opponent occupancy belief from video under a no-preview budget. Avoid first-belief, first-opponent-prediction and first-multi-view wording.
- Baselines owed by this literature: last-seen memory and occupancy prior (source 7), persistence and a transition prior (source 8), random selection, a best fixed policy and an all-views reference (source 2), exhaustive querying (source 3).

---

## 15. Open verification gaps

1. LogitScore: only company web summaries were available. The paper is under review and not public; input modality, model, splits and whether any observation limit exists are unverified. Section 7's differences are inferences.
2. Sharma et al.: supplementary document not found. Epsilon schedule, learning rate, batch size, buffer sizes, target network, Q-learning discount and latent size are not in the main paper. Eq. 1 was reconstructed from garbled text extraction and should be checked against the rendered PDF.
3. MVSelect: the code state behind the published numbers is unknown, and HEAD differs from both papers in reward, loss, target network and ε schedule. The repository has no licence on record, so code reuse needs the authors' permission. Supplementary material was not located. Parameter counts are my arithmetic.
4. X-Ego: repository code was not read. How the paper chose POV subsets, and whether results exist for the enemy-location forecast tasks, are unverified. The Hugging Face dataset card was not read.
5. CounterStrike-25K: the paper and README say nothing about odd tick origins. The relation between `frame0_tick`, `frame_tick_stride` and the per-frame `tick` should be confirmed on data. The README marks the 10K and 25K releases as not yet uploaded, so availability should be rechecked before planning on them. The Hugging Face dataset card, `scripts/README.md` and the meaning of the visibility flags were not read.
6. CrossView: arXiv HTML read in part only (abstract, task definitions, Sections 4.1 and 5.1, keyword scan).
7. DirCast: appendix read through keyword passages only; code not read.
8. CS2 HWM: all numbers are self-reported on a model card; no paper; code not read.
9. Later arXiv versions: listings showed v1 only for MVSelect, X-Ego, DirCast and CounterStrike-25K. I read v1 of ActiveWAM, Kuration SDK and CrossView and did not check for later versions.
10. Other related work (section 12): abstracts or search summaries only, as marked. The Hladky and Bulitko work and the esports-observer items were not read at all.
11. Search coverage: nine queries on one US-only search tool, with no citation-graph search. The negative result in section 12 is weak evidence.
12. Access notes: openaccess.thecvf.com returned HTTP 403 to WebFetch (PDF obtained with curl); the CounterStrike-25K PDF exceeded WebFetch's size limit (obtained with curl); github.com blob pages returned HTTP 503 (raw files used); web.archive.org was not reachable; the University of Alberta thesis page returned HTTP 403; one AAAI page showed bot protection and was left unread; the arXiv export API returned HTTP 403 to a scripted request, so abstract pages were used.
