# Data notice

The MIT licence in `LICENSE` covers the source code of this repository. It does not cover the dataset this
project uses, or anything taken from it. [`LICENSES.md`](LICENSES.md) maps every part of the repository to its
licence.

## The dataset

This project uses the CounterStrike dataset by Anirudhh Ramesh (`ArnieRamesh/CounterStrike-Dataset` on Hugging
Face), its CounterStrike-1K release, pinned to revision `4a431fb0123d1c8deb11059cca56d5cdc326232f`.

* The dataset is released by its authors under the
  [Creative Commons Attribution-NonCommercial 4.0 International licence](https://creativecommons.org/licenses/by-nc/4.0/)
  (CC BY-NC 4.0), to the extent of their rights.
* Counter-Strike 2 and its game assets belong to Valve Corporation, which keeps all rights to them. This project
  is not affiliated with or endorsed by Valve.
* Dataset page: <https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset>
* Paper: A. Ramesh (2026), *CounterStrike-25K: A large, multi-view gameplay dataset for multi-agent imitation
  learning & shared world modeling*, NeurIPS 2026 Evaluations and Datasets Track,
  [arXiv:2612.01376](https://arxiv.org/abs/2612.01376).

## What this repository contains

This repository does not include the dataset: none of its video files or label tables, and no frames apart from the
few credited media listed below. The scripts download the
files they need from the pinned revision, and `configs/provenance/hub_files.jsonl` records the path, size and
SHA-256 hash of every file read. To reproduce the results, get the data from the dataset's own page under its
own terms.

The stored results in `reports/results/` are aggregates (scores, intervals, counts) computed from the dataset.
They contain no frame and no per-tick label.

## Media that show dataset frames

A few videos and images show frames of the dataset, or positions from its labels, resized, cropped or composited
with the model's output:

* `reports/demo/`: the demo video and its stills (`scripts/make_demo.py`) and the social clip
  (`scripts/make_social_clip.py`);
* `reports/audit/rgb/`: contact sheets that check the alignment of video and labels (`scripts/audit_rgb.py`);
* `paper/figures/teaser.jpg`, Figure 1 of the technical report, a frame of the social clip;
* `site/assets/hidden-opponents-clip.mp4`, its poster `hidden-opponents-clip-poster.jpg` and the link preview
  `social-card.jpg`, made from the social clip for the website.

These media fall under the dataset's licence, not under the MIT licence. They may be used only for non-commercial
purposes, with attribution to the dataset's author, an indication of the changes, and the note that the game
assets belong to Valve. Credit line:

> Gameplay frames: CounterStrike-Dataset (Ramesh, 2026), CC BY-NC 4.0, resized and composited with the model's
> output. Counter-Strike 2 © Valve.
