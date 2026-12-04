# Licences

This repository holds three kinds of material under different terms.

| Material | Where | Licence |
|---|---|---|
| Source code and configuration | `cs2ab/`, `scripts/`, `tests/`, `configs/`, `paper/build_pdf.py`, `site/assets/site.css`, `site/assets/site.js`, `.github/`, `pyproject.toml` | MIT, see [`LICENSE`](LICENSE) |
| Reports, results and figures | `reports/` (except the media listed in the next row), `paper/technical_report.html`, `paper/technical_report.pdf`, `paper/figures/` (except `teaser.jpg`), the text, figures and icon of `site/`, `README.md` and the other documentation | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), attributed to James Liu |
| Media that show frames of the dataset or positions from its labels | `reports/demo/`, `reports/audit/rgb/`, `paper/figures/teaser.jpg` (Figure 1 of the technical report), `site/assets/hidden-opponents-clip.mp4`, `site/assets/hidden-opponents-clip-poster.jpg`, `site/assets/social-card.jpg` | CC BY-NC 4.0, under the dataset's terms (see [`DATA_NOTICE.md`](DATA_NOTICE.md)); keep the credit line |

The results, figures and reports are computed from a dataset released for non-commercial use, so they are
released for non-commercial use too.

These grants cover only rights that James Liu holds. They grant no rights in the CounterStrike dataset, which its
authors release under CC BY-NC 4.0, or in Counter-Strike 2 and its assets, which belong to Valve Corporation. This
project is not affiliated with or endorsed by Valve.

**Credit line for media that show dataset frames:** Gameplay frames: CounterStrike-Dataset (Ramesh, 2026),
CC BY-NC 4.0, resized and composited with the model's output. Counter-Strike 2 © Valve.

## Third-party software and models

No third-party code is included. The ports of MVSelect (Hou, Gould and Zheng, 2024) and of the camera scheduler of
Sharma, Anand and Kaul (2022) in `cs2ab/baselines/prior_work.py` are re-implementations from the papers. The visual
track downloads the DINOv2 ViT-S/14 encoder (Oquab et al., 2024) at run time; no model weights are distributed
here. The website uses only fonts installed on the reader's system.
