"""Copies of selected report charts for the technical report (``paper/``) and the project website (``site/``).

The charts are the report's own: the same SVG, drawn by ``report_charts`` from the stored results and rendered by
``report_png`` in a headless Chromium-family browser. The only difference is that the chart's title line is left out,
because the technical report and the website give every figure its own caption.

python scripts/export_release_figures.py

Writes ``paper/figures/<stem>.png`` (light theme) for the charts of the technical report and
``site/assets/figures/<stem>_light.png`` / ``_dark.png`` for those of the website.
Reads nothing but the stored result files; needs Edge, Chrome or Chromium.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import report_png as P                                                                   # noqa: E402
import report_sections as S                                                              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, CONFIGS = ROOT / "reports" / "results", ROOT / "configs"
PAPER = ("decision_step", "frontier_confirmatory_priv_full", "forest_memory_confirmatory_priv_full",
         "forest_selection_confirmatory_priv_full", "conf_retention")
SITE = ("decision_step", "region_map_de_dust2", "frontier_confirmatory_priv_full", "forest_selection_confirmatory_priv_full",
        "strata_confirmatory_priv_full", "conf_retention")
STEMS = tuple(dict.fromkeys(PAPER + SITE))
NO_TITLE = "<style>.fig-title { display: none !important; } .fig-card { padding-top: 14px !important; }</style>"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    data = S.Data(root=ROOT, confirm=load(RESULTS / "confirmatory_priv_full.json"), visual=load(RESULTS / "confirmatory_vis_dino672_full.json"),
                  freeze=load(CONFIGS / "protocol_freeze.json"), addendum=load(CONFIGS / "visual_addendum.json"), results=RESULTS, reports=ROOT / "reports")
    doc, _ = S.build(data)
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")      # preferred here: a headless Edge that is updating itself exits without a screenshot
    exe = str(chrome) if chrome.exists() else P.browser()
    if exe is None:
        sys.exit("no Chromium-family browser found")
    paper_dir, site_dir = ROOT / "paper" / "figures", ROOT / "site" / "assets" / "figures"
    paper_dir.mkdir(parents=True, exist_ok=True)
    site_dir.mkdir(parents=True, exist_ok=True)
    figures = {d["png"]: d for kind, d in doc.blocks if kind == "figure" and d.get("svg") and d.get("png")}
    missing = [s for s in STEMS if s not in figures]
    if missing:
        print("not in this build:", ", ".join(missing))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        for stem in STEMS:
            d = figures.get(stem)
            if d is None:
                continue
            box = P.re.search(r'viewBox="0 0 (\d+) (\d+)"', d["svg"])
            height = int(int(box.group(2)) * P.WIDTH / int(box.group(1))) + 160 if box else 900
            for theme in ("light", "dark") if stem in SITE else ("light",):
                source, out = tmp / f"{stem}_{theme}.html", (site_dir if stem in SITE else tmp) / f"{stem}_{theme}.png"
                source.write_text(P.page("", d["svg"], theme).replace("</head>", NO_TITLE + "</head>"), encoding="utf-8")
                cmd = [exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp / f'profile_{stem}_{theme}'}", f"--window-size={P.WIDTH},{height}",
                       f"--force-device-scale-factor={P.SCALE}", "--virtual-time-budget=3000", f"--screenshot={out}", source.as_uri()]
                subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if not out.exists():
                    print("no screenshot:", out.name)
                    continue
                P.trim(out)
                if theme == "light" and stem in PAPER:
                    shutil.copyfile(out, paper_dir / f"{stem}.png")
                    print("wrote", (paper_dir / f"{stem}.png").relative_to(ROOT))
                if stem in SITE:
                    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
