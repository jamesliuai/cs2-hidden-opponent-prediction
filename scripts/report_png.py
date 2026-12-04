"""Raster copies of the report's charts, for the Markdown report and for viewers without inline SVG.

Each chart is drawn once, as SVG, by ``report_charts``. This module renders that same SVG with the report's own style
sheet in a headless Chromium-family browser and saves ``reports/figures/<stem>_light.png`` and ``<stem>_dark.png``.
No browser found: nothing is written and the Markdown report keeps its table views.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

import report_doc as D

CANDIDATES = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
NAMES = ("chromium", "chromium-browser", "google-chrome", "microsoft-edge", "msedge", "chrome")
WIDTH, SCALE = 1040, 2


def browser() -> str | None:
    for path in CANDIDATES:
        if Path(path).exists():
            return path
    for name in NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def page(title: str, svg: str, theme: str) -> str:
    return (f'<!doctype html><html lang="en" data-theme="{theme}"><head><meta charset="utf-8">{D.FONTS}<style>{D.CSS}\n'
            "body { margin: 0; background: var(--surface); } .fig-card { border: 0; border-radius: 0; margin: 0; } .chart-scroll { overflow: visible; }</style></head>"
            f'<body><div class="fig-card" id="card"><p class="fig-title">{D.inline_html(title)}</p>{svg}</div></body></html>')


def trim(path: Path) -> None:
    """Cut the unused canvas below the chart (rows identical to the last row)."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    pixels = image.load()
    ref = [pixels[x, h - 1] for x in range(0, w, 23)]
    last = h - 1
    while last > 0 and [pixels[x, last] for x in range(0, w, 23)] == ref:
        last -= 1
    image.crop((0, 0, w, min(h, last + 12 * SCALE))).save(path, optimize=True)


def export(doc: D.Doc, figures_dir: Path) -> tuple:
    """Write both themes of every chart of ``doc``. Returns (files written, reason when none could be written)."""
    exe = browser()
    if exe is None:
        return 0, "no Chromium-family browser found"
    figures_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:     # a browser process may still hold a profile file when the folder is removed
        tmp = Path(tmp)
        for kind, d in doc.blocks:
            if kind != "figure" or not d["svg"] or not d["png"]:
                continue
            box = re.search(r'viewBox="0 0 (\d+) (\d+)"', d["svg"])
            height = int(int(box.group(2)) * WIDTH / int(box.group(1))) + 160 if box else 900
            for theme in ("light", "dark"):
                source, out = tmp / f"{d['png']}_{theme}.html", figures_dir / f"{d['png']}_{theme}.png"
                source.write_text(page(d["title"], d["svg"], theme), encoding="utf-8")
                cmd = [exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp / 'profile'}", f"--window-size={WIDTH},{height}",
                       f"--force-device-scale-factor={SCALE}", "--virtual-time-budget=3000", f"--screenshot={out}", source.as_uri()]
                subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if out.exists():
                    trim(out)
                    written += 1
    return written, "" if written else "the browser wrote no screenshot"
