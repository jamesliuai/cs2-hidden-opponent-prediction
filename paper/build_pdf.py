"""Render the technical report to PDF with a headless Chromium-family browser.

python paper/build_pdf.py

Reads ``paper/technical_report.html`` (and the images in ``paper/figures/``) and writes
``paper/technical_report.pdf``, then sets the document metadata and prints the page count.
Needs Chrome, Edge or Chromium, and ``pypdf``.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
SOURCE, TARGET = HERE / "technical_report.html", HERE / "technical_report.pdf"
CANDIDATES = (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
NAMES = ("google-chrome", "chromium", "chromium-browser", "chrome", "microsoft-edge", "msedge")
METADATA = {
    "/Title": "CS2 Predicting Hidden Opponents with a Limited Budget of Teammate Frames",
    "/Author": "James Liu",
    "/Subject": "Technical report: when memory saves frames, and why choosing the camera adds little",
    "/Keywords": "Counter-Strike 2, partial observability, active sensing, camera selection, memory, occupancy prediction",
}


def browser() -> str | None:
    for path in CANDIDATES:
        if Path(path).exists():
            return path
    for name in NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def main() -> None:
    exe = browser()
    if exe is None:
        sys.exit("no Chromium-family browser found")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        raw = Path(tmp) / "raw.pdf"
        cmd = [exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={Path(tmp) / 'profile'}",
               "--virtual-time-budget=5000", f"--print-to-pdf={raw}", SOURCE.as_uri()]
        subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if not raw.exists():
            sys.exit("the browser wrote no PDF")
        reader = PdfReader(raw)
        writer = PdfWriter(clone_from=reader)
        writer.add_metadata(METADATA)
        with TARGET.open("wb") as handle:
            writer.write(handle)
    print(f"wrote {TARGET.relative_to(HERE.parent)}: {len(PdfReader(TARGET).pages)} pages, {TARGET.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
