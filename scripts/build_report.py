"""Build the report from stored results: ``reports/REPORT.md`` and ``reports/report.html``.

python scripts/build_report.py --png
python scripts/build_report.py --confirm reports/results/confirm_selftest_priv_full.json --out-suffix _layout   # layout check

Every number in the report is read from a result file at build time; the prose around the numbers is written here.
A section whose result file is absent is left out and listed at the end of the build log, so a partial build never
shows a number that was not computed. ``report.html`` is a standalone document.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import report_charts as C                                                                # noqa: E402
import report_doc as D                                                                   # noqa: E402
import report_sections as S                                                              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS, CONFIGS = ROOT / "reports", ROOT / "configs"
RESULTS = REPORTS / "results"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", default=str(RESULTS / "confirmatory_priv_full.json"))
    parser.add_argument("--visual", default=str(RESULTS / "confirmatory_vis_dino672_full.json"))
    parser.add_argument("--out-suffix", default="")
    parser.add_argument("--results", default=str(RESULTS), help="directory of result files (a scratch copy with fixtures for layout tests; the default for real builds)")
    parser.add_argument("--png", action="store_true", help="also save every chart as PNG (light and dark) for the Markdown report; needs Edge, Chrome or Chromium")
    args = parser.parse_args()

    data = S.Data(
        root=ROOT,
        confirm=load(Path(args.confirm)),
        visual=load(Path(args.visual)),
        freeze=load(CONFIGS / "protocol_freeze.json"),
        addendum=load(CONFIGS / "visual_addendum.json"),
        results=Path(args.results),
        reports=REPORTS,
    )
    doc, skipped = S.build(data)
    if args.png:
        import report_png
        written, reason = report_png.export(doc, REPORTS / "figures")
        print(f"charts as PNG: {written} files" + (f" ({reason})" if reason else ""))
    md = D.to_markdown(doc, REPORTS / "figures")
    head, body = D.to_html(doc, REPORTS, S.PROJECT_TITLE, S.KICKER, S.footer(data))
    body += S.TOOLTIP_SCRIPT
    (REPORTS / f"REPORT{args.out_suffix}.md").write_text(md, encoding="utf-8")
    page = D.standalone(head, body)
    (REPORTS / f"report{args.out_suffix}.html").write_text(page, encoding="utf-8")
    print(f"built {time.strftime('%H:%M:%S')}: REPORT{args.out_suffix}.md {len(md) / 1024:.0f} kB, report{args.out_suffix}.html {len(page) / 1024:.0f} kB, "
          f"{sum(1 for kind, _ in doc.blocks if kind == 'figure')} figures, {sum(1 for kind, _ in doc.blocks if kind == 'table')} tables")
    for item in skipped:
        print(f"  left out: {item}")


if __name__ == "__main__":
    main()
