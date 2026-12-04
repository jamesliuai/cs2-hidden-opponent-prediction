"""A small document model with two renderers: Markdown (``REPORT.md``) and a themed HTML page.

The report builder fills a :class:`Doc` with blocks; nothing in this module knows about the study. Inline text uses a
small Markdown subset (``**bold**``, ``*emphasis*``, `` `code` ``, ``[text](url)``) plus verdict tokens such as
``{CONFIRMED}``, which become status chips in HTML and bold words in Markdown.
"""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path

VERDICTS = {"CONFIRMED": ("ok", "\u2713", "Confirmed"), "REFUTED": ("bad", "\u2715", "Refuted"), "INCONCLUSIVE": ("mid", "\u25cb", "Inconclusive"),
            "PENDING": ("none", "\u2026", "Pending"), "NO DATA": ("none", "\u2013", "No data"), "MET": ("ok", "\u2713", "Met"), "NOT MET": ("bad", "\u2715", "Not met"),
            "PASSED": ("ok", "\u2713", "Passed"), "FAILED": ("bad", "\u2715", "Failed"),
            "EXPLORATORY": ("none", "\u25c7", "Exploratory"), "DEVELOPMENT": ("none", "\u25c7", "Development map")}
TOKEN = re.compile(r"\{(" + "|".join(re.escape(k) for k in VERDICTS) + r")\}")


def chip(verdict: str) -> str:
    cls, glyph, word = VERDICTS[verdict]
    return f'<span class="chip chip-{cls}"><span class="chip-i" aria-hidden="true">{glyph}</span>{word}</span>'


def inline_html(text: str) -> str:
    out = html.escape(str(text), quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"(?<![*\w])\*([^*\s][^*]*)\*(?!\w)", r"<em>\1</em>", out)
    out = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', out)
    return TOKEN.sub(lambda m: chip(m.group(1)), out)


def inline_md(text: str) -> str:
    return TOKEN.sub(lambda m: f"**{VERDICTS[m.group(1)][2].upper()}**", str(text))


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def data_uri(path: Path) -> str:
    kind = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml"}[path.suffix.lower()]
    return f"data:{kind};base64," + base64.b64encode(path.read_bytes()).decode()


class Doc:
    def __init__(self, title: str, deck: str, meta: list):
        self.title, self.deck, self.meta = title, deck, meta
        self.blocks: list = []

    def add(self, kind: str, **data) -> None:
        self.blocks.append((kind, data))

    def h2(self, text: str, anchor: str | None = None) -> None:
        self.add("h2", text=text, anchor=anchor or slug(text))

    def h3(self, text: str) -> None:
        self.add("h3", text=text)

    def p(self, text: str, cls: str = "") -> None:
        self.add("p", text=text, cls=cls)

    def ul(self, items: list) -> None:
        self.add("ul", items=items)

    def ol(self, items: list) -> None:
        self.add("ol", items=items)

    def table(self, header: list, rows: list, caption: str = "", align: str = "", compact: bool = False) -> None:
        """``align``: one letter per column (l, r, c); numbers read best right-aligned."""
        self.add("table", header=header, rows=rows, caption=caption, align=align or "l" * len(header), compact=compact)

    def tiles(self, items: list) -> None:
        """``items``: dicts with ``value``, ``label`` and optional ``sub``."""
        self.add("tiles", items=items)

    def callout(self, title: str, text: str, kind: str = "note") -> None:
        self.add("callout", title=title, text=text, tone=kind)

    def figure(self, title: str, caption: str, *, svg: str = "", png: str = "", table: tuple | None = None, number: int = 0) -> None:
        """``svg``: inline chart for HTML. ``png``: file stem under ``reports/figures`` (``<stem>_light.png`` / ``_dark.png``) for Markdown and as HTML fallback."""
        self.add("figure", title=title, caption=caption, svg=svg, png=png, table=table)

    def image(self, files: list, caption: str, alt: str) -> None:
        """Raster images shown side by side (paths relative to ``reports/``)."""
        self.add("image", files=files, caption=caption, alt=alt)

    def code(self, text: str) -> None:
        self.add("code", text=text)

    def details(self, summary: str, header: list, rows: list, align: str = "") -> None:
        self.add("details", summary=summary, header=header, rows=rows, align=align or "l" * len(header))


# ----------------------------------------------------------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------------------------------------------------------
def md_table(header: list, rows: list, align: str) -> list:
    marks = {"l": ":---", "r": "---:", "c": ":---:"}
    cell = lambda v: inline_md(v).replace("|", "\\|").replace("\n", " ")                  # noqa: E731
    out = ["| " + " | ".join(cell(h) for h in header) + " |", "|" + "|".join(marks[a] for a in align) + "|"]
    out += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return out


def to_markdown(doc: Doc, figures_dir: Path) -> str:
    lines = [f"# {doc.title}", "", doc.deck, ""]
    lines += [" · ".join(doc.meta), ""]
    fig = 0
    for kind, d in doc.blocks:
        if kind == "h2":
            lines += [f"## {d['text']}", ""]
        elif kind == "h3":
            lines += [f"### {d['text']}", ""]
        elif kind == "p":
            lines += [inline_md(d["text"]), ""]
        elif kind in ("ul", "ol"):
            lines += [f"{'*' if kind == 'ul' else str(i + 1) + '.'} {inline_md(item)}" for i, item in enumerate(d["items"])] + [""]
        elif kind == "table":
            lines += md_table(d["header"], d["rows"], d["align"]) + [""]
            if d["caption"]:
                lines += [f"*{inline_md(d['caption'])}*", ""]
        elif kind == "tiles":
            lines += md_table(["Result", "Value", "Detail"], [[t["label"], t["value"], t.get("sub", "")] for t in d["items"]], "lrl") + [""]
        elif kind == "callout":
            lines += [f"> **{d['title']}** {inline_md(d['text'])}", ""]
        elif kind == "figure":
            fig += 1
            if d["png"] and (figures_dir / f"{d['png']}_light.png").exists():
                lines += [f"![{d['title']}](figures/{d['png']}_light.png)", ""]
            lines += [f"**Figure {fig}. {d['title']}.** {inline_md(d['caption'])}", ""]
            if d["table"]:
                lines += ["<details><summary>Table view</summary>", ""] + md_table(d["table"][0], d["table"][1], "l" + "r" * (len(d["table"][0]) - 1)) + ["", "</details>", ""]
        elif kind == "image":
            lines += [" ".join(f"![{d['alt']}]({f})" for f in d["files"]), "", f"*{inline_md(d['caption'])}*", ""]
        elif kind == "code":
            lines += ["```", d["text"], "```", ""]
        elif kind == "details":
            lines += [f"<details><summary>{d['summary']}</summary>", ""] + md_table(d["header"], d["rows"], d["align"]) + ["", "</details>", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------------------------------------------------------
CSS = """
:root {
  --page: #f4f5f7; --surface: #ffffff; --ink: #191919; --muted: #666666; --hair: rgba(11, 11, 11, 0.10); --grid: #e7e7e7; --axis: #c2c2c2;
  --accent: #1c66c4; --code-bg: #eceef2; --tile: #ffffff;
  --c-blue: #257de0; --c-orange: #f47230; --c-aqua: #00b894; --c-grey: #8d9199;
  --ok: #0aac23; --mid: #fbb315; --bad: #dc3c3d; --none: #8d9199;
  --q1: #cce3fd; --q2: #9dc8f7; --q3: #6aabf1; --q4: #338ced; --q5: #2370cd; --q6: #0f4a96;
  --show-light: block; --show-dark: none;
  --serif: "Source Serif 4", "Iowan Old Style", "Palatino Linotype", Georgia, serif;
  --sans: Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --muted: #9c9c9c; --hair: rgba(255, 255, 255, 0.10); --grid: #303030; --axis: #474747;
    --accent: #6aabf1; --code-bg: #232427; --tile: #191919;
    --c-blue: #338ced; --c-orange: #e76624; --c-aqua: #00a888; --c-grey: #7b8089;
    --q1: #0e3d7e; --q2: #1757ac; --q3: #2370cd; --q4: #338ced; --q5: #6aabf1; --q6: #b6d5f8;
    --show-light: none; --show-dark: block; color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --muted: #9c9c9c; --hair: rgba(255, 255, 255, 0.10); --grid: #303030; --axis: #474747;
  --accent: #6aabf1; --code-bg: #232427; --tile: #191919;
  --c-blue: #338ced; --c-orange: #e76624; --c-aqua: #00a888; --c-grey: #7b8089;
  --q1: #0e3d7e; --q2: #1757ac; --q3: #2370cd; --q4: #338ced; --q5: #6aabf1; --q6: #b6d5f8;
  --show-light: none; --show-dark: block; color-scheme: dark;
}
body { background: var(--page); color: var(--ink); font-family: var(--serif); font-size: 17px; line-height: 1.62; -webkit-text-size-adjust: 100%; }
.wrap { max-width: 1040px; margin: 0 auto; padding-block: 40px 72px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
.wrap > p, .wrap > ul, .wrap > ol, .wrap > h2, .wrap > h3, .wrap > .callout, header.top > * { max-width: 46rem; }
header.top { padding-bottom: 20px; border-bottom: 1px solid var(--hair); margin-bottom: 28px; }
.kicker { font: 600 12px/1.3 var(--sans); letter-spacing: 0.09em; text-transform: uppercase; color: var(--muted); margin: 0 0 10px; }
h1 { font: 700 clamp(30px, 5.2vw, 44px)/1.1 var(--sans); letter-spacing: -0.02em; margin: 0 0 14px; text-wrap: balance; }
.deck { font-size: 20px; line-height: 1.5; margin: 0 0 16px; color: var(--ink); text-wrap: pretty; }
.meta { display: flex; flex-wrap: wrap; gap: 6px 8px; margin: 0; padding: 0; list-style: none; font: 500 12.5px/1.4 var(--sans); color: var(--muted); }
.meta li { background: var(--surface); border: 1px solid var(--hair); border-radius: 999px; padding: 3px 10px; }
h2 { font: 700 25px/1.2 var(--sans); letter-spacing: -0.012em; margin: 56px 0 12px; text-wrap: balance; scroll-margin-top: 16px; }
h2 .no { color: var(--muted); font-weight: 600; margin-right: 10px; font-variant-numeric: tabular-nums; }
h3 { font: 650 18px/1.3 var(--sans); margin: 32px 0 8px; text-wrap: balance; }
p { margin: 0 0 16px; text-wrap: pretty; }
ul, ol { margin: 0 0 16px; padding-left: 22px; }
li { margin-bottom: 6px; }
a { color: var(--accent); text-decoration-thickness: 1px; text-underline-offset: 2px; }
code { font: 0.84em/1.4 var(--mono); background: var(--code-bg); border-radius: 4px; padding: 1px 5px; overflow-wrap: anywhere; }
pre { font: 13px/1.55 var(--mono); background: var(--code-bg); border-radius: 8px; padding: 14px 16px; overflow-x: auto; margin: 0 0 18px; }
pre code { background: none; padding: 0; font-size: inherit; }
strong { font-weight: 650; }
nav.toc { background: var(--surface); border: 1px solid var(--hair); border-radius: 12px; padding: 14px 18px; margin: 0 0 28px; font: 500 14px/1.5 var(--sans); }
nav.toc p { margin: 0 0 6px; font-weight: 650; color: var(--muted); font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; }
nav.toc ol { margin: 0; padding: 0; list-style: none; columns: 2 300px; column-gap: 32px; counter-reset: toc; }
nav.toc li { margin: 0 0 2px; counter-increment: toc; display: grid; grid-template-columns: 26px 1fr; break-inside: avoid; }
nav.toc li::before { content: counter(toc); color: var(--muted); font-variant-numeric: tabular-nums; }
nav.toc a { color: var(--ink); text-decoration: none; }
nav.toc a:hover { color: var(--accent); text-decoration: underline; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 22px 0 26px; }
.tile { background: var(--tile); border: 1px solid var(--hair); border-radius: 12px; padding: 16px 18px; min-width: 0; }
.tile .v { font: 700 30px/1.1 var(--sans); letter-spacing: -0.02em; }
.tile .l { font: 600 13.5px/1.35 var(--sans); margin-top: 8px; }
.tile .s { font: 400 12.5px/1.4 var(--sans); color: var(--muted); margin-top: 4px; }
.callout { border-left: 3px solid var(--c-blue); background: var(--surface); border-radius: 0 10px 10px 0; padding: 14px 18px; margin: 0 0 20px; font-size: 16px; }
.callout.warn { border-left-color: var(--mid); }
.callout b.t { font: 650 13px/1.3 var(--sans); letter-spacing: 0.04em; text-transform: uppercase; display: block; margin-bottom: 4px; color: var(--muted); }
.table-scroll { overflow-x: auto; margin: 0 0 8px; border: 1px solid var(--hair); border-radius: 10px; background: var(--surface); }
table { border-collapse: collapse; width: 100%; font: 400 13.5px/1.45 var(--sans); font-variant-numeric: tabular-nums; }
th, td { padding: 8px 12px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--hair); }
th { font-weight: 650; color: var(--muted); font-size: 12px; letter-spacing: 0.03em; white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
td.r, th.r { text-align: right; white-space: nowrap; }
td.c, th.c { text-align: center; }
table code { white-space: nowrap; }
table.compact th, table.compact td { padding: 5px 10px; }
table.compact th { white-space: normal; vertical-align: bottom; line-height: 1.3; } table.compact td:first-child { min-width: 190px; }
.cap { font: 400 13px/1.5 var(--sans); color: var(--muted); margin: 6px 0 22px; max-width: 46rem; }
figure.fig { margin: 26px 0 30px; }
.fig-card { background: var(--surface); border: 1px solid var(--hair); border-radius: 12px; padding: 16px 16px 10px; }
.fig-title { font: 650 14.5px/1.35 var(--sans); margin: 0 0 10px; }
figure.fig figcaption { font: 400 13.5px/1.55 var(--sans); color: var(--muted); margin-top: 10px; max-width: 46rem; }
figure.fig figcaption b { color: var(--ink); font-weight: 650; }
details.tv { margin-top: 8px; font: 400 13px/1.5 var(--sans); }
details.tv summary, details.more summary { cursor: pointer; color: var(--accent); font: 500 13px/1.6 var(--sans); }
details.tv .table-scroll, details.more .table-scroll { margin-top: 8px; }
details.more { margin: 0 0 22px; }
.chart-scroll { overflow-x: auto; }
svg.chart { width: 100%; height: auto; display: block; }
.chart text { font: 400 12px var(--sans); fill: var(--ink); }
.chart text.tick, .chart text.small { fill: var(--muted); font-size: 11px; }
.chart text.small { fill: var(--ink); }
.chart text.num { font-variant-numeric: tabular-nums; }
.chart text.group { font: 650 10.5px var(--sans); letter-spacing: 0.08em; fill: var(--muted); }
.chart text.tag { font: 500 10.5px var(--mono); fill: var(--muted); }
.chart text.panel { font: 650 13px var(--sans); }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .axis { stroke: var(--axis); stroke-width: 1; }
.chart .ref { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 3; }
.chart .lead { stroke: var(--axis); stroke-width: 1; }
.chart .drop { stroke: var(--c-blue); stroke-width: 1; stroke-dasharray: 2 3; }
.chart .range { stroke: var(--grid); stroke-width: 3; stroke-linecap: round; }
.chart .whisker { stroke: var(--ink); stroke-width: 1.25; }
.chart .ci { stroke-width: 2; stroke-linecap: round; fill: none; }
.chart .series { fill: none; stroke-width: 2; stroke-linejoin: round; }
.chart .series.thin { stroke-width: 1.25; } .chart .series.dash { stroke-dasharray: 5 4; } .chart .series.faint { stroke-width: 1; opacity: 0.3; }
.chart .ci.thin { stroke-width: 1.25; opacity: 0.7; }
.chart .l-blue { stroke: var(--c-blue); } .chart .l-orange { stroke: var(--c-orange); } .chart .l-aqua { stroke: var(--c-aqua); } .chart .l-grey { stroke: var(--c-grey); }
.chart .dot { stroke: var(--surface); stroke-width: 2; }
.chart .mapdot { fill: var(--c-grey); opacity: 0.55; }
.chart .s-blue { fill: var(--c-blue); stroke: var(--c-blue); } .chart .s-orange { fill: var(--c-orange); stroke: var(--c-orange); }
.chart .s-aqua { fill: var(--c-aqua); stroke: var(--c-aqua); } .chart .s-grey { fill: var(--c-grey); stroke: var(--c-grey); }
.chart .dot.s-blue, .chart .dot.s-orange, .chart .dot.s-aqua, .chart .dot.s-grey { stroke: var(--surface); }
.chart .bar { stroke: none; }
.chart .h-blue { fill: var(--surface); stroke: var(--c-blue); stroke-width: 2; } .chart .h-orange { fill: var(--surface); stroke: var(--c-orange); stroke-width: 2; }
.chart .h-aqua { fill: var(--surface); stroke: var(--c-aqua); stroke-width: 2; } .chart .h-grey { fill: var(--surface); stroke: var(--c-grey); stroke-width: 2; }
.chart .r-orange { stroke: var(--c-orange); } .chart .r-blue { stroke: var(--c-blue); } .chart .r-aqua { stroke: var(--c-aqua); } .chart .r-grey { stroke: var(--c-grey); }
.chart .v-ok { fill: var(--ok); font-weight: 700; } .chart .v-bad { fill: var(--bad); font-weight: 700; } .chart .v-mid { fill: var(--mid); font-weight: 700; } .chart .v-none { fill: var(--none); }
.chart .mask { fill: var(--surface); stroke: none; }
.chart .box { fill: var(--surface); stroke: var(--axis); stroke-width: 1; }
.chart .box-key { fill: var(--surface); stroke: var(--c-blue); stroke-width: 1.5; }
.chart .flow { stroke: var(--muted); stroke-width: 1.5; fill: none; }
.chart .flow-head { fill: var(--muted); }
.chart text.box-t { font: 650 12.5px var(--sans); }
.chart .q1 { fill: var(--q1); } .chart .q2 { fill: var(--q2); } .chart .q3 { fill: var(--q3); } .chart .q4 { fill: var(--q4); } .chart .q5 { fill: var(--q5); } .chart .q6 { fill: var(--q6); }
.chart .rmap path { stroke: var(--surface); stroke-linejoin: round; }
.chart .q0, .chart .rmap path.q0 { fill: var(--surface); stroke: var(--axis); }
.chart text.halo { font: 600 11px var(--sans); paint-order: stroke; stroke: var(--surface); stroke-width: 3px; stroke-linejoin: round; }
.chip { display: inline-flex; align-items: center; gap: 5px; font: 600 12px/1 var(--sans); border: 1px solid var(--hair); background: var(--surface); border-radius: 999px; padding: 3px 9px 3px 7px; white-space: nowrap; vertical-align: 1px; }
.chip-i { font-weight: 800; }
.chip-ok .chip-i { color: var(--ok); } .chip-bad .chip-i { color: var(--bad); } .chip-mid .chip-i { color: var(--mid); } .chip-none .chip-i { color: var(--none); }
.imgs { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
.imgs img { width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--hair); display: block; }
img.only-light { display: var(--show-light); } img.only-dark { display: var(--show-dark); }
.bar-cell { display: flex; align-items: center; gap: 8px; justify-content: flex-end; }
.bar-cell i { display: block; height: 8px; border-radius: 2px; background: var(--c-blue); }
.tip { position: fixed; z-index: 20; max-width: 320px; background: var(--ink); color: var(--surface); font: 500 12.5px/1.4 var(--sans); padding: 6px 9px; border-radius: 6px; pointer-events: none; box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25); }
[hidden] { display: none !important; }
.chart [data-tip] { cursor: default; }
footer.end { margin-top: 56px; padding-top: 18px; border-top: 1px solid var(--hair); font: 400 13px/1.55 var(--sans); color: var(--muted); max-width: 46rem; }
@media (max-width: 560px) { body { font-size: 16px; } .deck { font-size: 18px; } h2 { font-size: 22px; margin-top: 44px; } .tile .v { font-size: 26px; } }
"""

FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;'
         'family=JetBrains+Mono:wght@400;500&amp;family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&amp;display=swap">')


def html_table(header: list, rows: list, align: str, compact: bool = False) -> str:
    cls = lambda a: f' class="{a}"' if a in ("r", "c") else ""                                  # noqa: E731
    head = "".join(f"<th{cls(a)}>{inline_html(h)}</th>" for h, a in zip(header, align))
    body = "".join("<tr>" + "".join(f"<td{cls(a)}>{inline_html(c)}</td>" for c, a in zip(row, align)) + "</tr>" for row in rows)
    return f'<div class="table-scroll"><table{" class=compact" if compact else ""}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def to_html(doc: Doc, reports_dir: Path, title_tag: str, kicker: str, footer: str) -> tuple:
    """Returns ``(head, body)``: the page is the two parts in order; a standalone file wraps them in a full document."""
    head = f'<title>{html.escape(title_tag)}</title>\n{FONTS}\n<style>{CSS}</style>'
    out = ['<div class="wrap">', '<header class="top">', f'<p class="kicker">{html.escape(kicker)}</p>', f"<h1>{inline_html(doc.title)}</h1>",
           f'<p class="deck">{inline_html(doc.deck)}</p>', '<ul class="meta">' + "".join(f"<li>{inline_html(m)}</li>" for m in doc.meta) + "</ul>", "</header>"]
    sections = [d for kind, d in doc.blocks if kind == "h2"]
    out.append('<nav class="toc" aria-label="Contents"><p>Contents</p><ol>' + "".join(f'<li><a href="#{d["anchor"]}">{inline_html(d["text"])}</a></li>' for d in sections) + "</ol></nav>")
    fig = sec = 0
    figures_dir = reports_dir / "figures"
    for kind, d in doc.blocks:
        if kind == "h2":
            sec += 1
            out.append(f'<h2 id="{d["anchor"]}"><span class="no">{sec}</span>{inline_html(d["text"])}</h2>')
        elif kind == "h3":
            out.append(f"<h3>{inline_html(d['text'])}</h3>")
        elif kind == "p":
            out.append(f"<p{' class=' + d['cls'] if d['cls'] else ''}>{inline_html(d['text'])}</p>")
        elif kind in ("ul", "ol"):
            out.append(f"<{kind}>" + "".join(f"<li>{inline_html(item)}</li>" for item in d["items"]) + f"</{kind}>")
        elif kind == "table":
            out.append(html_table(d["header"], d["rows"], d["align"], d["compact"]))
            out.append(f'<p class="cap">{inline_html(d["caption"])}</p>' if d["caption"] else '<p class="cap"></p>')
        elif kind == "tiles":
            out.append('<div class="tiles">' + "".join(
                f'<div class="tile"><div class="v">{inline_html(t["value"])}</div><div class="l">{inline_html(t["label"])}</div>'
                + (f'<div class="s">{inline_html(t["sub"])}</div>' if t.get("sub") else "") + "</div>" for t in d["items"]) + "</div>")
        elif kind == "callout":
            out.append(f'<div class="callout{" warn" if d["tone"] == "warn" else ""}"><b class="t">{inline_html(d["title"])}</b>{inline_html(d["text"])}</div>')
        elif kind == "figure":
            fig += 1
            if d["svg"]:
                body = d["svg"]
            else:
                light, dark = figures_dir / f"{d['png']}_light.png", figures_dir / f"{d['png']}_dark.png"
                body = f'<img class="only-light" alt="{html.escape(d["title"])}" src="{data_uri(light)}">' if light.exists() else ""
                body += f'<img class="only-dark" alt="{html.escape(d["title"])}" src="{data_uri(dark if dark.exists() else light)}">' if light.exists() else ""
            view = ""
            if d["table"]:
                view = '<details class="tv"><summary>Table view</summary>' + html_table(d["table"][0], d["table"][1], "l" + "r" * (len(d["table"][0]) - 1), True) + "</details>"
            out.append(f'<figure class="fig"><div class="fig-card"><p class="fig-title">{inline_html(d["title"])}</p>{body}</div>'
                       f'<figcaption><b>Figure {fig}.</b> {inline_html(d["caption"])}</figcaption>{view}</figure>')
        elif kind == "image":
            imgs = "".join(f'<img alt="{html.escape(d["alt"])}" src="{data_uri(reports_dir / f)}">' for f in d["files"] if (reports_dir / f).exists())
            out.append(f'<figure class="fig"><div class="imgs">{imgs}</div><figcaption>{inline_html(d["caption"])}</figcaption></figure>')
        elif kind == "code":
            out.append(f"<pre><code>{html.escape(d['text'])}</code></pre>")
        elif kind == "details":
            out.append(f'<details class="more"><summary>{inline_html(d["summary"])}</summary>' + html_table(d["header"], d["rows"], d["align"], True) + "</details>")
    out.append(f'<footer class="end">{footer}</footer>')
    out.append("</div>")
    return head, "\n".join(out)


def standalone(head: str, body: str) -> str:
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            f"{head}\n</head>\n<body style=\"margin:0\">\n{body}\n</body>\n</html>\n")
