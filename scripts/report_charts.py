"""Inline SVG charts for the HTML report.

Every colour and typeface comes from CSS variables of the page (``--ink``, ``--muted``, ``--grid``, ``--axis``,
``--surface``, ``--c-blue``, ``--c-orange``, ``--c-aqua``, ``--c-grey``, ``--q1`` to ``--q6``), so a chart follows the viewer's light or
dark theme without a second rendering. Marks carry a native ``<title>`` with the exact value, which the page turns into
a tooltip. The functions return strings; they read nothing and compute nothing beyond geometry.

All charts share one drawing width, so text has the same size in every figure.

Roles of the colours (fixed across the report): blue = one frame per step in rotation and the main observer,
orange = all five feeds and hindsight diagnostics (drawn hollow), aqua = learned selection, grey = context.
"""

from __future__ import annotations

import html
import math

WIDTH = 980              # drawing width shared by all charts (CSS pixels at the page's full column width)
MIN_WIDTH = 760          # below this the chart scrolls sideways inside its container
CHAR_PX = 6.3            # mean advance of the UI face at 12 px, for label wrapping and collision estimates


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def unsigned_zero(text: str) -> str:
    """A value that rounds to zero carries no sign: ``-0.00`` and ``+0.00`` become ``0.00``."""
    return text.lstrip("+-") if not any(ch in "123456789" for ch in text) else text


def number(value, unit: str = "pct", digits: int = 2, sign: bool = True) -> str:
    """Format a value: ``pct`` multiplies by 100 and appends a percent sign; ``raw`` prints as is."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    if unit == "pct":
        text = f"{100 * value:+.{digits}f}" if sign else f"{100 * value:.{digits}f}"
        return unsigned_zero(text).replace("-", "−") + " %"
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return unsigned_zero(text).replace("-", "−")


def interval(lo, hi, unit: str = "pct", digits: int = 2, sign: bool = True) -> str:
    def one(v):
        if v is None:
            return "n/a"
        scaled = 100 * v if unit == "pct" else v
        text = f"{scaled:+.{digits}f}" if sign else f"{scaled:.{digits}f}"
        return unsigned_zero(text).replace("-", "−")
    return f"[{one(lo)}, {one(hi)}]"


def nice_ticks(lo: float, hi: float, target: int = 6) -> list:
    span = max(hi - lo, 1e-12)
    raw = span / max(target, 1)
    power = 10 ** math.floor(math.log10(raw))
    step = min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * power - raw)) * power
    first = math.ceil(lo / step - 1e-9) * step
    ticks, value = [], first
    while value <= hi + 1e-9 * span:
        ticks.append(0.0 if abs(value) < step * 1e-9 else value)
        value += step
    return ticks


def tick_labels(ticks: list, unit: str, sign: bool) -> list:
    """Tick texts with as few decimals as the step needs; the unit appears on the last tick only."""
    scale = 100 if unit == "pct" else 1
    step = abs(scale * (ticks[1] - ticks[0])) if len(ticks) > 1 else 1.0
    digits = 0 if step >= 1 - 1e-9 else (1 if step >= 0.1 - 1e-9 else 2)
    out = []
    for i, t in enumerate(ticks):
        value = scale * t
        text = "0" if abs(value) < 1e-12 else (f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}")
        out.append(text.replace("-", "−") + (" %" if unit == "pct" and i == len(ticks) - 1 else ""))
    return out


def wrap(label: str, max_chars: int) -> list:
    """At most two lines; the split falls at the space nearest the middle that keeps both lines inside ``max_chars``."""
    if len(label) <= max_chars:
        return [label]
    words, best = label.split(" "), None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if len(a) <= max_chars and (best is None or abs(len(a) - len(b)) < abs(len(best[0]) - len(best[1]))):
            best = (a, b)
    if best is None:
        return [label[:max_chars - 1] + "…"]
    return [best[0], best[1] if len(best[1]) <= max_chars else best[1][:max_chars - 1] + "…"]


class Canvas:
    def __init__(self, height: float, label: str, width: float = WIDTH):
        self.width, self.height, self.label = width, height, label
        self.parts: list = []

    def add(self, markup: str) -> None:
        self.parts.append(markup)

    def text(self, x, y, content, cls: str = "", anchor: str = "start", raw: bool = False) -> None:
        body = content if raw else esc(content)
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"' + (f' class="{cls}"' if cls else "") + f">{body}</text>")

    def line(self, x1, y1, x2, y2, cls: str) -> None:
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>')

    def mask(self, x, y, width, height) -> None:
        """A patch of the surface colour behind a label that crosses grid lines."""
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" class="mask"/>')

    def dot(self, x, y, role: str, title: str, radius: float = 5, hollow: bool = False, cls: str = "dot") -> None:
        kind = f"{cls} h-{role}" if hollow else f"{cls} s-{role}"
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" class="{kind}"><title>{esc(title)}</title></circle>')

    def render(self) -> str:
        return (f'<div class="chart-scroll"><svg class="chart" viewBox="0 0 {self.width:.0f} {self.height:.0f}" role="img" aria-label="{esc(self.label)}" '
                f'style="min-width:{MIN_WIDTH}px">' + "".join(self.parts) + "</svg></div>")


VERDICT_MARK = {"CONFIRMED": ("v-ok", "✓", "confirmed"), "REFUTED": ("v-bad", "✕", "refuted"), "INCONCLUSIVE": ("v-mid", "○", "inconclusive"),
                "PENDING": ("v-none", "…", "pending"), "NO DATA": ("v-none", "–", "no data")}


def forest(rows: list, *, x_label: str, aria: str, unit: str = "pct", digits: int = 2, bounds: tuple = (), zero: bool = True, label_w: int = 322,
           note_w: int = 262, row_h: int = 38, sign: bool = True) -> str:
    """Rows of estimates with intervals on one axis.

    ``rows``: dicts with ``label``, ``point``, ``lo``, ``hi`` and optionally ``per_map`` ({map: value}, drawn as small
    grey dots), ``role`` (colour), ``hollow``, ``verdict``, ``agree`` (text such as "7/7 maps"), ``tag`` (short id shown
    before the label) and ``group`` (a header is drawn when it changes). ``bounds``: ((value, label), ...) dashed lines.
    """
    plot_w = WIDTH - label_w - note_w
    values = [v for r in rows for v in (r.get("point"), r.get("lo"), r.get("hi"), *(r.get("per_map") or {}).values()) if v is not None and math.isfinite(v)]
    values += [b[0] for b in bounds] + ([0.0] if zero else [])
    lo, hi = min(values), max(values)
    pad = 0.06 * max(hi - lo, 1e-9)
    lo, hi = lo - pad, hi + pad
    ticks = nice_ticks(lo, hi, 7)
    headers = sum(1 for i, r in enumerate(rows) if r.get("group") and (i == 0 or rows[i - 1].get("group") != r.get("group")))
    top, bottom = 30, 46
    height = top + len(rows) * row_h + headers * 26 + bottom
    c = Canvas(height, aria)
    x = lambda v: label_w + (v - lo) / (hi - lo) * plot_w            # noqa: E731
    y0, y1 = top, height - bottom
    for t, shown in zip(ticks, tick_labels(ticks, unit, sign)):
        c.line(x(t), y0, x(t), y1, "grid")
        c.text(x(t), y1 + 16, shown, "tick", "middle")
    if zero and lo < 0 < hi:
        c.line(x(0), y0, x(0), y1, "axis")
    for value, label in bounds:
        c.line(x(value), y0 - 6, x(value), y1, "ref")
        c.text(x(value), y0 - 10, label, "tick", "middle")
    c.text(label_w + plot_w / 2, height - 8, x_label, "tick", "middle")
    tag_w = 46 if any(row.get("tag") for row in rows) else 0
    y = top
    for i, r in enumerate(rows):
        if r.get("group") and (i == 0 or rows[i - 1].get("group") != r.get("group")):
            title = r["group"].upper()
            c.mask(0, y + 5, min(len(title) * 7.3 + 10, WIDTH), 17)
            c.text(0, y + 18, title, "group")
            y += 26
        mid = y + row_h / 2
        if r.get("tag"):
            c.text(0, mid + 4, r["tag"], "tag")
        lines = wrap(r["label"], int((label_w - tag_w - 14) / CHAR_PX))
        for j, part in enumerate(lines):
            c.text(tag_w, mid + 4 + (j - (len(lines) - 1) / 2) * 14, part)
        for name, value in (r.get("per_map") or {}).items():
            if value is not None and math.isfinite(value):
                c.dot(x(value), mid, "grey", f"{name}: {number(value, unit, digits, sign)}", 3, cls="mapdot")
        role = r.get("role", "blue")
        note_x = label_w + plot_w + 16
        if r.get("point") is not None:
            if r.get("lo") is not None and r.get("hi") is not None:
                c.line(x(max(r["lo"], lo)), mid, x(min(r["hi"], hi)), mid, f"ci s-{role}")
            title = f"{r['label']}: {number(r['point'], unit, digits, sign)} {interval(r.get('lo'), r.get('hi'), unit, digits, sign)}"
            c.dot(x(r["point"]), mid, role, title, 5, hollow=bool(r.get("hollow")))
            second = []
            if r.get("verdict") in VERDICT_MARK:
                cls, glyph, word = VERDICT_MARK[r["verdict"]]
                second.append(f'<tspan class="{cls}">{glyph}</tspan> {word}')
            if r.get("agree"):
                second.append(esc(r["agree"]))
            c.text(note_x, mid - 2 if second else mid + 4, f"{number(r['point'], unit, digits, sign)}  {interval(r.get('lo'), r.get('hi'), unit, digits, sign)}", "num")
            if second:
                c.text(note_x, mid + 13, " · ".join(second), "tick", raw=True)
        else:
            c.text(note_x, mid + 4, "no data", "tick")
        y += row_h
    return c.render()


def frontier(points: list, refs: list, *, aria: str, x_label: str = "Frames purchased per second (log scale)", y_label: str = "Brier score, current occupancy",
             matched: tuple = (), digits: int = 4, extra: tuple = (), series: tuple = (), main_name: str = "") -> str:
    """Score against acquisition rate.

    ``points``: [(frames per second, score, title)] of the rate family, drawn as one line. ``refs``: dicts with
    ``label``, ``score``, optional ``cost`` (a marker at that rate), ``role``. ``matched``: [(rate, score, label)] ticks
    dropped from the curve to the axis. ``extra``: [(rate, score, label, role, hollow)] single markers with a label.
    ``series``: further lines, dicts with ``name``, ``role`` and ``points`` like the first argument; with them a legend
    row is drawn and ``main_name`` names the first line.
    """
    left, right, top, bottom, plot_h = 64, 300, 34 + (26 if series else 0), 52, 300
    plot_w = WIDTH - left - right
    height = top + plot_h + bottom
    c = Canvas(height, aria)
    xs = [p[0] for p in points] + [r["cost"] for r in refs if r.get("cost")] + [e[0] for e in extra] + [p[0] for g in series for p in g["points"]]
    x_lo, x_hi = math.log2(min(xs) * 0.8), math.log2(max(xs) * 1.25)
    scores = [p[1] for p in points] + [r["score"] for r in refs] + [e[1] for e in extra] + [p[1] for g in series for p in g["points"]]
    pad = 0.08 * (max(scores) - min(scores))
    y_lo, y_hi = min(scores) - pad, max(scores) + pad
    x = lambda v: left + (math.log2(v) - x_lo) / (x_hi - x_lo) * plot_w                 # noqa: E731
    y = lambda v: top + (y_hi - v) / (y_hi - y_lo) * plot_h                              # noqa: E731
    for t in nice_ticks(y_lo, y_hi, 6):
        c.line(left, y(t), left + plot_w, y(t), "grid")
        c.text(left - 8, y(t) + 4, f"{t:.{digits}f}", "tick", "end")
    for t in (0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 20):
        if x_lo <= math.log2(t) <= x_hi:
            c.line(x(t), top + plot_h, x(t), top + plot_h + 5, "axis")
            c.text(x(t), top + plot_h + 19, f"{t:g}", "tick", "middle")
    c.line(left, top + plot_h, left + plot_w, top + plot_h, "axis")
    c.text(left + plot_w / 2, height - 8, x_label, "tick", "middle")
    c.text(0, 14, y_label + " (lower is better)", "tick")
    placed = []
    for r in sorted(refs, key=lambda r: r["score"], reverse=True):
        target = y(r["score"]) + 4
        if placed and target - placed[-1] < 15:
            target = placed[-1] + 15
        placed.append(target)
        role = r.get("role", "grey")
        c.line(left, y(r["score"]), left + plot_w, y(r["score"]), f"ref r-{role}")
        if r.get("cost"):
            c.dot(x(r["cost"]), y(r["score"]), role, f"{r['label']}: {r['score']:.5f} at {r['cost']:g} frames/s", 5, hollow=True)
        c.line(left + plot_w, y(r["score"]), left + plot_w + 8, target - 4, f"lead r-{role}")
        c.text(left + plot_w + 12, target, r["label"], "small")
    for i, (rate, value, label) in enumerate(matched):
        c.line(x(rate), y(value), x(rate), top + plot_h, "drop")
        c.dot(x(rate), y(value), "blue", label, 3.5)
        if len(matched) > 1 and i == 0:                 # with several matches the first label sits left of its line, so the next line does not cross it
            c.text(x(rate) - 7, top + plot_h - 8, label, "small", "end")
        else:
            c.text(x(rate) + 7, top + plot_h - 8 - 14 * max(0, i - 1), label, "small")
    for g in series:
        path = " ".join(f"{'M' if i == 0 else 'L'}{x(p[0]):.1f},{y(p[1]):.1f}" for i, p in enumerate(g["points"]))
        c.add(f'<path d="{path}" class="series l-{g["role"]}"/>')
        for rate, value, title in g["points"]:
            c.dot(x(rate), y(value), g["role"], f"{g['name']}, {title}: {value:.5f}", 4.5, hollow=bool(g.get("hollow")))
    if series:
        lx = 0.0
        for name, role, hollow in [(main_name, "blue", False)] + [(g["name"], g["role"], bool(g.get("hollow"))) for g in series]:
            c.dot(lx + 6, 34, role, name, 5, hollow=hollow)
            c.text(lx + 17, 38, name, "small")
            lx += 40 + CHAR_PX * len(name)
    path = " ".join(f"{'M' if i == 0 else 'L'}{x(p[0]):.1f},{y(p[1]):.1f}" for i, p in enumerate(points))
    c.add(f'<path d="{path}" class="series l-blue"/>')
    for rate, value, title in points:
        c.dot(x(rate), y(value), "blue", f"{title}: {value:.5f}", 4.5)
    for rate, value, label, role, hollow in extra:
        c.dot(x(rate), y(value), role, f"{label}: {value:.5f} at {rate:.2f} frames/s", 5, hollow=hollow)
        c.text(x(rate) + 9, y(value) + 4, label, "small")
    return c.render()


def bar_panels(panels: list, *, aria: str, unit: str = "pct", digits: int = 0, gap: int = 30, row_h: int = 26, shared_scale: bool = True) -> str:
    """Small multiples of horizontal bars from a zero baseline.

    ``panels``: dicts with ``title``, optional ``subtitle``, ``role`` and ``bars`` = [(label, value, lo, hi)].
    The label column is as wide as the longest label; the value is written at the end of the bar on the side that is free.
    """
    def extent(panel):
        vals = [v for bar in panel["bars"] for v in bar[1:] if v is not None] + [0.0]
        return min(vals), max(vals)

    spans = [extent(p) for p in panels]
    if shared_scale:
        spans = [(min(s[0] for s in spans), max(s[1] for s in spans))] * len(panels)
    rows = max(len(p["bars"]) for p in panels)
    top, bottom, value_w = 50, 30, 62
    panel_w = (WIDTH - (len(panels) - 1) * gap) / len(panels)
    label_w = min(max(len(bar[0]) for p in panels for bar in p["bars"]) * CHAR_PX + 14, panel_w * 0.55)
    plot_w = panel_w - label_w - value_w
    height = top + rows * row_h + bottom
    c = Canvas(height, aria)
    for index, (panel, (lo, hi)) in enumerate(zip(panels, spans)):
        pad = 0.05 * max(hi - lo, 1e-9)
        lo, hi = lo - (pad if lo < 0 else 0), hi + pad
        ox = index * (panel_w + gap)
        x = lambda v, lo=lo, hi=hi, ox=ox: ox + label_w + (v - lo) / (hi - lo) * plot_w                 # noqa: E731
        c.text(ox, 16, panel["title"], "panel")
        if panel.get("subtitle"):
            c.text(ox, 33, panel["subtitle"], "tick")
        ticks = nice_ticks(lo, hi, max(3, int(plot_w / 62)))
        for t, shown in zip(ticks, tick_labels(ticks, unit, True)):
            c.line(x(t), top - 4, x(t), top + rows * row_h, "grid")
            c.text(x(t), top + rows * row_h + 15, shown, "tick", "middle")
        role = panel.get("role", "blue")
        for j, (label, value, b_lo, b_hi) in enumerate(panel["bars"]):
            mid = top + j * row_h + row_h / 2
            c.text(ox + label_w - 10, mid + 4, label, "", "end")
            if value is None:
                continue
            a, b = sorted((x(0.0), x(value)))
            title = f"{panel['title']}, {label}: {number(value, unit, max(digits, 1))}" + (f" {interval(b_lo, b_hi, unit, max(digits, 1))}" if b_lo is not None else "")
            c.add(f'<rect x="{a:.1f}" y="{mid - 8:.1f}" width="{max(b - a, 1.5):.1f}" height="16" rx="3" class="bar s-{role}"><title>{esc(title)}</title></rect>')
            if b_lo is not None and b_hi is not None:
                c.line(x(b_lo), mid, x(b_hi), mid, "whisker")
            # the value goes right of everything drawn in this row (bar, whisker, zero line)
            edge = max(b, x(b_hi) if b_hi is not None else b, x(0.0))
            c.text(edge + 6, mid + 4, number(value, unit, digits), "num")
        c.line(x(0.0), top - 4, x(0.0), top + rows * row_h, "axis")
    return c.render()


def strata_dots(strata: list, series: list, *, aria: str, y_label: str, digits: int = 2) -> str:
    """One column per stratum, one dot per series. ``series``: dicts with ``name``, ``role``, ``hollow``, ``values`` (aligned with ``strata``)."""
    left, right, top, bottom, plot_h = 56, 236, 66, 62, 250
    plot_w = WIDTH - left - right
    col_w = plot_w / len(strata)
    height = top + plot_h + bottom
    c = Canvas(height, aria)
    values = [v for s in series for v in s["values"] if v is not None]
    lo, hi = 0.0, max(values) * 1.06
    y = lambda v: top + (hi - v) / (hi - lo) * plot_h                 # noqa: E731
    for t in nice_ticks(lo, hi, 5):
        c.line(left, y(t), left + plot_w, y(t), "grid")
        c.text(left - 8, y(t) + 4, f"{t:.{1 if hi > 0.5 else digits}f}", "tick", "end")
    c.line(left, y(0), left + plot_w, y(0), "axis")
    c.text(0, top - 14, y_label + " (lower is better)", "tick")
    for i, name in enumerate(strata):
        cx = left + col_w * (i + 0.5)
        for j, part in enumerate(wrap(name, int(col_w / CHAR_PX) - 2)):
            c.text(cx, top + plot_h + 18 + 14 * j, part, "tick", "middle")
        present = [s["values"][i] for s in series if s["values"][i] is not None]
        if len(present) > 1:
            c.line(cx, y(max(present)), cx, y(min(present)), "range")
    placed = []
    for s in sorted(series, key=lambda s: -(s["values"][-1] or 0)):
        for i, value in enumerate(s["values"]):
            if value is not None:
                c.dot(left + col_w * (i + 0.5), y(value), s["role"], f"{s['name']}, {strata[i]}: {value:.3f}", 5.5, hollow=bool(s.get("hollow")))
        last = s["values"][-1]
        if last is not None:
            target = y(last) + 4
            if placed and target - placed[-1] < 15:
                target = placed[-1] + 15
            placed.append(target)
            c.line(left + col_w * (len(strata) - 0.5) + 9, y(last), left + plot_w + 2, target - 4, "lead")
            c.text(left + plot_w + 6, target, s["name"], "small")
    lx = 0.0
    for s in series:                                                  # legend row
        c.dot(lx + 6, 14, s["role"], s["name"], 5.5, hollow=bool(s.get("hollow")))
        c.text(lx + 17, 18, s["name"], "small")
        lx += 40 + CHAR_PX * len(s["name"])
    return c.render()


def curves(categories: list, series: list, *, aria: str, y_label: str, x_label: str = "", note: str = "", digits: int = 2, refs: tuple = (), plot_h: int = 280,
           end_labels: bool = True) -> str:
    """Lines over ordered categories.

    ``series``: dicts with ``name``, ``role``, ``values`` (aligned with ``categories``, None for a gap) and optionally
    ``lo``/``hi`` (interval ends), ``hollow``, ``dashed`` and ``faint`` ([[values], ...]: thin unlabelled lines behind,
    for example one per map) and ``label_at`` = (category index, "above" | "below"): the name is written next to the line there.
    ``refs``: ((value, label), ...) horizontal dashed lines. ``note`` follows the axis title. ``end_labels``: names at the right end of each line.
    """
    left, right, top, bottom = 56, (250 if end_labels else 24), 66, 62 + (16 if x_label else 0)
    plot_w = WIDTH - left - right
    col_w = plot_w / len(categories)
    height = top + plot_h + bottom
    c = Canvas(height, aria)
    values = [v for s in series for key in ("values", "lo", "hi") for v in (s.get(key) or []) if v is not None]
    values += [v for s in series for line in (s.get("faint") or []) for v in line if v is not None] + [r[0] for r in refs]
    lo, hi = min(0.0, min(values)), max(values) * 1.06
    y = lambda v: top + (hi - v) / (hi - lo) * plot_h                 # noqa: E731
    cx = lambda i: left + col_w * (i + 0.5)                           # noqa: E731
    for t in nice_ticks(lo, hi, 6):
        c.line(left, y(t), left + plot_w, y(t), "grid")
        c.text(left - 8, y(t) + 4, f"{t:.{digits}f}", "tick", "end")
    c.line(left, y(0), left + plot_w, y(0), "axis")
    c.text(0, top - 14, y_label + (f" ({note})" if note else ""), "tick")
    for i, name in enumerate(categories):
        for j, part in enumerate(wrap(name, max(int(col_w / CHAR_PX) - 1, 6))):
            c.text(cx(i), top + plot_h + 18 + 14 * j, part, "tick", "middle")
    if x_label:
        c.text(left + plot_w / 2, height - 8, x_label, "tick", "middle")
    for value, label in refs:
        c.line(left, y(value), left + plot_w, y(value), "ref")
        c.text(left + 6, y(value) - 5, label, "tick")

    def path(vals: list) -> str:
        out, pen = [], False
        for i, v in enumerate(vals):
            if v is None:
                pen = False
                continue
            out.append(f"{'L' if pen else 'M'}{cx(i):.1f},{y(v):.1f}")
            pen = True
        return " ".join(out)

    for s in series:
        for line in s.get("faint") or []:
            c.add(f'<path d="{path(line)}" class="series faint l-{s["role"]}"/>')
    for s in series:
        c.add(f'<path d="{path(s["values"])}" class="series l-{s["role"]}{" dash" if s.get("dashed") else ""}"/>')
        for i, v in enumerate(s["values"]):
            if v is None:
                continue
            a, b = (s.get("lo") or [None] * len(categories))[i], (s.get("hi") or [None] * len(categories))[i]
            if a is not None and b is not None:
                c.line(cx(i), y(a), cx(i), y(b), f"ci s-{s['role']}")
            title = f"{s['name']}, {categories[i]}: {v:.3f}" + (f" [{a:.3f}, {b:.3f}]" if a is not None and b is not None else "")
            c.dot(cx(i), y(v), s["role"], title, 4.5, hollow=bool(s.get("hollow")))
    labels = []
    for s in series:
        if s.get("label_at"):
            index, side = s["label_at"]
            labels.append((cx(index) + 9, y(s["values"][index]) + (-10 if side == "above" else 19), s["name"]))

    def crowded(tx: float, ty: float, name: str) -> bool:
        """Would a name written at (tx, ty) sit on a marker or a line of any series?"""
        x0, x1, y0, y1 = tx - 4, tx + CHAR_PX * len(name) + 6, ty - 13, ty + 5
        for s in series:
            vals = s["values"]
            for i, v in enumerate(vals):
                if v is None:
                    continue
                if x0 <= cx(i) <= x1 and y(v) + 5 >= y0 and y(v) - 5 <= y1:
                    return True
                nxt = vals[i + 1] if i + 1 < len(vals) else None
                for step in range(1, 16) if nxt is not None else ():
                    px, py = cx(i) + col_w * step / 16, y(v) + (y(nxt) - y(v)) * step / 16
                    if x0 <= px <= x1 and y0 <= py <= y1:
                        return True
        return False

    if not any(crowded(*label) for label in labels):          # names on the lines only where they fit; the legend row always names every series
        for tx, ty, name in labels:
            c.mask(tx - 3, ty - 11, CHAR_PX * len(name) + 8, 15)
            c.text(tx, ty, name, "small")
    placed = []
    for s in sorted(series, key=lambda s: -(next((v for v in reversed(s["values"]) if v is not None), 0.0))) if end_labels else ():
        last_i = max((i for i, v in enumerate(s["values"]) if v is not None), default=None)
        if last_i is None:
            continue
        target = y(s["values"][last_i]) + 4
        if placed and target - placed[-1] < 15:
            target = placed[-1] + 15
        placed.append(target)
        c.line(cx(last_i) + 8, y(s["values"][last_i]), left + plot_w + 4, target - 4, "lead")
        c.text(left + plot_w + 8, target, s["name"], "small")
    lx = 0.0
    for s in series:                                                  # legend row
        if s.get("dashed"):
            c.line(lx, 14, lx + 24, 14, f"series l-{s['role']} dash")
        c.dot(lx + 12 if s.get("dashed") else lx + 6, 14, s["role"], s["name"], 5, hollow=bool(s.get("hollow")))
        offset = 30 if s.get("dashed") else 17
        c.text(lx + offset, 18, s["name"], "small")
        lx += offset + 23 + CHAR_PX * len(s["name"])
    return c.render()


def cell_outline(cells) -> str:
    """Outline of a set of unit grid cells as SVG path data in cell units: one closed loop per boundary, straight runs merged.

    Every boundary edge is walked once with the cells on its right, so holes come out as loops of their own and an even-odd fill shows them.
    """
    cells = {(int(i), int(j)) for i, j in cells}
    following: dict = {}
    for i, j in cells:
        for missing, start, end in (((i, j - 1), (i, j), (i + 1, j)), ((i + 1, j), (i + 1, j), (i + 1, j + 1)),
                                    ((i, j + 1), (i + 1, j + 1), (i, j + 1)), ((i - 1, j), (i, j + 1), (i, j))):
            if missing not in cells:
                following.setdefault(start, []).append(end)
    parts = []
    while following:
        start = min(following)
        here, steps = start, []
        while True:
            ends = following[here]
            there = ends.pop()
            if not ends:
                del following[here]
            dx, dy = there[0] - here[0], there[1] - here[1]
            if steps and (steps[-1][0] == 0) == (dx == 0) and (steps[-1][0] > 0) == (dx > 0) and (steps[-1][1] > 0) == (dy > 0):
                steps[-1] = (steps[-1][0] + dx, steps[-1][1] + dy)
            else:
                steps.append((dx, dy))
            here = there
            if here == start:
                break
        parts.append(f"M{start[0]},{start[1]}" + "".join(f"h{dx}" if dy == 0 else f"v{dy}" for dx, dy in steps[:-1]) + "z")
    return "".join(parts)


def region_map(regions: list, columns: int, rows: int, panels: list, *, aria: str, legend: str, edges: tuple, labels: tuple = (), max_labels: int = 11,
               gap: int = 40, hollow_label: str = "") -> str:
    """Small multiples of one map seen from above, each region filled by the bin its value falls in (one hue, classes ``q1`` to ``q6``).

    ``regions``: dicts with ``cells`` = [[column, row], ...] on a square grid, rows counted upwards. ``panels``: dicts with ``title``, ``subtitle``, ``values`` and
    ``tips`` (hover texts), the last two aligned with ``regions``, and optionally ``hollow``: one flag per region that takes it off the scale; such a region is
    drawn as an outline without fill (class ``q0``), which ``hollow_label`` explains in the legend. ``edges``: the ascending bin edges as fractions, one more
    than there are bins. ``labels``: (text, column, row) in order of priority; a name is written only where it does not touch one that is already there.
    """
    bins = len(edges) - 1
    panel_w = (WIDTH - (len(panels) - 1) * gap) / len(panels)
    cell = panel_w / columns
    top = 104
    c = Canvas(top + rows * cell + 8, aria)
    c.text(0, 12, legend, "tick")
    swatch = 46
    for b in range(bins):
        c.add(f'<rect x="{b * swatch:.1f}" y="20" width="{swatch - 2}" height="10" rx="2" class="q{b + 1}"/>')
    for b, edge in enumerate(edges):
        c.text(max(b * swatch - 1, 0), 44, f"{100 * edge:.0f}" + (" %" if b == bins else ""), "tick", "middle" if b else "start")
    if hollow_label:
        c.add(f'<rect x="{bins * swatch + 34.5:.1f}" y="20.5" width="{swatch - 3}" height="9" rx="2" class="q0" stroke-width="1"/>')
        c.text((bins + 1) * swatch + 40, 29, hollow_label, "tick")
    outlines = [cell_outline([(i, rows - 1 - j) for i, j in region["cells"]]) for region in regions]
    for index, panel in enumerate(panels):
        ox = index * (panel_w + gap)
        c.text(ox, 72, panel["title"], "panel")
        c.text(ox, 89, panel["subtitle"], "tick")
        c.add(f'<g class="rmap" transform="translate({ox:.1f} {top}) scale({cell:.4f})" fill-rule="evenodd" stroke-width="{1.3 / cell:.3f}">')
        shapes = zip(panel.get("hollow") or [False] * len(outlines), outlines, panel["values"], panel["tips"])
        for hollow, path, value, tip in sorted(shapes, key=lambda shape: shape[0]):               # outlines last, so that no neighbour paints over them
            if path:
                c.add(f'<path d="{path}" class="q{0 if hollow else 1 + sum(value >= e for e in edges[1:-1])}"><title>{esc(tip)}</title></path>')
        c.add("</g>")
        placed = []
        for text, column, row in labels:
            half = 3.3 * len(text) + 4
            x = min(max(ox + (column + 0.5) * cell, ox + half), ox + panel_w - half)
            y = top + (rows - 1 - row + 0.5) * cell + 4
            box = (x - half, y - 12, x + half, y + 5)
            if len(placed) < max_labels and not any(box[0] < q[2] and q[0] < box[2] and box[1] < q[3] and q[1] < box[3] for q in placed):
                placed.append(box)
                c.text(x, y, text, "halo", "middle")
    return c.render()


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def calibration(panels: list, *, aria: str) -> str:
    """Reliability diagrams on log-odds axes (rare events: most forecasts sit near zero).

    ``panels``: dicts with ``title`` and ``series`` = dicts with ``name``, ``role``, ``hollow`` and
    ``points`` = [(mean forecast, observed frequency, cells)]. A forecast is calibrated where its points lie on the diagonal.
    """
    gap, top, bottom, left_pad = 70, 62, 50, 58
    panel_w = (WIDTH - (len(panels) - 1) * gap) / len(panels)
    side = min(panel_w - left_pad - 10, 330)
    height = top + side + bottom
    c = Canvas(height, aria)
    marks = (0.001, 0.01, 0.1, 0.5, 0.9, 0.99)
    probs = [p for panel in panels for s in panel["series"] for pt in s["points"] for p in pt[:2]]
    lo, hi = logit(max(min(probs), 1e-4)) - 0.4, logit(min(max(probs), 1 - 1e-4)) + 0.4
    for index, panel in enumerate(panels):
        ox = index * (panel_w + gap) + left_pad
        x = lambda p, ox=ox: ox + (logit(p) - lo) / (hi - lo) * side                    # noqa: E731
        yy = lambda p: top + side - (logit(p) - lo) / (hi - lo) * side                 # noqa: E731
        c.text(ox - left_pad, 34, panel["title"], "panel")
        for m in marks:
            if lo <= logit(m) <= hi:
                label = f"{100 * m:g} %"
                c.line(x(m), top, x(m), top + side, "grid")
                c.line(ox, yy(m), ox + side, yy(m), "grid")
                c.text(x(m), top + side + 16, label, "tick", "middle")
                c.text(ox - 8, yy(m) + 4, label, "tick", "end")
        c.line(ox, top + side, ox + side, top + side, "axis")
        c.line(ox, top, ox, top + side, "axis")
        c.line(ox, top + side, ox + side, top, "ref")
        c.text(ox + side / 2, height - 8, "Forecast probability (log-odds scale)", "tick", "middle")
        c.text(ox - left_pad, top - 10, "Observed frequency", "tick")
        for s in panel["series"]:
            pts = sorted(s["points"])
            d = " ".join(f"{'M' if i == 0 else 'L'}{x(p[0]):.1f},{yy(p[1]):.1f}" for i, p in enumerate(pts))
            c.add(f'<path d="{d}" class="series thin l-{s["role"]}"/>')
            for forecast, observed, cells in pts:
                c.dot(x(forecast), yy(observed), s["role"], f"{panel['title']}, {s['name']}: forecast {100 * forecast:.2f} %, observed {100 * observed:.2f} % ({cells:,} cells)", 4,
                      hollow=bool(s.get("hollow")))
    lx = 0.0
    for s in panels[0]["series"]:
        c.dot(lx + 6, 10, s["role"], s["name"], 5, hollow=bool(s.get("hollow")))
        c.text(lx + 17, 14, s["name"], "small")
        lx += 40 + CHAR_PX * len(s["name"])
    c.line(lx, 10, lx + 22, 10, "ref")
    c.text(lx + 28, 14, "perfect calibration", "small")
    return c.render()


def scatter(points: list, *, aria: str, x_label: str, y_label: str, x_unit: str = "pct", y_unit: str = "pct", x_digits: int = 0, y_digits: int = 1,
            zero_line: bool = True, plot_h: int = 340) -> str:
    """Labelled points with optional intervals on both axes.

    ``points``: dicts with ``label``, ``x``, ``y``, ``role`` and optionally ``hollow``, ``x_lo``/``x_hi``, ``y_lo``/``y_hi``.
    A label goes on the first free side of its point (right, left, above, below, then the diagonals); a point whose
    label finds no room keeps its tooltip only.
    """
    left, right, top, bottom = 64, 30, 30, 50
    plot_w = WIDTH - left - right
    height = top + plot_h + bottom
    c = Canvas(height, aria)
    xs = [v for p in points for v in (p["x"], p.get("x_lo"), p.get("x_hi")) if v is not None]
    ys = [v for p in points for v in (p["y"], p.get("y_lo"), p.get("y_hi")) if v is not None] + ([0.0] if zero_line else [])
    x_pad, y_pad = 0.08 * (max(xs) - min(xs) or 1.0), 0.10 * (max(ys) - min(ys) or 1.0)
    x_lo, x_hi, y_lo, y_hi = min(xs) - x_pad, max(xs) + x_pad, min(ys) - y_pad, max(ys) + y_pad
    x = lambda v: left + (v - x_lo) / (x_hi - x_lo) * plot_w                 # noqa: E731
    y = lambda v: top + (y_hi - v) / (y_hi - y_lo) * plot_h                 # noqa: E731
    xt, yt = nice_ticks(x_lo, x_hi, 8), nice_ticks(y_lo, y_hi, 6)
    for t, shown in zip(xt, tick_labels(xt, x_unit, False)):
        c.line(x(t), top, x(t), top + plot_h, "grid")
        c.text(x(t), top + plot_h + 16, shown, "tick", "middle")
    for t, shown in zip(yt, tick_labels(yt, y_unit, True)):
        c.line(left, y(t), left + plot_w, y(t), "grid")
        c.text(left - 8, y(t) + 4, shown, "tick", "end")
    if zero_line and y_lo < 0 < y_hi:
        c.line(left, y(0), left + plot_w, y(0), "axis")
    c.text(left + plot_w / 2, height - 8, x_label, "tick", "middle")
    c.text(0, 14, y_label, "tick")
    boxes = [(x(p["x"]) - 7, y(p["y"]) - 7, x(p["x"]) + 7, y(p["y"]) + 7) for p in points]

    def free(box) -> bool:
        if box[0] < left or box[2] > left + plot_w or box[1] < top or box[3] > top + plot_h:
            return False
        return all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in boxes)

    for p in points:
        px, py, role = x(p["x"]), y(p["y"]), p.get("role", "blue")
        if p.get("x_lo") is not None and p.get("x_hi") is not None:
            c.line(x(p["x_lo"]), py, x(p["x_hi"]), py, f"ci thin s-{role}")
        if p.get("y_lo") is not None and p.get("y_hi") is not None:
            c.line(px, y(p["y_lo"]), px, y(p["y_hi"]), f"ci thin s-{role}")
    for p in sorted(points, key=lambda p: len(p["label"])):
        px, py, role = x(p["x"]), y(p["y"]), p.get("role", "blue")
        w = CHAR_PX * len(p["label"]) + 4
        options = (("start", px + 10, py + 4, (px + 8, py - 8, px + 10 + w, py + 8)), ("end", px - 10, py + 4, (px - 10 - w, py - 8, px - 8, py + 8)),
                   ("middle", px, py - 12, (px - w / 2, py - 24, px + w / 2, py - 9)), ("middle", px, py + 21, (px - w / 2, py + 9, px + w / 2, py + 24)),
                   ("start", px + 10, py - 9, (px + 8, py - 21, px + 10 + w, py - 5)), ("start", px + 10, py + 17, (px + 8, py + 5, px + 10 + w, py + 21)),
                   ("end", px - 10, py - 9, (px - 10 - w, py - 21, px - 8, py - 5)), ("end", px - 10, py + 17, (px - 10 - w, py + 5, px - 8, py + 21)))
        for anchor, tx, ty, box in options:
            if free(box):
                boxes.append(box)
                c.text(tx, ty, p["label"], "small", anchor)
                break
        title = f"{p['label']}: {number(p['x'], x_unit, max(x_digits, 1), False)}, {number(p['y'], y_unit, max(y_digits, 2))}"
        c.dot(px, py, role, title, 5.5, hollow=bool(p.get("hollow")))
    return c.render()
