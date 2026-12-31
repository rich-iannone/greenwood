#!/usr/bin/env python
"""Regenerate the inline SVG figures in the user-guide pages.

The explanatory figures in `user_guide/` are inline SVG, drawn here from a few lines of geometry so
their coordinates stay consistent. Each page with figures holds one support block (the CSS custom
properties that switch the figures between Quarto's light and dark themes, and a small script that
plays their animations and links their parts on hover) and one `::: {#fig-...}` block per figure.
This script rewrites those blocks in place.

Run from the repo root after changing a figure here:

    .venv/bin/python python/scripts/generate_guide_figures.py            # update the pages
    .venv/bin/python python/scripts/generate_guide_figures.py --check    # fail if stale
    .venv/bin/python python/scripts/generate_guide_figures.py --preview out.html

A few figures are drawn from fits to the bundled data (the survival tree and the cumulative
incidence curves), so the script imports Greenwood.

Design rules (see the dataviz guidance used to build them):

- Colors come from CSS custom properties on `.gw-fig`, defined for the light theme and for
  `body.quarto-dark`. The palette (blue, orange, aqua) was validated for color-vision deficiency
  and contrast against both page surfaces. Aqua is below 3:1 on the light surface, so every aqua
  mark carries a text label.
- Text uses the page ink (`currentColor`) or a muted ink, never a series color.
- Marks differ by shape as well as color: a filled dot is an event, an open circle is censored,
  a diamond is a competing event, a shaded band is where the event could be, and a dashed line is
  time not observed.
- Motion is an entrance only. Elements marked `gw-draw`, `gw-rise`, or `gw-fade` animate once
  when the figure first scrolls into view, and every animation ends on the still picture. Without
  the script, with reduced motion, or in print, the still picture is all there is.
- Hover links are optional extras. An element with `data-hk="key"` highlights every element whose
  `data-k` lists `key` and dims the rest, so no figure depends on hovering to be read.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import sys
from collections.abc import Callable, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[1]
GUIDE = ROOT / "user_guide"
FENCE = "```"

# Palette validated with the dataviz skill's validator (light and dark, all pairs).
STYLE = """<style>
.gw-fig { --gw-event: #2a78d6; --gw-window: #eb6834; --gw-entry: #1baf7a;
  --gw-surface: #fcfeff; --gw-muted: rgba(0, 0, 0, 0.62); --gw-faint: rgba(0, 0, 0, 0.16);
  --gw-box: rgba(0, 0, 0, 0.035);
  margin: 1.5rem 0; }
body.quarto-dark .gw-fig { --gw-surface: #1a1a1a; --gw-event: #3987e5; --gw-window: #d95926;
  --gw-entry: #199e70;
  --gw-muted: rgba(255, 255, 255, 0.66); --gw-faint: rgba(255, 255, 255, 0.2);
  --gw-box: rgba(255, 255, 255, 0.05); }
.gw-fig svg { display: block; width: 100%; height: auto; overflow: visible; }
.gw-fig text { fill: currentColor; font-family: inherit; }
.gw-fig .t-muted { fill: var(--gw-muted); }
.gw-fig .t-mono {
  font-family: var(--bs-font-monospace, ui-monospace, SFMono-Regular, Menlo, monospace); }
.gw-fig .t-bold { font-weight: 600; }
.gw-fig .ink { stroke: currentColor; fill: none; }
.gw-fig .muted { stroke: var(--gw-muted); fill: none; }
.gw-fig .faint { stroke: var(--gw-faint); fill: none; }
.gw-fig .event { fill: var(--gw-event); stroke: none; }
.gw-fig .event-line { stroke: var(--gw-event); fill: none; }
.gw-fig .censor { fill: var(--gw-surface, Canvas); stroke: currentColor; }
.gw-fig .window { fill: var(--gw-window); stroke: none; opacity: 0.45; }
.gw-fig .window-line { stroke: var(--gw-window); fill: none; }
.gw-fig .entry-line { stroke: var(--gw-entry); fill: none; }
.gw-fig .box { fill: var(--gw-box); stroke: var(--gw-faint); }
.gw-fig .arrowhead { fill: var(--gw-muted); }
.gw-fig .arrowhead-window { fill: var(--gw-window); }
body.quarto-dark .gw-fig .window { opacity: 0.75; }
.gw-fig .group { fill: none; stroke: var(--gw-faint); stroke-dasharray: 5 5; }
.gw-fig .solid-event { fill: var(--gw-event); stroke: none; }
.gw-fig .solid-window { fill: var(--gw-window); stroke: none; }
.gw-fig .solid-ink { fill: currentColor; stroke: none; }
.gw-fig .area-event { fill: var(--gw-event); stroke: none; opacity: 0.3; }
.gw-fig .area-window { fill: var(--gw-window); stroke: none; opacity: 0.32; }
body.quarto-dark .gw-fig .area-event { opacity: 0.42; }
body.quarto-dark .gw-fig .area-window { opacity: 0.45; }
.gw-fig .chip { fill: var(--gw-box); stroke: var(--gw-muted); }
.gw-fig .node { fill: var(--gw-surface, Canvas); stroke: var(--gw-muted); }
.gw-fig .hit { fill: transparent; stroke: none; pointer-events: all; }
.gw-fig .hit-line { stroke: transparent; fill: none; pointer-events: stroke; }
.gw-fig [data-hk] { cursor: pointer; outline: none; }
.gw-fig [data-hk]:focus-visible .chip, .gw-fig [data-hk]:focus-visible .box {
  stroke: var(--gw-event); stroke-width: 2.5; }
.gw-fig [data-k] { transition: opacity 0.2s ease; }
.gw-fig svg.gw-hl [data-k]:not(.gw-on) { opacity: 0.14; }
.gw-fig .reveal { opacity: 0; }
.gw-fig svg.gw-hl .reveal:not(.gw-on) { opacity: 0; }
.gw-fig svg.gw-hl .reveal.gw-on { opacity: 1; }
@media screen and (prefers-reduced-motion: no-preference) {
  .gw-fig.gw-armed .gw-draw { stroke-dasharray: 1 2; stroke-dashoffset: 1.01; }
  .gw-fig.gw-armed .gw-rise, .gw-fig.gw-armed .gw-fade { opacity: 0; }
  .gw-fig.gw-play .gw-draw {
    animation: gw-draw var(--d, 0.7s) cubic-bezier(0.65, 0, 0.35, 1) var(--t, 0s) both; }
  .gw-fig.gw-play .gw-rise {
    animation: gw-rise var(--d, 0.6s) cubic-bezier(0.2, 0.8, 0.2, 1) var(--t, 0s) both; }
  .gw-fig.gw-play .gw-fade { animation: gw-fade var(--d, 0.6s) ease-out var(--t, 0s) both; }
}
@keyframes gw-draw { from { stroke-dashoffset: 1.01; } to { stroke-dashoffset: 0; } }
@keyframes gw-rise { from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: none; } }
@keyframes gw-fade { from { opacity: 0; } to { opacity: 1; } }
</style>"""

# Plays each figure's entrance once it scrolls into view, then drops the animation classes so the
# figure is back to its still picture, and wires up the hover links.
SCRIPT = """<script>
(function () {
  if (window.gwFigures) { return; }
  window.gwFigures = true;
  var still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var lengths = { "gw-draw": 0.7, "gw-rise": 0.6, "gw-fade": 0.6 };
  function seconds(el, name, fallback) {
    var v = parseFloat(getComputedStyle(el).getPropertyValue(name));
    return isNaN(v) ? fallback : v;
  }
  function play(fig) {
    var end = 0;
    fig.querySelectorAll(".gw-draw, .gw-rise, .gw-fade").forEach(function (el) {
      var kind = ["gw-draw", "gw-rise", "gw-fade"].filter(function (c) {
        return el.classList.contains(c);
      })[0];
      end = Math.max(end, seconds(el, "--t", 0) + seconds(el, "--d", lengths[kind]));
    });
    fig.classList.add("gw-play");
    setTimeout(function () { fig.classList.remove("gw-armed", "gw-play"); }, 1000 * end + 200);
  }
  function link(fig) {
    var svg = fig.querySelector("svg");
    var keyed = fig.querySelectorAll("[data-k]");
    function show(key) {
      svg.classList.add("gw-hl");
      keyed.forEach(function (el) {
        el.classList.toggle("gw-on", el.getAttribute("data-k").split(" ").indexOf(key) !== -1);
      });
    }
    function clear() {
      svg.classList.remove("gw-hl");
      keyed.forEach(function (el) { el.classList.remove("gw-on"); });
    }
    fig.querySelectorAll("[data-hk]").forEach(function (el) {
      var key = el.getAttribute("data-hk");
      el.addEventListener("mouseenter", function () { show(key); });
      el.addEventListener("mouseleave", clear);
      el.addEventListener("focus", function () { show(key); });
      el.addEventListener("blur", clear);
    });
  }
  function init() {
    var seen = null;
    if (!still && "IntersectionObserver" in window) {
      seen = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) { seen.unobserve(entry.target); play(entry.target); }
        });
      }, { threshold: 0.3 });
    }
    document.querySelectorAll(".gw-fig").forEach(function (fig) {
      if (!fig.querySelector("svg")) { return; }
      link(fig);
      if (seen && fig.querySelector(".gw-draw, .gw-rise, .gw-fade")) {
        fig.classList.add("gw-armed");
        seen.observe(fig);
      }
    });
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
</script>"""


# -- Drawing helpers -------------------------------------------------------------------------------


def svg(width: int, height: int, body: str, label: str) -> str:
    return (
        f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img" '
        f'aria-label="{label}">\n'
        '<defs><marker id="gw-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse">'
        '<path class="arrowhead" d="M0,0 L10,5 L0,10 z"/>'
        "</marker>"
        '<marker id="gw-arrow-window" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" '
        'markerHeight="6" orient="auto-start-reverse">'
        '<path class="arrowhead-window" d="M0,0 L10,5 L0,10 z"/>'
        "</marker></defs>\n" + body + "\n</svg>"
    )


def lin(lo: float, hi: float, a: float, b: float) -> Callable[[float], float]:
    """A linear map taking `lo` to `a` and `hi` to `b`."""
    k = (b - a) / (hi - lo)
    return lambda v: a + (v - lo) * k


def text(
    x: float,
    y: float,
    s: str,
    *,
    size: float = 14,
    anchor: str = "start",
    cls: str = "",
    extra: str = "",
) -> str:
    c = f' class="{cls}"' if cls else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}"{c}{extra}>'
        f"{s}</text>"
    )


def vtext(x: float, y: float, s: str, *, size: float = 13, cls: str = "t-muted") -> str:
    """Text rotated to read upward, for a y-axis label."""
    return text(
        x,
        y,
        s,
        size=size,
        anchor="middle",
        cls=cls,
        extra=f' transform="rotate(-90 {x:.1f} {y:.1f})"',
    )


def line(
    x1: float, y1: float, x2: float, y2: float, cls: str = "ink", w: float = 3, extra: str = ""
) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}" '
        f'stroke-width="{w}" stroke-linecap="round"{extra}/>'
    )


def path(d: str, cls: str = "ink", w: float = 3, extra: str = "") -> str:
    return (
        f'<path d="{d}" class="{cls}" stroke-width="{w}" stroke-linecap="round" '
        f'stroke-linejoin="round"{extra}/>'
    )


def polyline(points: Sequence[tuple[float, float]]) -> str:
    """A path through the points."""
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)


def steps(points: Sequence[tuple[float, float]], end: float) -> list[tuple[float, float]]:
    """The corners of a right-continuous step function through (x, value) points, run to `end`."""
    out: list[tuple[float, float]] = []
    for i, (x, v) in enumerate(points):
        nxt = points[i + 1][0] if i + 1 < len(points) else end
        out += [(x, v), (nxt, v)]
    return out


def timing(t: float | None = None, d: float | None = None) -> str:
    parts = []
    if t is not None:
        parts.append(f"--t:{t:g}s")
    if d is not None:
        parts.append(f"--d:{d:g}s")
    return ";".join(parts)


def drawn(t: float = 0, d: float = 0.7) -> str:
    """Attributes for an element that strokes itself in (give it the `gw-draw` class too)."""
    return f' pathLength="1" style="{timing(t, d)}"'


def g(
    body: str | Sequence[str],
    *,
    cls: str = "",
    t: float | None = None,
    d: float | None = None,
    key: str = "",
    hover: str = "",
    extra: str = "",
) -> str:
    """A group. `cls` can animate it, `key` lists the hover keys that keep it lit, and `hover`
    makes it the trigger for that key."""
    inner = body if isinstance(body, str) else "\n".join(body)
    a = f' class="{cls}"' if cls else ""
    style = timing(t, d)
    if style:
        a += f' style="{style}"'
    if hover and hover not in key.split():
        key = f"{key} {hover}".strip()
    if key:
        a += f' data-k="{key}"'
    if hover:
        a += f' data-hk="{hover}" tabindex="0"'
    return f"<g{a}{extra}>\n{inner}\n</g>"


def rect(
    x: float, y: float, w: float, h: float, cls: str, *, rx: float = 0, sw: float = 1.2
) -> str:
    r = f' rx="{rx:g}"' if rx else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"{r} class="{cls}" '
        f'stroke-width="{sw:g}"/>'
    )


def hit(x: float, y: float, w: float, h: float) -> str:
    """An invisible rectangle that catches the pointer for a hover group."""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" class="hit"/>'


def band(x1: float, x2: float, y: float) -> str:
    """A shaded band from `x1` to `x2`, centred on `y`: where the event could be."""
    return (
        f'<rect x="{x1:.1f}" y="{y - 7:.1f}" width="{x2 - x1:.1f}" height="14" rx="3" '
        'class="window"/>'
    )


def group_frame(x: float, y: float, w: float, h: float) -> str:
    """A dashed frame around a group of alternatives in the flow diagram."""
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" class="group" stroke-width="1.5"/>'
    )


def event_dot(x: float, y: float, r: float = 7) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="event"/>'


def censor_dot(x: float, y: float, r: float = 7) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="censor" stroke-width="2.5"/>'


def death_mark(x: float, y: float, r: float = 8) -> str:
    """A diamond: a competing event."""
    return (
        f'<path d="M{x:.1f},{y - r:.1f} L{x + r:.1f},{y:.1f} L{x:.1f},{y + r:.1f} '
        f'L{x - r:.1f},{y:.1f} Z" class="solid-window"/>'
    )


def axis(
    x0: float, x1: float, y: float, ticks: list[tuple[float, str]], label: str, label_y: float
) -> str:
    parts = [line(x0, y, x1, y, "muted", 1.5)]
    for x, s in ticks:
        parts.append(line(x, y, x, y + 6, "muted", 1.5))
        parts.append(text(x, y + 22, s, size=13, anchor="middle", cls="t-muted"))
    parts.append(text((x0 + x1) / 2, label_y, label, size=13, anchor="middle", cls="t-muted"))
    return "\n".join(parts)


def yticks(x: float, ticks: list[tuple[float, str]]) -> str:
    """Tick labels to the left of a y axis at `x`."""
    return "\n".join(
        line(x - 5, y, x, y, "muted", 1.5)
        + text(x - 9, y + 4, s, size=12.5, anchor="end", cls="t-muted")
        for y, s in ticks
    )


def legend(items: list[tuple[str, str]], x: float, y: float, gap: float = 26) -> str:
    parts = []
    for kind, label in items:
        if kind == "event":
            parts.append(event_dot(x + 7, y - 5, 6))
        elif kind == "censor":
            parts.append(censor_dot(x + 7, y - 5, 6))
        elif kind == "death":
            parts.append(death_mark(x + 7, y - 5, 7))
        elif kind == "window":
            parts.append(
                f'<rect x="{x:.1f}" y="{y - 11:.1f}" width="18" height="12" rx="2" class="window"/>'
            )
        elif kind in ("area-event", "area-window", "box", "solid-event"):
            parts.append(
                f'<rect x="{x:.1f}" y="{y - 11:.1f}" width="18" height="12" rx="2" '
                f'class="{kind}" stroke-width="1"/>'
            )
        elif kind == "entry":
            parts.append(line(x, y - 5, x + 18, y - 5, "entry-line", 3, ' stroke-dasharray="4 4"'))
        elif kind == "dashed":
            parts.append(line(x, y - 5, x + 18, y - 5, "muted", 2, ' stroke-dasharray="4 3"'))
        elif kind == "line":
            parts.append(line(x, y - 5, x + 18, y - 5, "ink", 3))
        elif kind == "line-event":
            parts.append(line(x, y - 5, x + 18, y - 5, "event-line", 3))
        elif kind == "line-window":
            parts.append(line(x, y - 5, x + 18, y - 5, "window-line", 3))
        parts.append(text(x + 26, y, label, size=13))
        x += 26 + 7.4 * len(label) + gap
    return "\n".join(parts)


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    sub: str = "",
    *,
    code: bool = False,
    bold: bool = True,
) -> str:
    cx = x + w / 2
    parts = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" class="box" stroke-width="1.5"/>'
    ]
    if sub:
        parts.append(
            text(cx, y + h / 2 - 5, title, size=14, anchor="middle", cls="t-bold" if bold else "")
        )
        parts.append(
            text(
                cx,
                y + h / 2 + 15,
                sub,
                size=12 if code else 12.5,
                anchor="middle",
                cls="t-mono" if code else "t-muted",
            )
        )
    else:
        parts.append(
            text(cx, y + h / 2 + 5, title, size=14, anchor="middle", cls="t-bold" if bold else "")
        )
    return "\n".join(parts)


def arrow(x1: float, y1: float, x2: float, y2: float, extra: str = "") -> str:
    return line(x1, y1, x2, y2, "muted", 1.8, ' marker-end="url(#gw-arrow)"' + extra)


def along(
    x1: float, y1: float, x2: float, y2: float, s: str, *, offset: float = 10, size: float = 12.5
) -> str:
    """Text centred on a line segment, turned to run along it and lifted `offset` above it."""
    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180
    rad = math.radians(angle)
    cx = (x1 + x2) / 2 + offset * math.sin(rad)
    cy = (y1 + y2) / 2 - offset * math.cos(rad)
    return text(
        cx,
        cy,
        s,
        size=size,
        anchor="middle",
        cls="t-muted",
        extra=f' transform="rotate({angle:.1f} {cx:.1f} {cy:.1f})"',
    )


def chip(cx: float, cy: float, label: str, key: str, w: float | None = None) -> str:
    """A small rounded label that triggers the hover key `key`."""
    w = w if w is not None else 16 + 7.2 * len(label)
    return g(
        [
            f'<rect x="{cx - w / 2:.1f}" y="{cy - 11:.1f}" width="{w:.1f}" height="22" rx="11" '
            'class="chip" stroke-width="1.2"/>',
            text(cx, cy + 4.5, label, size=12.5, anchor="middle"),
        ],
        hover=key,
    )


def hint(x: float, y: float, s: str) -> str:
    return text(x, y, s, size=12, cls="t-muted")


# -- Survival data (03) ----------------------------------------------------------------------------


def follow_up() -> str:
    x0, scale = 120, 15.0  # months 0..24 -> x 120..480

    def X(m: float) -> float:
        return x0 + m * scale

    rows = [
        ("Patient A", 8, "event", "8", "event"),
        ("Patient B", 24, "censor", "24", "censored"),
        ("Patient C", 13, "censor", "13", "censored"),
        ("Patient D", 17, "event", "17", "event"),
    ]
    notes = {"Patient B": "study ended", "Patient C": "moved away"}
    top, step = 74, 46
    parts = [
        legend(
            [("event", "Relapse observed"), ("censor", "Censored: relapse-free when last seen")],
            20,
            22,
        ),
        line(X(24), 44, X(24), top + step * 3 + 18, "muted", 1.5, ' stroke-dasharray="5 5"'),
        text(560, 52, "What is recorded", size=14, cls="t-bold"),
        text(560, 72, "time", size=13, cls="t-muted"),
        text(630, 72, "status", size=13, cls="t-muted"),
    ]
    for i, (name, t, kind, rec_t, rec_s) in enumerate(rows):
        y = top + 18 + step * i
        start = 0.1 + 0.25 * i
        done = start + 0.15 + 0.035 * t
        parts.append(text(x0 - 14, y + 5, name, size=14, anchor="end"))
        parts.append(line(X(0), y, X(t), y, "ink gw-draw", 3, drawn(start, done - start)))
        mark: list[str] = []
        if kind == "event":
            mark.append(event_dot(X(t), y))
        else:
            # The true relapse time is unknown and lies somewhere later.
            mark.append(
                line(
                    X(t) + 10,
                    y,
                    X(t) + 48,
                    y,
                    "window-line",
                    2.5,
                    ' stroke-dasharray="3 5" marker-end="url(#gw-arrow-window)"',
                )
            )
            mark.append(censor_dot(X(t), y))
            mark.append(text(X(t) + 56, y + 5, "?", size=15, cls="t-bold"))
            if name in notes:
                mark.append(
                    text(X(t) - 8, y - 12, notes[name], size=12, anchor="end", cls="t-muted")
                )
        parts.append(g(mark, cls="gw-fade", t=done))
        marker = event_dot(636, y, 5) if kind == "event" else censor_dot(636, y, 5)
        parts.append(
            g(
                [
                    text(560, y + 5, rec_t, size=14, cls="t-mono"),
                    marker,
                    text(648, y + 5, rec_s, size=14),
                ],
                cls="gw-rise",
                t=done + 0.1,
            )
        )
    parts.append(
        text(X(24), top + step * 3 + 34, "end of study", size=12, anchor="middle", cls="t-muted")
    )
    ticks = [(X(m), str(m)) for m in range(0, 25, 4)]
    parts.append(
        axis(X(0), X(24), top + step * 3 + 50, ticks, "Months since enrolment", top + step * 3 + 92)
    )
    height = top + step * 3 + 102
    return svg(
        720,
        int(height),
        "\n".join(parts),
        "Follow-up of four patients and the time and status recorded for each",
    )


def kinds() -> str:
    x0, scale = 230, 14.0  # 0..20 -> 230..510

    def X(m: float) -> float:
        return x0 + m * scale

    head = 30
    rows_y = [head + 52 + 64 * i for i in range(5)]
    parts = [
        text(20, head, "What we know about one subject", size=14, cls="t-bold"),
        text(560, head, "Written as", size=14, cls="t-bold"),
    ]
    labels = [
        ("Exact event", "The event was seen when it happened."),
        ("Right-censored", "Event-free when last seen."),
        ("Left-censored", "Already happened by the first check."),
        ("Interval-censored", "Happened between two visits."),
        ("Late entry", "Only observed after joining the study."),
    ]
    codes = [
        ('status "e"', "event at 8"),
        ('status "r"', "event after 12"),
        ('status "l"', "event before 8"),
        ('status "i"', "event in (4, 12]"),
        ("Surv(t0, t1, event)", "start, stop, event"),
    ]
    for (name, desc), (code, note), y in zip(labels, codes, rows_y, strict=True):
        parts.append(text(20, y - 3, name, size=14, cls="t-bold"))
        parts.append(text(20, y + 15, desc, size=12, cls="t-muted"))
        parts.append(text(560, y - 3, code, size=13, cls="t-mono"))
        parts.append(text(560, y + 15, note, size=12, cls="t-muted"))
        parts.append(line(X(0), y + 24, X(20), y + 24, "faint", 1))
    y1, y2, y3, y4, y5 = rows_y
    # Exact: observed up to the event at 8.
    parts += [line(X(0), y1, X(8), y1), event_dot(X(8), y1)]
    # Right-censored: seen event-free to 12, event somewhere later.
    parts += [
        band(X(12), X(20), y2),
        line(X(0), y2, X(12), y2),
        censor_dot(X(12), y2),
        text(X(16), y2 - 13, "somewhere here", size=12, anchor="middle", cls="t-muted"),
    ]
    # Left-censored: first check at 8 finds the event already happened.
    parts += [
        band(X(0), X(8), y3),
        line(X(8), y3 - 13, X(8), y3 + 13, "ink", 3),
        text(X(8) + 8, y3 + 5, "first check", size=12, cls="t-muted"),
        text(X(4), y3 - 13, "somewhere here", size=12, anchor="middle", cls="t-muted"),
    ]
    # Interval-censored: event-free at the visit at 4, event found at the visit at 12.
    parts += [
        band(X(4), X(12), y4),
        line(X(0), y4, X(4), y4),
        line(X(4), y4 - 13, X(4), y4 + 13, "ink", 3),
        line(X(12), y4 - 13, X(12), y4 + 13, "ink", 3),
        text(X(4), y4 - 18, "visit", size=12, anchor="middle", cls="t-muted"),
        text(X(12), y4 - 18, "visit", size=12, anchor="middle", cls="t-muted"),
    ]
    # Late entry: not observable before joining at 6, then followed to an event at 15.
    parts += [
        line(X(0), y5, X(6), y5, "entry-line", 3, ' stroke-dasharray="4 5"'),
        text(X(3), y5 - 12, "not yet in study", size=12, anchor="middle", cls="t-muted"),
        line(X(6), y5, X(15), y5),
        line(X(6), y5 - 10, X(6), y5 + 10, "ink", 3),
        event_dot(X(15), y5),
    ]
    bottom = rows_y[-1] + 44
    ticks = [(X(m), str(m)) for m in range(0, 21, 4)]
    parts.append(axis(X(0), X(20), bottom, ticks, "Time", bottom + 40))
    parts.append(
        legend(
            [
                ("event", "Event"),
                ("censor", "Censored"),
                ("window", "Where the event could be"),
                ("entry", "Not observed"),
            ],
            20,
            bottom + 72,
            gap=18,
        )
    )
    return svg(
        720,
        int(bottom + 86),
        "\n".join(parts),
        "Exact, right-censored, left-censored, interval-censored, and late-entry observations",
    )


def flow() -> str:
    L, R, W = 10, 370, 340  # left/right column x and width
    lc, rc = L + W / 2, R + W / 2
    parts = [
        box(250, 10, 220, 46, "Where is your data?"),
        arrow(300, 56, lc, 96),
        arrow(420, 56, rc, 96),
        box(L, 100, W, 56, "In a data frame", "pandas, Polars, PyArrow, DuckDB, lazy frames"),
        box(R, 100, W, 56, "Already in hand", "lists, NumPy arrays, simulated values"),
        arrow(lc, 156, lc, 180),
        arrow(rc, 156, rc, 180),
        group_frame(L - 4, 184, W + 8, 170),
        group_frame(R - 4, 184, W + 8, 170),
        box(
            L + 8,
            194,
            W - 16,
            58,
            "Name columns in a formula",
            '"Surv(time, status) ~ age"',
            code=True,
            bold=False,
        ),
        text(lc, 272, "or", size=13, anchor="middle", cls="t-muted"),
        box(
            L + 8,
            286,
            W - 16,
            58,
            "Describe it once with an Outcome",
            'gw.Outcome.surv(time="time", event="status")',
            code=True,
            bold=False,
        ),
        box(
            R + 8,
            194,
            W - 16,
            58,
            "Times and an event indicator",
            "gw.Surv(time=t, event=d)",
            code=True,
            bold=False,
        ),
        text(rc, 272, "or", size=13, anchor="middle", cls="t-muted"),
        box(
            R + 8,
            286,
            W - 16,
            58,
            "Event-time codes e, r, l, i",
            "gw.event_time(time=t, status=s)",
            code=True,
            bold=False,
        ),
        arrow(lc, 354, 320, 402),
        arrow(rc, 354, 400, 402),
        text(lc - 8, 384, "evaluated against data=", size=12.5, anchor="end", cls="t-muted"),
        text(rc + 8, 384, "converted with gw.as_surv()", size=12.5, cls="t-muted"),
        box(190, 406, 340, 58, "A Surv response", "right, left, interval, counting, multi-state"),
        arrow(360, 464, 360, 492),
        box(190, 496, 340, 46, "Any estimator's fit()", bold=False),
    ]
    return svg(
        720,
        550,
        "\n".join(parts),
        "Ways to build a survival response, from a data frame or from values",
    )


# -- Kaplan-Meier (05) -----------------------------------------------------------------------------

KM_DATA = [(3, 1), (5, 0), (7, 1), (9, 1), (11, 1), (14, 0)]  # (months, event)


def km_steps() -> list[tuple[float, float, int, int]]:
    """(time, survival after the time, at risk, events) at each event time."""
    s, at_risk, out = 1.0, len(KM_DATA), []
    for t, e in KM_DATA:
        if e:
            s *= (at_risk - 1) / at_risk
            out.append((t, s, at_risk, 1))
        at_risk -= 1
    return out


def km_swimmer() -> str:
    x0, scale = 130, 30.0  # 0..15 -> 130..580

    def X(m: float) -> float:
        return x0 + m * scale

    top, step = 62, 38
    parts = [text(x0 - 14, 34, "At risk:", size=13, anchor="end", cls="t-bold")]
    n_rows = len(KM_DATA)
    for t, _, at_risk, _ in km_steps():
        parts.append(
            g(
                [
                    line(
                        X(t),
                        44,
                        X(t),
                        top + step * (n_rows - 1) + 16,
                        "faint",
                        1.5,
                        ' stroke-dasharray="4 4"',
                    ),
                    text(X(t), 34, str(at_risk), size=14, anchor="middle", cls="t-bold"),
                ],
                cls="gw-fade",
                t=0.9 + 0.05 * t,
            )
        )
    for i, (t, e) in enumerate(KM_DATA):
        y = top + step * i
        parts.append(text(x0 - 14, y + 5, f"Patient {i + 1}", size=14, anchor="end"))
        parts.append(line(X(0), y, X(t), y, "ink gw-draw", 3, drawn(0.08 * i, 0.3 + 0.03 * t)))
        parts.append(
            g(
                event_dot(X(t), y) if e else censor_dot(X(t), y),
                cls="gw-fade",
                t=0.38 + 0.08 * i + 0.03 * t,
            )
        )
    axis_y = top + step * (n_rows - 1) + 30
    parts.append(
        axis(
            X(0),
            X(15),
            axis_y,
            [(X(m), str(m)) for m in range(0, 16, 3)],
            "Months since diagnosis",
            axis_y + 40,
        )
    )
    parts.append(
        legend([("event", "Died"), ("censor", "Censored: alive when last seen")], 130, axis_y + 72)
    )
    return svg(
        720,
        int(axis_y + 86),
        "\n".join(parts),
        "Six patients, with the number at risk at each death",
    )


def km_curve() -> str:
    x0, xs = 90, 30.0  # months 0..15 -> 90..540
    y_top, y_span = 30, 270  # survival 1 -> 30, 0 -> 300

    def X(m: float) -> float:
        return x0 + m * xs

    def Y(s: float) -> float:
        return y_top + (1 - s) * y_span

    parts = []
    for s in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(line(X(0), Y(s), X(15), Y(s), "faint", 1))
        parts.append(text(X(0) - 10, Y(s) + 4, f"{s:.2f}", size=12.5, anchor="end", cls="t-muted"))
    parts.append(
        axis(
            X(0),
            X(15),
            Y(0) + 4,
            [(X(m), str(m)) for m in range(0, 16, 3)],
            "Months since diagnosis",
            Y(0) + 46,
        )
    )
    parts.append(vtext(22, Y(0.5), "Probability still alive"))
    # The step function.
    pts = [f"M{X(0):.1f},{Y(1):.1f}"]
    for t, s_new, _, _ in km_steps():
        pts.append(f"H{X(t):.1f}")
        pts.append(f"V{Y(s_new):.1f}")
    pts.append(f"H{X(14):.1f}")
    parts.append(path("".join(pts), "event-line gw-draw", 3, drawn(0.1, 1.6)))
    # Censoring ticks on the curve.
    for t, e in KM_DATA:
        if not e:
            level = [s for (tt, s, _, _) in km_steps() if tt < t][-1]
            parts.append(
                g(
                    line(X(t), Y(level) - 9, X(t), Y(level) + 9, "ink", 2.5),
                    cls="gw-fade",
                    t=0.2 + 0.1 * t,
                )
            )
    # Annotations, each arriving as the curve reaches it.
    a = [
        (3, [text(X(3) + 12, Y(1) + 12, "Death at month 3: 1 of 6 at risk", size=12.5),
             text(X(3) + 12, Y(1) + 28, "1 × 5/6 = 0.83", size=12.5, cls="t-mono")]),
        (5, [text(X(0) + 8, Y(0.62), "Censored at month 5:", size=12.5),
             text(X(0) + 8, Y(0.62) + 16, "no drop, one fewer", size=12.5),
             text(X(0) + 8, Y(0.62) + 32, "at risk from here on", size=12.5),
             line(X(0) + 100, Y(0.62) - 12, X(5) - 6, Y(5 / 6) + 12, "muted", 1.2)]),
        (7, [text(X(7) + 12, Y(0.833) + 26, "Death at month 7: 1 of 4 at risk", size=12.5),
             text(X(7) + 12, Y(0.833) + 42, "0.83 × 3/4 = 0.63", size=12.5, cls="t-mono")]),
        (9, [text(X(9) + 12, Y(0.625) + 26, "Steps get bigger as fewer remain:", size=12.5),
             text(X(9) + 12, Y(0.625) + 42, "× 2/3 at month 9, × 1/2 at month 11", size=12.5,
                  cls="t-mono")]),
        (14, [text(X(11) + 12, Y(0.208) - 34, "Last patient censored at month 14:", size=12.5),
              text(X(11) + 12, Y(0.208) - 18, "the curve stops at 0.21, not at 0", size=12.5)]),
    ]  # fmt: skip
    for month, items in a:
        parts.append(g(items, cls="gw-rise", t=0.25 + 0.1 * month))
    return svg(
        720, int(Y(0) + 60), "\n".join(parts), "Annotated Kaplan-Meier curve for the six patients"
    )


# -- Get started (00) and data sources (04) --------------------------------------------------------


def pipeline() -> str:
    w, gap, top, h = 150, 26, 40, 58
    x0 = (720 - (4 * w + 3 * gap)) / 2
    stages = [
        (
            "Surv response",
            "gw.Surv(), formulas",
            ["right, left, interval,", "counting, multi-state"],
        ),
        ("Risk-set kernel", "gw.event_table()", ["at risk, events, and", "censored at each time"]),
        ("Estimators", ".fit()", ["KM, tests, Cox, AFT,", "competing risks, ML"]),
        ("Outputs", "to_frame(), plots", ["tidy frames, figures,", "and tables"]),
    ]
    parts = []
    for i, (title, code, notes) in enumerate(stages):
        x = x0 + i * (w + gap)
        cx = x + w / 2
        items = [
            text(cx, top - 12, str(i + 1), size=13, anchor="middle", cls="t-muted t-bold"),
            box(x, top, w, h, title, code, code=True),
        ]
        for j, note in enumerate(notes):
            items.append(
                text(cx, top + h + 24 + 17 * j, note, size=12.5, anchor="middle", cls="t-muted")
            )
        parts.append(g(items, cls="gw-rise", t=0.1 + 0.22 * i))
        if i < 3:
            parts.append(
                g(
                    arrow(x + w + 3, top + h / 2, x + w + gap - 3, top + h / 2),
                    cls="gw-fade",
                    t=0.25 + 0.22 * i,
                )
            )
    return svg(
        720,
        top + h + 70,
        "\n".join(parts),
        "The Greenwood pipeline: a Surv response, the risk-set kernel, estimators, and outputs",
    )


def backends() -> str:
    ins = ["pandas DataFrame", "Polars (eager or lazy)", "PyArrow Table", "DuckDB relation"]
    outs = ['format="pandas"', 'format="polars"', 'format="pyarrow"']
    mid = 128
    parts = [
        text(105, 24, "Your data, as it is", size=13, anchor="middle", cls="t-bold"),
        text(635, 44, "What you ask for", size=13, anchor="middle", cls="t-bold"),
    ]
    for i, name in enumerate(ins):
        y = 40 + 46 * i
        parts.append(g(box(10, y, 190, 34, name, bold=False), cls="gw-rise", t=0.05 * i))
        parts.append(g(line(200, y + 17, 222, mid, "muted", 1.5), cls="gw-fade", t=0.35))
    parts += [
        g(arrow(222, mid, 238, mid), cls="gw-fade", t=0.35),
        g(box(240, mid - 28, 120, 56, "Narwhals", "reads columns"), cls="gw-rise", t=0.5),
        g(arrow(360, mid, 398, mid), cls="gw-fade", t=0.7),
        g(box(400, mid - 28, 120, 56, "Greenwood", "NumPy arrays"), cls="gw-rise", t=0.8),
        g(line(520, mid, 538, mid, "muted", 1.5), cls="gw-fade", t=1.0),
    ]
    for i, name in enumerate(outs):
        y = 63 + 46 * i
        parts.append(g(arrow(538, mid, 558, y + 17), cls="gw-fade", t=1.0))
        parts.append(g(box(560, y, 150, 34, name, bold=False), cls="gw-rise", t=1.1 + 0.08 * i))
    parts += [
        text(635, 218, "pandas is imported", size=12, anchor="middle", cls="t-muted"),
        text(635, 234, "only when asked for", size=12, anchor="middle", cls="t-muted"),
    ]
    return svg(
        720,
        246,
        "\n".join(parts),
        "Data frames from any backend are read through Narwhals, and results come back in the "
        "format you ask for",
    )


# -- Comparing groups (06) -------------------------------------------------------------------------

LR_A = [(2, 1), (5, 1), (6, 0), (9, 0)]
LR_B = [(3, 1), (4, 1), (7, 1), (8, 0)]


def logrank_rows() -> list[tuple[int, int, int, int, int, float]]:
    """(time, at risk in A, at risk in B, deaths, deaths in A, expected deaths in A)."""
    rows = []
    for t in sorted({t for t, e in LR_A + LR_B if e}):
        na = sum(1 for s, _ in LR_A if s >= t)
        nb = sum(1 for s, _ in LR_B if s >= t)
        da = sum(1 for s, e in LR_A if s == t and e)
        d = da + sum(1 for s, e in LR_B if s == t and e)
        rows.append((t, na, nb, d, da, d * na / (na + nb)))
    return rows


def logrank() -> str:
    X = lin(0, 10, 110, 400)
    rows = logrank_rows()
    times = [r[0] for r in rows]
    lanes = [(f"A{i + 1}", t, e, 62 + 26 * i) for i, (t, e) in enumerate(LR_A)]
    lanes += [(f"B{i + 1}", t, e, 186 + 26 * i) for i, (t, e) in enumerate(LR_B)]
    parts = [
        text(20, 106, "Group A", size=14, cls="t-bold"),
        text(20, 230, "Group B", size=14, cls="t-bold"),
    ]
    for t in times:
        parts.append(line(X(t), 46, X(t), 276, "faint", 1.5, ' stroke-dasharray="4 4"'))
        parts.append(g(line(X(t), 46, X(t), 276, "event-line", 2), cls="reveal", key=f"t{t}"))
    for i, (_, t, e, y) in enumerate(lanes):
        keys = " ".join(f"t{s}" for s in times if t >= s)
        mark = event_dot(X(t), y, 6) if e else censor_dot(X(t), y, 6)
        parts.append(
            g(
                [
                    line(X(0), y, X(t), y, "ink gw-draw", 3, drawn(0.04 * i, 0.5)),
                    g(mark, cls="gw-fade", t=0.45 + 0.04 * i),
                ],
                key=keys,
            )
        )
    parts.append(axis(X(0), X(10), 288, [(X(m), str(m)) for m in range(0, 11, 2)], "Time", 326))

    cols = {"time": 455, "na": 505, "nb": 550, "d": 595, "o": 645, "e": 695}
    parts += [
        text(cols["time"], 58, "time", size=13, anchor="middle", cls="t-muted"),
        text((cols["na"] + cols["nb"]) / 2, 40, "at risk", size=13, anchor="middle", cls="t-muted"),
        text(cols["na"], 58, "A", size=13, anchor="middle", cls="t-muted"),
        text(cols["nb"], 58, "B", size=13, anchor="middle", cls="t-muted"),
        text(cols["d"], 58, "deaths", size=13, anchor="middle", cls="t-muted"),
        text(
            (cols["o"] + cols["e"]) / 2, 40, "deaths in A", size=13, anchor="middle", cls="t-muted"
        ),
        text(cols["o"], 58, "seen", size=13, anchor="middle", cls="t-muted"),
        text(cols["e"], 58, "expected", size=13, anchor="middle", cls="t-muted"),
        line(432, 68, 716, 68, "faint", 1.2),
    ]
    for j, (t, na, nb, d, da, ea) in enumerate(rows):
        y = 92 + 30 * j
        cells = [
            hit(432, y - 18, 284, 28),
            text(cols["time"], y, str(t), size=14, anchor="middle", cls="t-mono"),
            text(cols["na"], y, str(na), size=14, anchor="middle", cls="t-mono"),
            text(cols["nb"], y, str(nb), size=14, anchor="middle", cls="t-mono"),
            text(cols["d"], y, str(d), size=14, anchor="middle", cls="t-mono"),
            text(cols["o"], y, str(da), size=14, anchor="middle", cls="t-mono"),
            text(cols["e"], y, f"{ea:.2f}", size=14, anchor="middle", cls="t-mono"),
        ]
        parts.append(g(g(cells, cls="gw-rise", t=0.6 + 0.12 * j), hover=f"t{t}"))
    o = sum(r[4] for r in rows)
    e = sum(r[5] for r in rows)
    y_tot = 92 + 30 * len(rows) + 10
    parts += [
        line(432, y_tot - 20, 716, y_tot - 20, "faint", 1.2),
        text(cols["time"], y_tot, "total", size=13, anchor="middle", cls="t-muted"),
        text(
            cols["d"],
            y_tot,
            str(sum(r[3] for r in rows)),
            size=14,
            anchor="middle",
            cls="t-mono t-bold",
        ),
        text(cols["o"], y_tot, str(o), size=14, anchor="middle", cls="t-mono t-bold"),
        text(cols["e"], y_tot, f"{e:.2f}", size=14, anchor="middle", cls="t-mono t-bold"),
        text(
            436,
            y_tot + 30,
            "expected = deaths × A's share of those at risk",
            size=12.5,
            cls="t-muted",
        ),
        text(
            436,
            y_tot + 50,
            f"A: seen − expected = {o} − {e:.2f} = {o - e:.2f}",
            size=12.5,
            cls="t-mono",
        ),
        hint(436, 334, "Hover a row to see who is at risk."),
    ]
    return svg(
        720,
        344,
        "\n".join(parts),
        "Two groups of four, and the observed and expected deaths in group A at each death time",
    )


def gp_weights() -> str:
    def S(t: float) -> float:
        return math.exp(-t / 4)

    panels = [
        (0, 0, "the log-rank test: all alike"),
        (1, 0, "early differences"),
        (0, 1, "late differences"),
        (1, 1, "differences in the middle"),
    ]
    ts = [12 * i / 120 for i in range(121)]
    parts = []
    for i, (rho, gamma, note) in enumerate(panels):
        px = 20 + 180 * i
        X = lin(0, 12, px, px + 150)
        Y = lin(0, 1, 176, 60)
        w = [S(t) ** rho * (1 - S(t)) ** gamma for t in ts]
        top = max(w)
        parts += [
            text(px + 75, 22, f"ρ = {rho}, γ = {gamma}", size=14, anchor="middle", cls="t-bold"),
            text(px + 75, 40, note, size=12.5, anchor="middle", cls="t-muted"),
            line(px, 176, px + 150, 176, "muted", 1.5),
            line(px, 60, px, 176, "muted", 1.5),
            path(polyline([(X(t), Y(S(t))) for t in ts]), "muted", 1.6, ' stroke-dasharray="4 3"'),
            path(
                polyline([(X(t), Y(v / top)) for t, v in zip(ts, w, strict=True)]),
                "event-line gw-draw",
                3,
                drawn(0.2 + 0.2 * i, 0.9),
            ),
            text(px + 75, 196, "Time", size=12.5, anchor="middle", cls="t-muted"),
        ]
    parts.append(
        legend(
            [("line-event", "Weight, scaled to peak at 1"), ("dashed", "Pooled survival S(t)")],
            20,
            228,
        )
    )
    return svg(720, 240, "\n".join(parts), "How the G-rho weights spread over follow-up")


# -- Cox regression (08) ---------------------------------------------------------------------------


def ph() -> str:
    def h0(t: float) -> float:
        return 0.15 + 0.1 * t * math.exp(-t / 4)

    ts = [12 * i / 120 for i in range(121)]
    XL, XR = lin(0, 12, 70, 330), lin(0, 12, 430, 690)
    YL = lin(0, 0.7, 230, 50)
    log_y = lin(math.log(0.1), math.log(0.8), 230, 50)

    def YR(v: float) -> float:
        return log_y(math.log(v))

    parts = [
        text(200, 26, "Hazard: a constant ratio", size=14, anchor="middle", cls="t-bold"),
        text(560, 26, "Log hazard: parallel curves", size=14, anchor="middle", cls="t-bold"),
    ]
    for X, Y, px in ((XL, YL, 70), (XR, YR, 430)):
        parts += [
            line(px, 230, px + 260, 230, "muted", 1.5),
            line(px, 50, px, 230, "muted", 1.5),
            path(polyline([(X(t), Y(h0(t))) for t in ts]), "ink gw-draw", 2.5, drawn(0.1, 0.9)),
            path(
                polyline([(X(t), Y(2 * h0(t))) for t in ts]),
                "event-line gw-draw",
                3,
                drawn(0.3, 0.9),
            ),
            text(px + 130, 252, "Time", size=12.5, anchor="middle", cls="t-muted"),
        ]
    parts += [vtext(50, 140, "Hazard"), vtext(410, 140, "Log hazard")]
    marks = []
    for t in (2, 6, 10):
        y0, y1 = YL(h0(t)), YL(2 * h0(t))
        marks += [
            arrow(XL(t), y0 - 4, XL(t), y1 + 6),
            text(XL(t) + 6, (y0 + y1) / 2 + 4, "× 2", size=12.5),
        ]
        y0, y1 = YR(h0(t)), YR(2 * h0(t))
        marks += [
            line(XR(t), y0, XR(t), y1, "muted", 1.6),
            line(XR(t) - 4, y0, XR(t) + 4, y0, "muted", 1.6),
            line(XR(t) - 4, y1, XR(t) + 4, y1, "muted", 1.6),
            text(XR(t) + 7, (y0 + y1) / 2 + 4, "+ log 2", size=12.5),
        ]
    parts.append(g(marks, cls="gw-fade", t=1.2))
    parts += [
        text(XL(8), YL(2 * h0(8)) - 12, "h₀(t) × 2", size=12.5, anchor="middle"),
        text(XL(8), YL(h0(8)) + 22, "baseline h₀(t)", size=12.5, anchor="middle"),
        text(XR(4), YR(2 * h0(4)) - 12, "log h₀(t) + log 2", size=12.5, anchor="middle"),
        text(XR(4), YR(h0(4)) + 22, "log h₀(t)", size=12.5, anchor="middle"),
    ]
    return svg(
        720,
        262,
        "\n".join(parts),
        "Proportional hazards: a constant hazard ratio, and parallel curves on the log scale",
    )


def partial_likelihood() -> str:
    subjects = [
        ("A", 2, 1, 1.0),
        ("B", 3, 0, 0.7),
        ("C", 5, 1, 2.0),
        ("D", 7, 0, 0.8),
        ("E", 8, 1, 1.5),
        ("F", 10, 0, 0.5),
        ("G", 6, 0, 1.2),
    ]
    tj = 5
    X = lin(0, 10, 70, 330)
    risk = [s for s in subjects if s[1] >= tj]
    total = sum(s[3] for s in risk)
    parts = [
        line(X(tj), 46, X(tj), 230, "event-line", 1.8, ' stroke-dasharray="5 4"'),
        text(X(tj), 36, f"C dies at time {tj}", size=12.5, anchor="middle"),
        text(400, 36, "Risk score exp(η)", size=13, cls="t-bold"),
    ]
    for i, (name, t, e, score) in enumerate(subjects):
        y = 62 + 26 * i
        mark = event_dot(X(t), y, 6) if e else censor_dot(X(t), y, 6)
        lane = [
            text(56, y + 5, name, size=13.5, anchor="end"),
            line(X(0), y, X(t), y, "ink gw-draw", 3, drawn(0.04 * i, 0.5)),
            g(mark, cls="gw-fade", t=0.45),
        ]
        if t < tj:
            parts.append(g(lane, extra=' opacity="0.35"'))
            parts.append(text(400, y + 5, "left the risk set", size=12.5, cls="t-muted"))
            continue
        parts.append(g(lane))
        cls = "solid-event" if name == "C" else "box"
        parts.append(
            g(
                [
                    f'<rect x="400" y="{y - 7}" width="{score * 90:.1f}" height="14" rx="3" '
                    f'class="{cls}" stroke-width="1.2"/>',
                    text(408 + score * 90, y + 5, f"{score:.1f}", size=12.5, cls="t-mono"),
                ],
                cls="gw-rise",
                t=0.6 + 0.06 * i,
            )
        )
    x = 70.0
    share = []
    for name, _, _, score in risk:
        w = score / total * 620
        cls = "area-event" if name == "C" else "box"
        share += [
            rect(x, 262, w, 24, cls),
            text(x + w / 2, 279, name, size=13, anchor="middle"),
        ]
        x += w
    parts += [
        g(
            [text(70, 252, f"All the risk at time {tj}: {total:.1f}", size=13), *share],
            cls="gw-rise",
            t=1.1,
        ),
        g(
            [
                text(
                    70,
                    310,
                    f"C's term in the partial likelihood: 2.0 / {total:.1f} = {2 / total:.2f}",
                    size=13,
                ),
                text(
                    70,
                    330,
                    f"Each hazard is h₀({tj}) × exp(η), so the baseline h₀({tj}) cancels "
                    "from the share.",
                    size=12.5,
                    cls="t-muted",
                ),
            ],
            cls="gw-rise",
            t=1.4,
        ),
    ]
    return svg(
        720,
        342,
        "\n".join(parts),
        "The risk set at one death time, and the dying subject's share of the total risk",
    )


def immortal() -> str:
    X = lin(0, 100, 170, 520)
    y1, y2 = 84, 178
    parts = [
        text(20, 40, "Wrong: treated from enrolment", size=14, cls="t-bold"),
        line(X(0), y1, X(100), y1, "event-line gw-draw", 4, drawn(0.1, 0.8)),
        g(event_dot(X(100), y1), cls="gw-fade", t=0.85),
        g(
            [
                path(f"M{X(0):.1f},{y1 - 12} V{y1 - 20} H{X(30):.1f} V{y1 - 12}", "window-line", 2),
                text(X(15), y1 - 28, "immortal time", size=12.5, anchor="middle", cls="t-bold"),
                text(
                    X(30) + 10,
                    y1 - 28,
                    "the patient had to survive to day 30 to start the drug",
                    size=12,
                    cls="t-muted",
                ),
            ],
            cls="gw-rise",
            t=1.0,
        ),
        text(545, y1 + 5, "treated = 1", size=12.5, cls="t-mono"),
        text(20, 134, "Right: split the follow-up when treatment starts", size=14, cls="t-bold"),
        line(X(0), y2, X(30), y2, "ink gw-draw", 4, drawn(1.3, 0.35)),
        line(X(30), y2, X(100), y2, "event-line gw-draw", 4, drawn(1.65, 0.6)),
        line(X(30), y2 - 11, X(30), y2 + 11, "ink", 2.5),
        text(X(30), y2 - 18, "drug starts", size=12, anchor="middle", cls="t-muted"),
        g(event_dot(X(100), y2), cls="gw-fade", t=2.2),
        text(545, y2 - 5, "(0, 30], treated = 0", size=12, cls="t-mono"),
        text(545, y2 + 15, "(30, 100], treated = 1", size=12, cls="t-mono"),
        axis(
            X(0),
            X(100),
            214,
            [(X(m), str(m)) for m in (0, 30, 60, 90)],
            "Days since enrolment",
            252,
        ),
        legend(
            [
                ("line-event", "Counted as treated"),
                ("line", "Counted as untreated"),
                ("event", "Death"),
            ],
            20,
            284,
        ),
    ]
    return svg(
        720,
        296,
        "\n".join(parts),
        "Immortal time: counting the time before treatment as treated, and splitting it correctly",
    )


TVC_ROWS = [  # (subject, start, stop, event, treated): the intervals in the Cox chapter
    (1, 0, 4, 0, 0),
    (1, 4, 10, 1, 1),
    (2, 0, 7, 1, 0),
    (3, 0, 5, 0, 0),
    (3, 5, 14, 0, 1),
    (4, 0, 9, 1, 0),
    (5, 0, 3, 0, 0),
    (5, 3, 12, 1, 1),
]


def tvc_risk_sets() -> str:
    X = lin(0, 14, 110, 390)
    times = sorted(stop for _, _, stop, e, _ in TVC_ROWS if e)
    at_risk = {t: [j for j, (_, a, b, _, _) in enumerate(TVC_ROWS) if a < t <= b] for t in times}
    last = {s: max(b for ss, _, b, _, _ in TVC_ROWS if ss == s) for s, *_ in TVC_ROWS}
    parts = []
    for i, t in enumerate(times):
        rows = at_risk[t]
        treated = sum(TVC_ROWS[j][4] for j in rows)
        parts.append(
            g(
                [
                    line(X(t), 64, X(t), 240, "muted", 1.5, ' stroke-dasharray="4 4"'),
                    text(
                        110,
                        22,
                        f"At time {t}: {len(rows)} rows at risk, {treated} of them treated",
                        size=13,
                        cls="t-bold",
                    ),
                ],
                cls="reveal",
                key=f"t{t}",
            )
        )
        # Two event times are close, so the chips sit in a row rather than over their times.
        parts.append(chip(X(0) + 18 + 44 * i, 48, str(t), f"t{t}", w=34))
    parts.append(text(X(0) - 14, 52, "Event times", size=12.5, anchor="end", cls="t-muted"))
    for s in sorted(last):
        parts.append(
            text(X(0) - 14, 84 + 34 * (s - 1) + 5, f"Subject {s}", size=13.5, anchor="end")
        )
    for j, (s, a, b, e, tr) in enumerate(TVC_ROWS):
        y = 84 + 34 * (s - 1)
        keys = f"r{j} " + " ".join(f"t{t}" for t in times if j in at_risk[t])
        seg = [
            hit(X(a), y - 11, X(b) - X(a), 22),
            line(
                X(a),
                y,
                X(b),
                y,
                ("event-line" if tr else "ink") + " gw-draw",
                4,
                drawn(0.1 + 0.03 * a, 0.08 + 0.03 * (b - a)),
            ),
        ]
        if b == last[s]:
            seg.append(g(event_dot(X(b), y) if e else censor_dot(X(b), y), cls="gw-fade", t=0.6))
        else:
            seg.append(line(X(b), y - 8, X(b), y + 8, "ink", 2))
        parts.append(g(seg, key=keys, hover=f"r{j}"))
    parts.append(axis(X(0), X(14), 248, [(X(m), str(m)) for m in range(0, 15, 2)], "Time", 286))

    cols = [("subject", 440), ("start", 500), ("stop", 550), ("event", 605), ("treated", 668)]
    for name, x in cols:
        parts.append(text(x, 52, name, size=13, anchor="middle", cls="t-muted"))
    parts.append(line(420, 61, 712, 61, "faint", 1.2))
    for j, row in enumerate(TVC_ROWS):
        y = 82 + 22 * j
        keys = f"r{j} " + " ".join(f"t{t}" for t in times if j in at_risk[t])
        cells = [hit(420, y - 15, 292, 21)]
        cells += [
            text(x, y, str(v), size=13.5, anchor="middle", cls="t-mono")
            for (_, x), v in zip(cols, row, strict=True)
        ]
        parts.append(g(g(cells, cls="gw-rise", t=0.5 + 0.05 * j), key=keys, hover=f"r{j}"))
    parts += [
        legend(
            [
                ("line-event", "Treated"),
                ("line", "Untreated"),
                ("event", "Event"),
                ("censor", "Censored"),
            ],
            20,
            318,
        ),
        hint(20, 342, "Hover an event time to see its risk set, or a row to find its interval."),
    ]
    return svg(
        720,
        352,
        "\n".join(parts),
        "Five subjects' intervals in counting-process form, and the rows at risk at each event "
        "time",
    )


# -- Time-varying covariates (10) ------------------------------------------------------------------

PBCSEQ_2 = [(0, 1.1), (182, 0.8), (365, 1.0), (768, 1.9), (1790, 2.6), (2151, 3.6), (2515, 4.2),
            (2882, 3.6), (3226, 4.6)]  # fmt: skip
PBCSEQ_2_END = 5169  # censored


def split_episodes_fig() -> str:
    X = lin(0, 5200, 80, 410)
    Y = lin(0, 5, 190, 50)
    stops = [v[0] for v in PBCSEQ_2[1:]] + [PBCSEQ_2_END]
    rows = [(a, b, v) for (a, v), b in zip(PBCSEQ_2, stops, strict=True)]
    parts = [vtext(28, 120, "Bilirubin (mg/dl)")]
    for v in range(6):
        parts.append(line(X(0), Y(v), X(5200), Y(v), "faint", 1))
    parts.append(yticks(X(0), [(Y(v), str(v)) for v in range(6)]))
    for j, (a, b, v) in enumerate(rows):
        seg = [
            hit(X(a), 46, X(b) - X(a), 148),
            g(
                rect(X(a), 46, X(b) - X(a), 148, "area-event", sw=0),
                cls="reveal",
                key=f"r{j}",
            ),
            line(X(a), Y(v), X(b), Y(v), "event-line gw-draw", 3, drawn(0.1 + 0.12 * j, 0.2)),
        ]
        if j + 1 < len(rows):
            seg.append(line(X(b), Y(v), X(b), Y(rows[j + 1][2]), "faint", 1.5))
        parts.append(g(seg, hover=f"r{j}"))
    y_fu = 214
    parts += [
        text(X(0) - 8, y_fu + 4, "visits", size=12, anchor="end", cls="t-muted"),
        line(X(0), y_fu, X(PBCSEQ_2_END), y_fu, "ink", 2.5),
        *[line(X(a), y_fu - 8, X(a), y_fu + 8, "ink", 2.5) for a, _ in PBCSEQ_2],
        censor_dot(X(PBCSEQ_2_END), y_fu, 6),
        axis(
            X(0),
            X(5200),
            236,
            [(X(d), f"{d:,}") for d in range(0, 5001, 1000)],
            "Days since enrolment",
            274,
        ),
    ]
    cols = [("tstart", 470), ("tstop", 540), ("status", 605), ("bili", 665)]
    for name, x in cols:
        parts.append(text(x, 44, name, size=13, anchor="middle", cls="t-muted"))
    parts.append(line(430, 53, 712, 53, "faint", 1.2))
    for j, (a, b, v) in enumerate(rows):
        y = 72 + 20 * j
        cells = [hit(430, y - 14, 282, 20)]
        cells += [
            text(x, y, s, size=13, anchor="middle", cls="t-mono")
            for (_, x), s in zip(cols, [str(a), str(b), "0", f"{v:.1f}"], strict=True)
        ]
        parts.append(g(g(cells, cls="gw-rise", t=0.1 + 0.12 * j), key=f"r{j}", hover=f"r{j}"))
    parts.append(hint(430, 274, "Hover a row or a stretch of the chart."))
    return svg(
        720,
        288,
        "\n".join(parts),
        "Subject 2's bilirubin carried forward from each visit, and the counting-process rows",
    )


# -- Parametric models (11) ------------------------------------------------------------------------


def aft_ph() -> str:
    def S0(t: float) -> float:
        return 1 / (1 + (t / 5) ** 2)

    ts = [25 * i / 150 for i in range(151)]
    XL, XR = lin(0, 25, 70, 330), lin(0, 25, 430, 690)
    Y = lin(0, 1, 230, 60)
    parts = [
        text(200, 24, "Accelerated failure time", size=14, anchor="middle", cls="t-bold"),
        text(200, 42, "every time is multiplied by 2", size=12.5, anchor="middle", cls="t-muted"),
        text(560, 24, "Proportional hazards", size=14, anchor="middle", cls="t-bold"),
        text(
            560, 42, "the hazard is halved at every time", size=12.5, anchor="middle", cls="t-muted"
        ),
    ]

    def stretched(t: float) -> float:
        return S0(t / 2)

    def scaled(t: float) -> float:
        return S0(t) ** 0.5

    for X, px, alt in ((XL, 70, stretched), (XR, 430, scaled)):
        parts += [
            line(px, 230, px + 260, 230, "muted", 1.5),
            line(px, 60, px, 230, "muted", 1.5),
            yticks(px, [(Y(0), "0"), (Y(0.5), "0.5"), (Y(1), "1")]),
            path(polyline([(X(t), Y(S0(t))) for t in ts]), "ink gw-draw", 2.5, drawn(0.1, 0.9)),
            path(
                polyline([(X(t), Y(alt(t))) for t in ts]), "event-line gw-draw", 3, drawn(0.4, 0.9)
            ),
            text(px + 130, 252, "Time", size=12.5, anchor="middle", cls="t-muted"),
        ]
    marks = []
    for s in (0.75, 0.5, 0.25):
        t0 = 5 * math.sqrt(1 / s - 1)
        marks += [
            arrow(XL(t0) + 3, Y(s), XL(2 * t0) - 3, Y(s)),
            text(XL(2 * t0) + 8, Y(s) + 4, "× 2", size=12),
        ]
    for t in (4, 8, 14):
        marks.append(arrow(XR(t), Y(S0(t)) - 3, XR(t), Y(S0(t) ** 0.5) + 4))
    parts.append(g(marks, cls="gw-fade", t=1.3))
    parts.append(vtext(30, 145, "Survival"))
    parts.append(
        legend([("line", "Baseline S₀(t)"), ("line-event", "With the covariate")], 70, 286)
    )
    return svg(
        720,
        298,
        "\n".join(parts),
        "An AFT effect stretches the time axis, while a proportional-hazards effect scales the "
        "hazard",
    )


def _norm_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# A curve's label: its text, the time and hazard to put it at, and its anchor.
_Label = tuple[str, float, float, str]


def hazard_shapes() -> str:
    def lognormal(t: float) -> float:
        z = math.log(t) / 0.5
        dens = math.exp(-z * z / 2) / (math.sqrt(2 * math.pi) * 0.5 * t)
        return dens / (1 - _norm_cdf(z))

    def loglogistic(beta: float) -> Callable[[float], float]:
        return lambda t: beta * t ** (beta - 1) / (1 + t**beta)

    def weibull(k: float) -> Callable[[float], float]:
        return lambda t: k * t ** (k - 1)

    # Each curve: its hazard, and where to put its label.
    panels: list[tuple[str, str, float, list[tuple[Callable[[float], float], _Label | None]]]] = [
        ("Exponential", "constant", 2.0, [(lambda t: 1.0, None)]),
        (
            "Weibull",
            "falls or rises",
            4.0,
            [
                (weibull(0.6), ("shape 0.6", 2.2, 0.85, "middle")),
                (weibull(1.8), ("shape 1.8", 2.15, 2.7, "start")),
            ],
        ),
        ("Log-normal", "rises, then falls", 2.2, [(lognormal, None)]),
        (
            "Log-logistic",
            "rises then falls, or falls",
            2.2,
            [
                (loglogistic(3), ("shape 3", 2.3, 1.62, "middle")),
                (loglogistic(0.8), ("shape 0.8", 2.3, 0.42, "middle")),
            ],
        ),
    ]
    ts = [0.02 + 2.98 * i / 160 for i in range(161)]
    parts = [vtext(12, 120, "Hazard")]
    for i, (name, note, ymax, curves) in enumerate(panels):
        px = 30 + 180 * i
        X = lin(0, 3, px, px + 150)
        Y = lin(0, ymax, 180, 60)
        parts += [
            f'<clipPath id="gw-clip-hazard-{i}">{rect(px, 56, 150, 126, "", sw=0)}</clipPath>',
            text(px + 75, 22, name, size=14, anchor="middle", cls="t-bold"),
            text(px + 75, 40, note, size=12.5, anchor="middle", cls="t-muted"),
            line(px, 180, px + 150, 180, "muted", 1.5),
            line(px, 60, px, 180, "muted", 1.5),
            text(px + 75, 200, "Time", size=12.5, anchor="middle", cls="t-muted"),
        ]
        for c, (h, label) in enumerate(curves):
            cls = "event-line" if c == 0 else "window-line"
            pts = [(X(t), Y(h(t))) for t in ts]
            parts.append(
                g(
                    path(
                        polyline(pts), cls + " gw-draw", 3, drawn(0.15 + 0.25 * i + 0.15 * c, 0.8)
                    ),
                    extra=f' clip-path="url(#gw-clip-hazard-{i})"',
                )
            )
            if label:
                s, t, v, anchor = label
                parts.append(text(X(t), Y(v), s, size=12, anchor=anchor, cls="t-muted"))
    return svg(720, 210, "\n".join(parts), "The hazard shapes of the four AFT distributions")


def threshold() -> str:
    gamma, k, lam = 2.0, 1.5, 6.0
    X = lin(0, 20, 70, 650)
    Y = lin(0, 1, 220, 50)
    ts = [20 * i / 200 for i in range(201)]

    def s_t(t: float) -> float:
        return 1.0 if t <= gamma else math.exp(-(((t - gamma) / lam) ** k))

    def s_prime(t: float) -> float:
        return math.exp(-((t / lam) ** k))

    m_prime = lam * math.log(2) ** (1 / k)
    parts = [
        rect(X(0), 50, X(gamma) - X(0), 170, "area-window", sw=0),
        text(X(0) + 4, 42, "before γ: no event is possible", size=12, cls="t-muted"),
        line(X(0), 220, X(20), 220, "muted", 1.5),
        line(X(0), 50, X(0), 220, "muted", 1.5),
        yticks(X(0), [(Y(0), "0"), (Y(0.5), "0.5"), (Y(1), "1")]),
        path(polyline([(X(t), Y(s_prime(t))) for t in ts]), "muted", 2, ' stroke-dasharray="5 4"'),
        path(polyline([(X(t), Y(s_t(t))) for t in ts]), "event-line gw-draw", 3, drawn(0.2, 1.2)),
        g(
            [
                arrow(X(m_prime) + 3, Y(0.5), X(m_prime + gamma) - 3, Y(0.5)),
                text(X(m_prime) - 8, Y(0.5) + 4, "+ γ", size=12.5, anchor="end"),
            ],
            cls="gw-fade",
            t=1.4,
        ),
        text(X(8) + 10, Y(s_t(8)) - 8, "T = γ + T′", size=13),
        text(X(8) - 10, Y(s_prime(8)) + 20, "T′ alone", size=13, anchor="end"),
        line(X(gamma), 220, X(gamma), 226, "muted", 1.5),
        text(X(0), 242, "0", size=13, anchor="middle", cls="t-muted"),
        text(X(gamma), 242, "γ", size=13, anchor="middle", cls="t-muted"),
        text(X(12), 242, "Time", size=13, anchor="middle", cls="t-muted"),
        vtext(36, 135, "Survival"),
    ]
    return svg(
        720, 254, "\n".join(parts), "A threshold shifts the whole distribution later by gamma"
    )


def delayed_entry() -> str:
    X = lin(0, 24, 130, 490)
    patients = [(3, 10, 1), (6, 4, 1), (2, 18, 0), (8, 2, 1), (5, 21, 1), (1, 24, 0)]
    parts = [
        text(520, 32, "In the data", size=14, cls="t-bold"),
        text(520, 50, "Surv(entry, time, status)", size=12, cls="t-mono t-muted"),
    ]
    for i, (entry, time, status) in enumerate(patients):
        y = 76 + 34 * i
        parts.append(text(X(0) - 14, y + 5, f"Patient {i + 1}", size=13.5, anchor="end"))
        mark = event_dot(X(time), y) if status else censor_dot(X(time), y)
        if time <= entry:
            parts.append(
                g(
                    [
                        line(X(0), y, X(time), y, "faint", 3, ' stroke-dasharray="4 5"'),
                        g(mark, extra=' opacity="0.4"'),
                        text(
                            X(time) + 14,
                            y + 4,
                            "died before referral: never seen",
                            size=12,
                            cls="t-muted",
                        ),
                    ],
                    cls="gw-fade",
                    t=0.2,
                )
            )
            parts.append(text(520, y + 5, "not in the data", size=12.5, cls="t-muted"))
            continue
        parts += [
            line(X(0), y, X(entry), y, "entry-line", 3, ' stroke-dasharray="4 5"'),
            line(X(entry), y - 9, X(entry), y + 9, "ink", 2.5),
            line(X(entry), y, X(time), y, "ink gw-draw", 3, drawn(0.3 + 0.08 * i, 0.6)),
            g(mark, cls="gw-fade", t=0.85 + 0.08 * i),
            g(
                text(520, y + 5, f"({entry}, {time}, {status})", size=13.5, cls="t-mono"),
                cls="gw-rise",
                t=1.0 + 0.08 * i,
            ),
        ]
    bottom = 76 + 34 * 5 + 30
    parts += [
        axis(
            X(0),
            X(24),
            bottom,
            [(X(m), str(m)) for m in range(0, 25, 4)],
            "Months since diagnosis",
            bottom + 38,
        ),
        text(
            20,
            bottom + 68,
            "Each row is conditioned on surviving to its entry: its likelihood is divided by "
            "S(entry).",
            size=12.5,
        ),
        legend(
            [("entry", "Alive, not yet followed"), ("event", "Death"), ("censor", "Censored")],
            20,
            bottom + 98,
        ),
    ]
    return svg(
        720,
        bottom + 110,
        "\n".join(parts),
        "Delayed entry: patients followed from referral, and those who died before it never seen",
    )


# -- Piecewise exponential (12) --------------------------------------------------------------------

PEM_HAZARD = [
    (0, 180, 0.001299),
    (180, 365, 0.002215),
    (365, 730, 0.002392),
]  # lung, breaks 180 365


def pem_split() -> str:
    X = lin(0, 730, 80, 400)
    Yh = lin(0, 0.0028, 120, 40)
    pts = steps([(a, h) for a, _, h in PEM_HAZARD], 730)
    parts = [
        text(80, 24, "Baseline hazard, constant within each interval", size=13.5, cls="t-bold"),
        line(X(0), 120, X(730), 120, "muted", 1.5),
        line(X(0), 40, X(0), 120, "muted", 1.5),
        vtext(62, 80, "hazard", size=12),
        path(polyline([(X(x), Yh(v)) for x, v in pts]), "event-line gw-draw", 3, drawn(0.1, 0.9)),
    ]
    for i, (a, b, h) in enumerate(PEM_HAZARD):
        parts.append(text(X((a + b) / 2), Yh(h) - 8, f"λ{'₁₂₃'[i]}", size=13, anchor="middle"))
    for brk in (180, 365):
        parts.append(line(X(brk), 36, X(brk), 296, "faint", 1.5, ' stroke-dasharray="4 4"'))
    subjects = [("Subject 1", 500, 1), ("Subject 2", 250, 0)]
    cols = [("interval", 480), ("exposure", 585), ("events", 665)]
    parts += [text(x, 150, name, size=13, anchor="middle", cls="t-muted") for name, x in cols]
    parts.append(line(430, 159, 712, 159, "faint", 1.2))
    row_y, j = 180, 0
    for name, end, event in subjects:
        cuts = [c for c in (0, 180, 365) if c < end] + [end]
        n = len(cuts) - 1
        lane_y = row_y + 22 * (n - 1) / 2
        parts.append(text(X(0) - 12, lane_y + 5, name, size=13.5, anchor="end"))
        for k in range(n):
            a, b = cuts[k], cuts[k + 1]
            ev = event if k == n - 1 else 0
            seg = [
                hit(X(a), lane_y - 11, X(b) - X(a), 22),
                line(X(a), lane_y, X(b), lane_y, "ink gw-draw", 4, drawn(0.4 + 0.2 * k, 0.25)),
            ]
            if k < n - 1:
                seg.append(line(X(b), lane_y - 8, X(b), lane_y + 8, "ink", 2))
            else:
                seg.append(
                    g(
                        event_dot(X(b), lane_y) if event else censor_dot(X(b), lane_y),
                        cls="gw-fade",
                        t=1.0,
                    )
                )
            parts.append(g(seg, key=f"r{j}", hover=f"r{j}"))
            y = row_y + 22 * k
            cells = [
                hit(430, y - 15, 282, 21),
                text(480, y, f"({a}, {b}]", size=13, anchor="middle", cls="t-mono"),
                text(585, y, str(b - a), size=13, anchor="middle", cls="t-mono"),
                text(665, y, str(ev), size=13, anchor="middle", cls="t-mono"),
            ]
            parts.append(g(g(cells, cls="gw-rise", t=1.0 + 0.08 * j), key=f"r{j}", hover=f"r{j}"))
            j += 1
        row_y += 22 * n + 24
    parts += [
        g(
            [
                text(440, 52, "Each row is one Poisson count:", size=13),
                text(440, 74, "events ~ Poisson(μ)", size=12.5, cls="t-mono"),
                text(440, 94, "μ = exposure × λₖ × exp(xβ)", size=12.5, cls="t-mono"),
            ],
            cls="gw-rise",
            t=1.5,
        ),
        axis(X(0), X(730), 300, [(X(m), str(m)) for m in (0, 180, 365, 730)], "Days", 338),
        hint(430, 338, "Hover a row or an interval."),
    ]
    return svg(
        720,
        350,
        "\n".join(parts),
        "A piecewise-constant hazard, and two subjects' follow-up split at the break points",
    )


# -- Competing risks (13) --------------------------------------------------------------------------


def competing() -> str:
    parts = [
        g(
            box(30, 120, 200, 70, "Event-free", "everyone starts here"),
            cls="gw-rise",
            t=0.1,
            key="pcm death",
        ),
        g(
            [arrow(232, 142, 476, 72), along(232, 142, 476, 72, "hazard of progression")],
            cls="gw-fade",
            t=0.4,
            key="pcm",
        ),
        g(
            [arrow(232, 168, 476, 238), along(232, 168, 476, 238, "hazard of death")],
            cls="gw-fade",
            t=0.55,
            key="death",
        ),
        g(
            g(
                [
                    box(480, 30, 210, 70, "Progression", "pcm, absorbing"),
                    text(
                        585,
                        118,
                        "its cumulative incidence",
                        size=12,
                        anchor="middle",
                        cls="t-muted",
                    ),
                ],
                cls="gw-rise",
                t=0.7,
            ),
            hover="pcm",
        ),
        g(
            g(
                [
                    box(480, 210, 210, 70, "Death", "without progression, absorbing"),
                    text(
                        585,
                        298,
                        "its cumulative incidence",
                        size=12,
                        anchor="middle",
                        cls="t-muted",
                    ),
                ],
                cls="gw-rise",
                t=0.85,
            ),
            hover="death",
        ),
        g(
            [
                line(130, 190, 130, 236, "muted", 1.8, ' stroke-dasharray="4 4"'),
                censor_dot(130, 244, 6),
                text(146, 249, "censored: still event-free when last seen", size=12, cls="t-muted"),
            ],
            cls="gw-fade",
            t=1.0,
            key="cens",
        ),
        hint(30, 300, "Hover an end state to trace the path into it."),
    ]
    return svg(
        720,
        310,
        "\n".join(parts),
        "Competing risks: from event-free, a subject moves to progression or to death, whichever "
        "comes first",
    )


def _mgus2_curves() -> dict[str, list[tuple[float, float]]]:
    """Aalen-Johansen cumulative incidence for each mgus2 cause, and one minus Kaplan-Meier for
    progression with death censored, as (time, value) steps."""
    import numpy as np

    import greenwood as gw

    mg = gw.load_dataset("mgus2", backend="polars")
    first = gw.Outcome.first_event(
        endpoints={"pcm": ("ptime", "pstat"), "death": ("futime", "death")}
    )
    cif = gw.AalenJohansen().fit(first, data=mg).to_frame(format="polars")
    out: dict[str, list[tuple[float, float]]] = {}
    for cause in ("pcm", "death"):
        rows = cif.filter(cif["cause"] == cause)
        out[cause] = [(0.0, 0.0)] + list(
            zip(rows["time"].to_list(), rows["estimate"].to_list(), strict=True)
        )
    pstat = mg["pstat"].to_numpy()
    etime = np.where(pstat == 1, mg["ptime"].to_numpy(), mg["futime"].to_numpy())
    km = gw.KaplanMeier().fit(gw.Surv(time=etime, event=pstat)).to_frame(format="polars")
    out["naive"] = [(0.0, 0.0)] + [
        (t, 1 - s) for t, s in zip(km["time"].to_list(), km["estimate"].to_list(), strict=True)
    ]
    return out


def _value_at(curve: list[tuple[float, float]], t: float) -> float:
    v = 0.0
    for x, y in curve:
        if x > t:
            break
        v = y
    return v


def cif_stack() -> str:
    curves = _mgus2_curves()
    end = 400.0
    times = sorted({t for c in ("pcm", "death") for t, _ in curves[c] if t <= end})
    pcm = [_value_at(curves["pcm"], t) for t in times]
    both = [p + _value_at(curves["death"], t) for p, t in zip(pcm, times, strict=True)]
    X = lin(0, end, 80, 560)
    Y = lin(0, 1, 270, 30)

    def corners(values: list[float]) -> list[tuple[float, float]]:
        return [(X(x), Y(v)) for x, v in steps(list(zip(times, values, strict=True)), end)]

    def area(lower: list[float], upper: list[float]) -> str:
        top = corners(upper)
        bottom = corners(lower)[::-1]
        return polyline(top + bottom) + " Z"

    zero, one = [0.0] * len(times), [1.0] * len(times)
    naive = [(X(x), Y(v)) for x, v in steps([p for p in curves["naive"] if p[0] <= end], end)]
    p_end, b_end = pcm[-1], both[-1]
    n_end = _value_at(curves["naive"], end)
    parts = [
        g(path(area(zero, pcm), "area-event", 0), cls="gw-fade", t=0.1),
        g(path(area(pcm, both), "area-window", 0), cls="gw-fade", t=0.4),
        g(path(area(both, one), "box", 0), cls="gw-fade", t=0.7),
        path(polyline(corners(pcm)), "event-line gw-draw", 1.8, drawn(0.1, 1.0)),
        path(polyline(corners(both)), "window-line gw-draw", 1.8, drawn(0.4, 1.0)),
        g(path(polyline(naive), "ink", 2, ' stroke-dasharray="6 4"'), cls="gw-fade", t=1.3),
        line(X(0), Y(0), X(0), Y(1), "muted", 1.5),
        yticks(X(0), [(Y(v), f"{v:g}") for v in (0, 0.25, 0.5, 0.75, 1)]),
        vtext(26, 150, "Probability"),
        axis(
            X(0),
            X(end),
            Y(0) + 4,
            [(X(m), str(m)) for m in range(0, 401, 100)],
            "Months since diagnosis",
            Y(0) + 44,
        ),
        g(
            [
                text(572, Y((b_end + 1) / 2) + 5, f"Event-free {1 - b_end:.2f}", size=13),
                # Below the middle of its band, to clear the label of the dashed line.
                text(572, Y(0.35) + 5, f"Death {b_end - p_end:.2f}", size=13),
                text(572, Y(p_end / 2) + 9, f"Progression {p_end:.2f}", size=13),
                text(572, Y(n_end) + 2, f"1 − KM {n_end:.2f}", size=13),
                text(572, Y(n_end) + 18, "death censored", size=12, cls="t-muted"),
            ],
            cls="gw-rise",
            t=1.4,
        ),
    ]
    return svg(
        720,
        int(Y(0) + 58),
        "\n".join(parts),
        "Stacked cumulative incidence of progression and death in mgus2, with the event-free "
        "probability on top",
    )


def risk_sets() -> str:
    subjects = [
        ("A", 3, "pcm"),
        ("B", 4, "death"),
        ("C", 6, None),
        ("D", 10, None),
        ("E", 9, "pcm"),
    ]
    tstar = 7
    X = lin(0, 10, 110, 370)
    cs_x, fg_x = 490, 630
    parts = [
        line(X(tstar), 64, X(tstar), 232, "muted", 1.5, ' stroke-dasharray="5 4"'),
        text(X(tstar), 54, f"time {tstar}", size=12.5, anchor="middle"),
        chip(cs_x, 30, "Cause-specific", "cs", w=128),
        chip(fg_x, 30, "Fine-Gray", "fg", w=100),
        text(cs_x, 58, "hazard of progression", size=12, anchor="middle", cls="t-muted"),
        text(fg_x, 58, "subdistribution hazard", size=12, anchor="middle", cls="t-muted"),
    ]
    reasons = {"pcm": "progressed", "death": "died", None: "censored"}
    for i, (name, t, kind) in enumerate(subjects):
        y = 90 + 34 * i
        followed = t >= tstar
        in_cs = followed
        in_fg = followed or kind == "death"
        keys = " ".join(k for k, on in (("cs", in_cs), ("fg", in_fg)) if on)
        if kind == "pcm":
            mark = event_dot(X(t), y)
        elif kind == "death":
            mark = death_mark(X(t), y)
        else:
            mark = censor_dot(X(t), y)
        lane = [
            text(X(0) - 14, y + 5, f"Subject {name}", size=13.5, anchor="end"),
            line(X(0), y, X(t), y, "ink gw-draw", 3, drawn(0.05 * i, 0.5)),
            g(mark, cls="gw-fade", t=0.45 + 0.05 * i),
        ]
        if kind == "death":
            lane.append(line(X(t), y, X(10), y, "window-line", 2, ' stroke-dasharray="3 5"'))
        parts.append(g(lane, key=keys))
        for col, x, on in (("cs", cs_x, in_cs), ("fg", fg_x, in_fg)):
            if on:
                label = "at risk, weighted" if not followed else "at risk"
                cell = [
                    f'<circle cx="{x - 52}" cy="{y - 4}" r="5" class="solid-ink"/>',
                    text(x - 40, y + 1, label, size=12.5),
                ]
            else:
                cell = [text(x - 52, y + 1, reasons[kind], size=12.5, cls="t-muted")]
            parts.append(g(g(cell, cls="gw-rise", t=0.8 + 0.05 * i), key=col))
    parts += [
        axis(X(0), X(10), 236, [(X(m), str(m)) for m in range(0, 11, 2)], "Time", 274),
        g(
            [
                text(cs_x, 262, "still event-free", size=12, anchor="middle", cls="t-muted"),
                text(cs_x, 278, "and followed", size=12, anchor="middle", cls="t-muted"),
            ],
            key="cs",
        ),
        g(
            [
                text(fg_x, 262, "also keeps deaths", size=12, anchor="middle", cls="t-muted"),
                text(fg_x, 278, "from the other cause", size=12, anchor="middle", cls="t-muted"),
            ],
            key="fg",
        ),
        legend([("event", "Progression"), ("death", "Death"), ("censor", "Censored")], 20, 312),
        hint(20, 336, "Hover a column heading to see its risk set."),
    ]
    return svg(
        720,
        346,
        "\n".join(parts),
        "Who is at risk of progression at one time, under the cause-specific and Fine-Gray hazards",
    )


# -- Multi-state models (14) -----------------------------------------------------------------------


def illness_death() -> str:
    H, ILL, D = (30, 40, 190, 64), (500, 40, 190, 64), (265, 226, 190, 64)
    hi = (222, 72, 498, 72)
    hd = (140, 106, 300, 224)
    idd = (580, 106, 420, 224)
    parts = [
        g(box(*H, "Healthy", "state mgus"), cls="gw-rise", t=0.1, key="hi hd"),
        g(box(*ILL, "Ill", "state pcm"), cls="gw-rise", t=0.4, key="hi id"),
        g(box(*D, "Death", "absorbing"), cls="gw-rise", t=0.7, key="hd id"),
    ]
    for key, (x1, y1, x2, y2), label, t in (
        ("hi", hi, "progression", 0.25),
        ("hd", hd, "death without progression", 0.55),
        ("id", idd, "death after progression", 0.85),
    ):
        parts.append(
            g(
                [
                    line(x1, y1, x2, y2, "hit-line", 18),
                    arrow(x1, y1, x2, y2),
                    along(x1, y1, x2, y2, label, offset=10),
                ],
                cls="gw-fade",
                t=t,
                hover=key,
            )
        )
    parts += [
        text(
            20,
            318,
            "At each time, the occupancy probabilities give the chance of being in each state,",
            size=12.5,
            cls="t-muted",
        ),
        text(20, 336, "and the three always sum to 1.", size=12.5, cls="t-muted"),
        hint(20, 360, "Hover a transition to trace it."),
    ]
    return svg(
        720,
        370,
        "\n".join(parts),
        "The illness-death model: healthy to ill, and death from either state",
    )


MS_SUBJECTS = [
    ("A", [(0, 40, "mgus", "pcm"), (40, 70, "pcm", "death")]),
    ("B", [(0, 90, "mgus", "death")]),
    ("C", [(0, 55, "mgus", "pcm"), (55, 100, "pcm", None)]),
    ("D", [(0, 120, "mgus", None)]),
]


def ms_rows() -> str:
    X = lin(0, 120, 110, 410)
    cols = [("start", 470), ("stop", 520), ("state", 580), ("event", 650)]
    parts = [text(x, 48, name, size=13, anchor="middle", cls="t-muted") for name, x in cols]
    parts.append(line(440, 57, 712, 57, "faint", 1.2))
    y_row, j = 78, 0
    for name, rows in MS_SUBJECTS:
        lane_y = y_row + 24 * (len(rows) - 1) / 2
        parts.append(text(X(0) - 14, lane_y + 5, f"Subject {name}", size=13.5, anchor="end"))
        for k, (a, b, state, event) in enumerate(rows):
            seg = [
                hit(X(a), lane_y - 11, X(b) - X(a), 22),
                line(
                    X(a),
                    lane_y,
                    X(b),
                    lane_y,
                    ("ink" if state == "mgus" else "window-line") + " gw-draw",
                    4,
                    drawn(0.1 + 0.5 * k, 0.45),
                ),
            ]
            if event == "pcm":
                seg.append(line(X(b), lane_y - 9, X(b), lane_y + 9, "ink", 2.5))
            elif event == "death":
                seg.append(g(event_dot(X(b), lane_y), cls="gw-fade", t=0.6 + 0.5 * k))
            else:
                seg.append(g(censor_dot(X(b), lane_y), cls="gw-fade", t=0.6 + 0.5 * k))
            parts.append(g(seg, key=f"r{j}", hover=f"r{j}"))
            y = y_row + 24 * k
            values = [str(a), str(b), f'"{state}"', f'"{event}"' if event else "None"]
            cells = [hit(440, y - 16, 272, 22)]
            cells += [
                text(
                    x,
                    y,
                    v,
                    size=13,
                    anchor="middle",
                    cls="t-mono" + (" t-muted" if v == "None" else ""),
                )
                for (_, x), v in zip(cols, values, strict=True)
            ]
            parts.append(g(g(cells, cls="gw-rise", t=1.2 + 0.08 * j), key=f"r{j}", hover=f"r{j}"))
            j += 1
        y_row += 24 * len(rows) + 14
    parts += [
        axis(
            X(0),
            X(120),
            y_row + 6,
            [(X(m), str(m)) for m in range(0, 121, 20)],
            "Months",
            y_row + 44,
        ),
        legend(
            [
                ("line", "In mgus"),
                ("line-window", "In pcm"),
                ("event", "Death"),
                ("censor", "Censored"),
            ],
            20,
            y_row + 76,
        ),
        hint(20, y_row + 100, "Hover a row or a stretch of follow-up."),
    ]
    return svg(
        720,
        int(y_row + 110),
        "\n".join(parts),
        "Four subjects' paths through the illness-death model and the rows they contribute",
    )


# -- Recurrent events (15) -------------------------------------------------------------------------


def recurrent() -> str:
    X = lin(0, 25, 290, 690)
    events = [3, 16, 23]  # patient 12 of bladder2, followed to month 23
    y_top = 52
    parts = [
        text(20, y_top + 5, "Patient 12", size=14, cls="t-bold"),
        line(X(0), y_top, X(23), y_top, "ink gw-draw", 3, drawn(0, 0.6)),
    ]
    for k, t in enumerate(events, 1):
        parts.append(
            g(
                [
                    hit(X(t) - 16, y_top - 34, 32, 46),
                    event_dot(X(t), y_top),
                    text(
                        X(t),
                        y_top - 14,
                        ["1st", "2nd", "3rd"][k - 1],
                        size=12.5,
                        anchor="middle",
                        cls="t-muted",
                    ),
                ],
                cls="gw-fade",
                t=0.15 + 0.15 * k,
                hover=f"k{k}",
            )
        )
    # Each model: name, response, strata, clock, then its lanes of (start, stop, event, key).
    models = [
        ("Andersen-Gill", "Surv(start, stop, event)", "no strata", "clock: since entry",
         [("all", [(0, 3, 1, "k1"), (3, 16, 1, "k2"), (16, 23, 1, "k3")])]),
        ("PWP total time", "Surv(start, stop, event)", "+ strata(enum)", "clock: since entry",
         [("enum 1", [(0, 3, 1, "k1")]), ("enum 2", [(3, 16, 1, "k2")]),
          ("enum 3", [(16, 23, 1, "k3")])]),
        ("PWP gap time", "Surv(stop - start, event)", "+ strata(enum)", "clock: since the last one",
         [("enum 1", [(0, 3, 1, "k1")]), ("enum 2", [(0, 13, 1, "k2")]),
          ("enum 3", [(0, 7, 1, "k3")])]),
        ("WLW marginal", "Surv(stop, event)", "+ strata(enum)", "clock: since entry",
         [("enum 1", [(0, 3, 1, "k1")]), ("enum 2", [(0, 16, 1, "k2")]),
          ("enum 3", [(0, 23, 1, "k3")]), ("enum 4", [(0, 23, 0, "k4")])]),
    ]  # fmt: skip
    top = 104
    for m, (name, response, strata, clock, lanes) in enumerate(models):
        parts.append(line(20, top - 22, 700, top - 22, "faint", 1))
        parts += [
            text(20, top + 4, name, size=14, cls="t-bold"),
            text(20, top + 22, response, size=12, cls="t-mono"),
            text(20, top + 38, strata, size=12, cls="t-mono t-muted"),
            text(20, top + 54, clock, size=12, cls="t-muted"),
        ]
        for i, (label, segs) in enumerate(lanes):
            y = top + 22 * i
            parts.append(text(X(0) - 10, y + 4, label, size=12, anchor="end", cls="t-muted"))
            for a, b, e, key in segs:
                if name == "PWP total time" and a > 0:
                    parts.append(line(X(0), y, X(a), y, "faint", 2.5, ' stroke-dasharray="3 5"'))
                mark = event_dot(X(b), y, 6) if e else censor_dot(X(b), y, 6)
                parts.append(
                    g(
                        g(
                            [line(X(a), y, X(b), y, "ink", 3), mark],
                            cls="gw-rise",
                            t=0.7 + 0.25 * m + 0.06 * i,
                        ),
                        key=key,
                    )
                )
        top += max(22 * (len(lanes) - 1), 54) + 48
    axis_y = top - 30
    parts += [
        axis(
            X(0),
            X(25),
            axis_y,
            [(X(v), str(v)) for v in range(0, 26, 5)],
            "Months on each model's clock",
            axis_y + 38,
        ),
        hint(20, axis_y + 38, "Hover a recurrence to find its rows."),
    ]
    return svg(
        720,
        int(axis_y + 50),
        "\n".join(parts),
        "One patient's three recurrences laid out for the Andersen-Gill, PWP, and WLW models",
    )


# -- Prediction performance (16) -------------------------------------------------------------------


def concordance_pairs() -> str:
    subjects = [("A", 2, 1, 2.1), ("B", 5, 1, 1.4), ("C", 3, 0, 0.9), ("D", 8, 0, 1.8)]
    X = lin(0, 10, 90, 290)
    pairs = []
    for i in range(len(subjects)):
        for j in range(i + 1, len(subjects)):
            first, second = sorted((subjects[i], subjects[j]), key=lambda s: s[1])
            if first[2] and first[1] < second[1]:
                note = f"{first[0]} died first"
                verdict = "concordant" if first[3] > second[3] else "discordant"
            elif not first[2] and not second[2]:
                note, verdict = "both censored", "not comparable"
            else:
                note, verdict = f"{first[0]} was censored first", "not comparable"
            pairs.append((subjects[i][0] + subjects[j][0], note, verdict))
    parts = [
        text(330, 50, "risk", size=13, anchor="middle", cls="t-muted"),
        text(380, 50, "pair", size=13, cls="t-muted"),
        text(430, 50, "which ended first", size=13, cls="t-muted"),
        text(610, 50, "verdict", size=13, cls="t-muted"),
        line(372, 59, 712, 59, "faint", 1.2),
    ]
    for i, (name, t, e, score) in enumerate(subjects):
        y = 82 + 36 * i
        keys = " ".join(f"p{p}" for p, _, _ in pairs if name in p)
        mark = event_dot(X(t), y) if e else censor_dot(X(t), y)
        parts.append(
            g(
                [
                    text(X(0) - 14, y + 5, name, size=14, anchor="end"),
                    line(X(0), y, X(t), y, "ink gw-draw", 3, drawn(0.05 * i, 0.5)),
                    g(mark, cls="gw-fade", t=0.5),
                    text(330, y + 5, f"{score:.1f}", size=13.5, anchor="middle", cls="t-mono"),
                ],
                key=keys,
            )
        )
    for j, (p, note, verdict) in enumerate(pairs):
        y = 82 + 28 * j
        muted = " t-muted" if verdict == "not comparable" else ""
        cells = [
            hit(372, y - 18, 340, 26),
            text(380, y, f"{p[0]}–{p[1]}", size=13.5, cls="t-mono"),
            text(430, y, note, size=12.5, cls="t-muted"),
            text(
                610, y, verdict, size=13, cls=("t-bold" if verdict == "discordant" else "") + muted
            ),
        ]
        parts.append(g(g(cells, cls="gw-rise", t=0.6 + 0.1 * j), hover=f"p{p}"))
    n_comp = sum(1 for _, _, v in pairs if v != "not comparable")
    n_conc = sum(1 for _, _, v in pairs if v == "concordant")
    parts += [
        axis(X(0), X(10), 220, [(X(m), str(m)) for m in range(0, 11, 2)], "Time", 258),
        text(
            372,
            268,
            f"C = concordant / comparable = {n_conc} / {n_comp} = {n_conc / n_comp:.2f}",
            size=13.5,
        ),
        legend([("event", "Died"), ("censor", "Censored")], 20, 290),
        hint(372, 290, "Hover a pair to find its two subjects."),
    ]
    return svg(
        720,
        300,
        "\n".join(parts),
        "Four subjects, their six pairs, and which pairs count toward the concordance index",
    )


def brier_weights() -> str:
    subjects = [(3, 1), (4, 0), (9, 0), (8, 1), (5, 1)]
    tstar = 6
    X = lin(0, 10, 100, 360)
    parts = [
        line(X(tstar), 56, X(tstar), 222, "muted", 1.5, ' stroke-dasharray="5 4"'),
        text(X(tstar), 46, f"horizon t = {tstar}", size=12.5, anchor="middle"),
        text(450, 46, "status at t", size=13, anchor="middle", cls="t-muted"),
        text(600, 46, "weight", size=13, anchor="middle", cls="t-muted"),
    ]
    for i, (t, e) in enumerate(subjects):
        y = 76 + 34 * i
        if t <= tstar and e:
            kind, status, weight = "dead", "0, died", f"1 / G({t})"
        elif t <= tstar:
            kind, status, weight = "lost", "unknown", "0"
        else:
            kind, status, weight = "alive", "1, alive", f"1 / G({tstar})"
        mark = event_dot(X(t), y) if e else censor_dot(X(t), y)
        parts.append(
            g(
                [
                    text(X(0) - 14, y + 5, f"Subject {i + 1}", size=13.5, anchor="end"),
                    line(X(0), y, X(t), y, "ink gw-draw", 3, drawn(0.05 * i, 0.5)),
                    g(mark, cls="gw-fade", t=0.5),
                    g(
                        [
                            text(
                                450,
                                y + 5,
                                status,
                                size=13.5,
                                anchor="middle",
                                cls="" if kind != "lost" else "t-muted",
                            ),
                            text(600, y + 5, weight, size=13.5, anchor="middle", cls="t-mono"),
                        ],
                        cls="gw-rise",
                        t=0.7 + 0.08 * i,
                    ),
                ],
                key=kind,
            )
        )
    parts += [
        axis(X(0), X(10), 228, [(X(m), str(m)) for m in range(0, 11, 2)], "Time", 266),
        text(
            20,
            296,
            "Brier(t) = the weighted average of (status − predicted survival at t)²",
            size=13,
        ),
        text(
            20,
            316,
            "G is the censoring survival curve. Subject 2 counts for nothing, and its weight "
            "passes to the others.",
            size=12.5,
            cls="t-muted",
        ),
        chip(80, 344, "died by t", "dead", w=92),
        chip(190, 344, "alive at t", "alive", w=96),
        chip(320, 344, "censored before t", "lost", w=136),
    ]
    return svg(
        720,
        360,
        "\n".join(parts),
        "Who contributes to the Brier score at one horizon, and with what weight",
    )


def cv_folds() -> str:
    k = 5
    parts = [
        text(321, 32, "The data, split once into 5 folds", size=13, anchor="middle", cls="t-muted")
    ]
    for i in range(k):
        y = 50 + 36 * i
        blocks = [text(64, y + 17, f"Fit {i + 1}", size=13.5, anchor="end")]
        for j in range(k):
            cls = "solid-event" if i == j else "box"
            blocks.append(rect(80 + 98 * j, y, 90, 24, cls, rx=4))
        blocks.append(text(590, y + 17, f"score on fold {i + 1}", size=13, cls="t-muted"))
        parts.append(g(blocks, cls="gw-rise", t=0.1 + 0.15 * i))
    parts += [
        text(
            20,
            250,
            "cross_validate() reports each fold's score, their mean, and their standard deviation.",
            size=13,
        ),
        legend([("box", "Used to fit the model"), ("solid-event", "Held out and scored")], 20, 280),
    ]
    return svg(720, 292, "\n".join(parts), "Five-fold cross-validation: each fold is held out once")


# -- Machine learning (17) -------------------------------------------------------------------------


def survival_tree() -> str:
    import numpy as np

    import greenwood as gw

    lung = gw.load_dataset("lung", backend="polars").drop_nulls(
        subset=["ph.ecog", "ph.karno", "wt.loss"]
    )
    formula = "Surv(time, status) ~ age + sex + ph.ecog + ph.karno + wt.loss"
    tree = gw.SurvivalTree(max_depth=2, random_state=0).fit(formula, data=lung)
    names = list(tree.feature_names_in_)
    x = lung.select(names).to_numpy()
    grid = np.asarray(tree.event_times_, dtype=float)
    everyone = gw.KaplanMeier().fit("Surv(time, status)", data=lung).to_frame(format="polars")

    def side(feature: int, thr: float, left: bool) -> str:
        name = names[feature]
        if name == "sex":
            return "male" if left else "female"
        whole = np.all(x[:, feature] == np.round(x[:, feature]))
        if whole and abs(thr * 2 - round(thr * 2)) < 1e-9 and round(thr * 2) % 2 == 1:
            return f"{name} ≤ {math.floor(thr)}" if left else f"{name} ≥ {math.ceil(thr)}"
        return f"{name} ≤ {thr:g}" if left else f"{name} > {thr:g}"

    root = tree._root  # pyright: ignore[reportPrivateUsage]
    assert root.left is not None and root.right is not None
    rows = np.ones(len(x), dtype=bool)
    go_left = x[:, root.feature] <= root.threshold
    level1 = [(root.left, rows & go_left, True), (root.right, rows & ~go_left, False)]
    centers1 = [190, 530]
    leaf_x = [100, 280, 440, 620]
    parts = [
        g(
            box(
                250, 20, 220, 52, f"All subjects ({rows.sum()})", f"split on {names[root.feature]}"
            ),
            key="l0 l1 l2 l3",
            cls="gw-rise",
            t=0.1,
        )
    ]
    t_end = float(grid.max())
    XS = [lin(0, t_end, c - 64, c + 64) for c in leaf_x]
    Ym = lin(0, 1, 314, 240)
    ref = steps(
        list(
            zip(
                [0.0, *everyone["time"].to_list()],
                [1.0, *everyone["estimate"].to_list()],
                strict=True,
            )
        ),
        t_end,
    )
    # The overall curve runs past the last event time any leaf has.
    ref = [(min(t, t_end), v) for t, v in ref]
    for i, (node, mask, is_left) in enumerate(level1):
        assert node.left is not None and node.right is not None
        cx = centers1[i]
        keys = f"l{2 * i} l{2 * i + 1}"
        parts.append(g(line(360, 72, cx, 112, "muted", 1.6), key=keys, cls="gw-fade", t=0.3))
        parts.append(
            g(
                box(
                    cx - 105,
                    112,
                    210,
                    52,
                    f"{side(root.feature, root.threshold, is_left)} ({mask.sum()})",
                    f"split on {names[node.feature]}",
                ),
                key=keys,
                cls="gw-rise",
                t=0.4,
            )
        )
        sub_left = x[:, node.feature] <= node.threshold
        for c, (leaf, leaf_mask, leaf_is_left) in enumerate(
            ((node.left, mask & sub_left, True), (node.right, mask & ~sub_left, False))
        ):
            n = 2 * i + c
            lx = leaf_x[n]
            assert leaf.survival is not None
            X = XS[n]
            curve = steps(
                list(
                    zip(
                        [0.0, *grid.tolist()],
                        [1.0, *np.asarray(leaf.survival).tolist()],
                        strict=True,
                    )
                ),
                t_end,
            )
            s365 = float(np.asarray(leaf.survival)[grid <= 365][-1])
            parts.append(g(line(cx, 164, lx, 206, "muted", 1.6), key=f"l{n}", cls="gw-fade", t=0.6))
            parts.append(
                g(
                    [
                        hit(lx - 72, 200, 144, 150),
                        text(
                            lx,
                            222,
                            f"{side(node.feature, node.threshold, leaf_is_left)} "
                            f"({leaf_mask.sum()})",
                            size=13,
                            anchor="middle",
                            cls="t-bold",
                        ),
                        rect(lx - 70, 232, 140, 88, "box", rx=6),
                        path(
                            polyline([(X(t), Ym(s)) for t, s in ref]),
                            "muted",
                            1.4,
                            ' stroke-dasharray="4 3"',
                        ),
                        path(
                            polyline([(X(t), Ym(s)) for t, s in curve]),
                            "event-line gw-draw",
                            2.5,
                            drawn(0.8 + 0.15 * n, 0.8),
                        ),
                        text(
                            lx,
                            338,
                            f"S(1 year) = {s365:.2f}",
                            size=12.5,
                            anchor="middle",
                            cls="t-muted",
                        ),
                    ],
                    hover=f"l{n}",
                )
            )
    parts += [
        legend(
            [("line-event", "The leaf's Kaplan-Meier curve"), ("dashed", "All subjects")], 20, 372
        ),
        hint(470, 372, "Hover a leaf to trace its path."),
    ]
    return svg(
        720,
        384,
        "\n".join(parts),
        "A depth-two survival tree on the lung data, with each leaf's Kaplan-Meier curve",
    )


def forest() -> str:
    parts = [g(box(20, 122, 120, 66, "Training data", "n subjects"), cls="gw-rise", t=0.1)]
    ys = [40, 130, 220]
    for i, y in enumerate(ys):
        cy = y + 25
        tree_nodes = [(420, cy - 16), (398, cy + 4), (442, cy + 4), (388, cy + 22), (408, cy + 22)]
        edges = [(0, 1), (0, 2), (1, 3), (1, 4)]
        glyph = [line(*tree_nodes[a], *tree_nodes[b], "muted", 1.5) for a, b in edges]
        glyph += [
            f'<circle cx="{px}" cy="{py}" r="5" class="node" stroke-width="1.5"/>'
            for px, py in tree_nodes
        ]
        parts += [
            g(arrow(140, 155, 188, cy), cls="gw-fade", t=0.3),
            g(
                box(190, y, 140, 50, f"Bootstrap sample {i + 1}", "≈ 63% of subjects"),
                cls="gw-rise",
                t=0.4 + 0.1 * i,
            ),
            g(arrow(332, cy, 372, cy), cls="gw-fade", t=0.7 + 0.1 * i),
            g(glyph, cls="gw-rise", t=0.8 + 0.1 * i),
            g(arrow(462, cy, 518, 125 + 30 * i), cls="gw-fade", t=1.1),
        ]
    parts.append(text(420, 300, "⋮", size=18, anchor="middle", cls="t-muted"))
    X = lin(0, 1, 546, 690)
    Y = lin(0, 2.2, 206, 146)
    ts = [i / 40 for i in range(41)]
    cs = [0.6, 1.0, 1.5]
    curves = [path(polyline([(X(t), Y(c * t**1.3)) for t in ts]), "muted", 1.3) for c in cs]
    avg = path(
        polyline([(X(t), Y(sum(cs) / 3 * t**1.3)) for t in ts]),
        "event-line gw-draw",
        3,
        drawn(1.6, 0.7),
    )
    parts += [
        g(
            [
                rect(520, 92, 190, 126, "box", rx=10, sw=1.5),
                text(615, 114, "Average the trees'", size=14, anchor="middle", cls="t-bold"),
                text(615, 132, "cumulative hazards", size=14, anchor="middle", cls="t-bold"),
                line(546, 206, 690, 206, "muted", 1.2),
                *curves,
            ],
            cls="gw-rise",
            t=1.3,
        ),
        avg,
        text(260, 300, "the other ≈ 37% are", size=12.5, anchor="middle", cls="t-muted"),
        text(260, 316, "out of bag", size=12.5, anchor="middle", cls="t-muted"),
        text(615, 244, "one curve per tree, and", size=12.5, anchor="middle", cls="t-muted"),
        text(615, 260, "their average", size=12.5, anchor="middle", cls="t-muted"),
        text(
            420, 330, "random covariates at each split", size=12.5, anchor="middle", cls="t-muted"
        ),
    ]
    return svg(
        720,
        340,
        "\n".join(parts),
        "A random survival forest: trees grown on bootstrap samples, their cumulative hazards "
        "averaged",
    )


FIGURES: dict[str, Callable[[], str]] = {
    "follow_up": follow_up,
    "kinds": kinds,
    "flow": flow,
    "km_swimmer": km_swimmer,
    "km_curve": km_curve,
    "pipeline": pipeline,
    "backends": backends,
    "logrank": logrank,
    "gp_weights": gp_weights,
    "ph": ph,
    "partial_likelihood": partial_likelihood,
    "immortal": immortal,
    "tvc_risk_sets": tvc_risk_sets,
    "split_episodes": split_episodes_fig,
    "aft_ph": aft_ph,
    "hazard_shapes": hazard_shapes,
    "threshold": threshold,
    "delayed_entry": delayed_entry,
    "pem_split": pem_split,
    "competing": competing,
    "cif_stack": cif_stack,
    "risk_sets": risk_sets,
    "illness_death": illness_death,
    "ms_rows": ms_rows,
    "recurrent": recurrent,
    "concordance_pairs": concordance_pairs,
    "brier_weights": brier_weights,
    "cv_folds": cv_folds,
    "survival_tree": survival_tree,
    "forest": forest,
}


# Which page holds which figure.
PAGES: dict[str, list[str]] = {
    "00-get-started.qmd": ["pipeline"],
    "03-survival-data.qmd": ["follow_up", "kinds", "flow"],
    "04-data-sources.qmd": ["backends"],
    "05-kaplan-meier.qmd": ["km_swimmer", "km_curve"],
    "06-comparing-groups.qmd": ["logrank", "gp_weights"],
    "08-cox-regression.qmd": ["ph", "partial_likelihood", "immortal", "tvc_risk_sets"],
    "10-time-varying-covariates.qmd": ["split_episodes"],
    "11-parametric-models.qmd": ["aft_ph", "hazard_shapes", "threshold", "delayed_entry"],
    "12-piecewise-exponential.qmd": ["pem_split"],
    "13-competing-risks.qmd": ["competing", "cif_stack", "risk_sets"],
    "14-multi-state.qmd": ["illness_death", "ms_rows"],
    "15-recurrent-events.qmd": ["recurrent"],
    "16-prediction-performance.qmd": ["concordance_pairs", "brier_weights", "cv_folds"],
    "17-machine-learning.qmd": ["survival_tree", "forest"],
}

# The Quarto figure label of each figure.
LABELS = {
    "follow_up": "fig-follow-up",
    "kinds": "fig-kinds",
    "flow": "fig-ways",
    "km_swimmer": "fig-km-patients",
    "km_curve": "fig-km-curve",
    "pipeline": "fig-pipeline",
    "backends": "fig-backends",
    "logrank": "fig-logrank",
    "gp_weights": "fig-weights",
    "ph": "fig-ph",
    "partial_likelihood": "fig-partial-likelihood",
    "immortal": "fig-immortal-time",
    "tvc_risk_sets": "fig-tvc-risk-sets",
    "split_episodes": "fig-split-episodes",
    "aft_ph": "fig-aft-ph",
    "hazard_shapes": "fig-hazard-shapes",
    "threshold": "fig-threshold",
    "delayed_entry": "fig-delayed-entry",
    "pem_split": "fig-pem",
    "competing": "fig-competing",
    "cif_stack": "fig-cif-stack",
    "risk_sets": "fig-risk-sets",
    "illness_death": "fig-illness-death",
    "ms_rows": "fig-ms-rows",
    "recurrent": "fig-recurrent",
    "concordance_pairs": "fig-concordance",
    "brier_weights": "fig-brier",
    "cv_folds": "fig-cv-folds",
    "survival_tree": "fig-tree",
    "forest": "fig-forest",
}

# One support block per page: the style, and (since the figures animated) the script after it.
_SUPPORT_BLOCK = re.compile(
    re.escape(FENCE)
    + r"\{=html\}\n<style>\n\.gw-fig .*?</style>\n(?:<script>\n.*?</script>\n)?"
    + re.escape(FENCE),
    re.S,
)


def _figure_block(label: str) -> re.Pattern[str]:
    """The raw-HTML part of a `::: {#label}` figure: from its html fence to the closing fence."""
    return re.compile(
        r"(::: \{#" + re.escape(label) + r"\}\n" + re.escape(FENCE) + r"\{=html\}\n)"
        r"<div class=\"gw-fig\">\n.*?\n</div>\n(" + re.escape(FENCE) + r")",
        re.S,
    )


def render_page(text: str, names: list[str], cache: dict[str, str]) -> str:
    """Return `text` with its support block and the named figures regenerated."""
    support = f"{FENCE}{{=html}}\n{STYLE}\n{SCRIPT}\n{FENCE}"
    text, n = _SUPPORT_BLOCK.subn(lambda _: support, text)
    if n != 1:
        raise ValueError("Expected exactly one figure support block.")
    for name in names:
        svg_text = cache.setdefault(name, FIGURES[name]())
        pattern = _figure_block(LABELS[name])
        text, n = pattern.subn(
            lambda m, s=svg_text: f'{m.group(1)}<div class="gw-fig">\n{s}\n</div>\n{m.group(2)}',
            text,
        )
        if n != 1:
            raise ValueError(f"Expected exactly one figure block labelled {LABELS[name]!r}.")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--check", action="store_true", help="fail if any page is out of date")
    parser.add_argument("--preview", type=pathlib.Path, help="also write a standalone HTML preview")
    args = parser.parse_args()

    cache: dict[str, str] = {}
    stale: list[str] = []
    for page, names in PAGES.items():
        path_ = GUIDE / page
        before = path_.read_text()
        after = render_page(before, names, cache)
        if after != before:
            stale.append(page)
            if not args.check:
                path_.write_text(after)
    if args.preview:
        blocks = "".join(
            f"<h3>{name}</h3><div class='gw-fig'>{cache.get(name) or make()}</div>"
            for name, make in FIGURES.items()
        )
        toggle = (
            "<button onclick=\"document.body.classList.toggle('quarto-dark');"
            "document.body.style.background=document.body.classList.contains('quarto-dark')"
            "?'#1a1a1a':'';document.body.style.color=document.body.classList.contains("
            "'quarto-dark')?'#ddd':''\">Toggle dark</button>"
        )
        args.preview.write_text(
            "<!doctype html><html><head><meta charset='utf-8'>" + STYLE + "</head>"
            "<body class='quarto-light' style='max-width:760px;margin:2rem auto;"
            "font-family:system-ui'>" + toggle + blocks + SCRIPT + "</body></html>"
        )
    if args.check:
        if stale:
            print("Out of date: " + ", ".join(stale) + ". Run without --check to update.")
            return 1
        print("All guide figures are up to date.")
        return 0
    print("Updated: " + ", ".join(stale) if stale else "Nothing to update.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
