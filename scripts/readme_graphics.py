#!/usr/bin/env python3
# ruff: noqa: E501 (the SVG markup reads best a line per element)
"""Draws the README's figures into `assets/readme/`, a light and a dark SVG of each, and the docs
site's animated hero logo into `python/assets/homepage/`.

A README image can't run a script, but it does play the CSS animations in its own <style>, so
that's all these use (with system fonts, since it can't load any). Every curve, band and number
is from a fit Greenwood makes here, and the Python-and-R figure runs the same analysis in the R
package to compare them. Every animation finishes on (or loops back to) the still picture, so
with reduced motion (or wherever nothing animates) the figures are complete as they stand.

Run it from the repository root after changing anything here (it needs R for the comparison):

    .venv/bin/python scripts/readme_graphics.py

or name the figures to draw just those (`site-logo` needs no R):

    .venv/bin/python scripts/readme_graphics.py site-logo
"""

from __future__ import annotations

import math
import subprocess
import sys
import warnings
from functools import cache
from html import escape
from pathlib import Path

import contourpy
import numpy as np
import polars as pl
from PIL import Image

import greenwood as gw
from greenwood.viz._schoenfeld import _prepare_schoenfeld_data

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "readme"
SITE_OUT = ROOT / "python" / "assets" / "homepage"
LOGO_PNG = ROOT / "python" / "assets" / "logo-light.png"

SANS = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"
NBSP = " "

THEMES = {
    "light": {
        "ink": "#1f2328",
        "muted": "#656d76",
        "faint": "#8c959f",
        "panel": "#ffffff",
        "surface": "#f6f8fa",
        "border": "#d8dee4",
        "green": "#05910e",
        "wood": "#8d5c00",
        "blue": "#2f6fc0",
        "plum": "#8250df",
        "logo_green": "#05910e",
        "logo_wood": "#8d5c00",
        "halo": "#ffffff",
        "str": "#0a3069",
    },
    "dark": {
        "ink": "#e6edf3",
        "muted": "#8b949e",
        "faint": "#6e7681",
        "panel": "#0d1117",
        "surface": "#161b22",
        "border": "#30363d",
        "green": "#4cc35a",
        "wood": "#d9a24c",
        "blue": "#79a6f2",
        "plum": "#c297ff",
        "logo_green": "#3fbf4c",
        "logo_wood": "#d39a3e",
        "halo": "#0d1117",
        "str": "#a5d6ff",
    },
}

# What every figure's animations are built from. `.draw` strokes a path in (it needs
# pathLength="1"), and `--t` and `--d` set when and for how long.
BASE_CSS = f"""
text {{ font-family: {SANS}; }}
.mono {{ font-family: {MONO}; }}
.draw {{ stroke-dasharray: 1 2; animation: draw var(--d, 0.6s) cubic-bezier(0.65, 0, 0.35, 1) var(--t, 0s) both; }}
@keyframes draw {{ from {{ stroke-dashoffset: 1.01; }} to {{ stroke-dashoffset: 0; }} }}
.rise {{ animation: rise 0.7s cubic-bezier(0.2, 0.8, 0.2, 1) var(--t, 0s) both; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(8px); }} }}
.fade {{ animation: fade 0.8s ease-out var(--t, 0s) both; }}
@keyframes fade {{ from {{ opacity: 0; }} }}
.loop {{ animation: var(--k) var(--c) linear infinite; }}
"""
STILL_CSS = "@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }\n"


def num(v: float) -> str:
    return f"{float(v):.1f}".rstrip("0").rstrip(".")


def svg(
    t: dict, width: int, height: int, title: str, css: str, defs: list[str], body: list[str]
) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">\n'
        f"<title>{escape(title)}</title>\n"
        f"<style>{BASE_CSS}{css}{STILL_CSS}</style>\n"
        f"<defs>{''.join(defs)}</defs>\n"
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="14" '
        f'fill="{t["panel"]}" stroke="{t["border"]}"/>\n' + "\n".join(body) + "\n</svg>\n"
    )


def keyframes(name: str, cycle: float, stops: list[tuple[float, str]]) -> str:
    """A @keyframes rule from (seconds into the cycle, declarations) pairs."""
    body = " ".join(f"{min(100, max(0, 100 * s / cycle)):.2f}% {{ {css} }}" for s, css in stops)
    return f"@keyframes {name} {{ {body} }}\n"


def shown(
    name: str,
    cycle: float,
    spans: list[tuple[float, float]],
    fade: float = 0.4,
    prop: str = "opacity",
) -> str:
    """Keyframes showing a thing over each (on, off) span of the cycle and hiding it the rest of
    the time. (A <tspan> can't fade by its opacity, so `prop` can be "fill-opacity" instead.)"""
    off_, on_ = f"{prop}: 0;", f"{prop}: 1;"
    stops = [(0.0, off_)]
    for on, off in spans:
        stops += [(max(0, on - fade), off_), (on, on_), (off, on_), (min(cycle, off + fade), off_)]
    stops.append((cycle, off_))
    return keyframes(name, cycle, stops)


def traced(name: str, cycle: float, on: float, done: float, off: float, fade: float = 0.4) -> str:
    """Keyframes drawing a `.draw` path in from `on` to `done`, then fading it out at `off`."""
    return keyframes(
        name,
        cycle,
        [
            (0, "stroke-dashoffset: 1.01; opacity: 1;"),
            (on, "stroke-dashoffset: 1.01; opacity: 1;"),
            (done, "stroke-dashoffset: 0; opacity: 1;"),
            (off, "stroke-dashoffset: 0; opacity: 1;"),
            (off + fade, "stroke-dashoffset: 0; opacity: 0;"),
            (cycle, "stroke-dashoffset: 0; opacity: 0;"),
        ],
    )


def looped(name: str, cycle: float) -> str:
    """The style attribute running a `.loop` element on keyframes `name`."""
    return f'style="--k:{name};--c:{cycle}s"'


class Scale:
    """A linear map from data to pixels."""

    def __init__(self, lo: float, hi: float, a: float, b: float):
        self.lo, self.hi, self.a, self.b = lo, hi, a, b

    def __call__(self, v):
        return self.a + (np.asarray(v, dtype=float) - self.lo) / (self.hi - self.lo) * (
            self.b - self.a
        )


def line(xs, ys) -> str:
    """A polyline's path."""
    return "M" + " L".join(f"{num(x)},{num(y)}" for x, y in zip(xs, ys, strict=True))


def area(xs, lower, upper) -> str:
    """The path of the region between two curves."""
    top = " L".join(f"{num(x)},{num(y)}" for x, y in zip(xs, upper, strict=True))
    bottom = " L".join(f"{num(x)},{num(y)}" for x, y in zip(xs[::-1], lower[::-1], strict=True))
    return f"M{top} L{bottom}Z"


def stepped(x, *ys, end: float):
    """The corners of a right-continuous step function that starts at x[0] and runs to `end`,
    for line() and area(): the x's, then each of `ys` held over its step."""
    x = np.asarray(x, dtype=float)
    xs = np.empty(2 * x.size)
    xs[0::2], xs[1::2] = x, np.append(x[1:], end)
    return (xs, *(np.repeat(np.asarray(y, dtype=float), 2) for y in ys))


def dots(xs, ys, r: float) -> str:
    """Circles at the points, as one path (much smaller than a <circle> each)."""
    return "".join(
        f"M{num(x - r)},{num(y)}a{r},{r} 0 1 0 {2 * r},0a{r},{r} 0 1 0 {-2 * r},0"
        for x, y in zip(xs, ys, strict=True)
    )


def ticks(xs, ys, h: float) -> str:
    """Censoring marks: a short vertical tick at each point, as one path."""
    return "".join(f"M{num(x)},{num(y - h)}v{num(2 * h)}" for x, y in zip(xs, ys, strict=True))


def code(
    t: dict,
    x: float,
    y: float,
    size: float,
    runs,
    fill: str | None = None,
    extra: str = "",
    cls: str = "mono",
) -> str:
    """A line of monospace text (its spaces kept) from (color key or None, text) runs."""
    spans = "".join(
        escape(text.replace(" ", NBSP))
        if key is None
        else f'<tspan fill="{t[key]}">{escape(text.replace(" ", NBSP))}</tspan>'
        for key, text in runs
    )
    return f'<text class="{cls}" x="{num(x)}" y="{num(y)}" font-size="{size}" fill="{fill or t["ink"]}"{extra}>{spans}</text>'


def window(t: dict, x: float, y: float, w: float, h: float) -> list[str]:
    """A rounded inset panel."""
    return [
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="10" fill="{t["surface"]}" stroke="{t["border"]}"/>'
    ]


def header(t: dict, title: str, note: str) -> list[str]:
    return [
        f'<text class="fade" x="32" y="42" font-size="17" font-weight="650" fill="{t["ink"]}">{escape(title)}</text>',
        f'<text class="fade" x="928" y="42" text-anchor="end" font-size="13" fill="{t["muted"]}">{escape(note)}</text>',
    ]


def frame(df) -> dict[str, np.ndarray]:
    """A Polars frame's columns as NumPy arrays."""
    return {c: df[c].to_numpy() for c in df.columns}


def km_strata(km) -> dict[str, dict[str, np.ndarray]]:
    """Each stratum's curve, starting from (0, 1), with its band and its censoring times."""
    d = frame(gw.tidy(km, format="polars"))
    out = {}
    for s in dict.fromkeys(d["strata"]):
        m = d["strata"] == s
        est = d["estimate"][m]
        lo = np.where(np.isnan(d["conf_low"][m]), est, d["conf_low"][m])
        hi = np.where(np.isnan(d["conf_high"][m]), est, d["conf_high"][m])
        cens = d["n_censor"][m] > 0
        out[str(s)] = {
            "time": np.append(0.0, d["time"][m]),
            "surv": np.append(1.0, est),
            "low": np.append(1.0, lo),
            "high": np.append(1.0, hi),
            "cens_time": d["time"][m][cens],
            "cens_surv": est[cens],
        }
    return out


def quiet():
    """Fits here are on small or toy data, so the warnings some raise aren't news."""
    warnings.simplefilter("ignore")


# ── The wordmark, traced from the logo ───────────────────────────────────────────────────────


def _simplify(p: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker on an open polyline."""
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    ab = b - a
    norm = math.hypot(*ab)
    d = (
        np.abs(np.cross(ab, p - a)) / norm
        if norm > 0
        else np.hypot(*(p - a).T)  # (a closed loop's ends meet)
    )
    i = int(np.argmax(d))
    if d[i] <= eps:
        return np.array([a, b])
    return np.vstack([_simplify(p[: i + 1], eps)[:-1], _simplify(p[i:], eps)])


@cache
def wordmark() -> tuple[list[tuple[str, float]], list[tuple[str, float]], tuple[float, ...]]:
    """The logo's two words as outlines, traced from its PNG: ("Green" contours, "wood"
    contours, bounding box), each contour a closed path and its length, in the PNG's pixels."""
    rgba = np.asarray(Image.open(LOGO_PNG).convert("RGBA"), dtype=float) / 255
    alpha = rgba[..., 3]
    is_green = rgba[..., 1] > rgba[..., 0]
    words = []
    xs, ys = [], []
    for mask in (alpha * is_green, alpha * ~is_green):
        z = np.pad(mask, 2)
        contours = []
        for c in contourpy.contour_generator(z=z).lines(0.5):
            c = np.asarray(c) - 2
            if len(c) < 8:
                continue
            # (Split each loop in two, so the simplifier has two distinct ends to work from)
            h = len(c) // 2
            p = np.vstack([_simplify(c[: h + 1], 0.3)[:-1], _simplify(c[h:], 0.3)])
            length = float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
            contours.append(("M" + " L".join(f"{num(x)},{num(y)}" for x, y in p) + "Z", length))
            xs += [p[:, 0].min(), p[:, 0].max()]
            ys += [p[:, 1].min(), p[:, 1].max()]
        words.append(contours)
    return words[0], words[1], (min(xs), min(ys), max(xs), max(ys))


# ── The hero: the wordmark over a cascade of survival curves ────────────────────────────────


@cache
def hero_curves():
    """Kaplan-Meier curves from the bundled datasets, each with its time scaled to 0..1."""
    fits = [
        ("lung", "Surv(time, status) ~ sex"),
        ("veteran", "Surv(time, status) ~ celltype"),
        ("pbc", "Surv(time, status == 2) ~ trt"),
        ("ovarian", "Surv(futime, fustat) ~ rx"),
        ("mgus2", "Surv(futime, death) ~ sex"),
        ("e1684", "Surv(FAILTIME, FAILCENS) ~ TRT"),
    ]
    curves = []
    for name, formula in fits:
        data = gw.load_dataset(name)
        strata = km_strata(gw.KaplanMeier().fit(formula, data=data))
        span = max(float(s["time"].max()) for s in strata.values())
        for s in strata.values():
            curves.append((s["time"] / span, s["surv"], s["cens_time"] / span, s["cens_surv"]))
    return curves


def hero(t: dict) -> str:
    W, H = 960, 360
    green, wood, (bx0, by0, bx1, by1) = wordmark()
    s = 430 / (bx1 - bx0)
    ox, oy = 480 - (bx0 + bx1) / 2 * s, 40 - by0 * s
    cycle = 18.0

    css = ""
    defs = [
        '<radialGradient id="hush" gradientUnits="userSpaceOnUse" cx="480" cy="170" r="560" '
        'gradientTransform="translate(480 170) scale(1 0.5) translate(-480 -170)">'
        '<stop offset="0.34" stop-color="#000"/><stop offset="0.86" stop-color="#fff"/></radialGradient>',
        f'<mask id="clearing"><rect width="{W}" height="{H}" fill="url(#hush)"/></mask>',
        f'<clipPath id="panel"><rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="13"/></clipPath>',
    ]
    body = ['<g clip-path="url(#panel)" mask="url(#clearing)">']
    curves = hero_curves()
    sx = Scale(0, 1, -10, W + 10)
    sy = Scale(0, 1, H - 18, 22)
    colors = ("green", "wood", "blue", "plum")
    for k, (tt, ss, ct, cs) in enumerate(curves):
        color = t[colors[k % len(colors)] if k % 3 else colors[k % 2]]
        xs, ys = stepped(sx(tt), sy(ss), end=float(sx(tt[-1])))
        at = 0.15 + 0.11 * k
        body.append(
            f'<path class="draw" pathLength="1" d="{line(xs, ys)}" fill="none" stroke="{color}" stroke-width="1.7" '
            f'stroke-opacity="0.55" stroke-linejoin="round" style="--t:{at:.2f}s;--d:2.6s"/>'
        )
        body.append(
            f'<path class="fade" d="{ticks(sx(ct), sy(cs), 3.2)}" stroke="{color}" stroke-opacity="0.5" stroke-width="1.2" '
            f'style="--t:{at + 2.3:.2f}s"/>'
        )
        # (Then a curve at a time lights up, for a moment each)
        name = f"lit{k}"
        on = 4.0 + k * (cycle - 4.0) / len(curves)
        css += shown(name, cycle, [(on, on + 1.4)], fade=0.6)
        body.append(
            f'<path class="loop" opacity="0" d="{line(xs, ys)}" fill="none" stroke="{color}" stroke-width="2.6" '
            f'stroke-linejoin="round" {looped(name, cycle)}/>'
        )
    body.append("</g>")

    # The wordmark: each outline drawn in (over a halo that keeps the curves off it), then filled
    body.append(
        f'<g transform="translate({num(ox)} {num(oy)}) scale({s:.4f})" stroke-linejoin="round" stroke-linecap="round">'
    )
    for i, (word, key) in enumerate(((green, "logo_green"), (wood, "logo_wood"))):
        body.append(
            f'<path class="fade" d="{"".join(d for d, _ in word)}" fill="{t[key]}" fill-rule="evenodd" '
            f'stroke="{t["halo"]}" stroke-width="16" paint-order="stroke" style="--t:{1.5 + 0.25 * i:.2f}s"/>'
        )
    order = [(d, n, "logo_green") for d, n in green] + [(d, n, "logo_wood") for d, n in wood]
    for i, (d, length, key) in enumerate(order):
        body.append(
            f'<path class="draw" pathLength="1" d="{d}" fill="none" stroke="{t[key]}" stroke-width="3.2" '
            f'style="--t:{0.2 + i * 0.07:.2f}s;--d:{0.5 + length / 2400:.2f}s"/>'
        )
    body.append("</g>")

    top = oy + by1 * s
    body.append(
        f'<text class="rise" x="480" y="{num(top + 42)}" text-anchor="middle" font-size="19.5" font-weight="500" '
        f'fill="{t["muted"]}" style="--t:1.8s">Survival analysis for Python and R, with one API in both</text>'
    )
    facts = [
        ("24", "estimators"),
        ("7", "hypothesis tests"),
        ("15", "accuracy metrics"),
        ("8", "kinds of plot"),
    ]
    spans = f'<tspan fill="{t["faint"]}">{NBSP * 2}·{NBSP * 2}</tspan>'.join(
        f'<tspan fill="{t["green"]}" font-weight="700">{escape(a)}</tspan>{NBSP}{escape(b)}'
        for a, b in facts
    )
    body.append(
        f'<text class="rise" x="480" y="{num(top + 80)}" text-anchor="middle" font-size="14.5" font-weight="550" '
        f'fill="{t["ink"]}" style="--t:2.0s">{spans}</text>'
    )
    pills = [
        [("green", "$ "), (None, "pip install greenwood")],
        [("wood", "> "), (None, "pak::pak("), ("str", '"rich-iannone/greenwood/r"'), (None, ")")],
    ]
    widths = [sum(len(s) for _, s in p) * 8.1 + 40 for p in pills]
    gap = 14
    x = 480 - (sum(widths) + gap) / 2
    for i, (p, w) in enumerate(zip(pills, widths, strict=True)):
        body.append(
            f'<g class="rise" style="--t:{2.2 + 0.12 * i:.2f}s"><rect x="{num(x)}" y="{num(top + 102)}" width="{num(w)}" height="34" rx="17" '
            f'fill="{t["surface"]}" stroke="{t["border"]}"/>'
            + code(t, x + w / 2, top + 124, 13.5, p, extra=' text-anchor="middle"')
            + "</g>"
        )
        x += w + gap
    title = (
        "Greenwood: survival analysis for Python and R, with one API in both. 24 estimators, 7 hypothesis "
        "tests, 15 accuracy metrics and 8 kinds of plot. pip install greenwood, or "
        'pak::pak("rich-iannone/greenwood/r") in R.'
    )
    return svg(t, W, H, title, css, defs, body)


# ── The docs site's hero logo: the wordmark, with a survival curve stepping out beneath it ──────


def site_logo(t: dict) -> str:
    """The wordmark on a clear background (the page's own shows through), its outlines drawn in
    and then filled, while the lung dataset's Kaplan-Meier curve steps down under the letters."""
    green, wood, (bx0, by0, bx1, by1) = wordmark()
    pad = 14
    x0, y0, x1, y1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + 100
    W, H = x1 - x0, y1 - y0

    defs = [
        f'<linearGradient id="grain" gradientUnits="userSpaceOnUse" x1="{num(bx0)}" x2="{num(bx1)}" y1="0" y2="0">'
        f'<stop offset="0.45" stop-color="{t["logo_green"]}"/><stop offset="0.6" stop-color="{t["logo_wood"]}"/></linearGradient>'
    ]
    body = ['<g stroke-linejoin="round" stroke-linecap="round">']
    for i, (word, key) in enumerate(((green, "logo_green"), (wood, "logo_wood"))):
        body.append(
            f'<path class="fade" d="{"".join(d for d, _ in word)}" fill="{t[key]}" fill-rule="evenodd" '
            f'style="--t:{1.3 + 0.25 * i:.2f}s"/>'
        )
    order = [(d, n, "logo_green") for d, n in green] + [(d, n, "logo_wood") for d, n in wood]
    for i, (d, length, key) in enumerate(order):
        body.append(
            f'<path class="draw" pathLength="1" d="{d}" fill="none" stroke="{t[key]}" stroke-width="3" '
            f'style="--t:{0.1 + i * 0.06:.2f}s;--d:{0.45 + length / 2600:.2f}s"/>'
        )
    body.append("</g>")

    # The curve: all of the lung dataset's patients, from the G's left edge to the d's right one
    lung = gw.load_dataset("lung")
    s = km_strata(gw.KaplanMeier().fit("Surv(time, status) ~ 1", data=lung))["all"]
    span = float(s["time"].max())
    sx = Scale(0, span, bx0 + 4, bx1 - 4)
    sy = Scale(0, 1, by1 + 92, by1 + 24)
    xs, ys = stepped(sx(s["time"]), sy(s["surv"]), end=float(sx(span)))
    xb, lo, hi = stepped(sx(s["time"]), sy(s["low"]), sy(s["high"]), end=float(sx(span)))
    body += [
        f'<path class="fade" d="{area(xb, lo, hi)}" fill="url(#grain)" fill-opacity="0.14" style="--t:2.6s"/>',
        f'<path class="draw" pathLength="1" d="{line(xs, ys)}" fill="none" stroke="url(#grain)" stroke-width="4" '
        f'stroke-linejoin="round" style="--t:1.0s;--d:2.2s"/>',
        f'<path class="fade" d="{ticks(sx(s["cens_time"]), sy(s["cens_surv"]), 5)}" stroke="url(#grain)" '
        f'stroke-width="2.4" stroke-opacity="0.7" style="--t:2.9s"/>',
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{num(x0)} {num(y0)} {num(W)} {num(H)}" '
        f'role="img" aria-label="Greenwood">\n<title>Greenwood</title>\n'
        f"<style>{BASE_CSS}{STILL_CSS}</style>\n<defs>{''.join(defs)}</defs>\n"
        + "\n".join(body)
        + "\n</svg>\n"
    )


# ── Survival curves, and what they say ───────────────────────────────────────────────────────


@cache
def lung_analysis():
    lung = gw.load_dataset("lung")
    km = gw.KaplanMeier().fit("Surv(time, status) ~ sex", data=lung)
    med = frame(km.median(format="polars"))
    test = gw.logrank_test("Surv(time, status) ~ sex", data=lung)
    cox = gw.CoxPH().fit("Surv(time, status) ~ age + sex", data=lung)
    hr = frame(gw.tidy(cox, exponentiate=True, format="polars"))
    risk = frame(gw.get_risk_table_frame(km, times=[0, 200, 400, 600, 800, 1000]))
    return lung, km, med, test, cox, hr, risk


def curves(t: dict) -> str:
    W, H = 960, 500
    lung, km, med, test, cox, hr, risk = lung_analysis()
    strata = km_strata(km)
    x0, x1, y0, y1 = 104, 600, 96, 342
    sx = Scale(0, 1050, x0, x1)
    sy = Scale(0, 1, y1, y0)
    cycle = 16.0
    hold = cycle - 1.2
    draw_on, band_on, cens_on, med_on, risk_on = 0.6, 3.0, 3.3, 4.2, 5.4
    groups = (("sex=1", "Men", "wood"), ("sex=2", "Women", "green"))

    css = ""
    body = header(
        t,
        "Survival curves, and what they say",
        "the lung dataset: 228 patients with advanced lung cancer",
    )
    body.append(
        code(
            t,
            32,
            70,
            12.5,
            [
                (None, "km = gw."),
                ("green", "KaplanMeier"),
                (None, "().fit("),
                ("str", '"Surv(time, status) ~ sex"'),
                (None, ", data=lung)"),
            ],
            cls="mono fade",
        )
    )

    # The axes
    for v in (0, 0.25, 0.5, 0.75, 1):
        yy = float(sy(v))
        body.append(
            f'<line x1="{x0}" y1="{num(yy)}" x2="{x1}" y2="{num(yy)}" stroke="{t["border"]}" stroke-dasharray="3 4"/>'
        )
        body.append(
            code(t, x0 - 8, yy + 4, 11, [(None, f"{v:g}")], t["faint"], ' text-anchor="end"')
        )
    days = [0, 200, 400, 600, 800, 1000]
    for d in days:
        body.append(
            code(
                t, float(sx(d)), y1 + 18, 11, [(None, str(d))], t["faint"], ' text-anchor="middle"'
            )
        )
    body.append(
        f'<text x="{x1}" y="{y1 + 34}" text-anchor="end" font-size="11" fill="{t["faint"]}">days</text>'
    )

    # Each group's curve, its band, its censoring marks, and its median
    for k, (key, _, color) in enumerate(groups):
        s = strata[key]
        end = float(sx(s["time"].max()))
        xs, ys, lo, hi = stepped(sx(s["time"]), sy(s["surv"]), sy(s["low"]), sy(s["high"]), end=end)
        css += shown(f"band{k}", cycle, [(band_on, hold)], fade=0.6)
        body.append(
            f'<path class="loop" d="{area(xs, lo, hi)}" fill="{t[color]}" fill-opacity="0.13" {looped(f"band{k}", cycle)}/>'
        )
        css += traced(f"km{k}", cycle, draw_on + 0.3 * k, draw_on + 0.3 * k + 2.2, hold)
        body.append(
            f'<path class="draw loop" pathLength="1" d="{line(xs, ys)}" fill="none" stroke="{t[color]}" stroke-width="2.4" '
            f'stroke-linejoin="round" {looped(f"km{k}", cycle)}/>'
        )
        css += shown(f"cens{k}", cycle, [(cens_on, hold)])
        body.append(
            f'<path class="loop" d="{ticks(sx(s["cens_time"]), sy(s["cens_surv"]), 3.6)}" stroke="{t[color]}" stroke-width="1.4" '
            f"{looped(f'cens{k}', cycle)}/>"
        )
        m = float(med["time"][k])
        mx, my = float(sx(m)), float(sy(0.5))
        css += shown(f"med{k}", cycle, [(med_on + 0.4 * k, hold)])
        body.append(
            f'<g class="loop" {looped(f"med{k}", cycle)}>'
            f'<path d="M{num(mx)},{num(my)} V{y1}" stroke="{t[color]}" stroke-width="1.3" stroke-dasharray="3 3"/>'
            f'<circle cx="{num(mx)}" cy="{num(my)}" r="4" fill="{t["panel"]}" stroke="{t[color]}" stroke-width="2"/>'
            f'<rect x="{num(mx - 19)}" y="{y1 - 22}" width="38" height="17" rx="8.5" fill="{t["panel"]}" stroke="{t[color]}"/>'
            + code(
                t,
                mx,
                y1 - 9.5,
                10.5,
                [(None, f"{m:.0f}")],
                t[color],
                ' text-anchor="middle" font-weight="650"',
            )
            + "</g>"
        )
    css += shown("half", cycle, [(med_on, hold)])
    body.append(
        f'<path class="loop" d="M{x0},{num(sy(0.5))} H{num(sx(float(med["time"][1])))}" stroke="{t["muted"]}" stroke-width="1" '
        f'stroke-dasharray="3 3" {looped("half", cycle)}/>'
    )

    # The legend
    for k, (_, label, color) in enumerate(groups):
        lx = x1 - 150 + k * 78
        body.append(
            f'<g class="fade" style="--t:0.4s"><line x1="{lx}" y1="{y0 + 2}" x2="{lx + 16}" y2="{y0 + 2}" stroke="{t[color]}" stroke-width="2.4"/>'
            f'<text x="{lx + 22}" y="{y0 + 6}" font-size="12" fill="{t["ink"]}">{label}</text></g>'
        )

    # The numbers at risk
    ry = y1 + 62
    body.append(
        f'<text class="fade" x="32" y="{ry - 4}" font-size="11.5" font-weight="600" fill="{t["muted"]}">Number at risk</text>'
    )
    for k, (key, label, color) in enumerate(groups):
        yy = ry + 18 + 20 * k
        css += shown(f"risk{k}", cycle, [(risk_on + 0.2 * k, hold)])
        body.append(f'<g class="loop" {looped(f"risk{k}", cycle)}>')
        body.append(
            f'<text x="32" y="{yy}" font-size="12" fill="{t[color]}" font-weight="600">{label}</text>'
        )
        for d in days:
            n = int(risk["n_risk"][(risk["strata"] == key) & (risk["time"] == d)][0])
            body.append(
                code(t, float(sx(d)), yy, 11.5, [(None, str(n))], extra=' text-anchor="middle"')
            )
        body.append("</g>")

    # What the curves say, a card at a time
    cx, cw = 632, 296
    sex = hr["term"] == "sex"
    cards = [
        (
            "Median survival",
            "km.median()",
            [
                (
                    "wood",
                    "Men",
                    f"{med['time'][0]:.0f} days",
                    f"95% CI {med['conf_low'][0]:.0f} to {med['conf_high'][0]:.0f}",
                ),
                (
                    "green",
                    "Women",
                    f"{med['time'][1]:.0f} days",
                    f"95% CI {med['conf_low'][1]:.0f} to {med['conf_high'][1]:.0f}",
                ),
            ],
            med_on + 0.6,
        ),
        (
            "Log-rank test",
            "gw.logrank_test(...)",
            [
                ("ink", "χ²", f"{test.statistic:.2f}", f"on {test.df} df"),
                ("ink", "p", f"{test.p_value:.4f}", "the curves differ"),
            ],
            risk_on + 0.8,
        ),
        (
            "Cox model, age + sex",
            "gw.CoxPH()",
            [
                (
                    "green",
                    "HR",
                    f"{hr['estimate'][sex][0]:.3f}",
                    f"95% CI {hr['conf_low'][sex][0]:.3f} to {hr['conf_high'][sex][0]:.3f}",
                ),
                ("ink", "p", f"{hr['p_value'][sex][0]:.4f}", "women vs. men, adjusted for age"),
            ],
            risk_on + 2.0,
        ),
    ]
    for k, (title, call, rows, on) in enumerate(cards):
        y, ch = 64 + k * 140, 124
        css += shown(f"card{k}", cycle, [(on, hold)])
        body.append(f'<g class="loop" {looped(f"card{k}", cycle)}>')
        body += window(t, cx, y, cw, ch)
        body.append(
            f'<text x="{cx + 16}" y="{y + 24}" font-size="13.5" font-weight="650" fill="{t["ink"]}">{escape(title)}</text>'
        )
        body.append(
            code(t, cx + cw - 14, y + 24, 10.5, [(None, call)], t["muted"], ' text-anchor="end"')
        )
        body.append(
            f'<line x1="{cx + 16}" y1="{y + 36}" x2="{cx + cw - 16}" y2="{y + 36}" stroke="{t["border"]}"/>'
        )
        for j, (color, key, value, note) in enumerate(rows):
            ry_ = y + 64 + 38 * j
            body.append(
                f'<text x="{cx + 16}" y="{ry_}" font-size="12.5" font-weight="600" fill="{t[color]}">{escape(key)}</text>'
            )
            body.append(
                code(
                    t,
                    cx + 72,
                    ry_,
                    15,
                    [(None, value)],
                    t[color] if color != "ink" else t["ink"],
                    ' font-weight="650"',
                )
            )
            body.append(
                f'<text x="{cx + 72}" y="{ry_ + 16}" font-size="11" fill="{t["muted"]}">{escape(note)}</text>'
            )
        body.append("</g>")

    title = (
        "Kaplan-Meier curves for men and women in the lung dataset, drawn in with their 95% bands, censoring marks "
        f"and numbers at risk. Median survival is {med['time'][0]:.0f} days for men and {med['time'][1]:.0f} days for "
        f"women; the log-rank test gives a chi-squared of {test.statistic:.2f} (p = {test.p_value:.4f}); and a Cox "
        f"model with age gives a hazard ratio for women of {hr['estimate'][sex][0]:.3f}."
    )
    return svg(t, W, H, title, css, [], body)


# ── One analysis, two languages ──────────────────────────────────────────────────────────────

PY_CODE = [
    [("plum", "import"), (None, " greenwood "), ("plum", "as"), (None, " gw")],
    [(None, "lung = gw.load_dataset("), ("str", '"lung"'), (None, ")")],
    [(None, "km = gw."), ("green", "KaplanMeier"), (None, "().fit(")],
    [(None, "    "), ("str", '"Surv(time, status) ~ sex"'), (None, ", data=lung")],
    [(None, ")")],
    [(None, "km."), ("green", "median"), (None, "()")],
    [
        (None, "gw."),
        ("green", "logrank_test"),
        (None, "("),
        ("str", '"Surv(time, status) ~ sex"'),
        (None, ", ...)"),
    ],
    [(None, "cox = gw."), ("green", "CoxPH"), (None, "().fit(")],
    [(None, "    "), ("str", '"Surv(time, status) ~ age + sex"'), (None, ", data=lung")],
    [(None, ")")],
    [
        (None, "gw."),
        ("green", "tidy"),
        (None, "(cox, exponentiate="),
        ("plum", "True"),
        (None, ")"),
    ],
]
R_CODE = [
    [("plum", "library"), (None, "(greenwood)")],
    [("faint", "# lung comes with the package")],
    [(None, "km <- "), ("wood", "kaplan_meier"), (None, "(")],
    [(None, "  Surv(time, status) ~ sex, data = lung")],
    [(None, ")")],
    [("wood", "median"), (None, "(km)")],
    [("wood", "logrank_test"), (None, "(Surv(time, status) ~ sex, ...)")],
    [(None, "cox <- "), ("wood", "cox_ph"), (None, "(")],
    [(None, "  Surv(time, status) ~ age + sex, data = lung")],
    [(None, ")")],
    [("wood", "tidy"), (None, "(cox, exponentiate = "), ("plum", "TRUE"), (None, ")")],
]
# Which lines each step of the analysis is, and what it gives
STEPS = ((2, 5), (6, 6), (7, 10))

R_SCRIPT = r"""
suppressMessages(pkgload::load_all("r", quiet = TRUE))
km <- kaplan_meier(Surv(time, status) ~ sex, data = lung)
d <- tidy(km)
m <- median(km)
lr <- logrank_test(Surv(time, status) ~ sex, data = lung)
cox <- cox_ph(Surv(time, status) ~ age + sex, data = lung)
h <- tidy(cox, exponentiate = TRUE)
g <- glance(cox)
x <- c(d$estimate, d$std_error, d$conf_low, d$conf_high, m$time, m$conf_low, m$conf_high,
       lr$statistic, lr$p_value, h$estimate, h$std_error, h$statistic, h$p_value, h$conf_low,
       h$conf_high, g$loglik, g$aic, g$lr_statistic)
writeLines(formatC(x, digits = 17, format = "g"))
"""


def python_numbers() -> np.ndarray:
    lung, km, med, test, cox, hr, _ = lung_analysis()
    d = frame(gw.tidy(km, format="polars"))
    g = frame(gw.glance(cox, format="polars"))
    parts = [
        d["estimate"],
        d["std_error"],
        d["conf_low"],
        d["conf_high"],
        med["time"],
        med["conf_low"],
        med["conf_high"],
    ]
    parts += [[test.statistic, test.p_value]]
    parts += [
        hr[c] for c in ("estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high")
    ]
    parts += [g["loglik"][-1:], g["aic"], g["lr_statistic"]]
    return np.concatenate([np.asarray(p, dtype=float) for p in parts])


@cache
def parity() -> tuple[int, float]:
    """How many numbers the two packages give for the analysis, and the largest gap between them."""
    out = subprocess.run(
        ["Rscript", "-e", R_SCRIPT], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout
    r = np.array([float(v) for v in out.split()])
    py = python_numbers()
    if r.shape != py.shape:
        raise RuntimeError(f"R gave {r.size} numbers and Python {py.size}")
    ok = ~(np.isnan(r) & np.isnan(py))
    return int(ok.sum()), float(np.max(np.abs(r[ok] - py[ok])))


def twins(t: dict) -> str:
    W, H = 960, 520
    lung, km, med, test, cox, hr, _ = lung_analysis()
    n, gap_ = parity()
    sex = hr["term"] == "sex"
    px = (32, 492)
    pw, py0, lh = 436, 84, 20
    ph = 40 + lh * len(PY_CODE)
    cycle = 15.0
    step_on = (1.2, 4.4, 7.6)
    each = 3.2

    css = ""
    body = header(
        t, "One analysis, two languages", "the same names, the same options, the same numbers"
    )
    for i, (x, lang, color, lines) in enumerate(
        ((px[0], "Python", "green", PY_CODE), (px[1], "R", "wood", R_CODE))
    ):
        body.append(f'<g class="rise" style="--t:{0.2 + 0.1 * i:.1f}s">')
        body += window(t, x, py0 - 20, pw, ph)
        body.append(
            f'<circle cx="{x + 18}" cy="{py0 - 1}" r="4.5" fill="{t[color]}"/>'
            f'<text x="{x + 30}" y="{py0 + 3}" font-size="12.5" font-weight="650" fill="{t["ink"]}">{lang}</text>'
        )
        body.append("</g>")
        for j, runs in enumerate(lines):
            yy = py0 + 30 + lh * j
            # (The lines of the step that's running light up, on both sides at once)
            for k, (a, b) in enumerate(STEPS):
                if a <= j <= b:
                    name = f"hl{i}{j}"
                    css += shown(name, cycle, [(step_on[k], step_on[k] + each - 0.3)], fade=0.3)
                    body.append(
                        f'<rect class="loop" opacity="0" x="{x + 8}" y="{yy - 14}" width="{pw - 16}" height="{lh}" rx="4" '
                        f'fill="{t[color]}" fill-opacity="0.12" {looped(name, cycle)}/>'
                    )
            body.append(
                code(
                    t,
                    x + 18,
                    yy,
                    11.5,
                    runs,
                    extra=f' style="--t:{0.4 + 0.05 * j:.2f}s"',
                    cls="mono fade",
                )
            )

    # Each step's result, the same from both, under the code
    results = [
        (
            "Median survival",
            [("Men", f"{med['time'][0]:.0f}"), ("Women", f"{med['time'][1]:.0f}")],
            "days",
        ),
        ("Log-rank test", [("χ²", f"{test.statistic:.4f}"), ("p", f"{test.p_value:.6f}")], ""),
        (
            "Hazard ratio, women",
            [("HR", f"{hr['estimate'][sex][0]:.6f}"), ("SE", f"{hr['std_error'][sex][0]:.6f}")],
            "",
        ),
    ]
    ry, rw, rh = py0 - 20 + ph + 18, 288, 92
    for k, (label, pairs, unit) in enumerate(results):
        x = 32 + k * (rw + 12)
        body.append(f'<g class="rise" style="--t:{0.6 + 0.1 * k:.1f}s">')
        body += window(t, x, ry, rw, rh)
        body.append(
            f'<text x="{x + 14}" y="{ry + 22}" font-size="12.5" font-weight="650" fill="{t["ink"]}">{escape(label)}</text>'
        )
        if unit:
            body.append(
                f'<text x="{x + rw - 14}" y="{ry + 22}" text-anchor="end" font-size="11" fill="{t["muted"]}">{unit}</text>'
            )
        for j, (key, value) in enumerate(pairs):
            yy = ry + 48 + 26 * j
            body.append(
                f'<text x="{x + 14}" y="{yy}" font-size="11.5" fill="{t["muted"]}">{escape(key)}</text>'
            )
            body.append(code(t, x + 66, yy, 12.5, [("green", value)], extra=' font-weight="600"'))
            body.append(code(t, x + 174, yy, 12.5, [("wood", value)], extra=' font-weight="600"'))
        body.append(
            f'<text x="{x + 66}" y="{ry + rh - 4}" font-size="9.5" fill="{t["faint"]}">Python</text>'
            f'<text x="{x + 174}" y="{ry + rh - 4}" font-size="9.5" fill="{t["faint"]}">R</text>'
        )
        body.append("</g>")
        name = f"res{k}"
        css += shown(name, cycle, [(step_on[k] + 0.6, step_on[k] + each - 0.3)], fade=0.3)
        body.append(
            f'<rect class="loop" opacity="0" x="{x}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="none" '
            f'stroke="{t["green"]}" stroke-width="1.8" {looped(name, cycle)}/>'
        )
        # (A check mark for the match)
        cxm, cym = x + rw - 22, ry + rh - 26
        body.append(
            f'<g class="loop" opacity="0" {looped(name, cycle)}><circle cx="{cxm}" cy="{cym}" r="9" fill="{t["green"]}"/>'
            f'<path d="M{cxm - 4},{cym} l3,3 l5,-6" fill="none" stroke="{t["panel"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></g>'
        )

    exp = int(math.floor(math.log10(gap_))) if gap_ > 0 else 0
    gap_text = f"{gap_ / 10**exp:.1f} × 10^{exp}" if gap_ > 0 else "0"
    mant, _, power = gap_text.partition("^")
    body.append(
        f'<text class="rise" x="480" y="{ry + rh + 34}" text-anchor="middle" font-size="13" fill="{t["muted"]}" style="--t:1.0s">'
        f"The two packages give these {n:,} numbers (curves, bands, tests and coefficients), and the largest gap between them is "
        f'<tspan fill="{t["ink"]}" font-weight="650">{escape(mant)}'
        + (f'<tspan dy="-6" font-size="10">{escape(power)}</tspan>' if power else "")
        + "</tspan></text>"
    )
    H = int(ry + rh + 56)
    title = (
        "The same survival analysis of the lung dataset in Python and in R, line for line: Kaplan-Meier curves, a "
        "log-rank test and a Cox model. Each step lights up on both sides, with the same result from each: medians of "
        f"{med['time'][0]:.0f} and {med['time'][1]:.0f} days, a chi-squared of {test.statistic:.4f}, and a hazard ratio "
        f"of {hr['estimate'][sex][0]:.6f}. Across all {n:,} numbers the analysis gives, the largest gap between the two "
        f"packages is {gap_:.1e}."
    )
    return svg(t, W, H, title, css, [], body)


# ── Every part of a survival analysis ────────────────────────────────────────────────────────

TILES = (
    ("Kaplan-Meier", "KaplanMeier()", "kaplan_meier()", "km"),
    ("Nelson-Aalen", "NelsonAalen()", "nelson_aalen()", "na"),
    ("Interval censoring", "Turnbull()", "turnbull()", "turnbull"),
    ("Restricted mean", "rmst_diff()", "rmst_diff()", "rmst"),
    ("Hazard ratios", "plot_forest(cox)", "plot_forest(cox)", "forest"),
    ("Proportional hazards", "cox.cox_zph()", "cox_zph(cox)", "zph"),
    ("Weibull AFT", 'AFT("weibull")', 'aft(dist = "weibull")', "aft"),
    ("Flexible hazards", "RoystonParmar()", "royston_parmar()", "rp"),
    ("Competing risks", "AalenJohansen()", "aalen_johansen()", "cif"),
    ("Cure models", "MixtureCure()", "mixture_cure()", "cure"),
    ("Elastic-net Cox", "CoxNet()", "cox_net()", "coxnet"),
    ("Survival forests", "RandomSurvivalForest()", "random_survival_forest()", "rsf"),
)


def survival_columns(pred, times) -> np.ndarray:
    """A predict(type=...) frame (a time column, then a column per subject) as (subject, time)."""
    return pred.drop("time").to_numpy().T


@cache
def tile_data(kind: str):
    """What a tile draws, in data units, with the ranges to draw it in."""
    lung = gw.load_dataset("lung")
    if kind == "km":
        vet = gw.load_dataset("veteran")
        return km_strata(gw.KaplanMeier().fit("Surv(time, status) ~ celltype", data=vet))
    if kind == "na":
        vet = gw.load_dataset("veteran")
        d = frame(
            gw.NelsonAalen().fit("Surv(time, status) ~ trt", data=vet).to_frame(format="polars")
        )
        return {
            s: {
                c: np.append(0.0, d[c][d["strata"] == s])
                for c in ("time", "estimate", "conf_low", "conf_high")
            }
            for s in dict.fromkeys(d["strata"])
        }
    if kind == "turnbull":
        rng = np.random.default_rng(4)
        n = 80
        truth = rng.weibull(1.6, n) * 9
        # (Clinics on three visit schedules, each patient missing a visit now and then, so the
        # intervals overlap and only some of their intersections get mass)
        lo, hi = np.zeros(n), np.full(n, np.inf)
        for i in range(n):
            visits = np.arange(3.0, 30, 3.0) - (i % 3)
            visits = visits[rng.random(visits.size) > 0.2]
            before, after = visits[visits < truth[i]], visits[visits >= truth[i]]
            lo[i] = before[-1] if before.size else 0.0
            hi[i] = after[0] if after.size else np.inf
        tb = gw.Turnbull().fit(gw.Surv(time=lo, time2=hi, type="interval2"))
        return frame(tb.to_frame(format="polars"))
    if kind == "rmst":
        strata = km_strata(gw.KaplanMeier().fit("Surv(time, status) ~ sex", data=lung))
        diff = frame(gw.rmst_diff("Surv(time, status) ~ sex", tau=730, data=lung))
        return strata, diff, 730.0
    if kind == "forest":
        cox = gw.CoxPH().fit(
            "Surv(time, status) ~ age + sex + ph.ecog + ph.karno + wt.loss", data=lung
        )
        return frame(gw.tidy(cox, exponentiate=True, format="polars"))
    if kind == "zph":
        vet = gw.load_dataset("veteran")
        cox = gw.CoxPH().fit("Surv(time, status) ~ karno + trt", data=vet)
        d, _ = _prepare_schoenfeld_data(cox, transform="log")
        x, y = np.asarray(d["time"]), np.asarray(d["karno"])
        # (A running mean, as the trend line)
        order = np.argsort(x)
        xs, ys = x[order], y[order]
        grid = np.linspace(xs.min(), xs.max(), 60)
        bw = 0.15 * (xs.max() - xs.min())
        w = np.exp(-0.5 * ((grid[:, None] - xs[None, :]) / bw) ** 2)
        smooth = (w @ ys) / w.sum(axis=1)
        return xs, ys, grid, smooth, cox.cox_zph(transform="log").per_term["karno"]["p_value"]
    if kind == "aft":
        strata = km_strata(gw.KaplanMeier().fit("Surv(time, status) ~ sex", data=lung))
        aft = gw.AFT("weibull").fit("Surv(time, status) ~ sex", data=lung)
        grid = np.linspace(0, 1000, 120)
        pred = survival_columns(
            aft.predict(pl.DataFrame({"sex": [1, 2]}), type="survival", times=grid), grid
        )
        return strata, grid, pred
    if kind == "rp":
        rp = gw.RoystonParmar(df=3).fit("Surv(time, status) ~ sex", data=lung)
        grid = np.linspace(8, 900, 120)
        pred = survival_columns(
            rp.predict(pl.DataFrame({"sex": [1, 2]}), type="hazard", times=grid), grid
        )
        return grid, pred
    if kind == "cif":
        mg = gw.load_dataset("mgus2")
        o = gw.Outcome.first_event(
            endpoints={"pcm": ("ptime", "pstat"), "death": ("futime", "death")}
        )
        d = frame(gw.AalenJohansen().fit(o, data=mg).to_frame(format="polars"))
        return {
            c: {k: np.append(0.0, d[k][d["cause"] == c]) for k in ("time", "estimate")}
            for c in ("pcm", "death")
        }
    if kind == "cure":
        e = gw.load_dataset("e1684", backend="pandas")
        y = gw.Surv(time=e["FAILTIME"], event=e["FAILCENS"].astype(bool))
        strata = km_strata(gw.KaplanMeier().fit(y, by=e["TRT"]))
        m = gw.MixtureCure().fit(y, latency=e[["TRT"]], cure=e[["TRT"]], nboot=0)
        grid = np.linspace(0, float(e["FAILTIME"].max()), 120)
        pred = [
            np.asarray(m.predict_survival(grid, np.array([[v]]), np.array([[v]]))).ravel()
            for v in (0, 1)
        ]
        return strata, grid, pred
    if kind == "coxnet":
        terms = ["age", "sex", "ph.ecog", "ph.karno", "pat.karno", "meal.cal", "wt.loss"]
        data = lung.drop_nulls(subset=["time", "status", *terms])
        # (On a common scale, so the paths are comparable)
        data = data.with_columns([(pl.col(c) - pl.col(c).mean()) / pl.col(c).std() for c in terms])
        formula = "Surv(time, status) ~ " + " + ".join(terms)
        pens = np.geomspace(0.002, 0.4, 36)
        path = []
        for p in pens:
            f = frame(
                gw.CoxNet(penalizer=float(p), l1_ratio=1.0)
                .fit(formula, data=data)
                .to_frame(format="polars")
            )
            path.append([float(f["estimate"][f["term"] == term][0]) for term in terms])
        return pens, np.array(path)
    if kind == "rsf":
        terms = ["age", "sex", "ph.ecog", "ph.karno", "wt.loss"]
        data = lung.drop_nulls(subset=["time", "status", *terms])
        rsf = gw.RandomSurvivalForest(n_estimators=150, min_samples_leaf=8, random_state=1).fit(
            "Surv(time, status) ~ " + " + ".join(terms), data=data
        )
        grid = np.linspace(0, 900, 90)
        rows = data[[3, 20, 41, 60, 88, 120, 150, 170]]
        surv = survival_columns(rsf.predict(rows, type="survival", times=grid), grid)
        return grid, surv
    raise ValueError(kind)


def tile(t: dict, kind: str, x: float, y: float, w: float, h: float, at: float) -> list[str]:
    """A tile's drawing in the box (x, y, w, h), drawn in from `at` seconds."""
    pad = 12
    X0, X1, Y0, Y1 = x + pad, x + w - pad, y + pad, y + h - pad
    out: list[str] = []
    palette = ("green", "wood", "blue", "plum")

    def stroke(d: str, color: str, k: int = 0, width: float = 2, extra: str = "") -> str:
        return (
            f'<path class="draw" pathLength="1" d="{d}" fill="none" stroke="{t[color]}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{extra} style="--t:{at + 0.12 * k:.2f}s;--d:1.1s"/>'
        )

    def fill(d: str, color: str, opacity: float = 0.15, delay: float = 0.6) -> str:
        return f'<path class="fade" d="{d}" fill="{t[color]}" fill-opacity="{opacity}" style="--t:{at + delay:.2f}s"/>'

    def label(xx: float, yy: float, text: str, color: str = "muted", anchor: str = "start") -> str:
        return (
            f'<text class="fade" x="{num(xx)}" y="{num(yy)}" font-size="9.5" fill="{t[color]}" text-anchor="{anchor}" '
            f'stroke="{t["surface"]}" stroke-width="3" stroke-linejoin="round" paint-order="stroke" '
            f'style="--t:{at + 0.8:.2f}s">{escape(text)}</text>'
        )

    data = tile_data(kind)
    if kind == "km":
        sx, sy = Scale(0, 1000, X0, X1), Scale(0, 1, Y1, Y0)
        for k, s in enumerate(data.values()):
            xs, ys = stepped(sx(s["time"]), sy(s["surv"]), end=float(sx(s["time"].max())))
            out.append(stroke(line(xs, ys), palette[k], k))
            out.append(
                f'<path class="fade" d="{ticks(sx(s["cens_time"]), sy(s["cens_surv"]), 2.5)}" stroke="{t[palette[k]]}" '
                f'stroke-width="1.1" style="--t:{at + 0.9:.2f}s"/>'
            )
        out.append(label(X1, Y0 + 8, "veteran, by cell type", anchor="end"))
    elif kind == "na":
        span = 400
        top = max(float(s["estimate"][s["time"] <= span].max()) for s in data.values()) * 1.25
        sx, sy = Scale(0, span, X0, X1), Scale(0, top, Y1, Y0)
        for k, s in enumerate(data.values()):
            keep = s["time"] <= span
            xs, ys, lo, hi = stepped(
                sx(s["time"][keep]),
                sy(s["estimate"][keep]),
                sy(np.nan_to_num(s["conf_low"][keep], nan=0)),
                sy(np.nan_to_num(s["conf_high"][keep], nan=0)),
                end=float(sx(span)),
            )
            hi = np.maximum(hi, Y0)
            out.append(fill(area(xs, lo, hi), palette[k], 0.12))
            out.append(stroke(line(xs, ys), palette[k], k))
        out.append(label(X0, Y0 + 8, "cumulative hazard"))
    elif kind == "turnbull":
        d = data
        end = 27.0
        sx, sy = Scale(0, end, X0, X1), Scale(0, 1, Y1, Y0)
        keep = d["prob_mass"] > 1e-6
        lows, highs, mass = (
            d["interval_low"][keep],
            np.minimum(d["interval_high"][keep], end),
            d["prob_mass"][keep],
        )
        est = d["estimate"][keep]
        prev = np.append(1.0, est[:-1])
        # (Flat between the intervals with mass; within one, the NPMLE says only how much falls
        # there, not where, so the drop across it is dashed)
        flat, drops, bars = f"M{num(X0)},{num(sy(1))}", "", ""
        for lo, hi, a, b, m in zip(lows, highs, prev, est, mass, strict=True):
            flat += f" L{num(sx(lo))},{num(sy(a))}"
            drops += f"M{num(sx(lo))},{num(sy(a))} L{num(sx(hi))},{num(sy(b))}"
            flat += f" M{num(sx(hi))},{num(sy(b))}"
            bars += f'<rect x="{num(sx(lo))}" y="{num(sy(m / mass.max() * 0.45))}" width="{num(max(1.5, sx(hi) - sx(lo)))}" height="{num(Y1 - sy(m / mass.max() * 0.45))}"/>'
        flat += f" L{num(sx(end))},{num(sy(est[-1]))}"
        out.append(
            f'<g class="fade" fill="{t["blue"]}" fill-opacity="0.35" style="--t:{at:.2f}s">{bars}</g>'
        )
        out.append(stroke(flat, "green"))
        out.append(
            f'<path class="fade" d="{drops}" stroke="{t["green"]}" stroke-width="1.6" stroke-dasharray="2 2.5" '
            f'fill="none" style="--t:{at + 0.7:.2f}s"/>'
        )
        out.append(label(X1, Y0 + 8, "mass on the Turnbull intervals", anchor="end"))
    elif kind == "rmst":
        strata, diff, tau = data
        sx, sy = Scale(0, 1000, X0, X1), Scale(0, 1, Y1, Y0)
        for k, key in enumerate(("sex=1", "sex=2")):
            s = strata[key]
            keep = s["time"] <= tau
            color = ("wood", "green")[k]
            xs, ys = stepped(sx(s["time"][keep]), sy(s["surv"][keep]), end=float(sx(tau)))
            out.append(fill(area(xs, np.full(xs.size, Y1), ys), color, 0.14, 0.5 + 0.2 * k))
            full_xs, full_ys = stepped(sx(s["time"]), sy(s["surv"]), end=float(sx(s["time"].max())))
            out.append(stroke(line(full_xs, full_ys), color, k))
        out.append(
            f'<path class="fade" d="M{num(sx(tau))},{Y0} V{Y1}" stroke="{t["muted"]}" stroke-dasharray="3 3" style="--t:{at + 0.4:.2f}s"/>'
        )
        dd = float(np.asarray(diff["difference"])[0])
        out.append(
            label(float(sx(tau)) - 5, Y0 + 8, f"Δ {abs(dd):.0f} days over 2 years", anchor="end")
        )
    elif kind == "forest":
        d = data
        names = [str(v) for v in d["term"]]
        lo_, hi_ = float(np.min(d["conf_low"])), float(np.max(d["conf_high"]))
        sx = Scale(math.log(min(lo_, 0.4)), math.log(max(hi_, 2.0)), X0 + 52, X1)
        one = float(sx(0))
        out.append(
            f'<path class="fade" d="M{num(one)},{Y0} V{Y1}" stroke="{t["muted"]}" stroke-dasharray="3 3" style="--t:{at:.2f}s"/>'
        )
        step = (Y1 - Y0) / len(names)
        for k, name in enumerate(names):
            yy = Y0 + step * (k + 0.5)
            a, b, e = (
                float(sx(math.log(v)))
                for v in (d["conf_low"][k], d["conf_high"][k], d["estimate"][k])
            )
            color = (
                "green" if d["conf_high"][k] < 1 else "wood" if d["conf_low"][k] > 1 else "faint"
            )
            out.append(
                f'<g class="rise" style="--t:{at + 0.1 * k:.2f}s"><path d="M{num(a)},{num(yy)} H{num(b)}" stroke="{t[color]}" stroke-width="1.6"/>'
                f'<rect x="{num(e - 3.5)}" y="{num(yy - 3.5)}" width="7" height="7" fill="{t[color]}"/>'
                f'<text class="mono" x="{X0}" y="{num(yy + 3.2)}" font-size="9" fill="{t["muted"]}">{escape(name)}</text></g>'
            )
    elif kind == "zph":
        xs, ys, grid, smooth, p = data
        sx = Scale(xs.min(), xs.max(), X0, X1)
        lo_, hi_ = np.quantile(ys, [0.01, 0.99])
        sy = Scale(lo_, hi_ + 0.25 * (hi_ - lo_), Y1, Y0)
        keep = (ys >= lo_) & (ys <= hi_)
        out.append(
            f'<path class="fade" d="M{X0},{num(sy(0))} H{X1}" stroke="{t["border"]}" style="--t:{at:.2f}s"/>'
        )
        out.append(
            f'<path class="fade" d="{dots(sx(xs[keep]), sy(ys[keep]), 1.5)}" fill="{t["blue"]}" fill-opacity="0.45" style="--t:{at:.2f}s"/>'
        )
        out.append(stroke(line(sx(grid), sy(smooth)), "green", 2, 2.2))
        out.append(
            label(
                X1,
                Y0 + 8,
                f"veteran, Karnofsky score: p {'< 0.001' if p < 0.001 else f'= {p:.3f}'}",
                anchor="end",
            )
        )
    elif kind == "aft":
        strata, grid, pred = data
        sx, sy = Scale(0, 1000, X0, X1), Scale(0, 1, Y1, Y0)
        for k, key in enumerate(("sex=1", "sex=2")):
            s = strata[key]
            color = ("wood", "green")[k]
            xs, ys = stepped(sx(s["time"]), sy(s["surv"]), end=float(sx(s["time"].max())))
            out.append(
                f'<path class="fade" d="{line(xs, ys)}" fill="none" stroke="{t[color]}" stroke-opacity="0.35" stroke-width="1.2" style="--t:{at:.2f}s"/>'
            )
            out.append(stroke(line(sx(grid), sy(pred[k])), color, k + 2, 2.2))
        out.append(label(X1, Y0 + 8, "Weibull fit over Kaplan-Meier", anchor="end"))
    elif kind == "rp":
        grid, pred = data
        sx, sy = Scale(0, 900, X0, X1), Scale(0, float(pred.max()) * 1.1, Y1, Y0)
        for k in range(2):
            color = ("wood", "green")[k]
            out.append(fill(area(sx(grid), np.full(grid.size, Y1), sy(pred[k])), color, 0.1))
            out.append(stroke(line(sx(grid), sy(pred[k])), color, k, 2.2))
        out.append(label(X1, Y0 + 8, "spline hazard, by sex", anchor="end"))
    elif kind == "cif":
        sx, sy = Scale(0, 420, X0, X1), Scale(0, 1, Y1, Y0)
        pcm, death = data["pcm"], data["death"]
        # (Stacked: progression at the bottom, death above it, and alive and well on top)
        grid = np.linspace(0, 420, 160)
        f1 = pcm["estimate"][np.searchsorted(pcm["time"], grid, side="right") - 1]
        f2 = death["estimate"][np.searchsorted(death["time"], grid, side="right") - 1]
        base = np.full(grid.size, Y1)
        out.append(fill(area(sx(grid), base, sy(f1)), "wood", 0.55, 0.3))
        out.append(fill(area(sx(grid), sy(f1), sy(f1 + f2)), "blue", 0.3, 0.5))
        out.append(stroke(line(sx(grid), sy(f1 + f2)), "blue", 1, 1.6))
        out.append(stroke(line(sx(grid), sy(f1)), "wood", 0, 1.6))
        out.append(label(X1 - 4, float(sy(f1[-1])) - 5, "progression", "wood", "end"))
        out.append(label(float(sx(250)), float(sy(0.5)), "death", "blue"))
        out.append(label(X0 + 4, Y0 + 8, "mgus2, stacked"))
    elif kind == "cure":
        strata, grid, pred = data
        sx, sy = Scale(0, float(grid.max()), X0, X1), Scale(0, 1, Y1, Y0)
        for k, key in enumerate(strata):
            s = strata[key]
            color = ("wood", "green")[k]
            xs, ys = stepped(sx(s["time"]), sy(s["surv"]), end=float(sx(s["time"].max())))
            out.append(
                f'<path class="fade" d="{line(xs, ys)}" fill="none" stroke="{t[color]}" stroke-opacity="0.35" stroke-width="1.2" style="--t:{at:.2f}s"/>'
            )
            out.append(stroke(line(sx(grid), sy(pred[k])), color, k + 2, 2.2))
        out.append(label(X1, Y0 + 8, "e1684: a plateau of the cured", anchor="end"))
    elif kind == "coxnet":
        pens, path = data
        sx = Scale(math.log(pens.max()), math.log(pens.min()), X0, X1)
        top = np.abs(path).max()
        sy = Scale(-top, top, Y1, Y0)
        out.append(
            f'<path class="fade" d="M{X0},{num(sy(0))} H{X1}" stroke="{t["border"]}" style="--t:{at:.2f}s"/>'
        )
        cols = ("green", "wood", "blue", "plum", "green", "wood", "blue")
        for k in range(path.shape[1]):
            out.append(stroke(line(sx(np.log(pens)), sy(path[:, k])), cols[k], k, 1.7))
        out.append(label(X0, Y1 - 4, "lasso paths, as the penalty eases"))
    elif kind == "rsf":
        grid, surv = data
        sx, sy = Scale(0, 900, X0, X1), Scale(0, 1, Y1, Y0)
        order = np.argsort(surv[:, len(grid) // 2])
        for k, i in enumerate(order):
            mix = k / max(1, len(order) - 1)
            color = "wood" if mix < 0.5 else "green"
            out.append(
                stroke(
                    line(sx(grid), sy(surv[i])),
                    color,
                    k,
                    1.6,
                    f' stroke-opacity="{0.45 + 0.55 * abs(mix - 0.5) * 2:.2f}"',
                )
            )
        out.append(label(X1, Y0 + 8, "eight patients, 150 trees", anchor="end"))
    return out


def gallery(t: dict) -> str:
    W = 960
    cols, gap, tw, th, foot = 4, 16, 212, 118, 58
    top = 66
    rows = math.ceil(len(TILES) / cols)
    pitch = th + foot + gap
    H = top + rows * pitch + 4
    cycle = 1.1 * len(TILES)

    css = ""
    body = header(
        t,
        "Every part of a survival analysis",
        "each tile is a real fit, with Python's name and R's",
    )
    for i, (name, py, r, kind) in enumerate(TILES):
        rr, c = divmod(i, cols)
        x, y = 32 + c * (tw + gap), top + rr * pitch
        at = 0.2 + 0.12 * i
        body.append(f'<g class="rise" style="--t:{at:.2f}s">')
        body.append(
            f'<rect x="{x}" y="{y}" width="{tw}" height="{th + foot}" rx="10" fill="{t["surface"]}" stroke="{t["border"]}"/>'
        )
        body.append("</g>")
        lit = f"lit{i}"
        css += shown(
            lit, cycle, [(i * cycle / len(TILES) + 0.3, (i + 1) * cycle / len(TILES))], fade=0.3
        )
        body.append(
            f'<rect class="loop" opacity="0" x="{x}" y="{y}" width="{tw}" height="{th + foot}" rx="10" fill="{t["green"]}" fill-opacity="0.05" '
            f'stroke="{t["green"]}" stroke-width="1.6" {looped(lit, cycle)}/>'
        )
        body.append(
            f'<clipPath id="tile{i}"><rect x="{x}" y="{y}" width="{tw}" height="{th}" rx="10"/></clipPath>'
            f'<g clip-path="url(#tile{i})">'
        )
        body += tile(t, kind, x, y, tw, th, at + 0.3)
        body.append("</g>")
        body.append(
            f'<g class="fade" style="--t:{at + 0.3:.2f}s"><line x1="{x}" y1="{y + th}" x2="{x + tw}" y2="{y + th}" stroke="{t["border"]}"/>'
            + f'<text x="{x + 12}" y="{y + th + 19}" font-size="12.5" font-weight="600" fill="{t["ink"]}">{escape(name)}</text>'
            + code(t, x + 12, y + th + 35, 10.5, [("green", "py "), (None, py)], t["muted"])
            + code(t, x + 12, y + th + 49, 10.5, [("wood", "R  "), (None, r)], t["muted"])
            + "</g>"
        )
    title = (
        "A grid of twelve real fits, each with its name in Python and in R: "
        + ", ".join(f"{name} ({py})" for name, py, _, _ in TILES)
        + "."
    )
    return svg(t, W, H, title, css, [], body)


# ── Which model predicts best? ───────────────────────────────────────────────────────────────

PBC_TERMS = ["age", "bili", "albumin", "protime", "edema", "ast", "copper"]


@cache
def benchmark():
    """Four models fitted on two thirds of pbc and scored on the rest."""
    pbc = gw.load_dataset("pbc").drop_nulls(subset=["time", "status", *PBC_TERMS])
    rng = np.random.default_rng(2)
    test_rows = np.zeros(pbc.height, dtype=bool)
    test_rows[rng.choice(pbc.height, pbc.height // 3, replace=False)] = True
    train, test = pbc.filter(pl.Series(~test_rows)), pbc.filter(pl.Series(test_rows))
    formula = "Surv(time, status == 2) ~ " + " + ".join(PBC_TERMS)
    outcome = "Surv(time, status == 2)"
    times = np.linspace(200, 3600, 35)

    km = gw.KaplanMeier().fit(outcome, data=train)
    s = km_strata(km)["all"]
    km_surv = s["surv"][np.searchsorted(s["time"], times, side="right") - 1]
    models = {
        "Kaplan-Meier": np.tile(km_surv, (test.height, 1)),
        "Cox": survival_columns(
            gw.CoxPH().fit(formula, data=train).predict(test, type="survival", times=times), times
        ),
        "Random forest": survival_columns(
            gw.RandomSurvivalForest(n_estimators=300, min_samples_leaf=6, random_state=3)
            .fit(formula, data=train)
            .predict(test, type="survival", times=times),
            times,
        ),
        "Boosting": survival_columns(
            gw.GradientBoostingSurvivalAnalysis(
                n_estimators=150, learning_rate=0.05, max_depth=2, random_state=3
            )
            .fit(formula, data=train)
            .predict(test, type="survival", times=times),
            times,
        ),
    }
    scores = {}
    mid = int(np.argmin(np.abs(times - 1800)))
    for name, surv in models.items():
        brier = np.asarray(gw.brier_score(outcome, survival_prob=surv, times=times, data=test))
        ibs = float(gw.integrated_brier_score(outcome, survival_prob=surv, times=times, data=test))
        risk = 1 - surv[:, mid]
        cidx = (
            float(gw.concordance_index(outcome, risk=risk, data=test))
            if name != "Kaplan-Meier"
            else 0.5
        )
        scores[name] = (brier, ibs, cidx)
    return times, scores, train.height, test.height


def evaluate(t: dict) -> str:
    W, H = 960, 430
    times, scores, n_train, n_test = benchmark()
    x0, x1, y0, y1 = 70, 560, 112, 362
    top = max(float(b.max()) for b, _, _ in scores.values()) * 1.12
    sx = Scale(0, 3700, x0, x1)
    sy = Scale(0, top, y1, y0)
    cycle = 15.0
    hold = cycle - 1.2
    colors = {"Kaplan-Meier": "faint", "Cox": "blue", "Random forest": "green", "Boosting": "wood"}

    css = ""
    body = header(
        t,
        "Which model predicts best?",
        f"pbc: fitted on {n_train} patients, scored on {n_test} held out",
    )
    body.append(
        code(
            t,
            32,
            70,
            12,
            [
                (None, "gw."),
                ("green", "brier_score"),
                (None, "(outcome, survival_prob=probs, times=times, data=test)"),
            ],
            cls="mono fade",
        )
    )
    step = 0.05
    for v in np.arange(0, top, step):
        yy = float(sy(v))
        body.append(
            f'<line x1="{x0}" y1="{num(yy)}" x2="{x1}" y2="{num(yy)}" stroke="{t["border"]}" stroke-dasharray="3 4"/>'
        )
        body.append(
            code(t, x0 - 8, yy + 4, 11, [(None, f"{v:.2f}")], t["faint"], ' text-anchor="end"')
        )
    for yr in range(0, 11, 2):
        body.append(
            code(
                t,
                float(sx(yr * 365.25)),
                y1 + 18,
                11,
                [(None, f"{yr} y" if yr else "0")],
                t["faint"],
                ' text-anchor="middle"',
            )
        )
    body.append(
        f'<text x="{x0}" y="{y0 - 10}" font-size="11" fill="{t["muted"]}">Brier score over time (lower is better)</text>'
    )

    ranked = sorted(scores, key=lambda k: scores[k][1])
    for k, name in enumerate(scores):
        brier, _, _ = scores[name]
        on = 0.6 + 1.1 * k
        css += traced(f"b{k}", cycle, on, on + 1.4, hold)
        dash = ' stroke-dasharray="5 4"' if name == "Kaplan-Meier" else ""
        body.append(
            f'<path class="draw loop" pathLength="1" d="{line(sx(times), sy(brier))}" fill="none" stroke="{t[colors[name]]}" '
            f'stroke-width="{2.6 if name == ranked[0] else 2}" stroke-linecap="round" stroke-linejoin="round"{dash} {looped(f"b{k}", cycle)}/>'
        )

    # The leaderboard: integrated Brier score and concordance, as bars that grow in
    lx, lw = 600, 328
    body += window(t, lx, 64, lw, 324)
    body.append(
        f'<text x="{lx + 16}" y="{88}" font-size="13.5" font-weight="650" fill="{t["ink"]}">Leaderboard</text>'
    )
    body.append(
        f'<text x="{lx + 150}" y="{88}" font-size="10.5" fill="{t["muted"]}">Integrated Brier ↓</text>'
    )
    body.append(
        f'<text x="{lx + lw - 16}" y="{88}" text-anchor="end" font-size="10.5" fill="{t["muted"]}">C-index ↑</text>'
    )
    body.append(
        f'<line x1="{lx + 16}" y1="100" x2="{lx + lw - 16}" y2="100" stroke="{t["border"]}"/>'
    )
    ibs_max = max(v[1] for v in scores.values())
    for r, name in enumerate(ranked):
        brier, ibs, cidx = scores[name]
        yy = 132 + r * 66
        k = list(scores).index(name)
        on = 0.6 + 1.1 * k + 1.2
        css += shown(f"row{r}", cycle, [(on, hold)])
        body.append(f'<g class="loop" {looped(f"row{r}", cycle)}>')
        body.append(
            f'<text x="{lx + 16}" y="{yy}" font-size="12.5" font-weight="650" fill="{t["ink"]}">{r + 1}.{NBSP}{escape(name)}</text>'
        )
        bw = 76 * ibs / ibs_max
        body.append(
            f'<rect x="{lx + 150}" y="{yy + 10}" width="{num(bw)}" height="8" rx="4" fill="{t[colors[name]]}" fill-opacity="0.8"/>'
        )
        body.append(code(t, lx + 150, yy, 12, [(None, f"{ibs:.4f}")], extra=' font-weight="600"'))
        cw = 68 * max(0.0, (cidx - 0.5) / 0.5)
        body.append(
            f'<rect x="{num(lx + lw - 16 - 68)}" y="{yy + 10}" width="68" height="8" rx="4" fill="{t["border"]}"/>'
            f'<rect x="{num(lx + lw - 16 - 68)}" y="{yy + 10}" width="{num(max(cw, 0.1))}" height="8" rx="4" fill="{t[colors[name]]}" fill-opacity="0.8"/>'
        )
        body.append(
            code(
                t,
                lx + lw - 16,
                yy,
                12,
                [(None, f"{cidx:.3f}")],
                extra=' text-anchor="end" font-weight="600"',
            )
        )
        body.append(
            f'<line x1="{lx + 16}" y1="{yy + 22}" x2="{lx + 40}" y2="{yy + 22}" stroke="{t[colors[name]]}" stroke-width="2.4"'
            + (' stroke-dasharray="4 3"' if name == "Kaplan-Meier" else "")
            + "/></g>"
        )
    title = (
        f"Four models of the pbc dataset fitted on {n_train} patients and scored on {n_test} held out: the Brier score "
        "of each over ten years drawn in turn, and a leaderboard by integrated Brier score and concordance: "
        + "; ".join(
            f"{name}, IBS {scores[name][1]:.4f}, C-index {scores[name][2]:.3f}" for name in ranked
        )
        + "."
    )
    return svg(t, W, H, title, css, [], body)


def main(names: list[str]) -> None:
    quiet()
    figures = {
        "hero": hero,
        "curves": curves,
        "twins": twins,
        "gallery": gallery,
        "evaluate": evaluate,
        "site-logo": site_logo,
    }
    for name in names or figures:
        for theme, t in THEMES.items():
            if name == "site-logo":
                path = SITE_OUT / ("logo-hero.svg" if theme == "light" else "logo-hero-dark.svg")
            else:
                path = OUT / f"{name}.{theme}.svg"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(figures[name](t), encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main(sys.argv[1:])
