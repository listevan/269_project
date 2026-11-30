#!/usr/bin/env python3
"""Poster figures, drawn as SVG from the committed tables in reports/.

No plotting library: the SVG is written by hand, so the files open unchanged in PowerPoint, Keynote,
Illustrator, Inkscape or a browser, and rsvg-convert turns one into a PNG or PDF when a tool needs that.

    uv run tools/poster_figures.py                                  # docs/poster/*.svg, 13px type on white
    uv run tools/poster_figures.py --scale 1.3 --surface "#F4F4F1" --out <dir>
                                                                    # poster type (about 14 pt when placed 13 in
                                                                    # wide), drawn on the poster's card colour

The layout adapts to the type size: label columns are measured from the text, plots take the rest of the width.
Every number comes from reports/*_tables/*.csv; nothing is typed in by hand except the schematic in f0.
"""
import argparse
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"

# Reference palette (dataviz skill): categorical slots 1 and 2, a light step of the blue ramp, and inks.
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, BLUE_LIGHT, GRAY = "#2a78d6", "#eb6834", "#86b6ef", "#b5b4ae"
FONT = "Inter, Helvetica, Arial, sans-serif"

T = {}                 # typography, set by configure()
SURFACE = "#ffffff"    # the figure background; the poster passes its card colour
OUT = ROOT / "docs" / "poster"


def configure(scale=1.0, surface="#ffffff", out=None, titles=True, row=1.0):
    """titles=False leaves the title and subtitle off (a slide has its own heading); row stretches or tightens the
    row pitch of the row charts without changing the type."""
    global SURFACE, OUT
    SURFACE = surface
    OUT = Path(out) if out else ROOT / "docs" / "poster"
    T.update(FS=round(13 * scale), TS=round(16 * scale), SS=round(12.5 * scale), AS=round(12 * scale),
             ROW=round(34 * scale * row), R=round(5 * scale), BAR=round(16 * scale), LW=max(2, round(2 * scale)),
             S=scale, TITLES=titles)


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def tw(s, size):
    """Estimated width of a text run in px (Helvetica-like average glyph width)."""
    return 0.55 * size * len(str(s))


def wrap(text, width, size):
    lines, cur = [], ""
    for w in str(text).split():
        cand = (cur + " " + w).strip()
        if cur and tw(cand, size) > width:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def ticks_for(width, ticks, size, fmt):
    """Thin a tick list until its labels fit the plot width."""
    while len(ticks) > 3 and width / (len(ticks) - 1) < 1.4 * max(tw(fmt(t), size) for t in ticks):
        ticks = ticks[::2]
    return ticks


def ci(cell):
    """'+0.041 [+0.024, +0.060]' -> (0.041, 0.024, 0.060); a bare number -> (v, v, v)."""
    nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+", str(cell).replace("−", "-"))]
    return (nums[0], nums[1], nums[2]) if len(nums) >= 3 else (nums[0], nums[0], nums[0])


def signed(t):
    return "0" if abs(t) < 0.005 else f"{t:+.2f}".rstrip("0").rstrip(".").replace("-", "\u2212")


def plain(t):
    return f"{t:.2f}".rstrip("0").rstrip(".") if t else "0"


class SVG:
    def __init__(self, w, h=100):
        self.w, self.h, self.el = w, h, []

    def text(self, x, y, s, size=None, fill=INK, anchor="start", weight=None):
        size = size or T["FS"]
        w = f' font-weight="{weight}"' if weight else ""
        self.el.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}>'
                       f'{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1, cap="butt"):
        self.el.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                       f'stroke-width="{width}" stroke-linecap="{cap}"/>')

    def circle(self, cx, cy, r, fill, ring=True):
        if ring:
            self.el.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 2}" fill="{SURFACE}"/>')
        self.el.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}"/>')

    def path(self, d, stroke, width=2, fill="none"):
        self.el.append(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" '
                       f'stroke-linejoin="round" stroke-linecap="round"/>')

    def hbar(self, x0, y, length, h, fill):
        """A horizontal bar growing from the baseline x0, rounded at the data end, square at the baseline."""
        if abs(length) < 0.5:
            return
        r = min(4, abs(length) / 2, h / 2)
        if length >= 0:
            d = (f"M{x0:.1f},{y:.1f} h{length - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} "
                 f"a{r},{r} 0 0 1 -{r},{r} h-{length - r:.1f} z")
        else:
            L = -length
            d = (f"M{x0:.1f},{y:.1f} h-{L - r:.1f} a{r},{r} 0 0 0 -{r},{r} v{h - 2 * r:.1f} "
                 f"a{r},{r} 0 0 0 {r},{r} h{L - r:.1f} z")
        self.path(d, "none", 0, fill)

    def vbar(self, x, y0, w, height, fill):
        """A column growing up from the baseline y0, rounded at the top."""
        if height < 0.5:
            return
        r = min(4, w / 2, height / 2)
        d = (f"M{x:.1f},{y0:.1f} v-{height - r:.1f} a{r},{r} 0 0 1 {r},-{r} h{w - 2 * r:.1f} "
             f"a{r},{r} 0 0 1 {r},{r} v{height - r:.1f} z")
        self.path(d, "none", 0, fill)

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h:.0f}" '
                f'viewBox="0 0 {self.w} {self.h:.0f}" font-family="{FONT}" font-size="{T["FS"]}">\n'
                f'<rect width="{self.w}" height="{self.h:.0f}" fill="{SURFACE}"/>\n')
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text(head + "\n".join(self.el) + "\n</svg>\n")
        return OUT / name


class Axes:
    """A linear x scale over a plot rectangle (rows are placed by the caller)."""

    def __init__(self, svg, x, y, w, h, xmin, xmax):
        self.s, self.x, self.y, self.w, self.h, self.xmin, self.xmax = svg, x, y, w, h, xmin, xmax

    def X(self, v):
        return self.x + (v - self.xmin) / (self.xmax - self.xmin) * self.w

    def xaxis(self, ticks, fmt=signed, zero=None, label=None):
        """Gridlines, tick labels and an axis label; returns the y below the axis band."""
        a = T["AS"]
        for t in ticks_for(self.w, list(ticks), a, fmt):
            X = self.X(t)
            self.s.line(X, self.y, X, self.y + self.h, stroke=GRID)
            self.s.text(X, self.y + self.h + a * 1.3, fmt(t), size=a, fill=INK2, anchor="middle")
        if zero is not None:
            X = self.X(zero)
            self.s.line(X, self.y, X, self.y + self.h, stroke=INK2)
        if label:
            cx = min(max(self.x + self.w / 2, 24 + tw(label, a) / 2), self.s.w - 24 - tw(label, a) / 2)
            self.s.text(cx, self.y + self.h + a * 2.7, label, size=a, fill=INK2, anchor="middle")
            return self.y + self.h + a * 3.2
        return self.y + self.h + a * 1.8

    def dot_ci(self, y, m, lo, hi, color, label=None, left=False):
        self.s.line(self.X(lo), y, self.X(hi), y, stroke=color, width=T["LW"], cap="round")
        self.s.circle(self.X(m), y, T["R"], color)
        if label and left:      # left of the interval, for a negative value whose label would land on the zero line
            self.s.text(self.X(lo) - T["R"] - 6, y + T["AS"] * 0.35, label, size=T["AS"], fill=INK2, anchor="end")
        elif label:
            self.s.text(self.X(hi) + T["R"] + 6, y + T["AS"] * 0.35, label, size=T["AS"], fill=INK2)

    def bar_ci(self, y, m, lo, hi, color, label=None):
        h = T["BAR"]
        self.s.hbar(self.X(0), y - h / 2, self.X(m) - self.X(0), h, color)
        if hi > lo:
            self.s.line(self.X(lo), y, self.X(hi), y, stroke=INK2, width=1.5)
            for v in (lo, hi):
                self.s.line(self.X(v), y - h / 4, self.X(v), y + h / 4, stroke=INK2, width=1.5)
        if label:
            self.s.text(self.X(max(hi, m)) + 8, y + T["AS"] * 0.35, label, size=T["AS"], fill=INK2)


def title(svg, t, sub=None, x=24):
    """Wrapped title and subtitle; returns the y where content starts."""
    if not T.get("TITLES", True):
        return 12 + T["SS"] * 0.6
    y = 12
    for line in wrap(t, svg.w - 2 * x, T["TS"]):
        y += T["TS"]
        svg.text(x, y, line, size=T["TS"], weight=600)
        y += 4
    y += 2
    for line in (wrap(sub, svg.w - 2 * x, T["SS"]) if sub else []):
        y += T["SS"] * 1.3
        svg.text(x, y, line, size=T["SS"], fill=INK2)
    return y + T["SS"] * 1.7


def legend(svg, x, y, items, maxx=None):
    """Dots and names in a row, wrapping before maxx; returns the y below the legend."""
    a, x0 = T["AS"], x
    for color, text in items:
        w = T["R"] * 2 + 8 + tw(text, a)
        if maxx and x + w > maxx and x > x0:
            x, y = x0, y + a * 1.6
        svg.circle(x + T["R"], y - a * 0.35, T["R"], color, ring=False)
        svg.text(x + T["R"] * 2 + 6, y, text, size=a, fill=INK2)
        x += w + 26
    return y + a * 1.6


def row_labels(svg, x, rows, y0, pitch, color=INK):
    """Labels down a column; returns the row centre ys."""
    ys = []
    for i, lab in enumerate(rows):
        y = y0 + i * pitch + pitch / 2
        if lab is not None:
            svg.text(x, y + T["FS"] * 0.35, lab, fill=color)
        ys.append(y)
    return ys


# ---------------------------------------------------------------- f0: the mechanism, a schematic

def fig_mechanism():
    toks = ["the", "a", "wait", "we", "I don't"]
    before = [0.55, 0.25, 0.08, 0.07, 0.05]
    pun, kept = 2, 0.02

    # One punished token y: every logit moves by -c (1[k = y] - p_k), the gradient step on A log p(y) with A < 0.
    # c is the step size that takes the punished token from 0.08 to 0.02.
    def step(c):
        q = [p * math.exp(-c * ((i == pun) - p)) for i, p in enumerate(before)]
        return [v / sum(q) for v in q]
    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if step(mid)[pun] > kept else (lo, mid)
    after = step(lo)
    S = T["S"]
    cw, gap, ph, vmax = 48 * S, 18 * S, 2.8 * T["ROW"], 0.74
    left = 24 + tw("0.6", T["AS"]) + 10
    pw = 5 * (cw + gap)
    W = int(left + pw + 60 + pw + 24)
    s = SVG(W)
    y0 = title(s, "Punishing one token hands its probability to the model's top choice",
               "This schematic is not data. Only the token the model wrote, y = \"wait\", is punished. Each logit "
               "moves by \u0394z(k) = \u03b7\u00b7A\u00b7(1[k = y] \u2212 p(k)) with A < 0, so \"wait\" falls and "
               "the top choice gains.")
    head_y = y0 + T["FS"]
    base_y = head_y + 16 + ph
    for px, vals, head in ((left, before, "next-token distribution before the update"),
                           (left + pw + 60, after, "after punishing 'wait'")):
        s.text(px, head_y, head, weight=600)
        for g in (0.2, 0.4, 0.6):
            y = base_y - g / vmax * ph
            s.line(px, y, px + pw, y, stroke=GRID)
            s.text(px - 6, y + T["AS"] * 0.35, plain(g), size=T["AS"], fill=INK2, anchor="end")
        s.line(px, base_y, px + pw, base_y, stroke=INK2)
        for i, (t, v) in enumerate(zip(toks, vals)):
            x = px + i * (cw + gap)
            s.vbar(x, base_y, cw, v / vmax * ph, ORANGE if i == pun else BLUE)
            s.text(x + cw / 2, base_y + T["AS"] * 1.3, t, size=T["AS"], fill=INK2, anchor="middle")
            if i in (pun, 0):
                s.text(x + cw / 2, base_y - v / vmax * ph - 6, plain(v), size=T["AS"], fill=INK2, anchor="middle")
    s.h = legend(s, left, base_y + T["AS"] * 3.2, [(BLUE, "tokens the model did not write"), (ORANGE, "the token it wrote, which is punished")]) - T["AS"] * 0.9
    return s.save("f0_mechanism.svg")


# ---------------------------------------------------------------- f1: study 1, hidden rule

ARMS = [("base_B", "Noise floor (base model)"),
        ("opsa", "OPSA"),
        ("random", "Random"),
        ("answer_key", "Answer key"),
        ("teacher_sel", "Teacher-selected"),
        ("teacher_neg", "Teacher, negative only"),
        ("teacher_both", "Teacher, both signs"),
        ("sft", "SFT (worked examples)")]


def fig_hidden_rule():
    """Three groups of operators side by side; every dot carries its number, bold when the interval excludes zero,
    so the poster needs no table of the same values."""
    r = pd.read_csv(REP / "2026-11-24_hidden_rule_tables/reading.csv")
    c = pd.read_csv(REP / "2026-11-24_hidden_rule_tables/correct_new_numbers.csv")
    c = c[c.sym != "mean"]
    count = lambda col, m: (c[col].astype(float) * 384).round()[m].sum()       # 24 items x 16 samples per operator
    bands = [("rare (<5%)", "Rare operators (7)", "base rate under 5%"),
             ("uncommon (5-20%)", "Uncommon operators (2)", "base rate 5 to 20%"),
             ("common (>=20%)", "Common operators (3)", "base rate 27 to 44%")]
    W = 1000
    s = SVG(W)
    y0 = title(s, "Study 1. Change in the share of correct answers after 60 training steps",
               "Each dot is one training arm with its 95% interval. The number is the change, in bold when the "
               "interval excludes zero. Scoring uses number pairs not seen in training.")
    a = T["AS"]
    labw = max(tw(l, T["FS"]) for _, l in ARMS) + 20
    numw = tw("+0.47", a) + 12                     # the number column beside each plot
    gap = 22
    pw = (W - 48 - labw - 3 * numw - 2 * gap) / 3
    top = y0 + T["FS"] * 2.7
    pitch = T["ROW"] * 1.0
    rows_h = len(ARMS) * pitch
    ys = row_labels(s, 24, [l for _, l in ARMS], top, pitch)
    fmt = lambda v: "0.00" if abs(v) < 0.005 else f"{v:+.2f}".replace("-", "\u2212")
    for k, (band, head, desc) in enumerate(bands):
        px = 24 + labw + k * (pw + numw + gap)
        ax = Axes(s, px, top, pw, rows_h, -0.4, 0.55)
        s.text(px, y0 + T["FS"] * 0.2, head, weight=600)
        s.text(px, y0 + T["FS"] * 0.2 + a * 1.3, desc, size=a, fill=INK2)
        for g in (-0.2, 0.2):                      # unlabelled gridlines between the labelled ticks
            s.line(ax.X(g), top, ax.X(g), top + rows_h, stroke=GRID)
        ax.xaxis([-0.4, 0, 0.4], zero=0)
        for (key, lab), y in zip(ARMS, ys):
            row = r[(r.rarity == band) & (r.arm == key)].iloc[0]
            m, lo, hi = ci(row.d_correct)
            color = GRAY if key == "base_B" else BLUE          # a smaller dot here, so short intervals still show
            s.line(ax.X(lo), y, ax.X(hi), y, stroke=color, width=T["LW"])
            s.circle(ax.X(m), y, T["R"] * 0.75, color)
            sure = lo > 0 or hi < 0
            ops = c.sym.isin(list(row.syms))       # the printed change comes from the counts, not the rounded table
            exact = (count(key, ops) - count("base_A", ops)) / (384 * ops.sum())
            assert abs(exact - m) < 0.0006, (band, key, exact, m)
            s.text(px + pw + numw, y + a * 0.35, fmt(exact), size=a, fill=INK if sure else INK2, anchor="end",
                   weight=600 if sure else None)
    yb = top + rows_h
    s.text(24 + labw + (3 * (pw + numw) + 2 * gap) / 2, yb + a * 2.7,
           "change in the share of correct answers (0.10 = 10 points), trained minus base model", size=a, fill=INK2,
           anchor="middle")
    s.h = yb + a * 3.2 + 8
    return s.save("f1_hidden_rule.svg")


# ---------------------------------------------------------------- f2: study 2, the premise audit

# (row in premise.csv, or None for the by-construction average; label)
PREMISE_ROWS = [
    (None, "an average token"),
    ("refusal: first content token of the boxed refusal", "the final answer \"I don't know\""),
    ("hedge phrase in the reasoning of refusing responses: first token",
     "a doubt phrase in a refusal (\"cannot be determined\")"),
    ("hedge phrase in the reasoning of false-answer responses: first token", "a doubt phrase in a response that answers anyway"),
]


def fig_premise():
    p = pd.read_csv(REP / "2026-10-25_sum_premise_audit_tables/base_s0/premise.csv").set_index("tokens")
    col = "share in OPSA's set [95% CI]"
    W = 1000
    s = SVG(W)
    y0 = title(s, "Study 2, mechanism. The parts of a refusal OPSA would punish",
               "Before any training, the base model answers the 284 unanswerable problems and we mark the tokens "
               "OPSA would punish at its first step (the least likely 20%). Lines are 95% intervals.")
    labw = max(tw(l, T["FS"]) for _, l in PREMISE_ROWS) + 24
    px = 24 + labw
    pw = W - px - tw("0.66", T["AS"]) - 40
    pitch = T["ROW"] * 0.66
    rows_h = len(PREMISE_ROWS) * pitch
    ax = Axes(s, px, y0, pw, rows_h, 0, 0.75)
    s.h = ax.xaxis([0, 0.2, 0.4, 0.6], fmt=plain, label="share of these tokens that are marked") + 8
    ys = row_labels(s, 24, [l for _, l in PREMISE_ROWS], y0, pitch)
    for (key, _), y in zip(PREMISE_ROWS, ys):
        if key is None:                               # OPSA takes 20% of all tokens, by its own rule
            ax.bar_ci(y, 0.2, 0.2, 0.2, GRAY, label="0.20")
        else:
            m, lo, hi = ci(p.loc[key, col])
            ax.bar_ci(y, m, lo, hi, BLUE, label=f"{m:.2f}")
    return s.save("f2_premise_audit.svg")


# ---------------------------------------------------------------- f3: study 2, behavior of the released checkpoint

SUM_ROWS = [("all", "unanswerable", "refusal", "refuses the unanswerable problem (all responses)"),
            ("completed only", "unanswerable", "refusal", "refuses (finished responses only)"),
            ("all", "unanswerable", "no_answer", "gives no final answer (all responses)"),
            ("completed only", "answerable", "correct", "solves the solvable original (finished only)")]


def fig_sum_behavior():
    d = pd.read_csv(REP / "2026-10-25_sum_premise_audit_tables/opsa_s0_16k/paired_vs_base.csv")
    cb, co, cd = d.columns[3], d.columns[4], d.columns[5]
    W = 1000
    s = SVG(W)
    y0 = title(s, "Study 2, behavior. Finished responses refuse as often after OPSA training",
               "After training, the authors' checkpoint is compared with the base model on the same 284 "
               "problems.")
    y0 = legend(s, 24, y0, [(BLUE_LIGHT, "base model (2 seeds \u00d7 8 samples, limit 4,096 tokens)"),
                            (BLUE, "OPSA checkpoint (1 sample, limit 16,384 tokens)")], maxx=W - 24) + 6
    labw = max(tw(l, T["FS"]) for *_, l in SUM_ROWS) + 24
    dw = tw("checkpoint minus base model", T["AS"]) + 16
    px = 24 + labw
    pw = W - px - dw - 40
    pitch = T["ROW"] * 0.64
    rows_h = len(SUM_ROWS) * pitch
    ax = Axes(s, px, y0 + T["AS"] * 1.6, pw, rows_h, 0, 0.9)
    s.h = ax.xaxis([0, 0.2, 0.4, 0.6, 0.8], fmt=plain, label="share of responses") + 8
    s.text(px + pw + 40, y0 + T["AS"] * 1.1, "checkpoint minus base model", size=T["AS"], fill=INK2)
    ys = row_labels(s, 24, [l for *_, l in SUM_ROWS], y0 + T["AS"] * 1.6, pitch)
    for (resp, var, out, _), y in zip(SUM_ROWS, ys):
        row = d[(d.responses == resp) & (d.variant == var) & (d.outcome == out)].iloc[0]
        b, o = float(row[cb]), float(row[co])
        s.line(ax.X(b), y, ax.X(o), y, stroke=GRAY, width=T["LW"], cap="round")
        s.circle(ax.X(b), y, T["R"] + 1, BLUE_LIGHT)
        s.circle(ax.X(o), y, T["R"] + 1, BLUE)
        s.text(px + pw + 40, y + T["AS"] * 0.35, str(row[cd]).replace("-", "−"), size=T["AS"], fill=INK2)
    return s.save("f3_sum_refusal.svg")


# ---------------------------------------------------------------- f4: the released checkpoint (experiments 2 and 7)

def _end_labels(svg, x, entries):
    """Labels at line ends, pushed apart where they would collide, with a leader where moved."""
    entries = sorted(entries, key=lambda e: e[0])
    ys = [e[0] for e in entries]
    step = T["AS"] * 1.25
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + step)
    for (y0, text, color), y in zip(entries, ys):
        if abs(y - y0) > 1:
            svg.line(x - 6, y0, x - 1, y - T["AS"] * 0.35, stroke=color, width=1)
        svg.text(x, y, text, size=T["AS"], fill=INK2)


def _line_chart(s, y0, xs, xlabel, ylabel, ymin, ymax, yticks, xfmt, right_text):
    """Shared frame of the two line charts; returns X(i), Y(v) and the plot rectangle."""
    a = T["AS"]
    x0 = 24 + tw("1.0", a) + 12
    pw = s.w - x0 - tw(right_text, a) - 20
    ph = 3.6 * T["ROW"]
    y0 = y0 + a * 1.6
    s.text(x0 - tw("1.0", a) - 12, y0 - a * 1.0, ylabel, size=a, fill=INK2)
    Y = lambda v: y0 + ph - (v - ymin) / (ymax - ymin) * ph
    X = lambda i: x0 + i / (len(xs) - 1) * pw
    for g in yticks:
        s.line(x0, Y(g), x0 + pw, Y(g), stroke=GRID if g > ymin + 1e-9 else INK2)
        s.text(x0 - 8, Y(g) + a * 0.35, f"{g:.1f}" if ymax - ymin < 0.5 else plain(g), size=a, fill=INK2, anchor="end")
    for i, t in enumerate(xs):
        s.text(X(i), y0 + ph + a * 1.3, xfmt(t), size=a, fill=INK2, anchor="middle")
    s.text(x0 + pw / 2, y0 + ph + a * 2.7, xlabel, size=a, fill=INK2, anchor="middle")
    s.h = y0 + ph + a * 3.2 + 6
    return X, Y, (x0, y0, pw, ph)


PAIR_W = 520     # the two half-width charts: close to half of the full-width figures' 1000, so the type matches


def fig_passk_curves():
    c = pd.read_csv(REP / "2026-11-24_passk_tables/curves.csv").set_index("arm")
    series = [("trained", "OPSA", BLUE), ("base B (scoring)", "base", ORANGE), ("base T=0.4", "base, T = 0.4", GRAY)]
    s = SVG(PAIR_W)
    y0 = title(s, "OPSA checkpoint against Qwen3-1.7B: pass@k on 100 MATH-500 problems",
               "Base: Qwen3-1.7B at sampling temperature T = 1.0. Eight sampled answers per problem.")
    X, Y, (x0, _, pw, _) = _line_chart(s, y0, list(range(1, 9)), "k, attempts per problem", "pass@k",
                                       0.6, 1.0, (0.6, 0.7, 0.8, 0.9, 1.0), str, "0.84 base, T = 0.4")
    ends = []
    for key, lab, color in series:
        vals = [float(c.loc[key, f"pass@{k}"]) for k in range(1, 9)]
        s.path(" ".join(f"{'M' if i == 0 else 'L'}{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals)), color, T["LW"])
        for i, v in enumerate(vals):
            s.circle(X(i), Y(v), T["R"] - 1, color)
        ends.append((Y(vals[-1]) + T["AS"] * 0.35, f"{vals[-1]:.2f} {lab}", color))
    _end_labels(s, x0 + pw + 12, ends)
    return s.save("f4a_passk_curves.svg")


def fig_passk_budget():
    b = pd.read_csv(REP / "2026-11-24_passk_tables/budgets.csv")
    series = [("trained", "checkpoint", BLUE), ("base B (scoring)", "base model", ORANGE)]
    budgets = [1024, 2048, 4096, 8192, 16384]
    s = SVG(PAIR_W)
    y0 = title(s, "The price of the gain is length: pass@1 against the token budget",
               "A response counts only if it finished within the budget. The base gains little past 2,048 tokens.")
    X, Y, (x0, py, pw, ph) = _line_chart(s, y0, budgets, "response budget, tokens (log scale)", "pass@1",
                                         0, 1.0, (0, 0.2, 0.4, 0.6, 0.8, 1.0), lambda t: f"{t:,}", "0.82 checkpoint")
    for key, lab, color in series:
        rows = b[b.arm == key].sort_values("budget (tokens)")
        pts = [(budgets.index(int(r["budget (tokens)"])), float(r["pass@1"])) for _, r in rows.iterrows()]
        s.path(" ".join(f"{'M' if i == 0 else 'L'}{X(k):.1f},{Y(v):.1f}" for i, (k, v) in enumerate(pts)), color, T["LW"])
        for k, v in pts:
            s.circle(X(k), Y(v), T["R"] - 1, color)
        k, v = pts[-1]
        if k == len(budgets) - 1:
            s.text(X(k) + 10, Y(v) + T["AS"] * 0.35, f"{v:.2f} {lab}", size=T["AS"], fill=INK2)
        else:
            s.text(X(k) - 10, Y(v) - T["AS"], f"{v:.2f} {lab}", size=T["AS"], fill=INK2, anchor="end")
    s.line(X(2), py, X(2), py + ph, stroke=GRID)
    s.text(X(2) + 8, Y(0.24), "at 4,096 tokens,", size=T["AS"], fill=INK2)       # in the empty lower right
    s.text(X(2) + 8, Y(0.24) + T["AS"] * 1.25, "0.34 against 0.68", size=T["AS"], fill=INK2)
    return s.save("f4b_passk_budget.svg")


def fig_passk_groups():
    c = pd.read_csv(REP / "2026-11-24_passk_tables/contrasts.csv")
    c1 = [k for k in c.columns if k.startswith("Δ pass@1")][0]
    c8 = [k for k in c.columns if k.startswith("Δ pass@8")][0]
    groups = [("all problems", "all 100 problems"), ("all solved", "base always solved it (33 problems)"),
              ("some solved", "base sometimes solved it (56)"), ("none solved", "base never solved it in 16 tries (11)")]
    W = 1000
    s = SVG(W)
    y0 = title(s, "Where the released checkpoint's gain sits, by how the base model did on each problem",
               "OPSA checkpoint minus base model on 100 MATH-500 problems, with 95% intervals.")
    y0 = legend(s, 24, y0, [(BLUE, "change in pass@1 (first try)"), (ORANGE, "change in pass@8 (within 8 tries)")],
                maxx=W - 24)
    labw = max(tw(l, T["FS"]) for _, l in groups) + 24
    px = 24 + labw
    pw = W - px - tw("+0.46", T["AS"]) - 40
    pitch = T["ROW"] * 1.0
    ax = Axes(s, px, y0, pw, pitch * len(groups), -0.2, 0.8)
    s.h = ax.xaxis([-0.2, 0, 0.2, 0.4, 0.6, 0.8], zero=0, label="OPSA checkpoint minus base model") + 8
    ys = row_labels(s, 24, [l for _, l in groups], y0, pitch)
    for (key, _), y in zip(groups, ys):
        row = c[(c.arm == "trained") & (c.group == key)].iloc[0]
        for cell, dy, color in ((row[c1], -T["R"] * 1.7, BLUE), (row[c8], T["R"] * 1.7, ORANGE)):
            m, lo, hi = ci(cell)
            ax.dot_ci(y + dy, m, lo, hi, color, label=signed(m))
    return s.save("f4c_passk_groups.svg")


# ---------------------------------------------------------------- f5: study 3, token replay

RULES = [("OPSA: lowest 20% log-prob", "OPSA, its least likely 20%"),
         ("Random 20%", "random 20%"),
         ("Teacher-negative 20%", "teacher, the 20% it likes least"),
         ("NSR: failed responses", "every token of a wrong response")]


def fig_replay():
    u = pd.read_csv(REP / "2026-10-22_pilot_qwen3-1.7b_tables/usefulness.csv").set_index("rule")
    W = 1000
    s = SVG(W)
    y0 = title(s, "Study 3. Usefulness U of the tokens each selection would punish",
               "Each selection has 64 tokens. Lines are 95% intervals. The teacher here is Qwen3-4B.")
    labw = max(tw(l, T["FS"]) for _, l in RULES) + 24
    px = 24 + labw
    pw = W - px - tw("+0.07", T["AS"]) - 60
    pitch = T["ROW"] * 0.82
    rows_h = len(RULES) * pitch
    ax = Axes(s, px, y0, pw, rows_h, -0.2, 0.2)
    ax.xaxis([-0.2, -0.1, 0, 0.1, 0.2], zero=0)
    ys = row_labels(s, 24, [l for _, l in RULES], y0, pitch)
    for (key, _), y in zip(RULES, ys):
        m, lo, hi = ci(u.loc[key, "usefulness U [95% CI]"])
        ax.dot_ci(y, m, lo, hi, BLUE if key.startswith("OPSA") else GRAY, label=signed(m))
    ya = y0 + rows_h + T["AS"] * 2.9
    s.text(ax.X(-0.2), ya, "swapping the token helps", size=T["AS"], fill=INK2)
    s.text(ax.X(0), ya, "U (range \u22121 to +1)", size=T["AS"], fill=INK2, anchor="middle")
    s.text(ax.X(0.2), ya, "keeping the token helps", size=T["AS"], fill=INK2, anchor="end")
    s.h = ya + T["AS"] * 0.9
    return s.save("f5a_replay_usefulness.svg")


def _box(svg, x, y, w, h, fill, stroke="none"):
    svg.path(f"M{x:.1f},{y:.1f} h{w:.1f} v{h:.1f} h-{w:.1f} z", stroke, 2 if stroke != "none" else 0, fill)


def _arrow(svg, x1, y1, x2, y2, color=INK2):
    ang, L = math.atan2(y2 - y1, x2 - x1), 10
    svg.line(x1, y1, x2 - 4 * math.cos(ang), y2 - 4 * math.sin(ang), stroke=color, width=2)
    pts = [(x2 - L * math.cos(ang + d), y2 - L * math.sin(ang + d)) for d in (-0.45, 0.45)]
    svg.path(f"M{x2:.1f},{y2:.1f} L{pts[0][0]:.1f},{pts[0][1]:.1f} L{pts[1][0]:.1f},{pts[1][1]:.1f} z", "none", 0, color)


def fig_replay_method():
    """How one token is scored by replay: a schematic, with example numbers."""
    W = 1000
    s = SVG(W)
    y0 = title(s, "Study 3. How replay scores one token",
               "The numbers are examples. A swap token is sampled from the base model's probabilities without the "
               "original.")
    fs, a = T["FS"], T["AS"]
    bh = fs * 2.3
    y1, y2 = y0 + 6, y0 + 6 + bh + fs * 1.9             # the two branches
    yc = (y1 + y2) / 2                                  # the answer strip sits between them
    mid = lambda y: y + bh / 2 + fs * 0.35              # text baseline centred in a box
    # 1. the answer so far, and the token a method would punish
    _box(s, 24, yc, 262, bh, GRID)
    s.text(24 + 131, mid(yc), "the model's response so far", anchor="middle")
    _box(s, 292, yc, 96, bh, ORANGE)
    s.text(292 + 48, mid(yc), "a token", fill="#ffffff", anchor="middle", weight=600)
    s.text(388, yc + bh + a * 1.5, "one that a selection would punish", size=a, fill=INK2, anchor="end")
    # 2. two ways to go on from that point
    for y, label in ((y1, "keep the token"), (y2, "swap it for another token")):
        _arrow(s, 392, yc + bh / 2, 446, y + bh / 2)
        _box(s, 450, y, 252, bh, SURFACE, stroke=BLUE)
        s.text(450 + 126, mid(y), label, anchor="middle")
        _arrow(s, 706, y + bh / 2, 740, y + bh / 2)
    # 3. grade the endings
    s.text(748, mid(y1), "finish 8 times, 6 correct")
    s.text(748, mid(y2), "finish 8 times, 4 correct")
    yu = y2 + bh + fs * 1.9
    s.text(450, yu, "U = 6/8 \u2212 4/8 = +0.25. This token helps, so punishing it would hurt.", weight=600)
    s.h = yu + a * 0.9
    return s.save("f5c_replay_method.svg")


def fig_token_types():
    c = pd.read_csv(REP / "2026-10-22_pilot_qwen3-1.7b_tables/categories.csv", index_col=0)
    order = [("word", "word"), ("math/LaTeX", "math symbol"), ("digit", "digit"), ("space/newline", "space or newline"),
             ("punctuation/other", "punctuation"), ("doubt/fork word", "doubt word (\"wait\", \"but\")"),
             ("end token", "end of answer")]
    W = 1000
    s = SVG(W)
    y0 = title(s, "Study 3. What OPSA selects: kinds of token in its punished set and overall",
               "474,090 tokens from 480 answers to MATH-500 problems.")
    y0 = legend(s, 24, y0, [(BLUE, "OPSA's punished set (its least likely 20%)"), (GRAY, "all tokens")], maxx=W - 24)
    labw = max(tw(l, T["FS"]) for _, l in order) + 24
    px = 24 + labw
    pw = W - px - tw("0.592", T["AS"]) - 30
    pitch = T["ROW"] * 0.85
    bh = T["BAR"] * 0.6
    ax = Axes(s, px, y0, pw, pitch * len(order), 0, 0.65)
    s.h = ax.xaxis([0, 0.2, 0.4, 0.6], fmt=plain, label="share of the tokens") + 8
    ys = row_labels(s, 24, [l for _, l in order], y0, pitch)
    for (t, _), y in zip(order, ys):
        o, a = float(c.loc[t, "OPSA: lowest 20% log-prob"]), float(c.loc[t, "all tokens"])
        s.hbar(ax.X(0), y - bh - 1, ax.X(o) - ax.X(0), bh, BLUE)
        s.hbar(ax.X(0), y + 1, ax.X(a) - ax.X(0), bh, GRAY)
        s.text(ax.X(o) + 6, y - 1, f"{o:.3f}".rstrip("0"), size=T["AS"] - 1, fill=INK2)
        s.text(ax.X(a) + 6, y + bh, f"{a:.3f}".rstrip("0"), size=T["AS"] - 1, fill=INK2)
    return s.save("f5b_token_types.svg")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=1.0, help="type scale; 1.3 for the poster")
    ap.add_argument("--surface", default="#ffffff", help="background colour, e.g. the poster's card colour")
    ap.add_argument("--out", help="output folder (default docs/poster)")
    args = ap.parse_args(argv)
    configure(args.scale, args.surface, args.out)
    for f in (fig_mechanism, fig_hidden_rule, fig_premise, fig_sum_behavior, fig_passk_curves,
              fig_passk_budget, fig_passk_groups, fig_replay, fig_replay_method, fig_token_types):
        print(f())


if __name__ == "__main__":
    main()
