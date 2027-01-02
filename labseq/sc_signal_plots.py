"""Plots of the cell-cell signalling page: network, flow, and heatmaps of cell types and pathways.

The network and the flow plot are worked out once as a list of shapes (:class:`Scene`) and then drawn twice, by plotly for the screen and by
matplotlib for the download, so that both show exactly the same picture, legend included."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from labseq import static_plots as S
from labseq import style as ST
from labseq.plots import _layout, _tag
from labseq.sc_prep_plots import STRENGTH, _cbar, _fs

UP, DOWN, FADED, GREY = "#b2182b", "#2166ac", "#c9ccd1", "#6b7280"
DIVERGING = ["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"]


# ------------------------------------------------------------------------- shapes drawn by both


@dataclass
class Scene:
    width: float = 0.0
    top: float = 0.0  # y goes from -height to top
    bottom: float = 0.0
    lines: list[dict] = field(default_factory=list)  # x, y, color, width (px on screen), alpha
    areas: list[dict] = field(default_factory=list)  # x, y, color, alpha, edge, hover, z (0: under the lines, 1: over them)
    texts: list[dict] = field(default_factory=list)  # x, y, text, ha (left, center, right), va (middle, top, bottom), bold, size, italic

    def line(self, x, y, color, width, alpha=1.0, hover="") -> None:
        self.lines.append(dict(x=np.asarray(x, float), y=np.asarray(y, float), color=color, width=float(width), alpha=alpha, hover=hover))

    def area(self, x, y, color, alpha=1.0, edge="", hover="", z=1) -> None:
        self.areas.append(dict(x=np.asarray(x, float), y=np.asarray(y, float), color=color, alpha=alpha, edge=edge, hover=hover, z=z))

    def dot(self, x, y, r, color, alpha=1.0, edge="white", hover="", z=2) -> None:
        t = np.linspace(0, 2 * np.pi, 41)
        self.area(x + r * np.cos(t), y + r * np.sin(t), color, alpha, edge, hover, z)

    def text(self, x, y, text, ha="left", va="middle", bold=False, size=1.0, italic=False, alpha=1.0) -> None:
        self.texts.append(dict(x=float(x), y=float(y), text=str(text), ha=ha, va=va, bold=bold, size=size, italic=italic, alpha=alpha))


def _rgba(color: str, alpha: float) -> str:
    from matplotlib.colors import to_rgb

    r, g, b = (int(round(255 * v)) for v in to_rgb(color))
    return f"rgba({r},{g},{b},{alpha:g})"


def _draw(sc: Scene, title: str, per_unit: float) -> go.Figure:
    """The scene in plotly. ``per_unit``: pixels of one unit at full size."""
    fig = go.Figure()

    def areas(z: int) -> None:
        for a in (x for x in sc.areas if x["z"] == z):
            fig.add_trace(go.Scatter(x=a["x"], y=a["y"], mode="lines", fill="toself", fillcolor=_rgba(a["color"], a["alpha"]), showlegend=False, hoveron="fills",
                                     line=dict(color=_rgba(a["edge"], 1) if a["edge"] else "rgba(0,0,0,0)", width=1.5 if a["edge"] else 0),
                                     text=a["hover"], hoverinfo="text" if a["hover"] else "skip"))
    areas(0)
    for v in sc.lines:
        fig.add_trace(go.Scatter(x=v["x"], y=v["y"], mode="lines", line=dict(color=_rgba(v["color"], v["alpha"]), width=v["width"]), showlegend=False,
                                 text=v["hover"], hoverinfo="text" if v["hover"] else "skip"))
    areas(1)
    areas(2)
    fig = _layout(fig, title, height=int((sc.top + sc.bottom) * per_unit + (60 if title else 30)))
    base = ST.get().font_size
    for t in sc.texts:
        s = t["text"].replace("\n", "<br>")
        s = f"<i>{s}</i>" if t["italic"] else s
        fig.add_annotation(x=t["x"], y=t["y"], text=f"<b>{s}</b>" if t["bold"] else s, showarrow=False, xanchor=t["ha"], yanchor=t["va"], align=t["ha"], opacity=t["alpha"],
                           font=dict(size=base * 0.95 * t["size"], color=ST.ink()), borderpad=0)
    fig.update_layout(margin=dict(l=5, r=5, t=45 if title else 15, b=10), showlegend=False)
    fig.update_xaxes(visible=False, range=[0, sc.width], constrain="domain")
    fig.update_yaxes(visible=False, range=[-sc.bottom, sc.top], scaleanchor="x", constrain="domain")
    return fig


def _s_draw(sc: Scene, title: str, inch: float):
    """The same scene in matplotlib; ``inch``: inches of one unit."""
    fig, ax = S._subplots((sc.width * inch, (sc.top + sc.bottom) * inch))
    lw = inch * 72 / 110  # a line of 1 px on screen (110 px per unit) has the same share of the picture here
    for a in sc.areas:
        ax.fill(a["x"], a["y"], facecolor=a["color"], alpha=a["alpha"], edgecolor=a["edge"] or "none", linewidth=0.8 if a["edge"] else 0, zorder=1 + 2 * a["z"])
    for v in sc.lines:
        ax.plot(v["x"], v["y"], color=v["color"], lw=max(v["width"] * lw, 0.25), alpha=v["alpha"], solid_capstyle="butt", zorder=2)
    for t in sc.texts:
        ax.text(t["x"], t["y"], t["text"], ha=t["ha"], va={"middle": "center"}.get(t["va"], t["va"]), fontsize=_fs() * 0.9 * t["size"], alpha=t["alpha"],
                fontweight="bold" if t["bold"] else "normal", fontstyle="italic" if t["italic"] else "normal", zorder=8)
    ax.set(xlim=(0, sc.width), ylim=(-sc.bottom, sc.top), aspect="equal")
    ax.axis("off")
    S._title(ax, title)
    return fig


# ------------------------------------------------------------------------- network


def circle(levels: list[str]) -> dict[str, tuple[float, float]]:
    a = np.pi / 2 - 2 * np.pi * np.arange(len(levels)) / max(len(levels), 1)
    return {g: (float(np.cos(t)), float(np.sin(t))) for g, t in zip(levels, a, strict=True)}


def _nice(v: float) -> float:
    """A round number near v, for legends."""
    if v <= 0 or not np.isfinite(v):
        return 0.0
    p = 10.0 ** np.floor(np.log10(v))
    return float(min((1, 2, 3, 5, 10), key=lambda k: abs(k * p - v)) * p)


def _num(v: float) -> str:
    return f"{v:,.0f}" if v >= 10 or float(v).is_integer() else f"{v:.2g}"


def _width(v: float, top: float, low: float = 0.0) -> float:
    """From 1.2 px for the weakest link that is drawn to 9 px for the strongest."""
    return 1.2 + 7.8 * (max(abs(v) - low, 0) / (top - low) if top > low else 1.0)


def _radius(v: float, top: float) -> float:
    return 0.06 + 0.13 * np.sqrt(max(v, 0) / top) if top > 0 else 0.1


def _arrow(sc: Scene, p0, p1, r0: float, r1: float, w: float, color: str, alpha: float, hover: str, away) -> None:
    """A bent line from the rim of one dot to the rim of another with a clean triangle at its end; the same dot: a loop on its outer side."""
    head = 0.07 + 0.011 * w
    half = 0.035 + 0.0075 * w
    t = np.linspace(0, 1, 60)
    if p0 is p1 or np.allclose(p0, p1):
        u = np.asarray(p0) - away
        u = u / (np.linalg.norm(u) or 1)
        rad = 0.09 + 0.45 * r0
        c = np.asarray(p0) + u * (r0 + 0.72 * rad)
        a0 = np.arctan2(u[1], u[0])
        ang = np.linspace(a0 + np.pi * 0.80, a0 - np.pi * 0.80, 80)
        x, y = c[0] + rad * np.cos(ang), c[1] + rad * np.sin(ang)
    else:
        (x0, y0), (x1, y1) = p0, p1
        bx, by = (x0 + x1) / 2 - 0.16 * (y1 - y0), (y0 + y1) / 2 + 0.16 * (x1 - x0)  # bent, so that the two directions don't overlap
        x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * bx + t ** 2 * x1
        y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * by + t ** 2 * y1
        ok = (np.hypot(x - x0, y - y0) > r0) & (np.hypot(x - x1, y - y1) > r1 + 0.015)
        if ok.sum() < 3:
            return
        x, y = x[ok], y[ok]
    back = np.hypot(x - x[-1], y - y[-1]) > head
    k = int(np.flatnonzero(back)[-1]) if back.any() else 0
    d = np.array([x[-1] - x[k], y[-1] - y[k]])
    d = d / (np.linalg.norm(d) or 1)
    nrm = np.array([-d[1], d[0]])
    tip, base = np.array([x[-1], y[-1]]), np.array([x[-1], y[-1]]) - d * head
    sc.line(np.r_[x[:k + 1], base[0]], np.r_[y[:k + 1], base[1]], color, w, alpha, hover)
    tri = np.array([tip, base + nrm * half, base - nrm * half, tip])
    sc.area(tri[:, 0], tri[:, 1], color, alpha, hover=hover, z=1)


PANEL, LEGEND = 4.1, 1.75


def network_scene(panels: dict[str, pd.DataFrame], colors: dict[str, str], *, lowest: float = 0.0, unit: str = "pairs", dots: dict[str, pd.Series] | None = None,
                  dot_name: str = "cells", focus: str = "", direction: str = "both", loops: bool = True, at: dict[str, tuple[float, float]] | None = None,
                  missing: dict[str, list[str]] | None = None, change: tuple[str, str] | None = None, per_row: int = 2) -> Scene:
    """``panels``: name -> sender x receiver table, all with the same cell types. ``dots``: name -> size of each type. ``focus``: fade everything that
    does not touch this type. ``direction``: both | send | receive (of the focus type). ``change`` = (A, B): the tables are A minus B."""
    levels = list(next(iter(panels.values())).index)
    at = {**circle(levels), **(at or {})}
    top = max([float(np.abs(p.to_numpy(dtype=float)).max()) for p in panels.values() if p.size] + [1e-9])
    dtop = max([float(d.max()) for d in (dots or {}).values()] + [0.0])
    n, per_row = len(panels), min(per_row, len(panels))
    rows = -(-n // per_row)
    tall = 3.55
    sc = Scene(width=PANEL * per_row + LEGEND, top=0.0, bottom=rows * tall)
    away = np.zeros(2)
    for q, (name, m) in enumerate(panels.items()):
        ox, oy = PANEL * (q % per_row) + PANEL / 2, -(tall * (q // per_row)) - tall / 2 - (0.08 if n > 1 else 0)
        if n > 1 or name:
            sc.text(ox, oy + tall / 2 - 0.02, name, "center", "middle", bold=True, size=1.1)
        gone = (missing or {}).get(name, [])
        size = {g: 0.1 if dots is None else _radius(float(dots[name].get(g, 0)), dtop) for g in levels}
        links = [(float(m.loc[a, b]), a, b) for a in levels for b in levels]
        for v, a, b in sorted(links, key=lambda z: abs(z[0])):  # thick ones last, on top
            if v == 0 or abs(v) < lowest or (a == b and not loops):
                continue
            touch = not focus or (direction != "receive" and a == focus) or (direction != "send" and b == focus)
            if focus and not touch and direction != "both" and focus in (a, b):
                continue  # the other direction of the chosen type: left out, not only faded
            c = (UP if v > 0 else DOWN) if change else colors.get(a, "#555555")
            what = f"{a} → {b}: " + (f"{v:+,.0f}" if change and unit == "pairs" else f"{v:+.2f}" if change else f"{v:,.0f}" if unit == "pairs" else f"{v:.1f}") + f" {unit}"
            _arrow(sc, at[a], at[b], size[a], size[b], _width(v, top, lowest), c if touch else FADED, 0.75 if touch else 0.25, what, away)
        for k in range(len(sc.lines) - 1, -1, -1):  # from the circle's own coordinates to the panel
            if "done" in sc.lines[k]:
                break
            sc.lines[k].update(x=sc.lines[k]["x"] + ox, y=sc.lines[k]["y"] + oy, done=True)
        for a_ in sc.areas:
            if "done" not in a_:
                a_.update(x=a_["x"] + ox, y=a_["y"] + oy, done=True)
        near = {focus} | {b for v, a, b in links if a == focus and abs(v) >= max(lowest, 1e-12)} | {a for v, a, b in links if b == focus and abs(v) >= max(lowest, 1e-12)}
        for g in levels:
            x, y = at[g]
            off = g in gone
            fade = bool(focus) and g not in near
            tip = f"{g}: too few cells" if off else g if dots is None else f"{g}: {_num(float(dots[name].get(g, 0)))} {dot_name}"
            sc.dot(ox + x, oy + y, 0.06 if off else size[g], "#ffffff" if off else FADED if fade else colors.get(g, "#555555"), edge="#9aa0a6" if off else "#ffffff", hover=tip)
            u = np.array([x, y]) / (np.hypot(x, y) or 1)
            loop = loops and not off and float(m.loc[g, g]) != 0 and abs(float(m.loc[g, g])) >= lowest
            d = size[g] + (0.17 + 1.55 * (0.09 + 0.45 * size[g]) if loop else 0.07)
            ha = "left" if u[0] > 0.25 else "right" if u[0] < -0.25 else "center"
            va = "middle" if ha != "center" else "bottom" if u[1] > 0 else "top"
            sc.text(ox + x + u[0] * d, oy + y + u[1] * d, _wrap(g, 16 if ha == "center" else 12), ha, va, bold=g == focus, alpha=0.45 if fade else 1.0)
        for a_ in sc.areas:
            a_["done"] = True
    _network_legend(sc, PANEL * per_row + 0.1, top, dtop, lowest, unit, dot_name if dots is not None else "", change, bool(missing and any(missing.values())), bool(focus))
    return sc


def _wrap(g: str, n: int = 16) -> str:
    import textwrap

    return "\n".join(textwrap.wrap(str(g), n, break_long_words=False)[:3]) or str(g)


def _network_legend(sc: Scene, x: float, top: float, dtop: float, lowest: float, unit: str, dot_name: str, change, missing: bool, focus: bool) -> None:
    y = -0.35
    sc.text(x, y, "Line width:", bold=True, size=0.95, va="middle")
    what = {"pairs": "number of pairs", "strength": "summed strength"}.get(unit, unit)
    sc.text(x, y - 0.17, ("difference in " if change else "") + what, size=0.9)
    y -= 0.4
    whole = unit == "pairs"
    first = max(lowest, 1.0 if whole else top / 20)
    mid = (first + top) / 2
    for v in dict.fromkeys([first, round(mid) if whole else mid, top]):
        sc.line([x, x + 0.4], [y, y], GREY, _width(v, top, lowest), 0.9)
        sc.text(x + 0.48, y, _num(round(v, 0 if v >= 10 else 2)), size=0.9)
        y -= 0.2
    y -= 0.14
    sc.text(x, y, "Line colour", bold=True, size=0.95)
    y -= 0.22
    if change:
        for c, k in ((UP, change[0]), (DOWN, change[1])):
            sc.line([x, x + 0.4], [y, y], c, 4)
            sc.text(x + 0.48, y, _wrap(f"more in {k}", 18), size=0.9)
            y -= 0.26
    else:
        sc.text(x, y, "= the sender" + ("\n(grey: not linked to\nthe chosen type)" if focus else ""), size=0.9, va="top")
        y -= 0.5 if focus else 0.22
    if dot_name and dtop > 0:
        y -= 0.14
        sc.text(x, y, "Dot size:", bold=True, size=0.95)
        sc.text(x, y - 0.17, {"cells": "number of cells", "pairs": "pairs sent and received", "strength": "strength sent and\nreceived"}.get(dot_name, dot_name), size=0.9, va="top" if dot_name == "strength" else "middle")
        y -= 0.62 if dot_name == "strength" else 0.45
        for v in dict.fromkeys([_nice(dtop / 10), _nice(dtop / 2)] if dtop > 1 else [dtop]):
            sc.dot(x + 0.2, y, _radius(v, dtop), GREY)
            sc.text(x + 0.48, y, _num(v), size=0.9)
            y -= 0.36
    if missing:
        sc.dot(x + 0.2, y, 0.06, "#ffffff", edge="#9aa0a6")
        sc.text(x + 0.48, y, "too few cells", size=0.9)
        y -= 0.25
    sc.bottom = max(sc.bottom, -y)


@ST.styled("singlecell", after=_tag)
def network(panels, colors, *, title: str = "", **kw) -> go.Figure:
    return _draw(network_scene(panels, colors, **kw), title, 130 if len(panels) == 1 else 112)


@ST.styled("singlecell", after=S._finish)
def s_network(panels, colors, *, title="", **kw):
    return _s_draw(network_scene(panels, colors, **kw), title, 1.0 if len(panels) == 1 else 0.85)


# ------------------------------------------------------------------------- flow: sender -> ligand -> receptor -> receiver


def _stack(names: list[str], size: pd.Series, tall: float, gap: float) -> dict[str, list[float]]:
    """Top and height of each node of a column, centred."""
    unit = (tall - gap * (len(names) - 1)) / size[names].sum()
    y, out = 0.0, {}
    for n in names:
        h = float(size[n] * unit)
        out[n] = [y, h]
        y -= h + gap
    return out


def flow_scene(t: pd.DataFrame, colors: dict[str, str], *, weight: str = "strength") -> Scene:
    """Every signal is one band through four columns; its height is its strength, its colour the sender."""
    d = t.reset_index(drop=True).copy()
    cols = ["sender", "ligand", "receptor", "receiver"]
    sizes = {c: d.groupby(c)[weight].sum() for c in cols}
    order = {"sender": [g for g in colors if g in set(d["sender"])]}
    order["sender"] += [g for g in d["sender"].unique() if g not in order["sender"]]
    for prev, c in zip(cols, cols[1:], strict=False):  # each column sorted by where its bands come from
        rank = d[prev].map({g: i for i, g in enumerate(order[prev])})
        order[c] = list((rank * d[weight]).groupby(d[c]).sum().div(sizes[c]).sort_values(kind="stable").index)
    most = max(len(order[c]) for c in cols)
    gap = 0.06
    tall = max(2.6, 0.2 * most)
    xs = [1.35, 2.95, 4.65, 6.25]
    sc = Scene(width=7.6, top=0.45, bottom=tall + 0.35)
    node = {c: _stack(order[c], sizes[c], tall, gap if len(order[c]) * gap < tall * 0.5 else tall * 0.4 / len(order[c])) for c in cols}
    unit = {c: tall / 1 for c in cols}
    for c in cols:
        unit[c] = sum(h for _, h in node[c].values()) / d[weight].sum()
    place = {}
    for i, c in enumerate(cols):
        other = cols[i - 1] if i else cols[1]
        key = d[other].map({g: k for k, g in enumerate(order[other])})
        pos = {n: node[c][n][0] for n in order[c]}
        y0 = np.zeros(len(d))
        for k in key.sort_values(kind="stable").index:
            n = d.loc[k, c]
            y0[k] = pos[n]
            pos[n] -= d.loc[k, weight] * unit[c]
        place[c] = y0
    s = np.linspace(0, 1, 24)
    ease = s * s * (3 - 2 * s)
    wide = 0.09
    for k, r in d.iterrows():
        tip = f"{r['sender']} → {r['ligand']} → {r['receptor']} → {r['receiver']}: {weight} {r[weight]:.2f}"
        for i in range(3):
            a, b = cols[i], cols[i + 1]
            x = xs[i] + wide + (xs[i + 1] - xs[i] - 2 * wide) * s
            top = place[a][k] + (place[b][k] - place[a][k]) * ease
            ha, hb = r[weight] * unit[a], r[weight] * unit[b]
            low = top - (ha + (hb - ha) * ease)
            sc.area(np.r_[x, x[::-1], x[0]], np.r_[top, low[::-1], top[0]], colors.get(r["sender"], "#888888"), 0.5, hover=tip, z=0)
    for i, c in enumerate(cols):
        sc.text(xs[i], 0.3, {"sender": "Sending cells", "ligand": "Ligand", "receptor": "Receptor", "receiver": "Receiving cells"}[c], "center", bold=True)
        cell = c in ("sender", "receiver")
        for n, (y, h) in node[c].items():
            sc.area([xs[i] - wide, xs[i] + wide, xs[i] + wide, xs[i] - wide, xs[i] - wide], [y, y, y - h, y - h, y], colors.get(n, "#888888") if cell else GREY,
                    edge="#ffffff", hover=f"{n}: {sizes[c][n]:.1f}", z=1)
            left = c == "sender"
            sc.text(xs[i] + (-0.14 if left else 0.14), y - h / 2, _wrap(n) if cell and h > 0.3 else n, "right" if left else "left", size=0.95, italic=not cell)
    sc.text(0.05, -tall - 0.2, "Band = one signal: its height is the strength, its colour the sending cell type", size=0.9)
    return sc


@ST.styled("singlecell", after=_tag)
def flow(t, colors, *, title: str = "", **kw) -> go.Figure:
    return _draw(flow_scene(t, colors, **kw), title, 112)


@ST.styled("singlecell", after=S._finish)
def s_flow(t, colors, *, title="", **kw):
    return _s_draw(flow_scene(t, colors, **kw), title, 0.95)


# ------------------------------------------------------------------------- heatmaps, several side by side with one colour scale


def _ink_on(z: float, lo: float, hi: float, center: bool) -> str:
    f = (z - lo) / ((hi - lo) or 1)
    return "#ffffff" if (abs(f - 0.5) > 0.36 if center else f > 0.45) else "#222222"


def _cells(v: pd.DataFrame, sign: bool) -> np.ndarray:
    z = v.to_numpy(dtype=float)
    whole = np.allclose(z[np.isfinite(z)], np.round(z[np.isfinite(z)]))
    big = np.nanmax(np.abs(z), initial=0)
    f = ("{:+,.0f}" if sign else "{:,.0f}") if whole or big >= 100 else f"{{:{'+' if sign else ''}.{1 if big >= 2 else 2}f}}"
    return np.array([["" if not np.isfinite(x) or x == 0 else f.format(x) for x in row] for row in z], dtype=object)


def heats(panels: list[tuple[str, pd.DataFrame]], *, color: list[pd.DataFrame] | None = None, bar: str, xlab: str = "", ylab: str = "", center: bool = False,
          per_row: int = 2, top: float | None = None, title: str = "", numbers: bool = True) -> dict:
    """What both versions need. ``color``: tables that give the colour when it isn't the number itself."""
    z = [c.to_numpy(dtype=float) for c in (color or [p for _, p in panels])]
    hi = top or max([float(np.nanmax(np.abs(v))) if v.size and np.isfinite(v).any() else 0 for v in z] + [1e-9])
    return dict(z=z, lo=-hi if center else 0.0, hi=hi, scale=DIVERGING if center else STRENGTH, nc=min(per_row, len(panels)), nr=-(-len(panels) // min(per_row, len(panels))),
                text=[_cells(p, center) if numbers else None for _, p in panels])


@ST.styled("singlecell", after=_tag)
def heatmaps(panels, *, bar: str, xlab: str = "", ylab: str = "", center: bool = False, title: str = "", **kw) -> go.Figure:
    h = heats(panels, bar=bar, center=center, **kw)
    m = panels[0][1]
    nc, nr = h["nc"], h["nr"]
    long_x = max(len(str(c)) for _, p in panels for c in p.columns)
    cell = 26 if len(m) <= 20 else 21
    body = cell * len(m)
    foot = min(40 + 5 * long_x, 170)
    fig = make_subplots(rows=nr, cols=nc, subplot_titles=[n for n, _ in panels], shared_yaxes=True, shared_xaxes=True, horizontal_spacing=0.03,
                        vertical_spacing=45 / (nr * body + 45 * (nr - 1)) if nr > 1 else 0)
    for k, (name, p) in enumerate(panels):
        r, c = k // nc + 1, k % nc + 1
        z, tx = h["z"][k], h["text"][k]
        fig.add_trace(go.Heatmap(z=z, x=[str(v) for v in p.columns], y=[str(v) for v in p.index], zmin=h["lo"], zmax=h["hi"], colorscale=h["scale"], showscale=k == 0, xgap=1, ygap=1,
                                 colorbar=_cbar(bar) | dict(len=min(260, nr * body + 30), lenmode="pixels"), customdata=p.to_numpy(dtype=float), hovertemplate=(f"{name}<br>" if name else "") + (
                                     "%{y} → %{x}" if ylab == "Sender" else "%{y}, %{x}") + ": %{customdata:.3g}<extra></extra>"), row=r, col=c)
        if tx is not None:  # plotly picks black or white by the colour of the cell
            fig.data[-1].update(text=tx, texttemplate="%{text}", textfont=dict(size=ST.get().font_size * 0.8))
    fig = _layout(fig, title, height=nr * body + 45 * (nr - 1) + 60 + foot + (35 if title else 0))
    fig.update_xaxes(type="category", tickangle=-45, showticklabels=False, showline=False, ticks="")
    fig.update_yaxes(type="category", autorange="reversed", showline=False, ticks="", automargin=True)
    for c in range(1, nc + 1):  # names under the lowest panel of each column
        last = max(k // nc + 1 for k in range(len(panels)) if k % nc + 1 == c)
        fig.update_xaxes(showticklabels=True, title=xlab, row=last, col=c)
    for r in range(1, nr + 1):
        fig.update_yaxes(title=ylab, row=r, col=1)
    fig.update_layout(margin=dict(t=70 if title else 35, b=foot))
    return fig


@ST.styled("singlecell", after=S._finish)
def s_heatmaps(panels, *, bar, xlab="", ylab="", center=False, title="", **kw):
    from matplotlib.colors import LinearSegmentedColormap

    h = heats(panels, bar=bar, center=center, **kw)
    m = panels[0][1]
    nc, nr = h["nc"], h["nr"]
    cmap = LinearSegmentedColormap.from_list("h", h["scale"])
    fig, axs = S._subplots((1.9 + nc * max(1.2, 0.3 * m.shape[1]), 1.0 + nr * (0.35 + 0.22 * len(m))), nr, nc, squeeze=False, sharex=False, sharey=True)
    for k in range(nr * nc):
        ax = axs[k // nc][k % nc]
        if k >= len(panels):
            ax.axis("off")
            continue
        name, p = panels[k]
        z, tx = h["z"][k], h["text"][k]
        im = ax.imshow(z, cmap=cmap, vmin=h["lo"], vmax=h["hi"], aspect="auto")
        ax.set_title(name, fontsize=_fs() * 1.05)
        low = k + nc >= len(panels)
        ax.set_xticks(range(p.shape[1]), [str(c) for c in p.columns] if low else [], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(p)), [str(r) for r in p.index])
        ax.tick_params(length=0)
        ax.set(xlabel=xlab if low else "", ylabel=ylab if k % nc == 0 else "")
        for s in ax.spines.values():
            s.set_visible(False)
        if tx is not None:
            for i in range(z.shape[0]):
                for j in range(z.shape[1]):
                    if tx[i, j]:
                        ax.text(j, i, tx[i, j], ha="center", va="center", fontsize=_fs() * 0.72, color=_ink_on(z[i, j], h["lo"], h["hi"], center))
    fig.colorbar(im, ax=list(axs.ravel()), fraction=0.04, pad=0.02, shrink=min(1.0, 2.2 / (nr * (0.35 + 0.22 * len(m)))), label=bar)
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=S._label_fs() * 1.3)
    return fig
