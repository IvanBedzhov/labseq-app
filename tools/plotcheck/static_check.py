"""Checks of the exported (matplotlib) figures, the twins of the plots on screen: text over text, text over another
panel (a title on the group bar, gene names under the colour bar), legends over the data, rotated labels that collide,
"1e7" in a corner and empty plots. Used by ``collect.py`` for every figure that has an export."""

from __future__ import annotations

import numpy as np
from matplotlib.legend import Legend
from matplotlib.text import Annotation, Text

from labseq.static_plots import data_pixels


def _all_axes(fig) -> list:
    out = list(fig.axes)
    for sub in getattr(fig, "subfigs", []) or []:
        out += _all_axes(sub)
    return list(dict.fromkeys(out))


def _shown(t) -> bool:
    return t is not None and t.get_visible() and bool(t.get_text().strip())


def _overlap(a, b) -> float:
    """Shared area as a share of the smaller box."""
    w, h = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
    if w <= 1 or h <= 1:
        return 0.0
    return w * h / max(min(a.width * a.height, b.width * b.height), 1e-9)


def _tick_labels(ax, which: str, rend) -> list:
    axis = getattr(ax, f"{which}axis")
    if not (axis.get_visible() and ax.axison):
        return []
    out, k, frame = [], "xy".index(which), ax.get_window_extent(rend)
    lo, hi = (frame.x0, frame.x1) if which == "x" else (frame.y0, frame.y1)
    for t in axis.get_major_ticks():
        lab = t.label1 if t.label1.get_visible() else t.label2
        if _shown(lab) and lo - 2 <= lab.get_transform().transform(lab.get_position())[k] <= hi + 2:
            out.append(lab)
    return out


def _collisions(labels: list, rend, horizontal: bool) -> int:
    n = 0
    boxes = [(t, t.get_window_extent(rend)) for t in labels]
    boxes.sort(key=lambda p: (p[1].x0 + p[1].x1) if horizontal else (p[1].y0 + p[1].y1))
    for (a, ba), (_, bb) in zip(boxes[:-1], boxes[1:], strict=True):
        ang = a.get_rotation() % 180
        if horizontal and 5 < ang < 175:  # slanted: distance across the text against the letter height
            size = a.get_fontsize() * a.figure.dpi / 72
            pos = abs(a.get_transform().transform(a.get_position())[0] - _.get_transform().transform(_.get_position())[0])
            n += pos * np.sin(np.radians(ang)) < 0.8 * size
        else:
            n += _overlap(ba, bb) > 0.12
    return int(n)


def check(fig) -> list[str]:
    """Problems of one exported figure (empty list: none)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    axes = [a for a in _all_axes(fig) if a.get_visible()]
    err: list[str] = []
    texts: list[tuple[str, object, Text, object]] = []  # kind, axes, text, box
    for ax in axes:
        for which in "xy":
            labs = _tick_labels(ax, which, rend)
            n = _collisions(labs, rend, which == "x")
            if n:
                err.append(f"{n} tick label pair(s) collide ({labs[0].get_text()[:20]}…)")
            texts += [(f"{which} tick", ax, t, t.get_window_extent(rend)) for t in labs]
            axis = getattr(ax, f"{which}axis")
            if ax.axison and _shown(axis.get_label()):
                texts.append(("axis title", ax, axis.get_label(), axis.get_label().get_window_extent(rend)))
            off = axis.get_offset_text()
            if ax.axison and axis.get_visible() and _shown(off):
                err.append(f"'{off.get_text()}' in the corner of an axis")
        for t in (ax.title, ax._left_title, ax._right_title):
            if _shown(t):
                texts.append(("title", ax, t, t.get_window_extent(rend)))
        for t in ax.texts:
            if _shown(t):
                texts.append(("label", ax, t, Text.get_window_extent(t, rend) if isinstance(t, Annotation)
                              else t.get_window_extent(rend)))
    if _shown(getattr(fig, "_suptitle", None)):
        texts.append(("title", None, fig._suptitle, fig._suptitle.get_window_extent(rend)))
    legends = [(ax, ch) for ax in axes for ch in ax.get_children() if isinstance(ch, Legend) and ch.get_visible()]
    legends += [(None, lg) for lg in fig.legends if lg.get_visible()]

    for i, (ka, xa, ta, a) in enumerate(texts):
        for kb, xb, tb, b in texts[i + 1:]:
            if ka == kb and (xa is xb or "tick" in ka) and ka != "title":
                continue  # tick labels of one axis are measured above; point labels may touch
            if _overlap(a, b) > (0.4 if "tick" in ka and "tick" in kb and xa is xb else 0.1):  # corner numbers may touch
                err.append(f"{ka} '{ta.get_text()[:25]}' overlaps {kb} '{tb.get_text()[:25]}'")
    frames = [(ax, ax.patch.get_window_extent(rend)) for ax in axes if ax.axison or ax.images or ax.collections]
    for k, xa, t, a in texts:
        for ax, f in frames:
            same = xa is not None and np.allclose(xa.get_position().bounds, ax.get_position().bounds)
            if ax is xa or same or (xa is not None and xa in ax.child_axes) or (xa and ax in xa.child_axes):
                continue
            if _overlap(a, f) > 0.15:
                err.append(f"{k} '{t.get_text()[:25]}' lies over another panel")
                break
    for own, lg in legends:
        b = lg.get_window_extent(rend)
        for k, _, t, a in texts:
            if _overlap(a, b) > 0.15:
                err.append(f"legend over {k} '{t.get_text()[:25]}'")
        for ax in axes:
            if ax is not own and own is not None:
                continue
            p = data_pixels(ax)
            if len(p):
                hit = ((p[:, 0] > b.x0) & (p[:, 0] < b.x1) & (p[:, 1] > b.y0) & (p[:, 1] < b.y1)).sum()
                if hit > 3:
                    err.append(f"legend covers {hit} data points")
            for bar in ax.patches:
                if ax.axison and bar.get_visible() and hasattr(bar, "get_height") and \
                        _overlap(bar.get_window_extent(rend), b) > 0.3:
                    err.append("legend covers bars")
                    break
    if not any(ax.has_data() or ax.texts for ax in axes):
        err.append("nothing is drawn")
    seen: dict[str, int] = {}
    for e in err:
        seen[e] = seen.get(e, 0) + 1
    out = list(seen)
    return out[:6] + ([f"and {len(out) - 6} more"] if len(out) > 6 else [])
