"""Plots of the single-cell pages. Every plotly function has a matplotlib twin with the same arguments (``s_`` in front).

Rules kept here: one colour per cell type in every plot, cells drawn in mixed order so that none is systematically hidden
under others, replicates as dots, panels of one figure on the same scale unless switched off, and a note on the plot when
a group has too few cells.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from labseq import static_plots as S
from labseq import style as ST
from labseq.plots import _layout, _op, _outline, _ps, _tag

# 28 colours that stay apart next to each other (Okabe-Ito first, then darker and lighter steps)
CELL_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#8C6BB1", "#B2A000", "#5D4037", "#E7298A",
               "#66A61E", "#1B4F72", "#F4A582", "#01665E", "#C51B7D", "#7F7F7F", "#80CDC1", "#A6761D", "#6A51A3", "#FB6A4A",
               "#238B45", "#9ECAE1", "#BF812D", "#DD1C77", "#41AB5D", "#525252", "#FDD049", "#3690C0"]
PHASE_COLORS = {"G1": "#8FA3B8", "S": "#E69F00", "G2M": "#C2410C"}
OFF = "#d5d8dc"  # cells without the gene, or not picked
MAX_SCREEN = 120_000  # cells drawn on screen; exports draw all of them
SCALES = {"purple": ["#dcdfe3", "#c9b8dc", "#9e6fbf", "#6a2c91", "#2d0a4e"], "red": ["#dcdfe3", "#f3b9a2", "#e4694d", "#b3182b", "#5c0011"],
          "blue": ["#dcdfe3", "#a9cbe3", "#4a90c4", "#0b559f", "#052b5c"]}


def cell_colors(levels: list[str], have: dict[str, str] | None = None) -> dict[str, str]:
    """A colour for each level: the given ones (from the file or picked), the others from :data:`CELL_COLORS`."""
    have = have or {}
    used = {c.lower() for c in have.values()}
    free = [c for c in CELL_COLORS if c.lower() not in used] or CELL_COLORS
    out, i = {}, 0
    for v in levels:
        if v in have:
            out[v] = have[v]
        else:
            out[v] = free[i % len(free)]
            i += 1
    return out


def axis_names(name: str, variance: np.ndarray | None = None) -> tuple[str, str]:
    """'UMAP 1', 'UMAP 2'; for a PCA with the share of variance when the file has it."""
    if variance is not None and len(variance) > 1:
        return tuple(f"{name} {i + 1} ({100 * variance[i]:.1f} %)" for i in range(2))
    return f"{name} 1", f"{name} 2"


def _panels(panel, n: int, order: list[str] | None):
    if panel is None:
        return [("", np.arange(n))]
    p = np.asarray(panel, dtype=object).astype(str)
    lv = [x for x in (order or list(dict.fromkeys(p))) if x]
    return [(v, np.flatnonzero(p == v)) for v in lv if (p == v).any()]


def _mix(ix: np.ndarray, limit: int | None, seed: int = 0) -> np.ndarray:
    ix = np.random.default_rng(seed).permutation(ix)
    return ix[:limit] if limit else ix


def _size(n: int) -> float:
    return 6.0 if n < 1500 else 4.5 if n < 6000 else 3.2 if n < 25_000 else 2.2 if n < 80_000 else 1.6


def _grid(k: int) -> tuple[int, int]:
    nc = k if k <= 3 else 2 if k == 4 else 3
    return int(np.ceil(k / nc)), nc


def _ranges(xy: np.ndarray):
    lo, hi = np.nanmin(xy, axis=0), np.nanmax(xy, axis=0)
    pad = (hi - lo) * 0.04 + 1e-9
    return (lo - pad), (hi + pad)


def _umap_frame(panels, xy, title, axes, numbers, right: int):
    nr, nc = _grid(len(panels))
    fig = make_subplots(rows=nr, cols=nc, subplot_titles=[f"{t} ({len(i):,} cells)" if t else "" for t, i in panels]
                        if len(panels) > 1 else None, horizontal_spacing=0.05, vertical_spacing=0.12 if nr > 1 else 0)
    fig = _layout(fig, title, height=(270 if nc > 2 else 330 if nc > 1 else 430) * nr + 60)
    lo, hi = _ranges(xy)
    for k in range(len(panels)):
        r, c = k // nc + 1, k % nc + 1
        ref = "" if k == 0 else str(k + 1)
        fig.update_xaxes(range=[lo[0], hi[0]], title=axes[0], showticklabels=numbers, ticks="outside" if numbers else "",
                         showgrid=False, constrain="domain", row=r, col=c)
        fig.update_yaxes(range=[lo[1], hi[1]], title=axes[1] if c == 1 else None, showticklabels=numbers,
                         ticks="outside" if numbers else "", showgrid=False, scaleanchor=f"x{ref}", constrain="domain", constraintoward="top", row=r, col=c)
    if len(panels) > 1:  # zooming one map zooms the others to the same cells
        fig.update_xaxes(matches="x")
        fig.update_yaxes(matches="y")
    fig.update_layout(margin=dict(t=(76 if len(panels) > 1 else 50) if title else (40 if len(panels) > 1 else 20), r=right))
    return fig, nc


def _middle(xy: np.ndarray) -> np.ndarray:
    """The cell nearest to the median: a label there always lies on the cells."""
    m = np.median(xy, axis=0)
    return xy[np.argmin(((xy - m) ** 2).sum(axis=1))]


@ST.styled("singlecell", after=_tag)
def umap_groups(xy: np.ndarray, labels, colors: dict[str, str], *, panel=None, panel_order=None, title: str = "", legend: str = "",
                axes=("UMAP 1", "UMAP 2"), numbers: bool = False, names_on: bool = True, highlight=None, size: float = 1.0) -> go.Figure:
    """Cells coloured by a group (cell type, condition, phase…), optionally one panel per condition."""
    labels = np.asarray(labels, dtype=object).astype(str)
    panels = _panels(panel, len(labels), panel_order)
    fig, nc = _umap_frame(panels, xy, title, axes, numbers, 20)
    lim = MAX_SCREEN // len(panels)
    pick = set(highlight or [])
    cmap = {v: (c if not pick or v in pick else OFF) for v, c in colors.items()}
    n = max(len(i) for _, i in panels)
    for k, (_, ix) in enumerate(panels):
        d = _mix(ix, lim)
        if pick:  # picked cells on top of the grey ones
            d = d[np.argsort(np.isin(labels[d], list(pick)), kind="stable")]
        fig.add_trace(go.Scattergl(x=xy[d, 0], y=xy[d, 1], mode="markers", showlegend=False, text=labels[d],
                                   hovertemplate="%{text}<extra></extra>",
                                   marker=dict(size=_ps(_size(n) * size), color=[cmap.get(v, OFF) for v in labels[d]],
                                               opacity=_op(0.85), line=_outline())), row=k // nc + 1, col=k % nc + 1)
        if names_on:
            for v in colors:
                at = ix[labels[ix] == v]
                if len(at) and (not pick or v in pick):
                    x, y = _middle(xy[at])
                    fig.add_annotation(x=x, y=y, text=f"<b>{v}</b>", showarrow=False, bgcolor=ST.label_bg(),
                                       font=dict(size=ST.get().font_size * 0.85, color=ST.ink()), row=k // nc + 1, col=k % nc + 1)
    have = set(labels)
    for v in colors:
        if v in have:
            fig.add_trace(go.Scattergl(x=[None], y=[None], mode="markers", name=v, marker=dict(size=10, color=cmap[v])),
                          row=1, col=1)
    fig.update_layout(legend=dict(title=legend, itemsizing="constant", itemclick=False, itemdoubleclick=False))
    if nc > 1:  # below the maps, so that they get the whole width
        extra = 34 + 22 * int(np.ceil(sum(v in have for v in colors) / 4))
        fig.update_layout(height=fig.layout.height + extra, margin_b=extra + 50,
                          legend=dict(title=None, orientation="h", yref="container", y=0.01, yanchor="bottom", x=0, xanchor="left"))
    return fig


def _limits(v: np.ndarray, center: bool, top: float = 99.5) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, 1.0
    if center:
        m = float(np.percentile(np.abs(v), top)) or 1.0
        return -m, m
    lo = min(0.0, float(v.min()))
    on = v[v > 0]
    hi = float(np.percentile(on, top)) if len(on) else 1.0
    return lo, max(hi, lo + 1e-6)


def _colorscale(scale: str, center: bool):
    s = ST.get()
    if center:
        return s.div_scale
    if scale in SCALES:
        c = SCALES[scale]
        return [[i / (len(c) - 1), x] for i, x in enumerate(c)]
    return s.seq_scale


@ST.styled("singlecell", after=_tag)
def umap_values(xy: np.ndarray, values: np.ndarray, *, panel=None, panel_order=None, title: str = "", bar: str = "Expression",
                axes=("UMAP 1", "UMAP 2"), numbers: bool = False, same_scale: bool = True, on_top: bool = False, center: bool = False,
                scale: str = "purple", limits: tuple[float, float] | None = None, size: float = 1.0) -> go.Figure:
    """Cells coloured by a number (a gene, a score). Panels share one colour scale unless ``same_scale`` is off."""
    values = np.asarray(values, dtype=float)
    panels = _panels(panel, len(values), panel_order)
    fig, nc = _umap_frame(panels, xy, title, axes, numbers, 90)
    shown = np.concatenate([i for _, i in panels])
    lim_all = limits or _limits(values[shown], center)
    n = max(len(i) for _, i in panels)
    own = not same_scale and len(panels) > 1
    for k, (t, ix) in enumerate(panels):
        d = _mix(ix, MAX_SCREEN // len(panels))
        if on_top:
            d = d[np.argsort(values[d], kind="stable")]
        lo, hi = _limits(values[ix], center) if own else lim_all
        fig.add_trace(go.Scattergl(
            x=xy[d, 0], y=xy[d, 1], mode="markers", showlegend=False, customdata=values[d],
            hovertemplate="%{customdata:.2f}<extra></extra>",
            marker=dict(size=_ps(_size(n) * size), color=values[d], cmin=lo, cmax=hi, colorscale=_colorscale(scale, center),
                        opacity=_op(0.9), line=_outline(), showscale=own or k == 0,
                        colorbar=dict(title=dict(text=t if own else bar), thickness=14, len=0.6, y=0.5,
                                      x=1.01 + (0.09 * k if own else 0)))), row=k // nc + 1, col=k % nc + 1)
    if own:
        fig.update_layout(margin=dict(r=80 + 75 * len(panels)))
    return fig


@ST.styled("singlecell", after=_tag)
def dotplot(mean: pd.DataFrame, pct: pd.DataFrame, *, title: str = "", bar: str = "Mean expression", center: bool = False,
            scale: str = "red") -> go.Figure:
    """Genes (columns; many genes: rows) x groups: colour = mean expression, dot area = percent of cells with the gene."""
    g, t = list(mean.columns), list(mean.index)
    x, y = np.meshgrid(np.arange(len(g)), np.arange(len(t)))
    tall = _genes_on_rows(mean)
    if tall:
        x, y = y, x
    v, p = mean.to_numpy(dtype=float).ravel(), pct.to_numpy(dtype=float).ravel()
    lo, hi = _limits(v, center, 100)
    fig = go.Figure(go.Scatter(
        x=x.ravel(), y=y.ravel(), mode="markers", showlegend=False,
        customdata=np.column_stack([np.tile(g, len(t)), np.repeat(t, len(g)), v.round(2).astype(str), p.round(1).astype(str)]),
        hovertemplate="%{customdata[0]} in %{customdata[1]}<br>mean %{customdata[2]}<br>%{customdata[3]} % of cells<extra></extra>",
        marker=dict(size=_dot_px(p), color=v, cmin=lo, cmax=hi, colorscale=_colorscale(scale, center),
                    line=dict(width=0.5, color=ST.faint()), colorbar=dict(title=bar, thickness=14, len=0.55, y=1, yanchor="top"))))
    for q in (20, 50, 100):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{q} %", marker=dict(size=float(_dot_px(np.array([q]))[0]),
                                                                                              color="#8a8f98")))
    across, down = (t, g) if tall else (g, t)
    fig = _layout(fig, title, height=max(330, (24 if tall else 34) * len(down) + 170))
    fig.update_xaxes(tickvals=list(range(len(across))), ticktext=across, tickangle=-45 if tall else -60 if len(g) > 8 else 0,
                     range=[-0.6, len(across) - 0.4])
    fig.update_yaxes(tickvals=list(range(len(down))), ticktext=down, range=[len(down) - 0.4, -0.6])
    fig.update_layout(legend=dict(title="Cells with<br>the gene", x=1.02, y=0.3, yanchor="top", itemsizing="trace"), margin=dict(r=120, l=20))
    fig.update_yaxes(automargin=True)
    return fig


def _genes_on_rows(mean: pd.DataFrame) -> bool:
    """More than 16 genes would crowd the x axis."""
    return mean.shape[1] > max(16, mean.shape[0])


def _dot_px(p: np.ndarray, full: float = 22.0) -> np.ndarray:
    return np.maximum(full * np.sqrt(np.clip(np.nan_to_num(p), 0, 100) / 100), 1.0)


def sample_violin(values: np.ndarray, group, cond, sample, per: int = 3000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells for :func:`violin` (at most ``per`` random ones per violin) and the mean of each replicate (all cells)."""
    d = pd.DataFrame({"group": np.asarray(group, dtype=object), "condition": np.asarray(cond, dtype=object), "sample":
                      np.asarray(sample, dtype=object), "value": np.asarray(values, dtype=float)})
    d = d[(d["group"] != "") & (d["condition"] != "")]
    m = d.groupby(["group", "condition", "sample"], sort=False)["value"].agg(["mean", "size"]).reset_index()
    d = d.sample(frac=1, random_state=0).groupby(["group", "condition"], sort=False).head(per)
    return d.drop(columns="sample"), m[m["sample"] != ""]


def _offsets(k: int) -> np.ndarray:
    w = 0.8 / k
    return (np.arange(k) - (k - 1) / 2) * w


@ST.styled("singlecell", after=_tag)
def violin(cells: pd.DataFrame, reps: pd.DataFrame, groups: list[str], conds: list[str], colors: dict[str, str], *, title: str = "",
           ylab: str = "Expression (log, normalised)", few: int = 20) -> go.Figure:
    """Cells as violins, the mean of each replicate as a dot (the dots are what a test compares)."""
    fig = go.Figure()
    off = _offsets(len(conds))
    n = cells.groupby(["group", "condition"]).size()
    for j, c in enumerate(conds):
        col = colors.get(c, "#888888")
        first = True
        for i, g in enumerate(groups):
            v = cells.loc[(cells["group"] == g) & (cells["condition"] == c), "value"]
            if n.get((g, c), 0) >= few:
                fig.add_trace(go.Violin(x0=i + off[j], y=v, width=0.76 / len(conds), points=False, line=dict(color=col, width=1.2),
                                        fillcolor=col, opacity=0.45, name=c, legendgroup=c, showlegend=first, spanmode="hard",
                                        scalemode="width", hoverinfo="skip", meanline_visible=False))
                first = False
            r = reps[(reps["group"] == g) & (reps["condition"] == c)]
            if len(r):
                x = i + off[j] + (np.arange(len(r)) - (len(r) - 1) / 2) * min(0.08, 0.3 / len(conds) / max(len(r), 1))
                fig.add_trace(go.Scatter(x=x, y=r["mean"], mode="markers", showlegend=False, legendgroup=c,
                                         customdata=np.column_stack([r["sample"], r["size"].astype(str)]),
                                         hovertemplate="%{customdata[0]}: mean %{y:.2f} (%{customdata[1]} cells)<extra></extra>",
                                         marker=dict(size=_ps(8), color=col, line=dict(width=1.2, color=ST.ink()))))
    _few_marks(fig, cells, groups, conds, few)
    fig = _layout(fig, title, height=460)
    fig.update_xaxes(tickvals=list(range(len(groups))), ticktext=groups, range=[-0.6, len(groups) - 0.4],
                     tickangle=-35 if len(groups) > 5 else 0)
    fig.update_yaxes(title=ylab, rangemode="tozero")
    fig.add_annotation(text="dot = mean of one replicate", x=1, y=1.0, xref="paper", yref="paper", showarrow=False, xanchor="right",
                       yanchor="bottom", font=dict(size=ST.get().font_size * 0.8, color=ST.faint()))
    return fig


def _few_marks(fig, cells, groups, conds, few) -> None:
    n = cells.groupby(["group", "condition"]).size()
    for i, g in enumerate(groups):
        if any(n.get((g, c), 0) < few for c in conds):
            fig.add_annotation(x=i, y=0, yref="paper", yanchor="bottom", showarrow=False, text="too few<br>cells",
                               font=dict(size=ST.get().font_size * 0.75, color=ST.faint()))


@ST.styled("singlecell", after=_tag)
def stacked(share: pd.DataFrame, colors: dict[str, str], *, groups: pd.Series | None = None, title: str = "", ylab: str = "% of cells",
            legend: str = "") -> go.Figure:
    """Shares (rows add up to 1) as stacked bars, one bar per replicate, the replicates of a condition together."""
    rows = list(share.index)
    x = [[str(groups[r]) for r in rows], rows] if groups is not None else rows
    fig = go.Figure([go.Bar(x=x, y=100 * share[c], name=str(c), marker=dict(color=colors.get(c, "#888"), line=dict(width=0.4, color=ST.paper())),
                            hovertemplate=f"{c}: %{{y:.1f}} %<extra></extra>") for c in share])
    fig = _layout(fig, title, height=480, barmode="stack")
    fig.update_yaxes(title=ylab, range=[0, 100])
    fig.update_layout(legend=dict(title=legend, traceorder="normal"), bargap=0.15)
    long = max((len(str(r)) for r in rows), default=0)
    if groups is None and long > 6:  # names end at their bar and get the room they need, so the bars keep their height
        fig.update_xaxes(tickangle=-45)
        fig.update_layout(height=480 + max(0, int(5 * long) - 80))
    return fig


@ST.styled("singlecell", after=_tag)
def replicate_dots(d: pd.DataFrame, groups: list[str], conds: list[str], colors: dict[str, str], *, title: str = "", ylab: str = "",
                   notes: dict[str, str] | None = None, log: bool = False, zero: bool = True) -> go.Figure:
    """One dot per replicate and a line at the mean, for each group and condition (``d``: group, condition, sample, value)."""
    fig = go.Figure()
    off = _offsets(len(conds))
    for j, c in enumerate(conds):
        col = colors.get(c, "#888888")
        s = d[d["condition"] == c]
        xs, ys, tx, lx, ly = [], [], [], [], []
        for i, g in enumerate(groups):
            r = s[(s["group"] == g) & s["value"].notna()]
            k = len(r)
            xs += list(i + off[j] + (np.arange(k) - (k - 1) / 2) * min(0.09, 0.45 / len(conds) / max(k, 1)))
            ys += list(r["value"])
            tx += list(r["sample"].astype(str))
            if k:
                w = 0.3 / len(conds)
                lx += [i + off[j] - w, i + off[j] + w, None]
                ly += [r["value"].mean()] * 2 + [None]
        fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color=col, width=2.5), showlegend=False, legendgroup=c, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=c, legendgroup=c, text=tx, hovertemplate="%{text}: %{y:.3g}<extra></extra>",
                                 marker=dict(size=_ps(9), color=col, opacity=_op(0.9), line=dict(width=1, color=ST.ink()))))
    fig = _layout(fig, title, height=470)
    fig.update_xaxes(tickvals=list(range(len(groups))), ticktext=groups, range=[-0.6, len(groups) - 0.4],
                     tickangle=-35 if len(groups) > 5 else 0)
    v = d["value"].dropna()
    if log and (v > 0).any():
        fig.update_yaxes(type="log")
    elif len(v):
        lo, hi = float(v.min()), float(v.max())
        pad = (hi - lo or abs(hi) or 1) * 0.12
        fig.update_yaxes(range=[0 if zero and lo >= 0 else lo - pad, hi + 1.6 * pad])
    fig.update_yaxes(title=ylab)
    for i, g in enumerate(groups):
        t = (notes or {}).get(g)
        if t:
            fig.add_annotation(x=i, y=1, yref="paper", yanchor="top", text=t, showarrow=False, font=dict(size=ST.get().font_size * 0.8,
                                                                                                         color=ST.ink()))
    if not zero:
        fig.add_hline(y=0, line=dict(width=1, dash="dot", color=ST.faint()))
    return fig


# ------------------------------------------------------------------------- matplotlib twins


def _s_axes(panels, xy, title, axes, numbers):
    nr, nc = _grid(len(panels))
    fig, ax = S._subplots((3.0 * nc + 1.0, 2.9 * nr), nr, nc, squeeze=False)
    lo, hi = _ranges(xy)
    for k, a in enumerate(ax.ravel()):
        if k >= len(panels):
            a.axis("off")
            continue
        a.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xlabel=axes[0])
        a.set_aspect("equal", adjustable="box")
        if k % nc == 0:
            a.set_ylabel(axes[1])
        if not numbers:
            a.set_xticks([])
            a.set_yticks([])
        if len(panels) > 1:
            a.set_title(f"{panels[k][0]} ({len(panels[k][1]):,} cells)", fontsize=S._label_fs() * 1.1)
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=S._label_fs() * 1.3)
    return fig, ax.ravel()


def _s_dot(n: int, size: float) -> float:
    return S._ps((_size(n) * size * 0.42) ** 2)


@ST.styled("singlecell", after=S._finish)
def s_umap_groups(xy, labels, colors, *, panel=None, panel_order=None, title="", legend="", axes=("UMAP 1", "UMAP 2"), numbers=False,
                  names_on=True, highlight=None, size=1.0):
    from matplotlib import patheffects
    from matplotlib.lines import Line2D

    labels = np.asarray(labels, dtype=object).astype(str)
    panels = _panels(panel, len(labels), panel_order)
    fig, axs = _s_axes(panels, xy, title, axes, numbers)
    pick = set(highlight or [])
    cmap = {v: (c if not pick or v in pick else OFF) for v, c in colors.items()}
    n = max(len(i) for _, i in panels)
    for a, (_, ix) in zip(axs, panels, strict=False):
        d = _mix(ix, None)
        if pick:
            d = d[np.argsort(np.isin(labels[d], list(pick)), kind="stable")]
        a.scatter(xy[d, 0], xy[d, 1], s=_s_dot(n, size), c=[cmap.get(v, OFF) for v in labels[d]], alpha=S._op(0.9), rasterized=True,
                  **S._edge())
        if names_on:
            for v in colors:
                at = ix[labels[ix] == v]
                if len(at) and (not pick or v in pick):
                    x, y = _middle(xy[at])
                    a.text(x, y, v, ha="center", va="center", fontsize=S._label_fs() * (0.9 if len(panels) == 1 else 0.75), fontweight="bold",
                           path_effects=[patheffects.withStroke(linewidth=2, foreground="white")])
    have = [v for v in colors if v in set(labels)]
    axs[min(_grid(len(panels))[1], len(panels)) - 1].legend(
        handles=[Line2D([], [], marker="o", ls="", color=cmap[v], ms=4.5, label=v) for v in have], title=legend or None, frameon=False,
        loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=S._label_fs() * 0.9, ncols=1 + len(have) // 22)
    return fig


def _s_cmap(scale: str, center: bool):
    from matplotlib.colors import LinearSegmentedColormap

    s = ST.get()
    if center:
        return s.div_cmap
    return LinearSegmentedColormap.from_list(scale, SCALES[scale]) if scale in SCALES else s.seq_cmap


@ST.styled("singlecell", after=S._finish)
def s_umap_values(xy, values, *, panel=None, panel_order=None, title="", bar="Expression", axes=("UMAP 1", "UMAP 2"), numbers=False,
                  same_scale=True, on_top=False, center=False, scale="purple", limits=None, size=1.0):
    values = np.asarray(values, dtype=float)
    panels = _panels(panel, len(values), panel_order)
    fig, axs = _s_axes(panels, xy, title, axes, numbers)
    lim_all = limits or _limits(values[np.concatenate([i for _, i in panels])], center)
    n = max(len(i) for _, i in panels)
    own = not same_scale and len(panels) > 1
    for a, (_, ix) in zip(axs, panels, strict=False):
        d = _mix(ix, None)
        if on_top:
            d = d[np.argsort(values[d], kind="stable")]
        lo, hi = _limits(values[ix], center) if own else lim_all
        im = a.scatter(xy[d, 0], xy[d, 1], s=_s_dot(n, size), c=values[d], vmin=lo, vmax=hi, cmap=_s_cmap(scale, center),
                       alpha=S._op(0.95), rasterized=True, **S._edge())
        if own:
            _solid(fig.colorbar(im, ax=a, shrink=0.55, pad=0.02, label=bar))
    if not own:
        _solid(fig.colorbar(im, ax=list(axs[:len(panels)]), shrink=0.55, pad=0.02, label=bar))
    return fig


def _solid(cb) -> None:
    cb.solids.set_alpha(1)


@ST.styled("singlecell", after=S._finish)
def s_dotplot(mean, pct, *, title="", bar="Mean expression", center=False, scale="red"):
    g, t = list(mean.columns), list(mean.index)
    tall = _genes_on_rows(mean)
    across, down = (t, g) if tall else (g, t)
    fig, ax = S._subplots((1.9 + 0.27 * len(across) + 1.2, 1.1 + (0.21 if tall else 0.27) * len(down)))
    x, y = np.meshgrid(np.arange(len(g)), np.arange(len(t)))
    if tall:
        x, y = y, x
    v, p = mean.to_numpy(dtype=float).ravel(), pct.to_numpy(dtype=float).ravel()
    lo, hi = _limits(v, center, 100)
    area = lambda q: (_dot_px(np.asarray(q, dtype=float)) * 0.5) ** 2  # noqa: E731
    im = ax.scatter(x.ravel(), y.ravel(), s=area(p), c=v, vmin=lo, vmax=hi, cmap=_s_cmap(scale, center), edgecolor="#777777", linewidth=0.3)
    ax.set(xlim=(-0.6, len(across) - 0.4), ylim=(len(down) - 0.4, -0.6))
    ax.set_xticks(range(len(across)), across, rotation=45 if tall else 60, ha="right", rotation_mode="anchor", fontstyle="normal" if tall else "italic")
    ax.set_yticks(range(len(down)), down, fontstyle="italic" if tall else "normal")
    fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02, label=bar, anchor=(0, 1.0))
    h = [ax.scatter([], [], s=float(area([q])[0]), color="#8a8f98", label=f"{q} %") for q in (20, 50, 100)]
    ax.legend(handles=h, title="Cells with the gene", loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False,
              fontsize=S._label_fs() * 0.9, title_fontsize=S._label_fs() * 0.9)
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=S._label_fs() * 1.3)
    return fig


def _s_groups(ax, groups) -> None:
    ax.set_xlim(-0.6, len(groups) - 0.4)
    long = len(groups) > 4
    ax.set_xticks(range(len(groups)), groups, rotation=35 if long else 0, ha="right" if long else "center", rotation_mode="anchor")


def _s_legend(ax, conds, colors) -> None:
    from matplotlib.lines import Line2D

    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=colors.get(c, "#888"), markeredgecolor="#222", ms=5, label=c) for c in conds],
              frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))


@ST.styled("singlecell", after=S._finish)
def s_violin(cells, reps, groups, conds, colors, *, title="", ylab="Expression (log, normalised)", few=20):
    fig, ax = S._subplots((1.6 + 0.8 * len(groups), 3.0))
    off = _offsets(len(conds))
    for j, c in enumerate(conds):
        col = colors.get(c, "#888888")
        for i, g in enumerate(groups):
            v = cells.loc[(cells["group"] == g) & (cells["condition"] == c), "value"].to_numpy()
            if len(v) >= few and np.ptp(v) > 0:
                b = ax.violinplot([v], [i + off[j]], widths=0.76 / len(conds), showextrema=False)["bodies"][0]
                b.set(facecolor=col, edgecolor=col, alpha=0.45, linewidth=0.8)
            r = reps[(reps["group"] == g) & (reps["condition"] == c)]
            x = i + off[j] + (np.arange(len(r)) - (len(r) - 1) / 2) * min(0.08, 0.3 / len(conds) / max(len(r), 1))
            ax.scatter(x, r["mean"], s=S._ps(16), color=col, edgecolor="#222222", linewidth=0.7, zorder=3)
            if len(v) < few and j == 0:
                ax.text(i, 0.01, "too few\ncells", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color="#777777",
                        fontsize=S._label_fs() * 0.8)
    _s_groups(ax, groups)
    low = float(cells["value"].min()) if len(cells) else 0.0
    ax.set_ylim(bottom=low - 0.04 * (ax.get_ylim()[1] - low) if low < 0 else 0)
    ax.set_ylabel(ylab)
    _s_legend(ax, conds, colors)
    S._title(ax, title)
    return fig


@ST.styled("singlecell", after=S._finish)
def s_stacked(share, colors, *, groups=None, title="", ylab="% of cells", legend=""):
    fig, ax = S._subplots((1.9 + 0.42 * len(share), 3.1))
    bottom = np.zeros(len(share))
    for c in share:
        v = 100 * share[c].fillna(0).to_numpy()
        ax.bar(range(len(share)), v, bottom=bottom, color=colors.get(c, "#888"), width=0.85, label=str(c), edgecolor="white", linewidth=0.3)
        bottom += v
    long = max(len(str(r)) for r in share.index) > 6
    ax.set_xticks(range(len(share)), list(share.index), rotation=45 if long else 0, ha="right" if long else "center", rotation_mode="anchor")
    ax.set(ylim=(0, 100), ylabel=ylab)
    if groups is not None:
        g = [str(groups[r]) for r in share.index]
        for v in dict.fromkeys(g):
            at = [i for i, k in enumerate(g) if k == v]
            ax.text(np.mean(at), 101.5, v, ha="center", va="bottom", fontweight="bold")
            if at[0]:
                ax.axvline(at[0] - 0.5, color="#555555", lw=0.8)
    h, lb = ax.get_legend_handles_labels()
    ax.legend(h, lb, title=legend or None, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=S._label_fs() * 0.9)
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=S._label_fs() * 1.3)
    return fig


@ST.styled("singlecell", after=S._finish)
def s_replicate_dots(d, groups, conds, colors, *, title="", ylab="", notes=None, log=False, zero=True):
    fig, ax = S._subplots((1.6 + 0.8 * len(groups), 3.0))
    off = _offsets(len(conds))
    for j, c in enumerate(conds):
        col = colors.get(c, "#888888")
        for i, g in enumerate(groups):
            r = d[(d["condition"] == c) & (d["group"] == g) & d["value"].notna()]
            k = len(r)
            if not k:
                continue
            x = i + off[j] + (np.arange(k) - (k - 1) / 2) * min(0.09, 0.45 / len(conds) / k)
            w = 0.3 / len(conds)
            ax.plot([i + off[j] - w, i + off[j] + w], [r["value"].mean()] * 2, color=col, lw=1.6)
            ax.scatter(x, r["value"], s=S._ps(20), color=col, edgecolor="#222222", linewidth=0.6, alpha=S._op(0.95), zorder=3)
    _s_groups(ax, groups)
    v = d["value"].dropna()
    if log and (v > 0).any():
        ax.set_yscale("log")
    elif len(v):
        lo, hi = float(v.min()), float(v.max())
        pad = (hi - lo or abs(hi) or 1) * 0.12
        ax.set_ylim(0 if zero and lo >= 0 else lo - pad, hi + 1.6 * pad)
    if not zero:
        ax.axhline(0, color="#999999", lw=0.8, ls=":")
    for i, g in enumerate(groups):
        t = (notes or {}).get(g)
        if t:
            ax.text(i, 0.995, t.replace("<br>", "\n"), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=S._label_fs() * 0.85)
    ax.set_ylabel(ylab)
    _s_legend(ax, conds, colors)
    S._title(ax, title)
    return fig
