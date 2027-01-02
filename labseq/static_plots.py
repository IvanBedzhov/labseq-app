"""Publication-style static figures (matplotlib) for SVG / PDF / PNG export.

Same arguments as the interactive versions in :mod:`labseq.plots`. Fonts, sizes, colours and
the journal width come from the active :class:`labseq.style.FigureStyle`. Text stays text in
SVG and PDF, so figures can be edited in Illustrator or Inkscape.

Every function draws into the figure returned by :func:`_figure`, which is normally a new
figure but can be a panel of a multi-panel figure (see :func:`compose`).
"""

from __future__ import annotations

import io
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap, TwoSlopeNorm  # noqa: E402

from labseq import plots as P  # noqa: E402
from labseq import style as ST  # noqa: E402
from labseq.analysis.heatmap import HeatmapData  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",  # keep text editable in Illustrator/Inkscape
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MPL_MARKERS = ["o", "s", "D", "^", "X", "P", "*", "h"]
_PANELS: list = []  # subfigures handed out by compose()


def _figure(figsize: tuple[float, float]):
    """A new figure sized to the journal width, or the next panel when composing a figure."""
    s = ST.get()
    plt.rcParams.update(s.mpl_rc())
    if _PANELS:
        return _PANELS.pop(0)
    return plt.figure(figsize=s.fit(figsize))


def _subplots(figsize: tuple[float, float], *args, **kw):
    fig = _figure(figsize)
    return fig, fig.subplots(*args, **kw)


def _ps(size: float) -> float:
    return size * ST.get().point_size


def _op(opacity: float) -> float:
    return float(min(1.0, max(0.05, opacity * ST.get().opacity)))


def _edge(default: str = "none", width: float = 0.0) -> dict:
    """Point outline: the style's 'outline points' setting, else the plot's default."""
    if ST.get().outline:
        return dict(edgecolor="#222222", linewidth=0.4)
    return dict(edgecolor=default, linewidth=width)


def _all_axes(fig):
    axes = list(getattr(fig, "axes", []))
    for sub in getattr(fig, "subfigs", []) or []:
        axes += _all_axes(sub)
    return axes


def _positions(axis) -> None:
    """Genome positions in Mb or with thousands separators, never as 9.596 with '1e7' in the corner."""
    from matplotlib.ticker import FuncFormatter, ScalarFormatter

    fmt = axis.get_major_formatter()
    if axis.get_scale() != "linear" or type(fmt) is not ScalarFormatter:
        return
    lo, hi = sorted(axis.get_view_interval())
    label = axis.get_label().get_text()
    if hi >= 1e6 and ("position" in label.lower() or "(bp)" in label):
        ticks = axis.get_majorticklocs()
        step = (ticks[1] - ticks[0]) / 1e6 if len(ticks) > 1 else 1.0
        dec = int(min(6, max(0, np.ceil(-np.log10(step) - 1e-9)))) if step > 0 else 2
        axis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / 1e6:.{dec}f}"))
        axis.set_label_text(label.replace("(bp)", "(Mb)") if "(bp)" in label else f"{label} (Mb)")
    elif max(abs(lo), abs(hi)) >= 1e4:
        axis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))


def _beside_labels(fig, ax, *right, gap: float = 0.08) -> None:
    """Move what stands to the right of ``ax`` (colour bar) past its row names, however long they are."""
    root = fig.figure if hasattr(fig, "figure") and fig.figure is not None else fig
    rend = root.canvas.get_renderer()
    names = [t for t in ax.get_yticklabels() if t.get_text() and t.get_visible()]
    if not names:
        return
    inv = fig.transSubfigure.inverted() if hasattr(fig, "transSubfigure") else fig.transFigure.inverted()
    end = max(t.get_window_extent(rend).x1 for t in names) + gap * root.dpi
    x = inv.transform((end, 0))[0]
    for a in right:
        p = a.get_position()
        a.set_position([max(x, p.x0), p.y0, p.width, p.height])


def _own_room(fig) -> None:
    """Panels side by side: let the numbers and titles of each decide how far apart they stand."""
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("constrained")


def _flat_colorbars(axes) -> None:
    """A colour bar of one single value shows that value, not a made-up range around it."""
    for ax in axes:
        cb = getattr(ax, "_colorbar", None)
        arr = None if cb is None or cb.mappable is None else cb.mappable.get_array()
        if arr is None:
            continue
        v = np.ma.masked_invalid(np.ma.asarray(arr, float)).compressed()
        if len(v) and np.ptp(v) == 0 and cb.vmin <= v[0] <= cb.vmax and cb.vmax - cb.vmin <= 0.3 * abs(v[0]) + 1e-9:
            cb.set_ticks([v[0]], labels=[f"{v[0]:,.3g}" if abs(v[0]) < 1000 else f"{v[0]:,.0f}"])


def data_pixels(ax) -> np.ndarray:
    """Positions of the data in an axes, in pixels."""
    from matplotlib.collections import PathCollection

    pts = [np.empty((0, 2))]
    for c in ax.collections:
        off = c.get_offsets()
        if isinstance(c, PathCollection) and len(off):
            pts.append(c.get_offset_transform().transform(np.ma.filled(np.ma.asarray(off, float), np.nan)))
    for ln in ax.lines:
        if ln.get_visible() and len(ln.get_xdata()) > 2:
            xy = np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)])
            pts.append(ln.get_transform().transform(xy))
    return np.vstack(pts)


def _clear_legends(fig, axes) -> None:
    """A legend that still covers data in its best place moves beside the plot."""
    root = fig.figure if getattr(fig, "figure", None) is not None else fig
    for ax in axes:
        leg = ax.get_legend()
        if leg is None or leg.get_bbox_to_anchor().bounds != ax.bbox.bounds:  # none, or placed by hand
            continue
        b, p = leg.get_window_extent(root.canvas.get_renderer()), data_pixels(ax)
        over = ((p[:, 0] > b.x0) & (p[:, 0] < b.x1) & (p[:, 1] > b.y0) & (p[:, 1] < b.y1)).sum()
        last = ax.get_subplotspec() is None or ax.get_subplotspec().is_last_col()
        if last and over > 3:
            leg.set_bbox_to_anchor((1.01, 1), transform=ax.transAxes)
            leg.set_loc("upper left")


def boxplot(ax, data, whis=1.5, **kw):
    """Box plot with the same quartiles and whiskers as the screen (plotly's default quartile method)."""
    stats = []
    for v in data:
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if not len(v):
            stats.append(dict.fromkeys(("med", "q1", "q3", "whislo", "whishi"), np.nan) | {"fliers": []})
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75], method="hazen")
        reach = whis * (q3 - q1)
        stats.append(dict(q1=q1, med=med, q3=q3, whislo=min(q1, v[v >= q1 - reach].min()),
                          whishi=max(q3, v[v <= q3 + reach].max()), fliers=[]))
    return ax.bxp(stats, showfliers=False, **kw)


def _log_axis(axis) -> None:
    """Counts on a log axis read 2k, 5k, 10k (as on screen) instead of 2 x 10^3."""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

    if axis.get_scale() != "log":
        return
    lo, hi = sorted(axis.get_view_interval())
    if lo < 0.5:
        return
    ticks = [t for t in P.log_ticks(max(lo, 1.0), max(hi, 2.0)) if lo <= t <= hi]
    if len(ticks) >= 2:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter([P._si(t) for t in ticks]))
        axis.set_minor_locator(NullLocator())


def _finish(fig):
    """Apply the shared appearance settings (legend position, export height) after a plot is drawn."""
    s = ST.get()
    axes = _all_axes(fig)
    # panels that share an axis share its number format: the one with the axis title decides
    for axis in sorted([a for ax in axes for a in (ax.xaxis, ax.yaxis)], key=lambda a: not a.get_label().get_text()):
        _positions(axis)
        _log_axis(axis)
    _flat_colorbars(axes)
    legends = [ax.get_legend() for ax in _all_axes(fig)] + list(getattr(fig, "legends", []))
    for leg in [lg for lg in legends if lg is not None]:
        if s.legend == "none":
            leg.remove()
            continue
        if s.legend in ("bottom", "top", "right"):
            ax = leg.axes if leg.axes is not None else None
            if ax is None or not hasattr(ax, "legend"):
                continue
            handles, texts = leg.legend_handles, [t.get_text() for t in leg.get_texts()]
            leg.remove()
            pos = {"bottom": ("upper center", (0.5, -0.18)), "top": ("lower center", (0.5, 1.08)),
                   "right": ("upper left", (1.02, 1.0))}[s.legend]
            ax.legend(handles, texts, frameon=False, ncol=1 if s.legend == "right" else min(4, max(1, len(texts))),
                      loc=pos[0], bbox_to_anchor=pos[1], fontsize=s.export_font_size * 0.8)
    if s.legend not in ("none", "bottom", "top", "right"):
        _clear_legends(fig, axes)
    if s.export_scale and abs(s.export_scale - 1) > 1e-6 and hasattr(fig, "set_figheight") and not _PANELS:
        fig.set_figheight(fig.get_figheight() * s.export_scale)
    return fig


def _label_fs() -> float:
    s = ST.get()
    return s.export_font_size * s.label_size


def _title(ax, text: str, **kw) -> None:
    if text:
        ax.set_title(text, loc="left", fontsize=ST.get().export_font_size * ST.get().title_scale, **kw)


def to_bytes(fig, fmt: str = "svg", dpi: int | None = None) -> bytes:
    buf = io.BytesIO()
    fmt = "tiff" if fmt == "tif" else fmt
    fig.savefig(buf, format=fmt, dpi=dpi or ST.get().dpi, bbox_inches="tight",
                **({"pil_kwargs": {"compression": "tiff_lzw"}} if fmt == "tiff" else {}))
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------- QC

@ST.styled("qc", after=_finish)
def library_sizes(stats: pd.DataFrame, groups: pd.Series | None = None):
    fig, ax = _subplots((max(4, 0.3 * len(stats) + 1.5), 3))
    colors = ST.get().colors[0]
    if groups is not None:
        cmap = P.group_colors(groups)
        colors = [cmap.get(str(groups.get(s, "")), P.ns()) for s in stats.index]
    ax.bar(stats.index, stats["total_reads"] / 1e6, color=colors)
    ax.set_ylabel("Assigned reads (millions)")
    ax.tick_params(axis="x", rotation=90)
    return fig


@ST.styled("qc", after=_finish)
def pca(scores, variance, samples=None, color_by=None, shape_by=None, x="PC1", y="PC2", label=False,
        title=None):
    fig, ax = _subplots((4.6, 3.8))
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold")
    colors = samples[color_by].astype(str).reindex(scores.index) if (samples is not None and color_by) \
        else pd.Series("all", index=scores.index)
    shapes = samples[shape_by].astype(str).reindex(scores.index) if (samples is not None and shape_by) \
        else pd.Series("", index=scores.index)
    cmap = P.group_colors(colors)
    smap = {v: MPL_MARKERS[i % len(MPL_MARKERS)] for i, v in enumerate(dict.fromkeys(shapes))}
    for (c, sh), sub in scores.groupby([colors.values, shapes.values], sort=False):
        ax.scatter(sub[x], sub[y], s=_ps(45), c=cmap[c], marker=smap[sh], alpha=_op(1), **_edge("white", 0.6),
                   label=c if not shape_by else f"{c} · {sh}")
        if label:
            for s, r in sub.iterrows():
                right = r[x] > (scores[x].min() + scores[x].max()) / 2  # names point to the middle, not off the plot
                ax.annotate(s, (r[x], r[y]), fontsize=_label_fs(), xytext=(-4 if right else 4, 3),
                            textcoords="offset points", ha="right" if right else "left")
    ax.set_xlabel(f"{x} ({variance[x] * 100:.1f}%)" if variance[x] == variance[x] else x)
    ax.set_ylabel(f"{y} ({variance[y] * 100:.1f}%)" if variance[y] == variance[y] else y)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    return fig


@ST.styled("qc", after=_finish)
def correlation_heatmap(corr, samples=None, annotate=None, label="r"):
    order = P._cluster_order(corr.values)
    c = corr.iloc[order, order]
    return _matrix_heatmap(c, "Sample correlation", False, label, None, samples, annotate, 40, False, False)


def _char_w(fig, ax) -> float:
    """One character's width as a fraction of the axes width (for label placement)."""
    return 0.55 * _label_fs() / 72 / max(ax.get_window_extent().width / fig.dpi, 0.5)


def _de_scatter(ax, fig, d, xcol, ycol, n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others,
                column):
    hl_ids = set().union(*map(set, highlight.values())) if highlight else set()
    for cls, color, s in (("Not significant", P.ns(), 4), ("Down", P.down(), 7), ("Up", P.up(), 7)):
        sub = d[d["cls"] == cls]
        op = 0.25 if (dim_others and hl_ids) else 0.7
        ax.scatter(sub[xcol], sub[ycol], s=_ps(s), c=color, alpha=_op(op), **_edge(),
                   label=f"{cls} ({len(sub)})", rasterized=True)
    if highlight:
        cols = P.highlight_colors(list(highlight))
        for name, ids in highlight.items():
            sub = d.loc[[i for i in ids if i in d.index]]
            ax.scatter(sub[xcol], sub[ycol], s=_ps(14), c=cols[name], edgecolor="#222", linewidth=0.4, alpha=_op(1),
                       label=f"{name} ({len(sub)})", zorder=3)
    extra = list(labels or [])
    if highlight and label_highlight:
        extra += [i for ids in highlight.values() for i in ids][:200]
    lab = P.top_labels(d, alpha, lfc, n_labels, extra, column)
    if len(lab):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.12 * (hi - lo))  # room above the highest points for their names
        label_points(fig, ax, d.loc[lab.index, xcol], d.loc[lab.index, ycol], list(lab["gene_name"]), d[xcol], d[ycol])


def _ink_on(im, value) -> str:
    """Black or white, whichever reads better on the colour ``im`` gives ``value``."""
    r, g, b, _a = im.cmap(im.norm(value))
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.45 else "#222222"


def label_points(fig, ax, x, y, texts, all_x, all_y, size: float = 1.0, **text) -> None:
    """Names next to points, moved apart so that they don't cover each other, with a thin line to their point.
    Call it after the axis scales and limits are set."""
    if not len(texts):
        return
    fwd = [np.log10 if a.get_scale() == "log" else np.asarray for a in (ax.xaxis, ax.yaxis)]
    back = [(lambda v: 10**v) if a.get_scale() == "log" else (lambda v: v) for a in (ax.xaxis, ax.yaxis)]
    x, y, all_x, all_y = (np.asarray(v, float) for v in (x, y, all_x, all_y))
    lims = [tuple(f(np.asarray(v, float))) for f, v in zip(fwd, (ax.get_xlim(), ax.get_ylim()), strict=True)]
    fs = _label_fs() * size
    pos = P.repel(fwd[0](x), fwd[1](y), [str(t) for t in texts], xlim=lims[0], ylim=lims[1],
                  obstacles=(fwd[0](all_x), fwd[1](all_y)), char_w=_char_w(fig, ax) * size * 1.1,
                  line_h=1.3 * fs / 72 / max(ax.get_window_extent().height / fig.dpi, 0.5))
    for i, (tx, ty) in enumerate(pos):
        ax.annotate(str(texts[i]), (x[i], y[i]), xytext=(back[0](tx), back[1](ty)), textcoords="data",
                    fontsize=fs, ha="center", va="center", zorder=4,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#555", shrinkA=0, shrinkB=1), **text)


def _legend_below(ax) -> None:
    ax.legend(frameon=False, markerscale=1.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
              fontsize=ST.get().export_font_size * 0.8, handletextpad=0.2, columnspacing=1.0)


@ST.styled("ma", after=_finish)
def untested_ma(table, title="", n_labels=10):
    d = table.dropna(subset=["log2FoldChange"])
    x = np.log10(d["baseMean"] + 1)
    fig, ax = _subplots((4.2, 4))
    show = P.thin(d.assign(pvalue=1.0)).index
    ax.scatter(x[show], d.loc[show, "log2FoldChange"], s=_ps(5), c=P.ns(), alpha=_op(0.7), lw=0, rasterized=True)
    ax.axhline(0, color="#999", lw=0.6)
    ax.margins(0.08, 0.2)
    ax.set_ylim(*ax.get_ylim())
    lab = d.reindex(d["log2FoldChange"].abs().sort_values(ascending=False).index).head(n_labels)
    label_points(fig, ax, x[lab.index], lab["log2FoldChange"], list(lab["gene_name"]), x, d["log2FoldChange"])
    for t in ax.texts:  # the strongest changes lie on a dense line of dots
        t.set_bbox(dict(facecolor="white", alpha=0.8, linewidth=0, pad=0.6))
    ax.set_xlabel("log10 mean normalised count")
    ax.set_ylabel("log2 fold change (not tested)")
    _title(ax, P.titled("Fold changes", title))
    return fig


@ST.styled("volcano", after=_finish)
def volcano(table, alpha=0.05, lfc=1.0, title="", n_labels=10, labels=None, highlight=None, label_highlight=True,
            dim_others=False, column="log2FoldChange"):
    d = table.dropna(subset=["pvalue", column]).copy()
    d["nlp"] = P.neg_log10_p(d["pvalue"])
    d["cls"] = P._de_classes(d, alpha, lfc, column)
    fig, ax = _subplots((4.2, 4))
    _de_scatter(ax, fig, d, column, "nlp", n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others,
                column)
    if lfc > 0:
        for v in (lfc, -lfc):
            ax.axvline(v, color="#999", ls=":", lw=0.8)
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel("-log10 p-value")
    _title(ax, title or "Volcano plot")
    _legend_below(ax)
    return fig


@ST.styled("ma", after=_finish)
def ma_plot(table, alpha=0.05, lfc=1.0, title="", n_labels=0, labels=None, highlight=None, label_highlight=True,
            dim_others=False, column="log2FoldChange"):
    d = table.dropna(subset=["pvalue", column]).copy()
    d["cls"] = P._de_classes(d, alpha, lfc, column)
    d["lbm"] = np.log10(d["baseMean"] + 1)
    fig, ax = _subplots((4.4, 3.4))
    _de_scatter(ax, fig, d, "lbm", column, n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others,
                column)
    ax.axhline(0, color="#666", lw=0.8)
    if lfc > 0:
        for v in (lfc, -lfc):
            ax.axhline(v, color="#999", ls=":", lw=0.8)
    ax.set_xlabel("log10 mean normalised count")
    ax.set_ylabel("log2 fold change")
    _title(ax, title or "MA plot")
    _legend_below(ax)
    return fig


# --------------------------------------------------------------------------- heatmaps

@ST.styled("heatmap", after=_finish)
def heatmap(hm: HeatmapData, samples=None, annotate=None, title="", clip=2.5, show_names=None,
            dendrogram: bool = True, mark=None):
    annot = P._annotation_codes(samples, list(hm.values.columns), annotate or [])
    n, m = hm.values.shape
    has_cl = hm.clusters is not None
    show_dend = dendrogram and hm.row_linkage is not None
    show_cdend = dendrogram and hm.col_linkage is not None
    fig = _figure((0.22 * m + 3.2, min(0.13 * n + 2.0, 16)))
    show = n <= 100 if show_names is None else show_names
    widths = ([0.6] if show_dend else []) + ([0.12] if has_cl else []) + [max(m * 0.22, 2.0)] \
        + ([0.9] if show else []) + [0.12]
    heights = ([0.5] if show_cdend else []) + [0.14] * len(annot) + [max(min(0.13 * n, 14), 1.5)]
    gs = fig.add_gridspec(len(heights), len(widths), width_ratios=widths, height_ratios=heights,
                          wspace=0.03, hspace=0.04)
    mc = len(widths) - (3 if show else 2)  # main column
    mr = len(heights) - 1  # main row
    ax = fig.add_subplot(gs[mr, mc])
    zmin, zmax, zmid, cmap = P.heat_range(hm, clip, mpl=True)
    norm = TwoSlopeNorm(vmin=zmin, vcenter=zmid, vmax=zmax) if zmid is not None else None
    im = ax.imshow(hm.values.values, cmap=cmap, norm=norm, vmin=None if norm else zmin, vmax=None if norm else zmax,
                   aspect="auto", interpolation="nearest")
    ax.set_xticks(range(m), list(hm.values.columns), rotation=90, fontsize=6)
    marked = set(mark or []) & set(hm.values.index)
    pos_m = [i for i, g in enumerate(hm.values.index) if g in marked]
    if show:
        ax.yaxis.tick_right()
        ax.set_yticks(range(n), hm.row_labels, fontsize=max(4, min(7, 500 / max(n, 1))))
        for i in pos_m:
            ax.get_yticklabels()[i].set_fontweight("bold")
    elif pos_m:
        ax.yaxis.tick_right()
        ax.set_yticks(pos_m, [hm.row_labels[i] for i in pos_m], fontsize=6, fontweight="bold")
    else:
        ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if show_dend:
        from scipy.cluster.hierarchy import dendrogram as dg

        axd = fig.add_subplot(gs[mr, 0])
        dg(hm.row_linkage, orientation="left", ax=axd, no_labels=True, color_threshold=0,
           above_threshold_color="#555")
        axd.set_ylim(10 * n, 0)  # leaves sit at 5, 15, 25…; row 0 of the heatmap is at the top
        axd.axis("off")
    axc = axa = None
    if show_cdend:
        from scipy.cluster.hierarchy import dendrogram as dg

        axc = fig.add_subplot(gs[0, mc])
        dg(hm.col_linkage, ax=axc, no_labels=True, color_threshold=0, above_threshold_color="#555")
        axc.set_xlim(0, 10 * m)
        axc.axis("off")
    if has_cl:
        axk = fig.add_subplot(gs[mr, mc - 1])
        cl = hm.clusters.values.astype(int)
        k = int(cl.max())
        ccols = P.cluster_colors(k)
        axk.imshow((cl - 1)[:, None], cmap=ListedColormap(ccols), vmin=0, vmax=max(k - 1, 1) if k > 1 else 1,
                   aspect="auto", interpolation="nearest")
        axk.set_ylim(n - 0.5, -0.5)
        axk.set_xticks([])
        axk.set_yticks([])
        for sp in axk.spines.values():
            sp.set_visible(False)
        for c in range(1, k + 1):
            idx = np.where(cl == c)[0]
            axk.text(-0.8, idx.mean(), str(c), ha="right", va="center", fontsize=6)
    handles, labels_ = [], []
    first = 1 if show_cdend else 0
    for i, (name, v, levels, colors) in enumerate(annot):
        axi = fig.add_subplot(gs[first + i, mc], sharex=ax)
        axa = axa or axi
        axi.imshow([[levels.index(x) for x in v]], cmap=ListedColormap(colors), vmin=0,
                   vmax=max(len(levels) - 1, 1) if len(levels) > 1 else 1, aspect="auto", interpolation="nearest")
        axi.set_yticks([0], [name], fontsize=6)
        axi.tick_params(axis="x", bottom=False, labelbottom=False)
        for sp in axi.spines.values():
            sp.set_visible(False)
        handles += [plt.Rectangle((0, 0), 1, 1, color="none")] + [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
        labels_ += [name] + levels
    top_ax = axc if show_cdend else (axa if annot else ax)
    _title(top_ax, title or "Heatmap", pad=12 if (annot and not show_cdend) else 4)
    cax = fig.add_subplot(gs[mr, len(widths) - 1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label({"zscore": "z-score", "log2": "log2 count", "normalized": "count",
                  "centered": "log2 vs mean"}[hm.scale])
    _beside_labels(fig, ax, cax)
    if handles:
        # above the colour bar, whose top is the top of the heatmap: start right of its numbers
        fig.legend(handles, labels_, loc="upper left", bbox_to_anchor=(cax.get_position().x1 + 0.17, 0.98),
                   frameon=False, fontsize=6)
    return fig


@ST.styled("heatmap", after=_finish)
def expression_heatmap(values, gene_names, samples=None, group_by=None, title=""):
    from labseq.analysis.heatmap import cluster, zscore_rows

    z = zscore_rows(values)
    z = z.iloc[cluster(z).order]
    cols = list(z.columns)
    if samples is not None and group_by:
        cols = list(samples[group_by].astype(str).reindex(cols).sort_values(kind="stable").index)
    hm = HeatmapData(z[cols], [str(gene_names.get(i, i)) for i in z.index], None, None, None, "zscore")
    return heatmap(hm, samples, [group_by] if group_by else [], title or "Top genes", dendrogram=False)


# --------------------------------------------------------------------------- gene-level views

@ST.styled("gene", after=_finish)
def gene_panel(normalized, gene_ids, gene_names, samples, group_by, kind="Box + points", log=True, padj=None,
               pair=None, ncols=4, order=None, ylab="Normalised count", zero=False):
    ids = [g for g in gene_ids if g in normalized.index]
    n = max(len(ids), 1)
    nc = min(ncols, n)
    nr = int(np.ceil(n / nc))
    g_all = samples[group_by].astype(str)
    levels = order or list(dict.fromkeys(g_all.reindex(normalized.columns).dropna()))
    cmap = P.group_colors(levels)
    fig = _figure((nc * (0.45 * len(levels) + 0.9), nr * 2.3))
    axes = np.atleast_1d(fig.subplots(nr, nc, squeeze=False)).ravel()
    rng = np.random.default_rng(0)
    for k, ax in enumerate(axes):
        if k >= len(ids):
            ax.axis("off")
            continue
        gid = ids[k]
        v = normalized.loc[gid]
        g = g_all.reindex(v.index)
        data = [v[g == lvl].values for lvl in levels]
        xs = range(len(levels))
        if kind.startswith("Box"):
            boxplot(ax, data, positions=list(xs), widths=0.55,
                       medianprops=dict(color="#222"), boxprops=dict(color="#666"), whiskerprops=dict(color="#666"),
                       capprops=dict(color="#666"))
        elif kind.startswith("Violin"):
            ok = [i for i, dd in enumerate(data) if len(dd) > 1]
            if ok:
                parts = ax.violinplot([data[i] for i in ok], positions=ok, widths=0.7, showextrema=False)
                for body, i in zip(parts["bodies"], ok, strict=True):
                    body.set_facecolor(cmap[levels[i]])
                    body.set_alpha(0.35)
        else:
            means = [dd.mean() if len(dd) else np.nan for dd in data]
            ses = [dd.std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else 0 for dd in data]
            if kind.startswith("Bar"):
                ax.bar(list(xs), means, yerr=ses, color=[cmap[lv] for lv in levels], alpha=0.5, width=0.65,
                       capsize=2, error_kw=dict(lw=0.8))
            else:
                ax.errorbar(list(xs), means, yerr=ses, fmt="_", ms=14, mew=1.6, color="#222", capsize=3, lw=0.9,
                            zorder=4)
        for i, lvl in enumerate(levels):
            vals = data[i]
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=_ps(12), color=cmap[lvl], zorder=3,
                       alpha=_op(1), **_edge("white", 0.3))
        ax.set_xticks(list(xs), levels, rotation=45, ha="right")
        if log:
            ax.set_yscale("log")
        elif zero:
            ax.set_ylim(-0.03 * float(v.max() or 1), 1.1 * float(v.max() or 1))
        if k % nc == 0:
            ax.set_ylabel(ylab)
        name = str(gene_names.get(gid, gid))
        ax.set_title(name, loc="left", fontsize=ST.get().export_font_size * ST.get().title_scale, style="italic")
        if padj and pair and padj.get(gid) is not None and all(p in levels for p in pair):
            i0, i1 = levels.index(pair[0]), levels.index(pair[1])
            ymax = np.nanmax(np.concatenate([data[i0], data[i1]]))
            y = ymax * (1.5 if log else 1.08)
            h = ymax * (0.25 if log else 0.03)
            ax.plot([i0, i0, i1, i1], [y, y + h, y + h, y], color="#222", lw=0.7)
            ax.text((i0 + i1) / 2, y + h * 1.1, P._p_text(padj[gid]).replace("padj ", "p.adj "), ha="center",
                    va="bottom", fontsize=_label_fs())
    _own_room(fig)
    return fig


@ST.styled("gene", after=_finish)
def gene_expression(normalized, gene_id, gene_name, samples, group_by, kind="Box + points", log=True, padj=None,
                    pair=None, order=None):
    return gene_panel(normalized, [gene_id], {gene_id: gene_name}, samples, group_by, kind, log,
                      {gene_id: padj} if padj is not None else None, pair, 1, order)


# --------------------------------------------------------------------------- comparisons

@ST.styled("compare", after=_finish)
def upset(inter, set_sizes, title="", unit="genes", set_colors=None):
    names = list(set_sizes)
    if inter.empty:
        fig, ax = _subplots((4, 2))
        ax.axis("off")
        ax.text(0.5, 0.5, f"No {unit} shared by these sets with the current settings.", ha="center", va="center")
        return fig
    nb = len(inter)
    cols = P._upset_colors(names, set_colors)
    # the set names have a column of their own between the set sizes and the dots, as wide as the longest name
    fs = ST.get().export_font_size
    name_w = max(len(n) for n in names) * fs * 0.6 / 72 + 0.25
    bars_w = max(nb * 0.28, 2)
    fig = _figure((1.3 + name_w + bars_w + 0.6, 2.6 + 0.22 * len(names)))
    # when the figure is scaled to the journal's width the letters are not: the names keep their inches
    left = max(fig.get_size_inches()[0] - name_w - 0.6, 2.0) if hasattr(fig, "get_size_inches") else 1.3 + bars_w
    gs = fig.add_gridspec(2, 3, width_ratios=[left * 1.3 / (1.3 + bars_w), name_w, left * bars_w / (1.3 + bars_w)],
                          height_ratios=[2.2, 0.22 * len(names) + 0.2], wspace=0, hspace=0.04)
    axb = fig.add_subplot(gs[0, 2])
    axm = fig.add_subplot(gs[1, 2], sharex=axb)
    axs = fig.add_subplot(gs[1, 0], sharey=axm)
    xs = np.arange(nb)
    bars = axb.bar(xs, inter["size"], color="#333", width=0.6)
    longest = max(len(f"{v:,}") for v in inter["size"])
    pitch = left * bars_w / (1.3 + bars_w) / max(nb, 1) * 72 * 0.9  # points per bar: the numbers must not touch
    axb.bar_label(bars, labels=[f"{v:,}" for v in inter["size"]], padding=1,
                  fontsize=max(4.5, min(_label_fs(), pitch / (0.6 * longest))))
    axb.set_ylabel(f"{unit.capitalize()} in intersection")
    axb.set_ylim(0, float(inter["size"].max()) * 1.15)
    axb.tick_params(axis="x", bottom=False, labelbottom=False)
    for j, n in enumerate(names):
        on = inter[n].values.astype(bool)
        axm.scatter(xs, [j] * nb, s=_ps(28), c=np.where(on, cols[j], "#dddddd"), zorder=3)
    for i, r in inter.iterrows():
        ys = [j for j, n in enumerate(names) if r[n]]
        if len(ys) > 1:
            axm.plot([i, i], [min(ys), max(ys)], color="#222", lw=1.4, zorder=2)
    axm.set_yticks(range(len(names)), names)
    axm.tick_params(axis="y", left=False, labelleft=False)
    axm.set_xticks([])
    for sp in axm.spines.values():
        sp.set_visible(False)
    hb = axs.barh(range(len(names)), [set_sizes[n] for n in names], color=cols)
    top = max(set_sizes.values()) or 1
    axs.set_xlim(top * 1.75, 0)  # room for the numbers left of the bars
    for bar, n in zip(hb, names, strict=True):
        axs.annotate(f"{set_sizes[n]:,}", (set_sizes[n], bar.get_y() + bar.get_height() / 2), xytext=(-2, 0),
                     textcoords="offset points", ha="right", va="center", fontsize=_label_fs())
    axs.set_yticks(range(len(names)), names)
    axs.yaxis.tick_right()
    axs.set_xlabel("Set size")
    axs.spines["left"].set_visible(False)
    axs.spines["right"].set_visible(True)
    axm.set_ylim(-0.6, len(names) - 0.4)
    _title(axb, title or "Overlap between sets")
    return fig


@ST.styled("compare", after=_finish)
def venn(counts, names, title=""):
    from matplotlib.patches import Circle

    n = len(names)
    fig, ax = _subplots((3.6, 3.4))
    cols = ST.get().colors
    for i, nm in enumerate(names):
        cx, cy = P.VENN_POS[n][i]
        c = cols[i % len(cols)]
        ax.add_patch(Circle((cx, cy), 1, facecolor=c, alpha=0.25, edgecolor=c, lw=1.5))
        ax.text(cx * 1.9, cy + (1.08 if cy >= 0 else -1.08), "\n".join(P.venn_name(nm)), ha="center",
                va="bottom" if cy >= 0 else "top", color=c, weight="bold", fontsize=ST.get().export_font_size * 0.9)
    for combo, cnt in counts.items():
        idx = tuple(names.index(x) for x in combo)
        x, y = P._venn_label_pos(idx, n)
        ax.text(x, y, f"{cnt:,}", ha="center", va="center", fontsize=ST.get().export_font_size * 1.1)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.0, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    _title(ax, title)
    return fig


@ST.styled("compare", after=_finish)
def fc_scatter(m, name_a, name_b, n_labels=10, labels=None, title="", xlab="", ylab="", diagonal=None):
    s = ST.get()
    colors = {"Neither": P.ns(), "First only": s.colors[0], "Second only": s.colors[1 % len(s.colors)],
              "Both": s.colors[3 % len(s.colors)]}
    names = {"Neither": "Neither", "First only": f"Only {name_a}", "Second only": f"Only {name_b}", "Both": "Both"}
    fig, ax = _subplots((4.2, 4))
    for cat in P.FC_CATS:
        sub = m[m["category"] == cat]
        ax.scatter(sub["lfc_a"], sub["lfc_b"], s=_ps(3 if cat == "Neither" else 7), c=colors[cat],
                   alpha=_op(0.5 if cat == "Neither" else 0.85), **_edge(), label=f"{names[cat]} ({len(sub)})",
                   rasterized=True)
    if (not (xlab or ylab) if diagonal is None else diagonal) and len(m):
        lim = float(min(np.nanmax(np.abs(m["lfc_a"])), np.nanmax(np.abs(m["lfc_b"]))))
        ax.plot([-lim, lim], [-lim, lim], color="#aaa", ls=":", lw=0.8)
    ax.axhline(0, color="#ccc", lw=0.6)
    ax.axvline(0, color="#ccc", lw=0.6)
    sig = m[m["category"] != "Neither"]
    lab = sig.reindex((sig["lfc_a"].abs() + sig["lfc_b"].abs()).sort_values(ascending=False).index).head(n_labels)
    if labels:
        u = {x.upper() for x in labels}
        lab = pd.concat([lab, m[m["gene_name"].str.upper().isin(u) | m.index.str.upper().isin(u)]])
        lab = lab[~lab.index.duplicated()]
    if len(lab):
        pos = P.scatter_labels(lab["lfc_a"], lab["lfc_b"], list(lab["gene_name"]), m["lfc_a"], m["lfc_b"],
                               char_w=_char_w(fig, ax))
        for (_gid, r), (tx, ty) in zip(lab.iterrows(), pos, strict=True):
            ax.annotate(r["gene_name"], (r["lfc_a"], r["lfc_b"]), xytext=(tx, ty), textcoords="data",
                        fontsize=_label_fs(), ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#555", shrinkA=0, shrinkB=1))
    ax.set_xlabel(xlab or f"log2FC {name_a}")
    ax.set_ylabel(ylab or f"log2FC {name_b}")
    _title(ax, title or "Fold change vs fold change")
    _legend_below(ax)
    return fig


# --------------------------------------------------------------------------- enrichment

def _size_legend(fig, ax, counts, area_of, title: str) -> None:
    """What the dot sizes mean: example dots with their numbers, in one row under everything else. Call it last."""
    v = pd.to_numeric(pd.Series(list(counts)), errors="coerce").dropna()
    if v.empty:
        return
    lo, hi = float(v.min()), float(v.max())
    refs = sorted({P._nice(x) for x in (lo, (lo * hi) ** 0.5 if lo > 0 else (lo + hi) / 2, hi)})
    areas = np.asarray(area_of(np.r_[v.to_numpy(), refs]), dtype=float)[len(v):]
    h = [ax.scatter([], [], s=a, color="#b5b8bd", edgecolor="#333", linewidth=0.4, label=f"{r:,.0f}" if r >= 1 else f"{r:.2g}") for r, a in zip(refs, areas, strict=True)]
    box, (w, t) = fig.get_tightbbox(fig.canvas.get_renderer()), fig.get_size_inches()
    fig.legend(handles=h, title=title, loc="upper center", bbox_to_anchor=((box.x0 + box.x1) / 2 / w, (box.y0 - 0.05) / t), ncols=len(h), frameon=False,
               fontsize=_label_fs(), title_fontsize=_label_fs())


def _cmap_scatter(ax, fig, x, y, size, color, cmap, label):
    sc = ax.scatter(x, y, s=size, c=color, cmap=cmap, edgecolor="#333", linewidth=0.4)
    fig.colorbar(sc, ax=ax, label=label, shrink=0.7)
    return sc


@ST.styled("ora", after=_finish)
def ora_dotplot(table, top=15, title="", x="gene_ratio", label_len=60, dot_scale=1.0):
    d = P._ora_prepare(table).head(top).sort_values(x, kind="stable")
    fig, ax = _subplots((6, 0.28 * len(d) + 1.2))
    _cmap_scatter(ax, fig, d[x], range(len(d)), (P.dot_sizes(d["n_overlap"], dot_scale) * 0.75) ** 2,
                  d["neg_log10_padj"], ST.get().seq_cmap, "-log10 padj")
    ax.set_yticks(range(len(d)), P.ora_labels(d, label_len))
    ax.set_xlabel(P.ORA_X.get(x, x))
    _title(ax, P.ora_title(d, title))
    _size_legend(fig, ax, d["n_overlap"], lambda v: (P.dot_sizes(v, dot_scale) * 0.75) ** 2, "Genes in term")
    return fig


@ST.styled("ora", after=_finish)
def ora_barplot(table, top=15, title="", x="neg_log10_padj", label_len=60):
    d = P._ora_prepare(table).head(top).iloc[::-1]
    fig, ax = _subplots((6, 0.28 * len(d) + 1.2))
    cm = plt.get_cmap(ST.get().seq_cmap)
    v = d["neg_log10_padj"].values
    norm = plt.Normalize(v.min(), v.max() if v.max() > v.min() else v.min() + 1)
    ax.barh(range(len(d)), d[x], color=cm(norm(v)))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
    fig.colorbar(sm, ax=ax, label="-log10 padj", shrink=0.7)
    for i, n in enumerate(d["n_overlap"]):
        ax.text(0, i, f" {n}", va="center", fontsize=_label_fs(), color="white")
    ax.set_yticks(range(len(d)), P.ora_labels(d, label_len))
    ax.set_xlabel(P.ORA_X.get(x, x))
    _title(ax, P.ora_title(d, title))
    return fig


@ST.styled("ora", after=_finish)
def ora_compare(tables, top=8, title="", label_len=55):
    terms: list[str] = []
    for t in tables.values():
        if not t.empty:
            terms += [x for x in t.sort_values("padj").head(top)["term"] if x not in terms]
    names = list(tables)
    fig, ax = _subplots((1.2 * len(names) + 4.5, 0.26 * len(terms) + 1.4))
    xs, ys, ss, cs = [], [], [], []
    for i, (_name, t) in enumerate(tables.items()):
        if t.empty:
            continue
        sub = t.set_index("term").reindex(terms)
        for j, term in enumerate(terms):
            r = sub.loc[term]
            if pd.isna(r["padj"]):
                continue
            xs.append(i)
            ys.append(len(terms) - 1 - j)
            ss.append(max(float(r["gene_ratio"]), 0.005) * 400 * ST.get().point_size)
            cs.append(-np.log10(max(float(r["padj"]), 1e-300)))
    if xs:
        _cmap_scatter(ax, fig, xs, ys, ss, cs, ST.get().seq_cmap, "-log10 padj")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(terms)), P.unique_labels(terms, label_len)[::-1])
    ax.set_xlim(-0.6, len(names) - 0.4)
    _title(ax, title or "Enrichment by gene list")
    _size_legend(fig, ax, [s / (400 * ST.get().point_size) for s in ss], lambda v: np.asarray(v) * 400 * ST.get().point_size, "Gene ratio")
    return fig


@ST.styled("ora", after=_finish)
def term_network(table, sim, pos, threshold=0.2, color="padj", title="", label_len=40):
    from labseq.analysis.terms import edges

    t = table.set_index("term").reindex(sim.index)
    fig, ax = _subplots((6.5, 5.5))
    for i, j, w in edges(sim, threshold):
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color="#c9ccd1", lw=0.4 + 2 * w, zorder=1)
    size_col = "n_overlap" if "n_overlap" in t.columns else "size"
    sizes = np.clip(pd.to_numeric(t[size_col], errors="coerce").fillna(5).values, 3, None) * 4 * ST.get().point_size
    if color == "NES":
        cvals = t["NES"].values
        lim = float(np.nanmax(np.abs(cvals))) or 1
        sc = ax.scatter(pos[:, 0], pos[:, 1], s=sizes, c=cvals, cmap=ST.get().div_cmap, vmin=-lim, vmax=lim,
                        edgecolor="#333", linewidth=0.4, zorder=2)
        label = "NES"
    else:
        pcol = "padj" if "padj" in t.columns else "fdr"
        cvals = -np.log10(t[pcol].astype(float).clip(lower=1e-300)).values
        sc = ax.scatter(pos[:, 0], pos[:, 1], s=sizes, c=cvals, cmap=ST.get().seq_cmap, edgecolor="#333",
                        linewidth=0.4, zorder=2)
        label = f"-log10 {pcol}"
    fig.colorbar(sc, ax=ax, label=label, shrink=0.6)
    texts = P.unique_labels(sim.index, label_len)
    lp = P.repel(pos[:, 0], pos[:, 1], texts, xlim=(-1.25, 1.25), ylim=(-1.2, 1.25),
                 obstacles=(pos[:, 0], pos[:, 1]), char_w=_char_w(fig, ax) * 0.9, line_h=0.035)
    for (x, y), (tx, ty), txt in zip(pos, lp, texts, strict=True):
        ax.annotate(txt, (x, y), xytext=(tx, ty), textcoords="data", fontsize=_label_fs() * 0.9, ha="center",
                    va="center", zorder=3, arrowprops=dict(arrowstyle="-", lw=0.3, color="#999"))
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.25, 1.3)
    ax.axis("off")
    _title(ax, P.titled("Enrichment map", title))
    _size_legend(fig, ax, pd.to_numeric(t[size_col], errors="coerce").fillna(5), lambda v: np.clip(np.asarray(v, dtype=float), 3, None) * 4 * ST.get().point_size, "Genes in term")
    return fig


@ST.styled("ora", after=_finish)
def gene_concept_heatmap(m, title="", label_len=50):
    fig, ax = _subplots((0.16 * m.shape[1] + 4, 0.25 * m.shape[0] + 1.6))
    vals = np.ma.masked_invalid(m.values)
    lim = float(np.nanmax(np.abs(m.values))) if np.isfinite(m.values).any() else 1
    ax.set_facecolor("#f4f5f7")
    im = ax.imshow(vals, cmap=ST.get().div_cmap, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(m.shape[1]), list(m.columns), rotation=90, fontsize=5.5, style="italic")
    ax.set_yticks(range(m.shape[0]), P.unique_labels(m.index, label_len))
    fig.colorbar(im, ax=ax, label="log2FC", shrink=0.6)
    _title(ax, P.titled("Genes in top terms", title))
    return fig


@ST.styled("gsea", after=_finish)
def gsea_bar(table, top=10, title="", label_len=60, fdr=0.05):
    d = table.dropna(subset=["NES"])
    up_ = d[d["NES"] > 0].sort_values("fdr").head(top)
    dn = d[d["NES"] < 0].sort_values("fdr").head(top)
    d = pd.concat([up_, dn]).sort_values("NES")
    fig, ax = _subplots((6, 0.26 * len(d) + 1.2))
    ax.barh(range(len(d)), d["NES"], color=[P.up() if v > 0 else P.down() for v in d["NES"]])
    for bar, f in zip(ax.patches, d["fdr"], strict=False):
        bar.set_alpha(1.0 if f < fdr else 0.4)
    ax.set_yticks(range(len(d)), P.unique_labels(d["term"], label_len))
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel(f"NES (faded: FDR ≥ {fdr:g})")
    _title(ax, P.titled("GSEA", title))
    return fig


@ST.styled("gsea", after=_finish)
def gsea_dotplot(table, top=10, title="", label_len=60):
    d = table.dropna(subset=["NES"])
    d = pd.concat([d[d["NES"] > 0].sort_values("fdr").head(top), d[d["NES"] < 0].sort_values("fdr").head(top)])
    d = d.sort_values("NES")
    le = P._le_count(d)
    fig, ax = _subplots((6, 0.26 * len(d) + 1.2))
    _cmap_scatter(ax, fig, d["NES"], range(len(d)), np.clip(le, 1, None) * 4 * ST.get().point_size,
                  -np.log10(d["fdr"].clip(lower=1e-4)), ST.get().seq_cmap, "-log10 FDR")
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_yticks(range(len(d)), P.unique_labels(d["term"], label_len))
    ax.set_xlabel("NES")
    _title(ax, P.titled("GSEA", title))
    _size_legend(fig, ax, le, lambda v: np.clip(np.asarray(v, dtype=float), 1, None) * 4 * ST.get().point_size, "Leading-edge genes")
    return fig


@ST.styled("gsea", after=_finish)
def gsea_curve(res, hits, n_genes, term, nes, fdr, ranking=None):
    return gsea_curves({term: {"res": res, "hits": hits}}, n_genes, {term: (nes, fdr)}, ranking)


@ST.styled("gsea", after=_finish)
def gsea_curves(curves, n_genes, stats, ranking=None, title=""):
    rows = 3 if ranking is not None else 2
    hts = [4, 0.35 * len(curves) + 0.4, 1.4][:rows] if rows == 3 else [4, 0.35 * len(curves) + 0.4]
    fig = _figure((4.6, 3.4 if rows == 2 else 4.0))
    axes = fig.subplots(rows, 1, sharex=True, gridspec_kw=dict(height_ratios=hts, hspace=0.05))
    a1, a2 = axes[0], axes[1]
    pal = ST.get().colors if len(curves) > 1 else ["#3a9a6a"]
    for k, (term, cv) in enumerate(curves.items()):
        col = pal[k % len(pal)]
        nes, fdr = stats.get(term, (np.nan, np.nan))
        a1.plot(np.arange(len(cv["res"])), cv["res"], color=col, lw=1.4,
                label=f"{P._short(term, 45)} (NES {nes:.2f}, FDR {P.fmt_q(fdr)})")
        a2.vlines(cv["hits"], k, k + 0.8, color=col, lw=0.5)
    a1.axhline(0, color="#999", lw=0.8)
    a1.set_ylabel("Enrichment score")
    a2.set_yticks([])
    a2.spines["left"].set_visible(False)
    if len(curves) == 1:
        term = next(iter(curves))
        nes, fdr = stats.get(term, (np.nan, np.nan))
        _title(a1, title or f"{P._short(term, 70)}\nNES {nes:.2f} · FDR {P.fmt_q(fdr)}")
    else:
        _title(a1, title or "Enrichment plots")
        # beside the curves, which can run anywhere in the panel
        a1.legend(frameon=False, fontsize=ST.get().export_font_size * 0.7, loc="upper left", bbox_to_anchor=(1.01, 1))
    if ranking is not None:
        a3 = axes[2]
        r = ranking.values
        a3.fill_between(np.arange(len(r)), r, color="#999", lw=0, alpha=0.7)
        a3.set_ylabel("Rank metric")
    axes[-1].set_xlabel(f"Rank in gene list (n = {n_genes})")
    return fig


@ST.styled("gsea", after=_finish)
def gsea_ridge(table, ranking, top=10, title="", label_len=50, core_only=True, sets=None,
               xlabel="Rank metric of leading-edge genes"):
    from scipy.stats import gaussian_kde

    from labseq.analysis.terms import term_genes

    d = table.dropna(subset=["NES"]).sort_values("fdr").head(top).sort_values("NES")
    rk = pd.Series(ranking.values, index=ranking.index.astype(str).str.upper())
    genes = term_genes(d) if core_only else {t: set(map(str, (sets or {}).get(t, []))) for t in d["term"]}
    fig, ax = _subplots((5.5, 0.4 * len(d) + 1.4))
    lo, hi = float(np.nanmin(rk.values)), float(np.nanmax(rk.values))
    grid = np.linspace(lo, hi, 300)
    for i, (_, r) in enumerate(d.iterrows()):
        vals = rk.reindex([g.upper() for g in (genes.get(r["term"]) or set())]).dropna().values
        col = P.up() if r["NES"] > 0 else P.down()
        if len(vals) > 2 and np.std(vals) > 0:
            dens = gaussian_kde(vals)(grid)
            dens = dens / dens.max() * 0.9
            ax.fill_between(grid, i, i + dens, color=col, alpha=0.6, lw=0.6, edgecolor="#333")
        else:
            ax.scatter(vals, [i + 0.1] * len(vals), s=6, color=col)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_yticks(np.arange(len(d)) + 0.3, P.unique_labels(d["term"], label_len))
    ax.set_xlabel(xlabel)
    _title(ax, title or "Leading-edge gene distributions")
    return fig


# --------------------------------------------------------------------------- multi-panel figures

def compose(panels: list[Callable[[], object]], ncols: int = 2, width_mm: float | None = None,
            row_height_mm: float | None = None, letters: bool = True, letter_style: str = "A",
            titles: list[str] | None = None):
    """Arrange several figures as panels A, B, C… of one figure, still fully vector.

    Each item of ``panels`` is a figure function from this module (e.g. a report item's ``static``);
    it draws into its own panel instead of a new figure.
    """
    s = ST.get()
    plt.rcParams.update(s.mpl_rc())
    n = len(panels)
    if n == 0:
        raise ValueError("Pick at least one figure.")
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    w_in = (width_mm or s.width_mm or 183) / 25.4
    h_row = (row_height_mm / 25.4) if row_height_mm else w_in / ncols * 0.85
    fig = plt.figure(figsize=(w_in, h_row * nrows), layout=None)
    subs = np.atleast_1d(fig.subfigures(nrows, ncols, squeeze=False)).ravel()
    for i, sub in enumerate(subs):
        if i >= n:
            continue
        _PANELS.clear()
        _PANELS.append(sub)
        try:
            panels[i]()
        finally:
            _PANELS.clear()
        if letters:
            letter = chr(ord("A") + i)
            letter = letter.lower() if letter_style == "a" else letter
            sub.text(0.005, 0.995, letter, ha="left", va="top", fontsize=s.export_font_size * 1.4, weight="bold")
    return fig


# --------------------------------------------------------------------------- generic pieces

def _matrix_heatmap(m, title, center, cbar, text, samples, annotate, label_len, cluster_rows, cluster_cols,
                    zmax=None):
    m, text = P.heat_order(m, text, cluster_rows, cluster_cols)
    annot = P._annotation_codes(samples, list(m.columns), annotate or [])
    n, k = m.shape
    fig = _figure((0.32 * k + 3.4, 0.2 * n + 1.6 + 0.15 * len(annot)))
    gs = fig.add_gridspec(len(annot) + 1, 2, height_ratios=[0.15] * len(annot) + [max(0.2 * n, 1.0)],
                          width_ratios=[max(0.32 * k, 1.5), 0.12], hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(gs[-1, 0])
    s = ST.get()
    lim = zmax or (float(np.nanquantile(np.abs(m.values), 0.98)) if np.isfinite(m.values).any() else 1.0) or 1.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim) if center else None
    im = ax.imshow(m.values, cmap=s.div_cmap if center else s.seq_cmap, norm=norm, aspect="auto",
                   interpolation="nearest")
    ax.set_xticks(range(k), P.unique_labels(m.columns, 30), rotation=60, ha="right")
    ax.set_yticks(range(n), P.unique_labels(m.index, label_len))
    for sp in ax.spines.values():
        sp.set_visible(False)
    if text is not None:
        for i in range(n):
            for j in range(k):
                v = text.iat[i, j]
                if isinstance(v, str) and v:
                    ax.text(j, i, v, ha="center", va="center", fontsize=_label_fs() * 0.8,
                            color=_ink_on(im, m.values[i, j]) if np.isfinite(m.values[i, j]) else "#222222")
    handles, labels_ = [], []
    for i, (name, v, levels, colors) in enumerate(annot):
        axi = fig.add_subplot(gs[i, 0], sharex=ax)
        axi.imshow([[levels.index(x) for x in v]], cmap=ListedColormap(colors), vmin=0,
                   vmax=max(len(levels) - 1, 1), aspect="auto", interpolation="nearest")
        axi.set_yticks([0], [name], fontsize=6)
        axi.tick_params(axis="x", bottom=False, labelbottom=False)
        for sp in axi.spines.values():
            sp.set_visible(False)
        handles += [plt.Rectangle((0, 0), 1, 1, color="none")] + [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
        labels_ += [name] + levels
    cax = fig.add_subplot(gs[-1, 1])
    fig.colorbar(im, cax=cax, label=cbar)
    _title(fig.axes[1] if annot else ax, title)  # above the first group bar
    if handles:
        fig.legend(handles, labels_, loc="upper left", bbox_to_anchor=(1.0, 0.98), frameon=False, fontsize=6)
    return fig


@ST.styled("activity", after=_finish)
def matrix_heatmap(m, title="", center=True, cbar="score", text=None, samples=None, annotate=None, label_len=50,
                   cluster_rows=True, cluster_cols=False):
    return _matrix_heatmap(m, title, center, cbar, text, samples, annotate, label_len, cluster_rows, cluster_cols,
                           1.0 if cbar == "r" else None)


module_heatmap = ST.styled("modules", after=_finish)(matrix_heatmap.__wrapped__)


@ST.styled("compare", after=_finish)
def lfc_heatmap(m, title="", cluster_cols=False):
    return _matrix_heatmap(m, title or "Fold changes across comparisons", True, "log2FC", None, None, None, 40,
                           True, cluster_cols)


def _bars_by_sample(values, groups, ylab, title):
    fig, ax = _subplots((max(4, 0.3 * len(values) + 1.5), 3))
    colors = ST.get().colors[0]
    if groups is not None:
        cmap = P.group_colors(groups)
        colors = [cmap.get(str(groups.get(s, "")), P.ns()) for s in values.index]
    ax.bar(values.index, values.values, color=colors)
    ax.set_ylabel(ylab)
    ax.tick_params(axis="x", rotation=90)
    _title(ax, title)
    return fig


# --------------------------------------------------------------------------- more QC

@ST.styled("qc", after=_finish)
def qc_metric(stats, column, groups=None, label=""):
    v = stats[column] / (1e6 if column == "total_reads" else 1)
    return _bars_by_sample(v, groups, label or column, "")


@ST.styled("qc", after=_finish)
def scree(variance, title=""):
    fig, ax = _subplots((4, 2.8))
    v = variance * 100
    ax.bar(range(len(v)), v.values, color=ST.get().colors[0])
    ax.plot(range(len(v)), np.cumsum(v.values), color="#888", marker="o", ms=3, lw=1)
    ax.set_xticks(range(len(v)), list(v.index), rotation=45)
    ax.set_ylabel("% of variance")
    ax.set_ylim(0, 105)
    _title(ax, title or "Variance explained")
    return fig


@ST.styled("qc", after=_finish)
def loadings_bar(top, pc):
    fig, ax = _subplots((3.6, 0.14 * len(top) + 1))
    ax.barh(range(len(top)), top["loading"], color=[P.up() if v > 0 else P.down() for v in top["loading"]])
    ax.set_yticks(range(len(top)), top["gene_name"], style="italic")
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel(f"Loading on {pc}")
    _title(ax, f"Genes driving {pc}")
    return fig


@ST.styled("qc", after=_finish)
def count_distributions(raw, norm, groups=None):
    fig, axes = _subplots((max(6, 0.5 * raw.shape[1] + 2), 3), 1, 2, sharey=True)
    cmap = P.group_colors(groups) if groups is not None else {}
    for ax, mat, ttl in ((axes[0], raw, "Raw counts"), (axes[1], norm, "Normalised counts")):
        lg = np.log2(mat + 1)
        bp = ax.boxplot([lg[c].values for c in lg.columns], whis=(5, 95), showfliers=False, patch_artist=True,
                        medianprops=dict(color="#222"), widths=0.6)
        for patch, c in zip(bp["boxes"], lg.columns, strict=True):
            patch.set_facecolor(cmap.get(str(groups.get(c, "")), ST.get().colors[0]) if groups is not None
                                else ST.get().colors[0])
            patch.set_alpha(0.7)
        ax.set_xticks(range(1, lg.shape[1] + 1), lg.columns, rotation=90)
        _title(ax, ttl)
    axes[0].set_ylabel("log2(count + 1)")
    return fig


@ST.styled("qc", after=_finish)
def mean_sd_plot(points, trend, label=""):
    fig, ax = _subplots((4, 3))
    pts = points.sample(min(len(points), 8000), random_state=0)
    ax.scatter(pts["rank"], pts["sd"], s=_ps(2), c=P.ns(), alpha=_op(0.4), linewidth=0, rasterized=True)
    ax.plot(trend["rank"], trend["sd"], color=P.up(), lw=2)
    ax.set_xlabel("Rank of mean expression")
    ax.set_ylabel(f"SD{' (' + label + ')' if label else ''}")
    _title(ax, "Mean–variance")
    return fig


@ST.styled("qc", after=_finish)
def sex_plot(table):
    fig, ax = _subplots((4, 3.6))
    cols = {"female": ST.get().colors[1 % len(ST.get().colors)], "male": ST.get().colors[0]}
    for pred, sub in table.groupby("predicted"):
        bad = sub.get("mismatch", pd.Series(False, index=sub.index)).fillna(False).astype(bool)
        ax.scatter(sub["xist"], sub["y_genes"], s=_ps(30), c=cols.get(pred, P.ns()), label=str(pred),
                   edgecolor=[P.up() if b else "white" for b in bad], linewidth=[1.5 if b else 0.4 for b in bad])
    label_points(fig, ax, table["xist"], table["y_genes"], list(table.index), table["xist"], table["y_genes"], 0.8)
    ax.set_xlabel("Xist / Tsix (log2)")
    ax.set_ylabel("Y-chromosome genes (log2)")
    ax.legend(frameon=False)
    _title(ax, "Male or Female check")
    return fig


# --------------------------------------------------------------------------- DE diagnostics

@ST.styled("volcano", after=_finish)
def pvalue_hist(table, title=""):
    fig, ax = _subplots((3.6, 2.6))
    ax.hist(table["pvalue"].dropna(), bins=np.linspace(0, 1, 41), color=ST.get().colors[0])
    ax.set_xlabel("p-value")
    ax.set_ylabel("Genes")
    _title(ax, title or "p-value histogram")
    return fig


@ST.styled("ma", after=_finish)
def dispersion_plot(disp, title=""):
    fig, ax = _subplots((4, 3.2))
    d = disp.dropna(subset=["baseMean"])
    d = d[d["baseMean"] > 0].sample(min(len(d), 10000), random_state=0)
    for col, name, color in (("genewise", "gene-wise", P.ns()), ("final", "final", P.down()),
                             ("fitted", "fitted trend", P.up())):
        if col in d and d[col].notna().any():
            ax.scatter(d["baseMean"], d[col], s=_ps(2), c=color, label=name, linewidth=0, alpha=_op(0.6),
                       rasterized=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Mean of normalised counts")
    ax.set_ylabel("Dispersion")
    ax.legend(frameon=False, markerscale=3)
    _title(ax, title or "Dispersion estimates")
    return fig


@ST.styled("volcano", after=_finish)
def de_summary(summ, title="", untested=None):
    grey = list(untested or [])
    fig, ax = _subplots((4.5, 0.35 * (len(summ) + len(grey)) + 1.2))
    y = np.arange(len(summ)) + len(grey)
    ax.barh(y, summ["up"], color=P.up(), label="Up")
    ax.barh(y, -summ["down"], color=P.down(), label="Down")
    for i, (u, d) in enumerate(zip(summ["up"], summ["down"], strict=True)):
        ax.text(u, i + len(grey), f" {u}", va="center", fontsize=_label_fs())
        ax.text(-d, i + len(grey), f"{d} ", va="center", ha="right", fontsize=_label_fs())
    for i in range(len(grey)):
        ax.text(0, i, "not tested", va="center", ha="center", fontsize=_label_fs(), color="#808080", bbox=dict(facecolor=ax.get_facecolor(), edgecolor="none", pad=1))
    ax.set_yticks(range(len(grey) + len(summ)), [*grey, *summ.index])
    ax.set_ylim(-0.6, len(grey) + len(summ) - 0.4)
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("Genes (down | up)")
    lim = max(summ["up"].max(), summ["down"].max(), 1) * 1.3
    ax.set_xlim(-lim, lim)
    _title(ax, title or "Significant genes per comparison")
    return fig


# --------------------------------------------------------------------------- comparisons, more

@ST.styled("compare", after=_finish)
def rrho_map(mat, edges, name_a, name_b, title=""):
    fig, ax = _subplots((3.8, 3.4))
    im = ax.imshow(mat, origin="lower", cmap=ST.get().seq_cmap, aspect="auto",
                   extent=[edges[0], edges[-1], edges[0], edges[-1]])
    fig.colorbar(im, ax=ax, label="-log10 p", shrink=0.8)
    ax.set_xlabel(f"{name_a}: up → down")
    ax.set_ylabel(f"{name_b}: up → down")
    _title(ax, title or "Rank-rank overlap (RRHO)")
    return fig


@ST.styled("compare", after=_finish)
def trend_lines(mat, clusters, title="", scaled=True, ylab=""):
    m = mat.fillna(0)
    if scaled:
        sd = m.std(axis=1).replace(0, 1)
        m = m.sub(m.mean(axis=1), axis=0).div(sd, axis=0)
    ks = sorted(clusters.dropna().unique())
    nc = min(3, len(ks)) or 1
    nr = int(np.ceil(len(ks) / nc)) or 1
    fig = _figure((2.4 * nc + 0.6, 2.1 * nr + 0.4))
    axes = np.atleast_1d(fig.subplots(nr, nc, squeeze=False, sharey=True)).ravel()
    cols = P.cluster_colors(len(ks))
    x = np.arange(m.shape[1])
    for i, ax in enumerate(axes):
        if i >= len(ks):
            ax.axis("off")
            continue
        k = ks[i]
        sub = m.loc[clusters[clusters == k].index.intersection(m.index)]
        for g in sub.index[:300]:
            ax.plot(x, sub.loc[g].values, color=cols[i], lw=0.4, alpha=0.35)
        ax.plot(x, sub.mean().values, color="#222", lw=1.8, marker="o", ms=3)
        ax.set_xticks(x, P.unique_labels(m.columns, 18), rotation=45, ha="right")
        _title(ax, f"Cluster {k} ({len(sub)})")
        if i % nc == 0:
            ax.set_ylabel(ylab or ("z-score" if scaled else "log2FC"))
    return fig


@ST.styled("gsea", after=_finish)
def gsea_compare(tables, top=8, title="", label_len=55):
    terms: list[str] = []
    for t in tables.values():
        if not t.empty:
            terms += [x for x in t.sort_values("fdr").head(top)["term"] if x not in terms]
    names = list(tables)
    fig, ax = _subplots((0.7 * len(names) + 4.5, 0.26 * len(terms) + 1.4))
    xs, ys, cs, ss = [], [], [], []
    for i, name in enumerate(names):
        sub = tables[name].set_index("term").reindex(terms).dropna(subset=["NES"])
        for term, r in sub.iterrows():
            xs.append(i)
            ys.append(len(terms) - 1 - terms.index(term))
            cs.append(r["NES"])
            ss.append(max(-np.log10(max(float(r["fdr"]), 1e-4)), 0.3) * 18 * ST.get().point_size)
    lim = max(np.abs(cs)) if cs else 2
    sc = ax.scatter(xs, ys, s=ss, c=cs, cmap=ST.get().div_cmap, vmin=-lim, vmax=lim, edgecolor="#333", linewidth=0.4)
    fig.colorbar(sc, ax=ax, label="NES", shrink=0.6)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(terms)), P.unique_labels(terms, label_len)[::-1])
    ax.set_xlim(-0.6, len(names) - 0.4)
    _title(ax, title or "GSEA across comparisons")
    return fig


# --------------------------------------------------------------------------- activity, networks, modules

@ST.styled("activity", after=_finish)
def activity_bar(table, top=15, title="", value="score"):
    d = table.dropna(subset=[value])
    d = pd.concat([d[d[value] > 0].sort_values("pvalue").head(top), d[d[value] < 0].sort_values("pvalue").head(top)])
    d = d.sort_values(value)
    fig, ax = _subplots((3.8, 0.16 * len(d) + 1.1))
    ax.barh(range(len(d)), d[value], color=[P.up() if v > 0 else P.down() for v in d[value]],
            alpha=None)
    for bar, p in zip(ax.patches, d["padj"], strict=True):
        bar.set_alpha(1.0 if p < 0.05 else 0.45)
    ax.set_yticks(range(len(d)), d["source"])
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("Activity score (t)")
    _title(ax, P.titled("Strongest activities", title))
    return fig


@ST.styled("activity", after=_finish)
def target_scatter(tt, source):
    d = tt.dropna(subset=["log2FoldChange"])
    fig, ax = _subplots((3.8, 3.4))
    ax.scatter(d["weight"], d["log2FoldChange"], s=_ps(14), c=np.where(d["agrees"], P.up(), P.ns()),
               alpha=_op(0.85), linewidth=0)
    lab = d.head(25)
    label_points(fig, ax, lab["weight"], lab["log2FoldChange"], list(lab["gene_name"]), d["weight"],
                 d["log2FoldChange"], 0.8, style="italic")
    ax.axhline(0, color="#999", lw=0.6)
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("Weight (+ activates, − represses)")
    ax.set_ylabel("log2 fold change")
    _title(ax, f"Targets of {source}")
    return fig


@ST.styled("activity", after=_finish)
def activity_volcano(table, labels=12, title=""):
    d = table.dropna(subset=["score"]).copy()
    nl = -np.log10(d["padj"].clip(lower=1e-300))
    col = np.where(d["padj"] >= 0.05, P.ns(), np.where(d["score"] > 0, P.up(), P.down()))
    fig, ax = _subplots((3.8, 3.4))
    ax.scatter(d["score"], nl, s=_ps(6 + 30 * np.sqrt(d["n_targets"] / max(1, d["n_targets"].max()))), c=col,
               alpha=_op(0.85), linewidth=0.3, edgecolor="#333")
    lab = P._act_top(d, labels // 2 or 1)
    ax.axhline(-np.log10(0.05), color="#999", ls=":", lw=0.6)
    ax.axvline(0, color="#999", lw=0.6)
    ax.margins(0.12)  # room for the names
    ax.set_ylim(*ax.get_ylim())
    label_points(fig, ax, lab["score"], -np.log10(lab["padj"].clip(lower=1e-300)), list(lab["source"]), d["score"],
                 nl, 0.8)
    ax.set_xlabel("Activity score (t)")
    ax.set_ylabel("−log10 adjusted p")
    _title(ax, P.titled("Activity volcano", title))
    return fig


@ST.styled("activity", after=_finish)
def activity_dots(table, top=15, title=""):
    d = P._act_top(table, top)
    nl = -np.log10(d["padj"].clip(lower=1e-300))
    fig, ax = _subplots((4.2, 0.18 * len(d) + 1.2))
    yy = np.arange(len(d))
    ax.hlines(yy, 0, d["score"], color="#bbb", lw=0.8)
    sc = ax.scatter(d["score"], yy, s=_ps(10 + 60 * np.sqrt(d["n_targets"] / max(1, d["n_targets"].max()))), c=nl,
                    cmap=ST.get().seq_cmap, linewidth=0.3, edgecolor="#333", zorder=3)
    fig.colorbar(sc, ax=ax, label="−log10 padj", shrink=0.6)
    ax.set_yticks(yy, d["source"])
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("Activity score (t); size = targets")
    _title(ax, P.titled("Strongest activities (dots)", title))
    return fig


@ST.styled("activity", after=_finish)
def activity_groups(smp, sources, groups, title=""):
    sources = [x for x in sources if x in smp.index][:8]
    n = max(1, len(sources))
    cols = min(4, n)
    rows = -(-n // cols)
    fig, axes = _subplots((2.1 * cols + 0.4, 2.0 * rows + 0.4), rows, cols, squeeze=False)
    g = groups.reindex(smp.columns).astype(str)
    levels = list(dict.fromkeys(g))
    gc = P.group_colors(levels)
    rng = np.random.default_rng(0)
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.axis("off")
            continue
        src = sources[i]
        data = [smp.loc[src, g.index[g == lv]].to_numpy(dtype=float) for lv in levels]
        boxplot(ax, data, widths=0.5, medianprops=dict(color="#333"))
        for j, (lv, y) in enumerate(zip(levels, data, strict=True)):
            ax.scatter(j + 1 + rng.uniform(-0.12, 0.12, len(y)), y, s=_ps(12), color=gc.get(lv), zorder=3,
                       linewidth=0)
        ax.set_xticks(range(1, len(levels) + 1), levels, rotation=30, ha="right", fontsize="small")
        ax.axhline(0, color="#ccc", lw=0.5)
        ax.set_title(src, fontsize="small")
    axes[0][0].set_ylabel("Activity (per sample)")
    fig.suptitle(P.titled("Activity per group", title), x=0.02, ha="left",
                 fontsize=ST.get().export_font_size * ST.get().title_scale)
    _own_room(fig)
    return fig


@ST.styled("activity", after=_finish)
def target_network(tt, source, top=40):
    d = tt.dropna(subset=["log2FoldChange"]).sort_values("padj").head(top).reset_index(drop=True)
    n = len(d)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = 1 + 0.25 * (np.arange(n) % 2)
    x, y = rad * np.cos(ang), rad * np.sin(ang)
    fig, ax = _subplots((4.6, 4.4))
    for i in range(n):
        w = d["weight"].iloc[i]
        ax.plot([0, x[i]], [0, y[i]], color=P.up() if d["agrees"].iloc[i] else "#bbbbbb",
                lw=0.4 + 1.2 * min(1.0, abs(w)), ls="-" if w > 0 else "--", zorder=1)
    lim = float(np.nanmax(np.abs(d["log2FoldChange"]))) if n else 1.0
    sc = ax.scatter(x, y, c=d["log2FoldChange"], cmap=ST.get().div_cmap, vmin=-lim, vmax=lim, s=_ps(40),
                    linewidth=0.3, edgecolor="#333", zorder=2)
    for i in range(n):
        ax.annotate(d["gene_name"].iloc[i], (x[i], y[i]), fontsize=_label_fs() * 0.7, xytext=(0, 5),
                    textcoords="offset points", ha="center", style="italic")
    ax.scatter([0], [0], s=_ps(500), color=ST.get().colors[0], alpha=0.25, zorder=2)
    ax.text(0, 0, source, ha="center", va="center", fontweight="bold", fontsize=_label_fs())
    fig.colorbar(sc, ax=ax, label="log2FC", shrink=0.6)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    _title(ax, f"{source}: {n} most changed targets")
    return fig


@ST.styled("modules", after=_finish)
def soft_threshold(fit, power):
    fig, axes = _subplots((6.6, 2.6), 1, 2)
    fig.subplots_adjust(wspace=0.4)
    axes[0].plot(fit["power"], fit["r2"], marker="o", ms=3, color=ST.get().colors[0])
    axes[0].axhline(0.8, color=P.up(), ls=":", lw=0.8)
    axes[0].set_ylabel("Scale-free fit R²")
    axes[1].plot(fit["power"], fit["mean_k"], marker="o", ms=3, color=ST.get().colors[0])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Mean connectivity")
    for ax in axes:
        ax.axvline(power, color="#999", ls=":", lw=0.8)
        ax.set_xlabel("Power")
    _title(axes[0], f"Soft-threshold power (picked: {power})")
    return fig


# --------------------------------------------------------------------------- WGCNA

@ST.styled("modules", after=_finish)
def network(edges, nodes, pos, values, degree, hubs, title="", cbar="kME", labels=None, center=False,
            size_label="connectivity", colors=None):
    fig, ax = _subplots((5, 4.6))
    labels = labels or {}
    idx = {n: i for i, n in enumerate(nodes)}
    for a, b in edges[["a", "b"]].itertuples(index=False):
        if a in idx and b in idx:
            ax.plot([pos[idx[a], 0], pos[idx[b], 0]], [pos[idx[a], 1], pos[idx[b], 1]], color="#c9ccd1", lw=0.5,
                    zorder=1)
    vals = np.array([values.get(n, 0.0) for n in nodes], dtype=float)
    sizes = np.array([degree.get(n, 0) for n in nodes], dtype=float)
    rel = sizes / (sizes.max() or 1)
    hub = set(hubs)
    if center:
        lim = float(np.nanmax(np.abs(vals))) if len(vals) else 1
        kw = dict(cmap=ST.get().div_cmap, vmin=-lim, vmax=lim)
    else:
        kw = dict(cmap=ST.get().seq_cmap)
    if colors:
        kw = {}
    sc = ax.scatter(pos[:, 0], pos[:, 1], s=(12 + rel * 70) * ST.get().point_size,
                    c=[colors.get(n, "#999999") for n in nodes] if colors else vals,
                    edgecolor=["#222" if n in hub else "#666" for n in nodes],
                    linewidth=[1.4 if n in hub else 0.3 for n in nodes], zorder=2, **kw)
    for i, n in enumerate(nodes):
        if n in hub or len(nodes) <= 60:
            ax.annotate(labels.get(n, n), pos[i], xytext=(0, ((12 + rel[i] * 70) * ST.get().point_size) ** 0.5 / 2 + 0.5), textcoords="offset points",
                        fontsize=_label_fs() * (1 if n in hub else 0.75), ha="center", va="bottom", style="italic", zorder=3)
    if not colors:
        fig.colorbar(sc, ax=ax, label=cbar, shrink=0.6)
    ax.axis("off")
    _title(ax, title or "Gene network")
    return fig


@ST.styled("modules", after=_finish)
def module_dendrogram(z, bars, title=""):
    from matplotlib.collections import LineCollection

    from labseq.analysis.coexpression import color_hex

    nb = len(bars)
    fig = _figure((7, 3.2))
    axes = fig.subplots(1 + nb, 1, gridspec_kw={"height_ratios": [6] + [0.5] * nb, "hspace": 0.06})
    axes = np.atleast_1d(axes)
    icoord, dcoord, leaves = P.dendro_coords(z)  # no recursion: large gene trees overflow scipy's dendrogram
    axes[0].add_collection(LineCollection([list(zip(i, d, strict=True)) for i, d in zip(icoord, dcoord, strict=True)],
                                          colors="#333333", linewidths=0.4))
    axes[0].set_xlim(0, 10 * len(leaves))
    axes[0].set_ylim(0, max((max(d) for d in dcoord), default=1) * 1.03)
    axes[0].set_ylabel("1 - TOM")
    axes[0].spines["bottom"].set_visible(False)
    axes[0].set_xticks([])
    for ax, (name, mods) in zip(axes[1:], bars.items(), strict=True):
        m = np.asarray(mods)[leaves]
        levels = sorted({int(x) for x in m})
        ax.imshow([[levels.index(int(x)) for x in m]], aspect="auto",
                  cmap=ListedColormap([color_hex(x) for x in levels]), vmin=0, vmax=max(len(levels) - 1, 1),
                  interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([0])
        ax.set_yticklabels([name])
        for sp in ax.spines.values():
            sp.set_visible(False)
    _title(axes[0], title or "Gene dendrogram and module colours")
    return fig


@ST.styled("modules", after=_finish)
def module_sizes(sizes, title=""):
    from labseq.analysis.coexpression import color_hex, color_name

    s = sizes.sort_values()
    fig, ax = _subplots((3.4, 0.6 + 0.22 * len(s)))
    ax.barh([f"M{m} {color_name(m)}" for m in s.index], s.values, color=[color_hex(m) for m in s.index],
            edgecolor="#333", linewidth=0.4)
    ax.set_xlabel("Genes")
    _title(ax, title or "Module sizes")
    return fig


@ST.styled("modules", after=_finish)
def mm_vs_gs(df, module, trait, color, n_labels=10, title="", highlight=None):
    from scipy.stats import pearsonr

    x, y = df["kME"].abs(), df["GS"].abs()
    r, p = pearsonr(x, y) if len(df) > 2 else (np.nan, np.nan)
    fig, ax = _subplots((3.4, 3.2))
    ax.scatter(x, y, s=_ps(12), color=color, alpha=0.8 * ST.get().opacity, edgecolor="#333", linewidth=0.3)
    top = df.assign(s=x * y).sort_values("s", ascending=False).head(n_labels)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    label_points(fig, ax, top["kME"].abs(), top["GS"].abs(), list(top["gene_name"]), x, y, style="italic")
    _mark_genes(ax, df, highlight, True)
    ax.set_xlabel(f"Module membership in {module} (|kME|)")
    ax.set_ylabel(f"Gene significance for {trait} (|r|)")
    _title(ax, title or f"{module}: r = {r:.2f}, {P._pfmt(p)}")
    return fig


@ST.styled("modules", after=_finish)
def tom_heatmap(tom, modules, title="", power=1.0, dendro=False):
    from matplotlib.collections import LineCollection

    from labseq.analysis.coexpression import color_hex

    order, z = P.tom_order(tom)
    t = P.tom_values(tom, order, power)
    m = modules.reindex(tom.index).values[order]
    levels = sorted({int(x) for x in m})
    cmap = ListedColormap([color_hex(x) for x in levels])
    codes = np.array([levels.index(int(x)) for x in m])
    tree = dendro and z is not None
    fig = _figure((4.6, 5.2 if tree else 4.4))
    hr = ([0.18] if tree else []) + [0.04, 1]
    gs = fig.add_gridspec(len(hr), 3, width_ratios=[0.04, 1, 0.05], height_ratios=hr, wspace=0.02, hspace=0.02)
    r0 = 1 if tree else 0
    top, left, main, cb = fig.add_subplot(gs[r0, 1]), fig.add_subplot(gs[r0 + 1, 0]), \
        fig.add_subplot(gs[r0 + 1, 1]), fig.add_subplot(gs[r0 + 1, 2])
    axes = [top, left, main]
    if tree:
        dax = fig.add_subplot(gs[0, 1])
        icoord, dcoord, _ = P.dendro_coords(z)
        dax.add_collection(LineCollection([list(zip([(v - 5) / 10 for v in i], d, strict=True))
                                           for i, d in zip(icoord, dcoord, strict=True)],
                                          colors="#333333", linewidths=0.3))
        dax.set_xlim(-0.5, len(order) - 0.5)
        dax.set_ylim(0, max((max(d) for d in dcoord), default=1) * 1.03)
        axes.append(dax)
    vmax = float(np.nanquantile(t, 0.99)) if np.isfinite(t).any() else 1
    im = main.imshow(t, cmap=ST.get().seq_cmap, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
    top.imshow(codes[None, :], cmap=cmap, vmin=0, vmax=max(len(levels) - 1, 1), aspect="auto",
               interpolation="nearest")
    left.imshow(codes[:, None], cmap=cmap, vmin=0, vmax=max(len(levels) - 1, 1), aspect="auto",
                interpolation="nearest")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.colorbar(im, cax=cb, label=P.tom_label(power))
    _title(axes[-1] if tree else top, title or f"Topological overlap ({len(tom)} sampled module genes)")
    return fig


@ST.styled("modules", after=_finish)
def tom_mds(mds, title="", labels=None):
    from labseq.analysis.coexpression import color_hex, color_name

    fig, ax = _subplots((4.6, 4))
    for m in sorted(mds["module"].unique(), key=lambda x: (x == 0, x)):
        d = mds[mds["module"] == m]
        grey = int(m) == 0
        ax.scatter(d["x"], d["y"], s=(5 if grey else 10) * ST.get().point_size, color=color_hex(int(m)),
                   alpha=(0.35 if grey else 0.85) * ST.get().opacity, linewidths=0.3 if ST.get().outline else 0,
                   edgecolors="#333", label="grey (no module)" if grey else f"M{int(m)} {color_name(int(m))}")
    ax.set_xlabel("MDS 1 (1 - TOM)")
    ax.set_ylabel("MDS 2")
    ax.legend(frameon=False, markerscale=1.5, fontsize=ST.get().export_font_size * 0.75, loc="center left",
              bbox_to_anchor=(1.0, 0.5))
    _title(ax, title or f"Genes placed by topological overlap ({len(mds)} genes)")
    return fig


# --------------------------------------------------------------------------- WGCNA module views


@ST.styled("modules", after=_finish)
def module_expression(z, eigengene, groups, color="#4c72b0", title="", kind="bar", labels=None):
    samples = list(z.columns)
    eg = eigengene.reindex(samples)
    gl = groups.reindex(samples).astype(str) if groups is not None else None
    n = len(z)
    fig = _figure((min(0.28 * len(samples) + 2.4, 9), 3.2 + min(n, 60) * 0.06))
    ratios = [1.2, 0.18, 4] if gl is not None else [1.2, 4]
    gs = fig.add_gridspec(len(ratios), 2, height_ratios=ratios, width_ratios=[1, 0.03], hspace=0.06, wspace=0.03)
    ax0 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(samples))
    if kind == "line":
        ax0.plot(x, eg.values, color=color, marker="o", ms=3, lw=1.2)
    else:
        ax0.bar(x, eg.values, color=np.where(eg.values >= 0, color, "#9aa0a6"), width=0.8)
    ax0.axhline(0, color="#777", lw=0.5)
    ax0.set_xlim(-0.5, len(samples) - 0.5)
    ax0.tick_params(axis="x", bottom=False, labelbottom=False)
    ax0.set_ylabel("eigengene", fontsize="small")
    r = 1
    if gl is not None:
        cols = P.group_colors(gl)
        lv = list(cols)
        axg = fig.add_subplot(gs[1, 0], sharex=ax0)
        axg.imshow([[lv.index(g) for g in gl]], aspect="auto", cmap=ListedColormap([cols[v] for v in lv]),
                   vmin=-0.5, vmax=len(lv) - 0.5, extent=(-0.5, len(samples) - 0.5, 1, 0), interpolation="nearest")
        axg.set_yticks([])
        axg.tick_params(axis="x", bottom=False, labelbottom=False)
        from matplotlib.patches import Patch

        ax0.legend(handles=[Patch(color=cols[v], label=v) for v in lv], fontsize="x-small", frameon=False,
                   loc="upper left", bbox_to_anchor=(1.01, 1))
        r = 2
    ax = fig.add_subplot(gs[r, 0], sharex=ax0)
    im = ax.imshow(z.values, aspect="auto", cmap=ST.get().div_cmap, vmin=-2.5, vmax=2.5, interpolation="nearest",
                   extent=(-0.5, len(samples) - 0.5, n, 0))
    ax.set_xticks(x, samples, rotation=90, fontsize="x-small")
    if n <= 60:
        ax.set_yticks(np.arange(n) + 0.5, [labels.get(g, g) if labels else g for g in z.index], fontsize="xx-small")
    else:
        ax.set_yticks([])
    fig.colorbar(im, cax=fig.add_subplot(gs[r, 1]), label="z-score")
    fig.suptitle(title or "Module expression", x=0.02, ha="left",
                 fontsize=ST.get().export_font_size * ST.get().title_scale)
    return fig


@ST.styled("modules", after=_finish)
def module_trait_map(r, p, title="Module-trait relationships"):
    fig, ax = _subplots((min(1.3 * r.shape[1] + 2.5, 9), 0.42 * len(r) + 1.4))
    im = ax.imshow(r.values, cmap=ST.get().div_cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            pv = p.values[i, j]
            ax.text(j, i, f"{r.values[i, j]:.2f}\n({pv:.0e})" if pv < 0.001 else f"{r.values[i, j]:.2f}\n({pv:.3f})",
                    ha="center", va="center", fontsize="xx-small",
                    color="white" if abs(r.values[i, j]) > 0.6 else "black")
    ax.set_xticks(range(r.shape[1]), list(r.columns), rotation=45, ha="right", fontsize="small")
    ax.set_yticks(range(r.shape[0]), list(r.index), fontsize="small")
    fig.colorbar(im, ax=ax, label="r", shrink=0.8)
    _title(ax, title)
    return fig


@ST.styled("modules", after=_finish)
def _mark_genes(ax, df, highlight, absolute):
    if not highlight or "gene_id" not in df.columns:
        return
    h = df[df["gene_id"].astype(str).isin([str(g) for g in highlight])]
    x, y = (h["kME"].abs(), h["GS"].abs()) if absolute else (h["kME"], h["GS"])
    ax.scatter(x, y, s=_ps(40), facecolor="none", edgecolor="#d62728", linewidth=1.5, zorder=5)
    for g, xx, yy in zip(h["gene_name"], x, y, strict=True):
        ax.text(xx, yy, g, fontsize=_label_fs(), style="italic", color="#d62728", ha="left", va="bottom", zorder=6)


def kme_gs(df, module, trait, color, n_labels=10, title="", signed=True, highlight=None):
    if not signed:
        return mm_vs_gs.__wrapped__(df, module, trait, color, n_labels, title, highlight=highlight)
    from scipy.stats import pearsonr

    x, y = df["kME"], df["GS"]
    rr, pp = pearsonr(x, y) if len(df) > 2 else (np.nan, np.nan)
    fig, ax = _subplots((3.4, 3.2))
    ax.scatter(x, y, s=_ps(12), color=color, alpha=0.8 * ST.get().opacity, edgecolor="#333", linewidth=0.3)
    top = df.assign(s=x.abs() * y.abs()).sort_values("s", ascending=False).head(n_labels)
    ax.axhline(0, color="#999", lw=0.5)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    label_points(fig, ax, top["kME"], top["GS"], list(top["gene_name"]), x, y, style="italic")
    _mark_genes(ax, df, highlight, False)
    ax.set_xlabel(f"Module membership in {module} (kME)")
    ax.set_ylabel(f"Gene significance for {trait} (r)")
    _title(ax, title or f"{module}: r = {rr:.2f}, {P._pfmt(pp)}")
    return fig


@ST.styled("gsea", after=_finish)
def nes_compare(tables, top=10, title="", label_len=55, fdr=0.05):
    nes, fd = P.nes_matrix(tables, top, fdr)
    fig, ax = _subplots((1.1 * nes.shape[1] + 3.6, 0.3 * len(nes) + 1.4))
    lim = max(1.0, float(np.nanmax(np.abs(nes.values)))) if nes.size and np.isfinite(nes.values).any() else 1.0
    sc = None
    for j, comp in enumerate(nes.columns):
        v = nes[comp].values
        f = fd[comp].fillna(1).clip(lower=1e-4).values
        ok = ~np.isnan(v)
        sc = ax.scatter(np.full(ok.sum(), j), np.arange(len(nes))[ok], c=v[ok], cmap=ST.get().div_cmap, vmin=-lim,
                        vmax=lim, s=_ps(10 + 25 * np.minimum(4, -np.log10(f[ok]))), edgecolor="#333", linewidth=0.3)
    ax.set_xticks(range(nes.shape[1]), list(nes.columns), rotation=30, ha="right", fontsize="small")
    ax.set_yticks(range(len(nes)), P.unique_labels(nes.index, label_len), fontsize="x-small")
    ax.set_xlim(-0.6, nes.shape[1] - 0.4)
    if sc is not None:
        fig.colorbar(sc, ax=ax, label="NES", shrink=0.7)
    _title(ax, title or "NES across comparisons")
    return fig


@ST.styled("qc", after=_finish)
def batch_shares(shares, batch, group=None, title="Where the variation comes from"):
    cols = [batch] + ([group] if group else []) + ["shared", "residual"]
    colors = {batch: "#e8833a", **({group: "#3b7dd8"} if group else {}), **P.SHARE_COLORS}
    labels = [f"{pc} ({w:.0%})" for pc, w in zip(shares.index, shares["weight"], strict=True)]
    fig, ax = _subplots((5.2, 3.4))
    bottom = np.zeros(len(shares))
    for c in cols:
        v = shares[c].to_numpy() * 100
        ax.bar(labels, v, bottom=bottom, color=colors[c], label=c)
        bottom += v
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of the PC")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    return fig


# ------------------------------------------------------------------ WGCNA: all modules
def _strip_colors(gl):
    cols = P.group_colors(gl)
    return cols, [cols[g] for g in gl]


@ST.styled("modules", after=_finish)
def modules_heatmap(z, module_of, colors, groups=None, title="All modules: expression"):
    from matplotlib.colors import to_rgb

    n, m = z.shape
    fig = _figure((min(12, 3 + 0.18 * m), min(11, 3 + n * 0.012)))
    has_g = groups is not None
    gs = fig.add_gridspec(2 if has_g else 1, 2, width_ratios=[0.04, 1], height_ratios=[0.04, 1] if has_g else [1],
                          wspace=0.01, hspace=0.01)
    r = 1 if has_g else 0
    mods = module_of.reindex(z.index)
    ax_m = fig.add_subplot(gs[r, 0])
    ax_m.imshow(np.array([[to_rgb(colors[x])] for x in mods]), aspect="auto", interpolation="nearest")
    ax_m.set_xticks([])
    ax_m.set_yticks([])
    pos = 0
    for mm in dict.fromkeys(mods):
        k = int((mods == mm).sum())
        ax_m.text(-0.8, pos + k / 2, mm, ha="right", va="center", fontsize=_label_fs())
        pos += k
    ax = fig.add_subplot(gs[r, 1], sharey=ax_m)
    im = ax.imshow(z.values, aspect="auto", cmap=ST.get().div_cmap, vmin=-2.5, vmax=2.5, interpolation="nearest")
    pos = 0
    for mm in dict.fromkeys(mods):
        pos += int((mods == mm).sum())
        if pos < n:
            ax.axhline(pos - 0.5, color="#222", lw=0.8)
    ax.set_yticks([])
    ax.set_xticks(range(m), list(z.columns), rotation=90, fontsize="x-small")
    if has_g:
        ax_g = fig.add_subplot(gs[0, 1], sharex=ax)
        cols, cs = _strip_colors(groups.reindex(z.columns).astype(str))
        ax_g.imshow(np.array([[to_rgb(c) for c in cs]]), aspect="auto", interpolation="nearest")
        ax_g.set_yticks([])
        ax_g.tick_params(labelbottom=False, bottom=False)
        ax_g.set_title(title, loc="left", fontsize=ST.get().export_font_size * ST.get().title_scale)
        from matplotlib.patches import Patch

        ax.legend(handles=[Patch(color=c, label=g) for g, c in cols.items()], frameon=False,
                  bbox_to_anchor=(1.12, 1), loc="upper left", fontsize="small")
    else:
        _title(ax, title)
    fig.colorbar(im, ax=ax, fraction=0.03, label="z-score")
    return fig


@ST.styled("modules", after=_finish)
def eigengene_heatmap(me, groups=None, title="Module eigengenes"):
    fig, ax = _subplots((min(12, 3 + 0.2 * me.shape[1]), 1.2 + 0.3 * len(me)))
    lim = float(np.nanmax(np.abs(me.values))) or 1.0
    im = ax.imshow(me.values.astype(float), aspect="auto", cmap=ST.get().div_cmap, vmin=-lim, vmax=lim)
    ax.set_yticks(range(len(me)), list(me.index), fontsize="small")
    ax.set_xticks(range(me.shape[1]), list(me.columns), rotation=90, fontsize="x-small")
    if groups is not None:
        cols, cs = _strip_colors(groups.reindex(me.columns).astype(str))
        for j, c in enumerate(cs):
            ax.add_patch(plt.Rectangle((j - 0.5, -1.1), 1, 0.5, color=c, clip_on=False, lw=0))
        from matplotlib.patches import Patch

        ax.legend(handles=[Patch(color=c, label=g) for g, c in cols.items()], frameon=False, fontsize="small",
                  bbox_to_anchor=(1.02 + 1.1 / fig.get_figwidth(), 1), loc="upper left")
    fig.colorbar(im, ax=ax, fraction=0.03, label="eigengene")
    _title(ax, title, pad=8 if groups is None else 8 + 0.7 * ax.get_window_extent().height / len(me) * 72 / fig.dpi)
    return fig


@ST.styled("modules", after=_finish)
def eigengene_lines(me, groups, colors, mode="overlay", title="Module eigengenes by group"):
    d = P.eigengene_summary(me, groups)
    mods = list(me.index)
    if mode == "overlay":
        fig, ax = _subplots((5.0, 3.4))
        for m in mods:
            s = d[d["module"] == m]
            ax.errorbar(s["group"], s["mean"], yerr=s["se"], marker="o", color=colors.get(m, "#555"), label=m,
                        capsize=3)
        ax.axhline(0, color="#999", lw=0.5)
        ax.set_ylabel("eigengene (mean ± SE)")
        ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize="small")
        _title(ax, title)
        return fig
    ncol = min(4, len(mods))
    nrow = int(np.ceil(len(mods) / ncol))
    fig, axes = _subplots((2.4 * ncol, 2.4 * nrow), nrow, ncol, sharey=True, squeeze=False)
    fig.subplots_adjust(hspace=0.85, top=1 - 0.5 / (2.4 * nrow))
    for i, ax in enumerate(axes.flat):
        if i >= len(mods):
            ax.axis("off")
            continue
        s = d[d["module"] == mods[i]]
        ax.errorbar(s["group"], s["mean"], yerr=s["se"], marker="o", color=colors.get(mods[i], "#555"), capsize=3)
        ax.axhline(0, color="#999", lw=0.5)
        ax.set_title(mods[i], fontsize="small")
        ax.set_xticks(range(len(s)), list(s["group"]), rotation=30, ha="right", fontsize="x-small")
    fig.suptitle(title, x=0.01, ha="left", fontsize=ST.get().export_font_size * ST.get().title_scale)
    return fig


@ST.styled("modules", after=_finish)
def eigengene_dendrogram(me, colors, title="Eigengene dendrogram and correlation"):
    if len(me) < 3:
        raise ValueError("Pick at least 3 modules for the eigengene dendrogram.")
    leaves, dn = P._dendro_order(me)
    order = [me.index[i] for i in leaves]
    c = pd.DataFrame(np.corrcoef(me.values.astype(float)), index=me.index, columns=me.index).loc[order, order]
    fig = _figure((1.5 + 0.4 * len(order), 2.5 + 0.4 * len(order)))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.35, 1], hspace=0.05)
    ax_d = fig.add_subplot(gs[0])
    for xs, ys in zip(dn["icoord"], dn["dcoord"], strict=True):
        ax_d.plot([(x - 5) / 10 for x in xs], ys, color="#333", lw=0.8)
    ax_d.scatter(range(len(order)), [0] * len(order), c=[colors.get(m, "#999") for m in order], marker="s", s=40,
                 zorder=3)
    ax_d.set_xlim(-0.5, len(order) - 0.5)
    ax_d.set_xticks([])
    ax_d.set_ylabel("1 - r")
    for sp in ("top", "right", "bottom"):
        ax_d.spines[sp].set_visible(False)
    _title(ax_d, title)
    ax = fig.add_subplot(gs[1])
    im = ax.imshow(c.values, cmap=ST.get().div_cmap, vmin=-1, vmax=1, aspect="auto")
    if len(c) <= 15:
        for i in range(len(c)):
            for j in range(len(c)):
                ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize="x-small",
                        color=_ink_on(im, c.values[i, j]))
    ax.set_xticks(range(len(order)), order, rotation=45, ha="right", fontsize="small")
    ax.set_yticks(range(len(order)), order, fontsize="small")
    fig.colorbar(im, ax=ax, fraction=0.04, label="r")
    return fig
