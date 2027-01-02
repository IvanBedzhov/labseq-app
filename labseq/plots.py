"""Interactive figures (Plotly) shown in the app and embedded in HTML reports.

Every function here has a matplotlib twin in :mod:`labseq.static_plots` with the same
arguments, used for SVG/PDF/PNG export. Colours, fonts and sizes come from the active
:class:`labseq.style.FigureStyle`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from labseq import style as ST
from labseq.analysis.heatmap import HeatmapData, unique_labels, zscore_rows  # noqa: F401 - re-exported
from labseq.labels import repel

SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "cross", "star", "hexagon"]


def _tag(fig: go.Figure) -> go.Figure:
    """Remember which plot kind drew the figure (the app's Appearance controls use it)."""
    k = ST.current_kind()
    if k and fig.layout.meta is None:
        fig.update_layout(meta={"kind": k})
    return fig


def is_app_problem(e: BaseException) -> bool:
    """Errors that no data or setting should cause: a renamed library argument, a missing function or module."""
    return isinstance(e, (TypeError, AttributeError, NameError, ImportError, NotImplementedError, AssertionError,
                          UnboundLocalError))


def friendly(e: BaseException) -> str:
    """A plain-language explanation of an analysis or plotting error, with what to change."""
    if isinstance(e, RecursionError):
        return ("There is too much data for this step (the tree of genes is too deep). Use fewer genes, for "
                "example fewer 'most variable genes', and run it again.")
    if isinstance(e, MemoryError):
        return "The computer ran out of memory for this step. Use fewer genes or samples and try again."
    if isinstance(e, ValueError) and str(e) and len(str(e)) < 300 and not str(e).startswith(("could not", "array")):
        return str(e)
    if isinstance(e, (KeyError, IndexError)):
        return ("Something this step needs is missing (for example a gene, sample or group that is no longer in "
                "the data). Check the sample sheet and the settings above, or run the analysis again.")
    if is_app_problem(e):
        return ("This is a problem in the app, not in your data. The rest of the page and your results still work; "
                "another option of the same plot may work too. Please send the technical details below.")
    return ("This could not be done with the current data and settings. Try another setting on this page, or run the "
            "analysis again.")


def placeholder(e: BaseException, name: str = "") -> go.Figure:
    """A blank figure carrying the error, shown by ui.figure as a note instead of a crash."""
    import traceback

    fig = go.Figure()
    fig.update_layout(meta={"error": friendly(e), "details": "".join(traceback.format_exception(e))[-4000:],
                            "plot": name}, height=120)
    return fig


ST.PLACEHOLDER = placeholder


def ns() -> str:
    """Colour of genes that are not significant."""
    return ST.get().ns_color


def up() -> str:
    return ST.get().up


def down() -> str:
    return ST.get().down


def _font() -> dict:
    s = ST.get()
    return dict(family=f"{s.font}, Inter, Segoe UI, Helvetica, Arial, sans-serif", size=s.font_size, color=ST.ink())


def _ps(size: float) -> float:
    return size * ST.get().point_size


def dot_size(n: int) -> float:
    """Dot diameter (px) for a scatter of ``n`` points: big when few, small when many, times the style's size."""
    base = 8 if n < 200 else 6 if n < 2000 else 4.5 if n < 20000 else 3.5
    return base * ST.get().point_size


def _op(opacity: float) -> float:
    """Point opacity scaled by the style's opacity setting."""
    return float(min(1.0, max(0.05, opacity * ST.get().opacity)))


def _outline(default_width: float = 0.0, default_color: str = "white") -> dict:
    s = ST.get()
    if s.outline:
        return dict(width=0.6, color=ST.ink())
    return dict(width=default_width, color=default_color if not ST.dark_plots() or default_color != "white"
                else ST.paper())


LEGEND_POS = {
    "right": dict(orientation="v", x=1.02, y=1, xanchor="left", yanchor="top"),
    "bottom": dict(orientation="h", x=0, y=-0.18, xanchor="left", yanchor="top"),
    "top": dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom"),
}


def _layout(fig: go.Figure, title: str = "", height: int = 460, **kw) -> go.Figure:
    s = ST.get()
    dark = ST.dark_plots()
    grid = "#2c313a" if dark else "#e8eaed"
    axis = "#8a9099" if dark else "#444444"
    legend = dict(bgcolor="rgba(0,0,0,0)" if dark else "rgba(255,255,255,0.8)", font=dict(color=ST.ink()))
    if s.legend in LEGEND_POS:
        legend.update(LEGEND_POS[s.legend])
    show = kw.pop("showlegend", None)
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=s.font_size * s.title_scale, color=ST.ink()))
        if title else None,
        template="plotly_dark" if dark else "simple_white", font=_font(),
        height=int(height * s.height_scale), margin=dict(l=60, r=20, t=50 if title else 20, b=50),
        legend=legend, colorway=s.colors, paper_bgcolor=ST.paper(), plot_bgcolor=ST.paper(),
        showlegend=False if s.legend == "none" else show, **kw,
    )
    lw = max(0.5, float(s.line_scale))
    fig.update_xaxes(showgrid=bool(s.grid), gridcolor=grid, linecolor=axis, tickcolor=axis, zeroline=False,
                     linewidth=lw, tickwidth=lw)
    fig.update_yaxes(showgrid=bool(s.grid), gridcolor=grid, linecolor=axis, tickcolor=axis, zeroline=False,
                     linewidth=lw, tickwidth=lw)
    return fig


def group_colors(values: pd.Series | list) -> dict[str, str]:
    """Colour per group level, stable across all plots (see FigureStyle.color_for)."""
    levels = list(dict.fromkeys(pd.Series(values).astype(str)))
    s = ST.get()
    return te_class_colors(levels) or {lvl: s.color_for(lvl) for lvl in levels}


TE_CLASS_ORDER = ("LINE", "LTR", "SINE", "DNA", "Retroposon", "other")


def te_class_colors(levels: list[str]) -> dict[str, str]:
    """The same colour for a transposon class in every plot (empty when ``levels`` are not all TE classes)."""
    pal = ST.get().colors
    if not levels or not set(levels) <= set(TE_CLASS_ORDER):
        return {}
    return {v: pal[TE_CLASS_ORDER.index(v) % len(pal)] for v in levels}


CLUSTER_COLORS = ["#8dd3c7", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5", "#d9d9d9",
                  "#bc80bd", "#ccebc5", "#ffed6f"]


def cluster_colors(k: int) -> list[str]:
    """Colours for gene clusters: kept apart from the group palette so they are not confused with groups."""
    return [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(k)]


def _discrete_scale(colors: list[str]) -> list:
    """Plotly colourscale that maps integer codes 0..n-1 to the given colours."""
    n = len(colors)
    if n == 1:
        return [[0, colors[0]], [1, colors[0]]]
    out = []
    for i, c in enumerate(colors):
        out += [[i / n, c], [(i + 1) / n, c]]
    return out


# --------------------------------------------------------------------------- QC

@ST.styled("qc", after=_tag)
def library_sizes(stats: pd.DataFrame, groups: pd.Series | None = None) -> go.Figure:
    colors = None
    if groups is not None:
        cmap = group_colors(groups)
        colors = [cmap[str(groups.get(s, ""))] if s in groups.index else ns() for s in stats.index]
    fig = go.Figure(go.Bar(x=stats.index, y=stats["total_reads"] / 1e6, marker_color=colors or ST.get().colors[0],
                           hovertemplate="%{x}<br>%{y:.2f} M reads<extra></extra>"))
    fig.update_yaxes(title="Assigned reads (millions)")
    return _layout(fig, "Reads per sample", height=360)


@ST.styled("qc", after=_tag)
def pca(scores: pd.DataFrame, variance: pd.Series, samples: pd.DataFrame | None = None,
        color_by: str | None = None, shape_by: str | None = None, x: str = "PC1", y: str = "PC2",
        label: bool = False, title: str = "Sample similarity (PCA)") -> go.Figure:
    df = scores.copy()
    df["sample"] = df.index
    fig = go.Figure()
    colors = samples[color_by].astype(str) if (samples is not None and color_by) else pd.Series("all", index=df.index)
    shapes = samples[shape_by].astype(str) if (samples is not None and shape_by) else pd.Series("", index=df.index)
    cmap = group_colors(colors.reindex(df.index))
    smap = {v: SYMBOLS[i % len(SYMBOLS)] for i, v in enumerate(dict.fromkeys(shapes.reindex(df.index)))}
    for (c, sh), sub in df.groupby([colors.reindex(df.index).values, shapes.reindex(df.index).values], sort=False):
        name = c if not shape_by else f"{c} · {sh}"
        fig.add_trace(go.Scatter(
            x=sub[x], y=sub[y], mode="markers", name=name,
            marker=dict(size=_ps(12), color=cmap[c], symbol=smap[sh], line=_outline(1, "white"),
                        opacity=_op(1)),
            customdata=sub["sample"], hovertemplate="%{customdata}<extra>" + name + "</extra>",
        ))
    if label and len(df):  # sample names placed apart from each other (replicates sit close together)
        pos = scatter_labels(df[x], df[y], list(df["sample"].astype(str)), df[x], df[y], char_w=0.009,
                             headroom=0.12)
        fs = ST.get().font_size * 0.85
        for (sx, sy, nm), (tx, ty) in zip(zip(df[x], df[y], df["sample"].astype(str), strict=True), pos,
                                          strict=True):
            fig.add_annotation(x=sx, y=sy, ax=tx, ay=ty, axref="x", ayref="y", text=nm, showarrow=True,
                               arrowhead=0, arrowwidth=0.6, arrowcolor=ST.faint(), font=dict(size=fs),
                               bgcolor=ST.label_bg())
        xs = np.r_[df[x].to_numpy(float), pos[:, 0]]
        ys = np.r_[df[y].to_numpy(float), pos[:, 1]]
        px, py = (xs.max() - xs.min()) * 0.08 or 1, (ys.max() - ys.min()) * 0.08 or 1
        fig.update_xaxes(range=[xs.min() - px, xs.max() + px])
        fig.update_yaxes(range=[ys.min() - py, ys.max() + py])
    fig.update_xaxes(title=(f"{x} ({_pct(variance[x])})" if variance[x] == variance[x] else x), zeroline=False)
    fig.update_yaxes(title=(f"{y} ({_pct(variance[y])})" if variance[y] == variance[y] else y), zeroline=False)
    return _layout(fig, title, height=480)


def _pct(share: float) -> str:
    """A share of variance as a percentage that never reads 0% when it is not zero (0.4% -> '0.4%')."""
    v = float(share) * 100
    if v == 0:
        return "0%"
    if v < 1:
        return f"{v:.1f}%" if v >= 0.1 else "< 0.1%"
    return f"{v:.1f}%" if v < 10 else f"{v:.0f}%"


@ST.styled("qc", after=_tag)
def correlation_heatmap(corr: pd.DataFrame, samples: pd.DataFrame | None = None,
                        annotate: list[str] | None = None, label: str = "r") -> go.Figure:
    order = _cluster_order(corr.values)
    c = corr.iloc[order, order]
    return _matrix_heatmap(c, "Sample correlation", False, label, None, samples, annotate, 40, False, False)


def _cluster_order(x: np.ndarray) -> list[int]:
    if x.shape[0] < 3:
        return list(range(x.shape[0]))
    from scipy.cluster.hierarchy import leaves_list, linkage

    return list(leaves_list(linkage(x, method="average", metric="euclidean")))


# --------------------------------------------------------------------------- DE scatter plots

def _de_classes(table: pd.DataFrame, alpha: float, lfc: float, column: str = "log2FoldChange") -> pd.Series:
    sig = (table["padj"] < alpha) & (table[column].abs() >= lfc)
    cls = pd.Series("Not significant", index=table.index)
    cls[sig & (table[column] > 0)] = "Up"
    cls[sig & (table[column] < 0)] = "Down"
    return cls


def top_labels(table: pd.DataFrame, alpha: float, lfc: float, n: int = 10,
               extra: list[str] | None = None, column: str = "log2FoldChange") -> pd.DataFrame:
    """Genes to label: the ``n`` most significant plus any in ``extra`` (gene IDs or symbols)."""
    cls = _de_classes(table, alpha, lfc, column)
    sig = table[cls != "Not significant"].sort_values("pvalue")
    lab = sig.head(n)
    if extra:
        up_ = {g.upper() for g in extra}
        hits = table[table["gene_name"].str.upper().isin(up_) | table.index.str.upper().isin(up_)]
        lab = pd.concat([lab, hits])
    return lab[~lab.index.duplicated()]


def neg_log10_p(p: pd.Series) -> pd.Series:
    """-log10(p) with p = 0 (below float precision) drawn just above the smallest non-zero p."""
    pos = p[p > 0]
    floor = pos.min() / 10 if len(pos) else 1e-300
    return -np.log10(p.clip(lower=floor))


def scatter_labels(x: pd.Series, y: pd.Series, texts: list[str], all_x: pd.Series, all_y: pd.Series,
                   char_w: float = 0.011, headroom: float = 0.06) -> np.ndarray:
    """Label positions (data coordinates) that avoid each other and the points. ``headroom``: extra room above
    the highest point (as a share of the y range) where labels of crowded top points can go."""
    pad_x = (all_x.max() - all_x.min()) * 0.04 or 1
    pad_y = (all_y.max() - all_y.min()) * 0.06 or 1
    top = (all_y.max() - all_y.min()) * headroom or 1
    xlim = (float(all_x.min() - pad_x), float(all_x.max() + pad_x))
    ylim = (float(all_y.min() - pad_y), float(all_y.max() + max(pad_y, top)))
    ls = ST.get().label_size
    return repel(x.values, y.values, texts, xlim=xlim, ylim=ylim, obstacles=(all_x.values, all_y.values),
                 char_w=char_w * ls / 0.85, line_h=0.035 * ls / 0.85)


def highlight_colors(names: list[str]) -> dict[str, str]:
    """Colours for highlighted gene lists: the palette, skipping colours too close to up/down."""
    s = ST.get()
    pal = [c for c in s.colors if c.lower() not in (s.up.lower(), s.down.lower())] or s.colors
    pal = [s.highlight_color, *pal]
    return {n: pal[i % len(pal)] for i, n in enumerate(names)}


def fmt_q(q: float) -> str:
    """An FDR / p for people: 0 from permutations means 'smaller than we can measure'."""
    try:
        q = float(q)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(q):
        return "n/a"
    if q <= 0:
        return "< 0.0001"
    return f"{q:.2g}" if q < 0.01 else f"{q:.3f}".rstrip("0").rstrip(".")


def extreme_fc_note(lfc: pd.Series, what: str = "peaks", cut: float = 6.0) -> str:
    """A plain note when many fold changes are extreme (|log2FC| > ``cut``): regions with (almost) no reads in one
    group, whose fold change is set by the small count added before the log, so they line up in bands near ±10.
    Empty when there are few."""
    v = pd.to_numeric(pd.Series(lfc), errors="coerce").dropna()
    if not len(v):
        return ""
    n = int((v.abs() > cut).sum())
    if n < 20 or n < 0.05 * len(v):
        return ""
    return (f"{n:,} {what} ({n / len(v):.0%}) have |log2FC| > {cut:g}: they have (almost) no reads in one group "
            f"(found in one condition only), so their fold change is set by the small count added before the log "
            f"and they line up in bands near ±10. They are real differences; the exact fold change means little.")


def _si(v: float) -> str:
    """1, 20, 500, 1k, 20k, 1.5M: short labels for log axes."""
    for div, suf in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if v >= div:
            return f"{v / div:g}{suf}"
    return f"{v:g}"


def log_ticks(lo: float, hi: float) -> list[float]:
    """Round numbers for a log axis over data from ``lo`` to ``hi`` (both >= 1)."""
    span = np.log10(hi / lo)
    steps = (1,) if span > 2.5 else (1, 2, 5) if span > 0.8 else (1, 1.5, 2, 3, 5, 7)
    tv = [m * 10 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1) for m in steps]
    return [v for v in tv if lo / 1.6 <= v <= hi * 1.6]


def tidy_axes(fig: go.Figure) -> go.Figure:
    """Log axes with readable tick labels: plotly writes 20,000 as a small '2' between 10k and 100k. Counts (>= 1)
    get 1k / 2k / 5k style labels, smaller values powers of ten only."""
    try:
        lay = fig.layout
        names = [k for k in lay.to_plotly_json() if k.startswith(("xaxis", "yaxis"))]
    except AttributeError:
        return fig
    for name in names:
        ax = lay[name]
        if ax.type != "log" or ax.tickformat or ax.dtick:
            continue
        letter, suffix = name[0], name[5:]
        ref = letter + suffix
        vals = []
        for t in fig.data:
            if getattr(t, f"{letter}axis", None) in (ref, None if suffix else ref) or \
                    (not suffix and getattr(t, f"{letter}axis", None) in (None, letter)):
                v = getattr(t, letter, None)
                if v is not None:
                    try:
                        a = np.asarray(v, dtype=float)
                        vals.append(a[np.isfinite(a) & (a > 0)])
                    except (TypeError, ValueError):
                        pass
        allv = np.concatenate(vals) if vals else np.array([])
        if len(allv) and allv.min() >= 1:
            tv = log_ticks(float(allv.min()), float(allv.max()))
            ax.update(tickvals=tv, ticktext=[_si(v) for v in tv])
        else:
            ax.update(exponentformat="power", dtick=1)
    return fig


def titled(what: str, title: str = "") -> str:
    """A title that says what the plot is: 'Volcano: liver vs forebrain', not just 'liver vs forebrain'."""
    t = (title or "").strip()
    if not t:
        return what
    if t.lower().startswith(what.lower().split()[0]):
        return t
    return f"{what}: {t}"


MAX_DOTS = 30_000  # per class: more dots only cover each other and make the page slow


def thin(d: pd.DataFrame, n: int = MAX_DOTS) -> pd.DataFrame:
    """At most ``n`` rows to draw as dots: the most significant quarter and a random part of the rest (so that the
    shape of the cloud stays)."""
    if len(d) <= n:
        return d
    top = d["pvalue"].nsmallest(n // 4).index if "pvalue" in d else d.index[:0]
    rest = d.index.difference(top, sort=False)
    keep = np.r_[np.asarray(top), np.random.default_rng(0).choice(np.asarray(rest), n - len(top), replace=False)]
    return d[d.index.isin(keep)]


def thin_note(fig: go.Figure, drawn: int, total: int) -> None:
    if drawn < total:
        fig.add_annotation(xref="paper", yref="paper", x=1, y=1.0, xanchor="right", yanchor="bottom", yshift=2,
                           text=f"{drawn:,} of {total:,} drawn (all the top ones); counts, tables and lists use all",
                           showarrow=False, font=dict(size=10, color=ST.faint()))


def _de_scatter(d: pd.DataFrame, xcol: str, ycol: str, hover: str, title: str, xlab: str, ylab: str,
                n_labels: int, labels: list[str] | None, highlight: Mapping[str, list[str]] | None,
                alpha: float, lfc: float, label_highlight: bool, dim_others: bool, height: int,
                column: str) -> go.Figure:
    fig = go.Figure()
    hl_ids = set().union(*map(set, highlight.values())) if highlight else set()
    drawn = 0
    for cls, color in (("Not significant", ns()), ("Down", down()), ("Up", up())):
        full = d[d["cls"] == cls]
        sub = thin(full)
        drawn += len(sub)
        op = 0.6 if cls == "Not significant" else 0.85
        if dim_others and hl_ids:
            op = 0.25
        fig.add_trace(go.Scattergl(
            x=sub[xcol], y=sub[ycol], mode="markers", name=f"{cls} ({len(full)})",
            marker=dict(size=_ps(5 if cls == "Not significant" else 6), color=color, opacity=_op(op),
                        line=_outline()),
            text=sub["gene_name"],
            customdata=np.stack([sub["padj"].fillna(1), sub["baseMean"], sub.index.values], axis=-1),
            hovertemplate=hover,
        ))
    thin_note(fig, drawn, len(d))
    if highlight:
        cols = highlight_colors(list(highlight))
        for name, ids in highlight.items():
            sub = d.loc[[i for i in ids if i in d.index]]
            fig.add_trace(go.Scattergl(
                x=sub[xcol], y=sub[ycol], mode="markers", name=f"{name} ({len(sub)})",
                marker=dict(size=_ps(8), color=cols[name], line=dict(width=0.8, color=ST.ink()), opacity=_op(1)),
                text=sub["gene_name"],
                customdata=np.stack([sub["padj"].fillna(1), sub["baseMean"], sub.index.values], axis=-1),
                hovertemplate=hover,
            ))
    extra = list(labels or [])
    if highlight and label_highlight:
        extra += [i for ids in highlight.values() for i in ids][:200]
    lab = top_labels(d, alpha, lfc, n_labels, extra, column)
    if len(lab):
        top_heavy = ycol == "nlp"  # volcano: the labelled genes crowd at the top; give them room above
        pos = scatter_labels(d.loc[lab.index, xcol], d.loc[lab.index, ycol], list(lab["gene_name"]),
                             d[xcol], d[ycol], headroom=0.22 if top_heavy else 0.06)
        if top_heavy:
            lo, hi = float(d[ycol].min()), float(max(d[ycol].max(), max(p[1] for p in pos)))
            fig.update_yaxes(range=[lo - 0.03 * (hi - lo), hi + 0.06 * (hi - lo)])
        fs = ST.get().font_size * ST.get().label_size
        for (gid, r), (tx, ty) in zip(lab.iterrows(), pos, strict=True):
            fig.add_annotation(x=d.loc[gid, xcol], y=d.loc[gid, ycol], ax=tx, ay=ty, axref="x", ayref="y",
                               text=r["gene_name"], showarrow=True, arrowhead=0, arrowwidth=0.7,
                               arrowcolor=ST.faint(), font=dict(size=fs), bgcolor=ST.label_bg())
    fig.update_xaxes(title=xlab)
    fig.update_yaxes(title=ylab)
    return _layout(fig, title, height=height, dragmode="lasso")


@ST.styled("volcano", after=_tag)
def volcano(table: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0, title: str = "",
            n_labels: int = 10, labels: list[str] | None = None,
            highlight: Mapping[str, list[str]] | None = None, label_highlight: bool = True,
            dim_others: bool = False, column: str = "log2FoldChange") -> go.Figure:
    """Volcano plot. ``labels``: extra genes to label (IDs or symbols); ``highlight``: name -> gene IDs
    drawn in their own colour on top (e.g. a pasted list or a pathway)."""
    d = table.dropna(subset=["pvalue", column]).copy()
    d["nlp"] = neg_log10_p(d["pvalue"])
    d["cls"] = _de_classes(d, alpha, lfc, column)
    hover = ("<b>%{text}</b><br>log2FC %{x:.2f}<br>padj %{customdata[0]:.2e}"
             "<br>mean count %{customdata[1]:.0f}<extra></extra>")
    fig = _de_scatter(d, column, "nlp", hover, titled("Volcano", title), "log2 fold change", "-log10 p-value",
                      n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others, 540, column)
    n0 = int((d["pvalue"] <= 0).sum())
    if n0:  # p below float precision: all drawn on one line at the top; say so
        fig.add_annotation(xref="paper", yref="paper", x=0, y=1.0, xanchor="left", yanchor="bottom", yshift=2,
                           text=f"{n0:,} with p < 1e-300 drawn on the top line", showarrow=False,
                           font=dict(size=10, color=ST.faint()))
    if lfc > 0:
        for v in (lfc, -lfc):
            fig.add_vline(x=v, line=dict(color=ST.faint(), dash="dot", width=1), annotation_text=f"{v:+g}",
                          annotation_position="bottom", annotation_font=dict(size=10, color=ST.faint()))
    return fig


@ST.styled("ma", after=_tag)
def ma_plot(table: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0, title: str = "",
            n_labels: int = 0, labels: list[str] | None = None,
            highlight: Mapping[str, list[str]] | None = None, label_highlight: bool = True,
            dim_others: bool = False, column: str = "log2FoldChange") -> go.Figure:
    d = table.dropna(subset=["pvalue", column]).copy()
    d["cls"] = _de_classes(d, alpha, lfc, column)
    d["lbm"] = np.log10(d["baseMean"] + 1)
    hover = "<b>%{text}</b><br>log2FC %{y:.2f}<br>padj %{customdata[0]:.2e}<br>mean count %{customdata[1]:.0f}<extra></extra>"
    fig = _de_scatter(d, "lbm", column, hover, titled("MA plot", title), "log10 mean normalised count",
                      "log2 fold change", n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others,
                      480, column)
    fig.add_hline(y=0, line=dict(color=ST.faint(), width=1))
    if lfc > 0:
        for v in (lfc, -lfc):
            fig.add_hline(y=v, line=dict(color=ST.faint(), dash="dot", width=1), annotation_text=f"log2FC {v:+g}",
                          annotation_position="top left", annotation_font=dict(size=10, color=ST.faint()))
    return fig


@ST.styled("ma", after=_tag)
def untested_ma(table: pd.DataFrame, title: str = "", n_labels: int = 10) -> go.Figure:
    """Fold change against mean count for a comparison without replicates: one colour, nothing is called changed."""
    d = table.dropna(subset=["log2FoldChange"])
    x = np.log10(d["baseMean"] + 1)
    show = thin(d.assign(pvalue=1.0))
    fig = go.Figure(go.Scattergl(
        x=x[show.index], y=show["log2FoldChange"], mode="markers", text=show["gene_name"], showlegend=False,
        marker=dict(size=_ps(5), color=ns(), opacity=_op(0.6)), customdata=show[["baseMean"]],
        hovertemplate="<b>%{text}</b><br>log2FC %{y:.2f}<br>mean count %{customdata[0]:.0f}<br>not tested<extra></extra>"))
    thin_note(fig, len(show), len(d))
    lab = d.reindex(d["log2FoldChange"].abs().sort_values(ascending=False).index).head(n_labels)
    if len(lab):
        pos = scatter_labels(x[lab.index], lab["log2FoldChange"], list(lab["gene_name"]), x, d["log2FoldChange"])
        for (i, row), (tx, ty) in zip(lab.iterrows(), pos, strict=True):
            fig.add_annotation(x=x[i], y=row["log2FoldChange"], ax=tx, ay=ty, axref="x", ayref="y",
                               text=row["gene_name"], showarrow=True, arrowhead=0, arrowwidth=0.7,
                               arrowcolor=ST.faint(), bgcolor=ST.label_bg(),
                               font=dict(size=ST.get().font_size * ST.get().label_size))
    fig.add_hline(y=0, line=dict(color=ST.faint(), width=1))
    fig.update_xaxes(title="log10 mean normalised count")
    fig.update_yaxes(title="log2 fold change (not tested)")
    return _layout(fig, titled("Fold changes", title), height=480)


def selected_gene_ids(event) -> list[str]:
    """Gene IDs from a Streamlit plotly selection event (lasso, box or click) on volcano/MA/FC plots."""
    try:
        pts = event["selection"]["points"] if isinstance(event, Mapping) else event.selection.points
    except (AttributeError, KeyError, TypeError):
        return []
    out = []
    for p in pts or []:
        cd = p.get("customdata") if isinstance(p, Mapping) else None
        if cd is None:
            continue
        gid = cd[-1] if isinstance(cd, (list, tuple)) else cd
        out.append(str(gid))
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- heatmaps

def _annotation_codes(samples: pd.DataFrame | None, cols: list[str], annotate: list[str]):
    out = []
    if samples is None:
        return out
    for a in annotate:
        if a not in samples.columns:
            continue
        v = samples[a].astype(str).reindex(cols).fillna("")
        cmap = group_colors(v)
        levels = list(cmap)
        out.append((a, v, levels, [cmap[x] for x in levels]))
    return out


def heat_range(hm: HeatmapData, clip: float = 2.5, mpl: bool = False) -> tuple:
    """(zmin, zmax, zmid, colours) for a heatmap scale: a Plotly colourscale, or a matplotlib colormap name."""
    s = ST.get()
    div, seq = (s.div_cmap, s.seq_cmap) if mpl else (s.div_scale, s.seq_scale)
    if hm.scale == "zscore":
        return -clip, clip, 0.0, div
    if hm.scale == "centered":
        m = float(np.nanquantile(np.abs(hm.values.values), 0.98)) or 1.0
        return -m, m, 0.0, div
    return None, float(np.nanquantile(hm.values.values, 0.99)), None, seq


@ST.styled("heatmap", after=_tag)
def heatmap(hm: HeatmapData, samples: pd.DataFrame | None = None, annotate: list[str] | None = None,
            title: str = "", clip: float = 2.5, show_names: bool | None = None,
            mark: list[str] | None = None) -> go.Figure:
    """Gene x sample heatmap with annotation bars (one per sample-sheet column) and gene clusters."""
    annot = _annotation_codes(samples, list(hm.values.columns), annotate or [])
    has_cl = hm.clusters is not None
    n_ann = len(annot)
    rows = n_ann + 1
    n = len(hm.values)
    main_h = max(300, min(14 * n, 1400))
    ann_h = 18
    total = main_h + ann_h * n_ann
    fig = make_subplots(rows=rows, cols=2 if has_cl else 1, shared_xaxes=True, shared_yaxes=True,
                        column_widths=[0.025, 0.975] if has_cl else None,
                        row_heights=[ann_h / total] * n_ann + [main_h / total],
                        vertical_spacing=0.004, horizontal_spacing=0.004)
    mc = 2 if has_cl else 1
    x = list(hm.values.columns)
    for i, (name, v, levels, colors) in enumerate(annot):
        codes = [levels.index(val) for val in v]
        fig.add_trace(go.Heatmap(z=[codes], x=x, y=[name], colorscale=_discrete_scale(colors), showscale=False,
                                 zmin=-0.5, zmax=len(levels) - 0.5, customdata=[list(v)],
                                 hovertemplate=f"%{{x}}<br>{name}: %{{customdata}}<extra></extra>"),
                      row=i + 1, col=mc)
        for lvl, col in zip(levels, colors, strict=True):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=lvl, legendgroup=name,
                                     legendgrouptitle_text=name, marker=dict(color=col, size=10, symbol="square")))
    zmin, zmax, zmid, cmap = heat_range(hm, clip)
    cbt = {"zscore": "z-score", "log2": "log2 count", "normalized": "count", "centered": "log2 vs mean"}[hm.scale]
    fig.add_trace(go.Heatmap(z=hm.values.values, x=x, y=hm.row_labels, colorscale=cmap, zmin=zmin, zmax=zmax,
                             zmid=zmid, colorbar=dict(title=cbt),
                             customdata=np.array(hm.values.index)[:, None].repeat(len(x), axis=1),
                             hovertemplate="%{y} · %{x}<br>value %{z:.2f}<extra></extra>"),
                  row=rows, col=mc)
    if has_cl:
        cl = hm.clusters.values.astype(int)
        k = int(cl.max())
        ccols = cluster_colors(k)
        fig.add_trace(go.Heatmap(z=(cl - 1)[:, None], y=hm.row_labels, x=["cluster"],
                                 colorscale=_discrete_scale(ccols), zmin=-0.5, zmax=k - 0.5, showscale=False,
                                 hovertemplate="%{y}<br>cluster %{z}<extra></extra>"), row=rows, col=1)
        fig.update_xaxes(showticklabels=False, ticks="", row=rows, col=1)
        fig.update_yaxes(showticklabels=False, ticks="", row=rows, col=1)
        for i in range(n_ann):  # empty corner cells left of the annotation bars
            fig.update_xaxes(visible=False, row=i + 1, col=1)
            fig.update_yaxes(visible=False, row=i + 1, col=1)
    show = n <= 100 if show_names is None else show_names
    fig.update_yaxes(autorange="reversed", row=rows)
    fig.update_yaxes(showticklabels=show, side="right", dtick=1, ticks="",
                     tickfont=dict(size=max(7, min(ST.get().font_size * 0.8, 900 / max(n, 1)))), row=rows, col=mc)
    marked = set(mark or []) & set(hm.values.index)
    if marked:  # genes picked in the table: always named, in bold with an arrow
        pos = [i for i, g in enumerate(hm.values.index) if g in marked]
        labs = [hm.row_labels[i] for i in pos]
        if show:
            vals, text = list(hm.row_labels), [f"<b>► {t}</b>" if i in pos else t for i, t in enumerate(hm.row_labels)]
        else:
            vals, text = labs, [f"<b>► {t}</b>" for t in labs]
        fig.update_yaxes(showticklabels=True, tickmode="array", tickvals=vals, ticktext=text, row=rows, col=mc)
    for i in range(n_ann):
        fig.update_yaxes(showticklabels=True, side="left", ticks="", row=i + 1, col=mc, tickfont=dict(size=10))
        fig.update_xaxes(ticks="", row=i + 1, col=mc)
    fig = _layout(fig, title or "Heatmap", height=int(total + 200))
    names_on = n <= 100 if show_names is None else show_names
    size = max(7, min(ST.get().font_size * 0.8, 900 / max(n, 1)))
    return heat_side(fig, _names_px(hm.row_labels, size, names_on or bool(marked)))


@ST.styled("heatmap", after=_tag)
def expression_heatmap(values: pd.DataFrame, gene_names: pd.Series, samples: pd.DataFrame | None = None,
                       group_by: str | None = None, title: str = "") -> go.Figure:
    """Row z-scores of log-expression (kept for plugins; the app uses :func:`heatmap`)."""
    from labseq.analysis.heatmap import cluster

    z = zscore_rows(values)
    z = z.iloc[cluster(z).order]
    cols = list(z.columns)
    if samples is not None and group_by:
        cols = list(samples[group_by].astype(str).reindex(cols).sort_values(kind="stable").index)
    hm = HeatmapData(z[cols], [str(gene_names.get(i, i)) for i in z.index], None, None, None, "zscore")
    return heatmap(hm, samples, [group_by] if group_by else [], title or "Top genes")


# --------------------------------------------------------------------------- gene-level views

GENE_PLOT_KINDS = ["Box + points", "Violin + points", "Mean ± SE + points", "Bar (mean ± SE) + points"]


def _p_text(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 1e-300:
        return "padj < 1e-300 ***"
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    return f"padj {p:.1e} {stars}" if p < 0.05 else f"padj {p:.2f} ns"


@ST.styled("gene", after=_tag)
def gene_panel(normalized: pd.DataFrame, gene_ids: list[str], gene_names: Mapping[str, str] | pd.Series,
               samples: pd.DataFrame, group_by: str, kind: str = "Box + points", log: bool = True,
               padj: Mapping[str, float] | None = None, pair: tuple[str, str] | None = None,
               ncols: int = 4, order: list[str] | None = None, ylab: str = "Normalised count", zero: bool = False) -> go.Figure:
    """One small plot per gene, groups on the x axis. ``padj`` + ``pair`` add a bracket with the DE padj
    between the two compared groups."""
    ids = [g for g in gene_ids if g in normalized.index]
    n = max(len(ids), 1)
    nc = min(ncols, n)
    nr = int(np.ceil(n / nc))
    titles = [str(gene_names.get(g, g)) for g in ids]
    if padj and pair:
        titles = [f"{t}<br><sup>{_p_text(padj.get(g))}</sup>" if padj.get(g) is not None else t
                  for t, g in zip(titles, ids, strict=True)]
    fig = make_subplots(rows=nr, cols=nc, subplot_titles=titles, horizontal_spacing=0.06,
                        vertical_spacing=min(0.12, 0.5 / max(nr, 1)))
    g_all = samples[group_by].astype(str)
    levels = order or list(dict.fromkeys(g_all.reindex(normalized.columns).dropna()))
    cmap = group_colors(levels)
    for k, gid in enumerate(ids):
        r, c = k // nc + 1, k % nc + 1
        v = normalized.loc[gid]
        g = g_all.reindex(v.index)
        for lvl in levels:
            vals = v[g == lvl]
            if vals.empty:
                continue
            common = dict(name=lvl, legendgroup=lvl, showlegend=k == 0, marker_color=cmap[lvl])
            if kind.startswith("Box"):
                fig.add_trace(go.Box(y=vals, x=[lvl] * len(vals), boxpoints="all", jitter=0.4, pointpos=0,
                                     line=dict(width=1.2), fillcolor="rgba(0,0,0,0)", text=vals.index,
                                     hovertemplate="%{text}<br>%{y:.1f}<extra></extra>", **common), row=r, col=c)
            elif kind.startswith("Violin"):
                fig.add_trace(go.Violin(y=vals, x=[lvl] * len(vals), points="all", pointpos=0, jitter=0.3,
                                        box_visible=True, line=dict(width=1), text=vals.index,
                                        hovertemplate="%{text}<br>%{y:.1f}<extra></extra>", **common), row=r, col=c)
            else:
                m = float(vals.mean())
                se = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                if kind.startswith("Bar"):
                    fig.add_trace(go.Bar(x=[lvl], y=[m], error_y=dict(type="data", array=[se], width=6),
                                         marker_opacity=0.55, hoverinfo="skip", **common), row=r, col=c)
                else:
                    fig.add_trace(go.Scatter(x=[lvl], y=[m], mode="markers",
                                             marker=dict(symbol="line-ew", size=26, line=dict(width=2.5, color=cmap[lvl])),
                                             error_y=dict(type="data", array=[se], width=8, color=cmap[lvl]),
                                             hoverinfo="skip", name=lvl, legendgroup=lvl, showlegend=False),
                                  row=r, col=c)
                fig.add_trace(go.Scatter(x=[lvl] * len(vals), y=vals, mode="markers",
                                         marker=dict(color=cmap[lvl], size=_ps(7), line=_outline(0.5, "white"),
                                                     opacity=_op(1)),
                                         text=vals.index, hovertemplate="%{text}<br>%{y:.1f}<extra></extra>",
                                         showlegend=False, legendgroup=lvl), row=r, col=c)
        fig.update_yaxes(type="log" if log else "linear", row=r, col=c)
        if zero and not log:  # one dot per group: without a 0 every difference looks the same size
            fig.update_yaxes(range=[-0.03 * float(v.max() or 1), 1.1 * float(v.max() or 1)], row=r, col=c)
    fig.update_yaxes(title=ylab, col=1)
    if kind.startswith("Bar"):
        fig.update_layout(barmode="overlay")
    fig = _layout(fig, "", height=max(340, 310 * nr), showlegend=len(ids) > 1)
    fig.update_layout(margin=dict(t=70))
    return fig


@ST.styled("gene", after=_tag)
def gene_expression(normalized: pd.DataFrame, gene_id: str, gene_name: str, samples: pd.DataFrame,
                    group_by: str, kind: str = "Box + points", log: bool = True, padj: float | None = None,
                    pair: tuple[str, str] | None = None, order: list[str] | None = None) -> go.Figure:
    fig = gene_panel(normalized, [gene_id], {gene_id: gene_name}, samples, group_by, kind, log,
                     {gene_id: padj} if padj is not None else None, pair, 1, order)
    fig.update_layout(height=400, showlegend=False)
    return fig


# --------------------------------------------------------------------------- comparisons

def upset_order(inter: pd.DataFrame, min_size: int = 1, top: int = 40, sort: str = "size") -> pd.DataFrame:
    """Filter and order UpSet bars: drop bars below ``min_size``, keep the ``top`` largest, then sort by size
    (largest first) or by degree (single sets first, then pairs, ...; by size within a degree)."""
    if inter.empty:
        return inter
    d = inter[inter["size"] >= int(min_size)].sort_values(["size", "degree"], ascending=[False, True]).head(int(top))
    if sort == "degree":
        d = d.sort_values(["degree", "size"], ascending=[True, False])
    d = d.reset_index(drop=True)
    d.attrs["total"] = int(inter["size"].sum())
    return d


def _upset_colors(names: list[str], set_colors: Mapping[str, str] | None) -> list[str]:
    s = ST.get()
    return [(set_colors or {}).get(n) or s.colors[i % len(s.colors)] for i, n in enumerate(names)]


def upset_note(inter: pd.DataFrame, names: list[str], unit: str, br: str = "<br>") -> str:
    """What the bars add up to; ``inter.attrs['total']`` (set by :func:`upset_order`) counts the hidden bars too."""
    shown = int(inter["size"].sum())
    total = max(int(inter.attrs.get("total", shown)), shown)
    n = f"{shown:,} of {total:,}{br}{unit} shown" if total > shown else f"{shown:,} {unit}"
    return f"{len(names)} sets · {len(inter)} bars{br}{n}{br}bar = in exactly{br}these sets only"


@ST.styled("compare", after=_tag)
def upset(inter: pd.DataFrame, set_sizes: Mapping[str, int], title: str = "", unit: str = "genes",
          set_colors: Mapping[str, str] | None = None) -> go.Figure:
    """UpSet plot: bars = items (``unit``) in exactly that combination of sets; dots show the combination.
    The left panel is sized to the set names; bar labels share one font size; ``set_colors`` colours the
    set-size bars and the dots of each set (e.g. by assay, up / down shades)."""
    names = list(set_sizes)
    s = ST.get()
    if inter.empty:
        return placeholder(ValueError(f"No {unit} shared by these sets with the current settings."))
    nb = len(inter)
    cols = _upset_colors(names, set_colors)
    off = "#3a3f47" if ST.dark_plots() else "#dddddd"
    name_px = int(max(len(n) for n in names) * s.font_size * 0.6) + 16
    side_px = 150
    width_guess = 900
    left = min(0.45, (name_px + side_px) / width_guess)
    fig = make_subplots(rows=2, cols=2, shared_xaxes="columns", shared_yaxes="rows",
                        row_heights=[0.62, 0.38], column_widths=[side_px / width_guess, 1 - left],
                        vertical_spacing=0.02, horizontal_spacing=name_px / width_guess)
    xs = list(range(nb))
    fs = max(8, int(s.font_size * 0.8))
    fig.add_trace(go.Bar(x=xs, y=inter["size"], marker_color=ST.ink(), text=[f"{v:,}" for v in inter["size"]],
                         textposition="outside", textfont=dict(size=fs), cliponaxis=False, constraintext="none",
                         customdata=inter["label"],
                         hovertemplate=f"%{{customdata}}<br>%{{y}} {unit}<br>click to list them<extra></extra>",
                         showlegend=False), row=1, col=2)
    for j, n in enumerate(names):
        on = inter[n].values.astype(bool)
        fig.add_trace(go.Scatter(x=xs, y=[j] * nb, mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=_ps(11), color=np.where(on, cols[j], off),
                                             line=dict(width=0))), row=2, col=2)
    for i, r in inter.iterrows():
        ys = [j for j, n in enumerate(names) if r[n]]
        if len(ys) > 1:
            fig.add_trace(go.Scatter(x=[i, i], y=[min(ys), max(ys)], mode="lines", line=dict(color=ST.ink(), width=2),
                                     showlegend=False, hoverinfo="skip"), row=2, col=2)
    fig.add_trace(go.Bar(y=list(range(len(names))), x=[set_sizes[n] for n in names], orientation="h",
                         marker_color=cols, text=[f"{set_sizes[n]:,}" for n in names], textposition="outside",
                         textfont=dict(size=fs), cliponaxis=False, constraintext="none",
                         customdata=names, hovertemplate=f"%{{customdata}}: %{{x}} {unit}<extra></extra>",
                         showlegend=False), row=2, col=1)
    smax = max(set_sizes.values()) if set_sizes else 1
    fig.update_xaxes(range=[smax * 1.6, 0], title="Set size", nticks=3, tickangle=0, row=2, col=1)
    fig.update_yaxes(tickvals=list(range(len(names))), ticktext=names, range=[-0.6, len(names) - 0.4],
                     tickfont=dict(size=fs + 1), row=2, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, ticks="", row=2, col=2)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, ticks="", range=[-0.6, nb - 0.4], row=2,
                     col=2)
    fig.update_xaxes(showticklabels=False, ticks="", row=1, col=2)
    fig.update_yaxes(title=f"{unit.capitalize()} in intersection", showticklabels=True, row=1, col=2)
    fig.update_yaxes(range=[0, float(inter["size"].max()) * 1.15], row=1)  # room for the bar labels
    fig.update_xaxes(visible=False, row=1, col=1)
    fig.update_yaxes(visible=False, row=1, col=1)
    # paper coordinates: an axis without data has no domain to anchor to, and the note would land on the bars
    fig.add_annotation(xref="paper", yref="paper", x=0, y=1, xanchor="left", yanchor="top", align="left",
                       showarrow=False, font=dict(size=fs - 1, color=ST.faint()), text=upset_note(inter, names, unit))
    fig = _layout(fig, title or "Overlap between sets (UpSet)", height=max(460, 330 + 26 * len(names)))
    fig.update_layout(bargap=0.25)
    return fig


VENN_POS = {
    2: [(-0.55, 0), (0.55, 0)],
    3: [(-0.55, 0.35), (0.55, 0.35), (0, -0.55)],
}


def _venn_label_pos(combo_idx: tuple[int, ...], n: int) -> tuple[float, float]:
    centers = VENN_POS[n]
    if len(combo_idx) == n:
        return (0.0, 0.0) if n == 2 else (0.0, 0.05)
    if len(combo_idx) == 1:
        cx, cy = centers[combo_idx[0]]
        return (cx * 1.6, cy * 1.6 + (0.25 if n == 3 and combo_idx[0] < 2 else 0)) if n == 3 else (cx * 1.55, cy)
    pts = np.array([centers[i] for i in combo_idx])
    m = pts.mean(axis=0)
    return float(m[0] * 1.25), float(m[1] * 1.25)


@ST.styled("compare", after=_tag)
def venn(counts: Mapping[tuple[str, ...], int], names: list[str], title: str = "") -> go.Figure:
    n = len(names)
    s = ST.get()
    fig = go.Figure()
    for i, nm in enumerate(names):
        cx, cy = VENN_POS[n][i]
        col = s.colors[i % len(s.colors)]
        fig.add_shape(type="circle", x0=cx - 1, x1=cx + 1, y0=cy - 1, y1=cy + 1, line=dict(color=col, width=2),
                      fillcolor=col, opacity=0.25)
        fig.add_annotation(x=cx * 1.9, y=cy + (1.15 if cy >= 0 else -1.15), showarrow=False,
                           text=f"<b>{'<br>'.join(venn_name(nm))}</b>",
                           font=dict(color=col))
    for combo, c in counts.items():
        idx = tuple(names.index(x) for x in combo)
        x, y = _venn_label_pos(idx, n)
        fig.add_annotation(x=x, y=y, text=f"{c:,}", showarrow=False, font=dict(size=s.font_size * 1.1))
    fig.update_xaxes(visible=False, range=[-2.4, 2.4])
    fig.update_yaxes(visible=False, range=[-2.0, 2.2], scaleanchor="x")
    return _layout(fig, title or "Shared genes (Venn)", height=480)


def venn_name(name: str) -> list[str]:
    """A set's name on short lines, so that the names of two circles don't run into each other."""
    import textwrap

    return textwrap.wrap(str(name), 16, break_long_words=False) or [str(name)]


FC_CATS = ("Neither", "First only", "Second only", "Both")


@ST.styled("compare", after=_tag)
def fc_scatter(m: pd.DataFrame, name_a: str, name_b: str, n_labels: int = 10, labels: list[str] | None = None,
               title: str = "", xlab: str = "", ylab: str = "", diagonal: bool | None = None) -> go.Figure:
    """log2FC in comparison A vs comparison B, coloured by where the gene is significant. ``diagonal``: the
    x = y line (default: only when both axes are log2 fold changes, i.e. no own axis titles)."""
    if diagonal is None:
        diagonal = not (xlab or ylab)
    s = ST.get()
    colors = {"Neither": ns(), "First only": s.colors[0], "Second only": s.colors[1 % len(s.colors)],
              "Both": s.colors[3 % len(s.colors)]}
    names = {"Neither": "Neither", "First only": f"Only {name_a}", "Second only": f"Only {name_b}", "Both": "Both"}
    fig = go.Figure()
    for cat in FC_CATS:
        sub = m[m["category"] == cat]
        fig.add_trace(go.Scattergl(x=sub["lfc_a"], y=sub["lfc_b"], mode="markers", name=f"{names[cat]} ({len(sub)})",
                                   marker=dict(size=_ps(4 if cat == "Neither" else 6), color=colors[cat],
                                               opacity=_op(0.5 if cat == "Neither" else 0.85), line=_outline()),
                                   text=sub["gene_name"], customdata=sub.index.values,
                                   hovertemplate="<b>%{text}</b><br>A %{x:.2f}<br>B %{y:.2f}<extra></extra>"))
    if diagonal and len(m):  # x = y, only over the range both axes share (it must not stretch either axis)
        lim = float(min(np.nanmax(np.abs(m["lfc_a"])), np.nanmax(np.abs(m["lfc_b"]))))
        fig.add_shape(type="line", x0=-lim, y0=-lim, x1=lim, y1=lim, line=dict(color=ST.faint(), dash="dot",
                                                                                 width=1))
    fig.add_hline(y=0, line=dict(color=ST.faint(), width=1))
    fig.add_vline(x=0, line=dict(color=ST.faint(), width=1))
    sig = m[m["category"] != "Neither"]
    lab = sig.reindex((sig["lfc_a"].abs() + sig["lfc_b"].abs()).sort_values(ascending=False).index).head(n_labels)
    if labels:
        u = {x.upper() for x in labels}
        lab = pd.concat([lab, m[m["gene_name"].str.upper().isin(u) | m.index.str.upper().isin(u)]])
        lab = lab[~lab.index.duplicated()]
    if len(lab):
        pos = scatter_labels(lab["lfc_a"], lab["lfc_b"], list(lab["gene_name"]), m["lfc_a"], m["lfc_b"])
        for (_gid, r), (tx, ty) in zip(lab.iterrows(), pos, strict=True):
            fig.add_annotation(x=r["lfc_a"], y=r["lfc_b"], ax=tx, ay=ty, axref="x", ayref="y", text=r["gene_name"],
                               showarrow=True, arrowhead=0, arrowwidth=0.7, arrowcolor=ST.faint(),
                               font=dict(size=s.font_size * s.label_size), bgcolor=ST.label_bg())
    sig_ = m[m["category"] != "Neither"]
    for sx, sy, xa, ya in ((1, 1, "right", "top"), (-1, 1, "left", "top"), (-1, -1, "left", "bottom"),
                           (1, -1, "right", "bottom")):
        n_q = int(((np.sign(sig_["lfc_a"]) == sx) & (np.sign(sig_["lfc_b"]) == sy)).sum())
        fig.add_annotation(xref="paper", yref="paper", x=0.99 if sx > 0 else 0.01, y=0.99 if sy > 0 else 0.01,
                           text=f"{n_q:,}", showarrow=False, xanchor=xa, yanchor=ya,
                           hovertext="significant in this quadrant", font=dict(size=s.font_size * 1.05,
                                                                              color=ST.faint()))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="text", name="corner numbers: significant per quadrant",
                             hoverinfo="skip"))
    fig.update_xaxes(title=xlab or f"log2FC {name_a}")
    fig.update_yaxes(title=ylab or f"log2FC {name_b}")
    return _layout(fig, title or "Fold change vs fold change", height=540, dragmode="lasso")


# --------------------------------------------------------------------------- enrichment

def _short(term: str, n: int = 60) -> str:
    return term if len(term) <= n else term[: n - 1] + "…"


def _by_term(terms, n: int) -> dict[str, str]:
    """Shortened label per distinct term (tables that list a term once per gene list)."""
    uniq = list(dict.fromkeys(str(t) for t in terms))
    return dict(zip(uniq, unique_labels(uniq, n), strict=True))


ORA_X = {"gene_ratio": "Gene ratio", "neg_log10_padj": "-log10 adjusted p", "odds_ratio": "Odds ratio",
         "combined_score": "Combined score", "n_overlap": "Genes in term"}


def _ora_prepare(table: pd.DataFrame) -> pd.DataFrame:
    d = table.copy()
    d["neg_log10_padj"] = -np.log10(d["padj"].clip(lower=1e-300))
    return d


def ora_labels(d: pd.DataFrame, label_len: int = 60) -> list[str]:
    """Term names; terms with adjusted p of 0.05 or more are marked "(n.s.)", as the top list is filled with them."""
    return [t if p < 0.05 else f"{t} (n.s.)" for t, p in
            zip(unique_labels(d["term"], label_len), d["padj"], strict=True)]


def ora_title(d: pd.DataFrame, title: str = "") -> str:
    """"Enriched terms" only when every term shown is significant."""
    sig = d["padj"] < 0.05
    what = "Enriched terms" if sig.all() else "Top terms" if sig.any() else "Top terms (none significant)"
    return titled(what, title)


def dot_sizes(n: pd.Series | np.ndarray | list, scale: float = 1.0) -> np.ndarray:
    """Marker diameters (px) for overlap counts: area follows the count relative to the largest one, from 5 to
    20 px (times ``scale``), so thousands of regions (GREAT) give the same plot as a few dozen genes."""
    v = np.sqrt(np.clip(np.asarray(n, dtype=float), 1, None))
    rel = v / v.max() if len(v) and v.max() > 0 else v
    return (5 + 15 * rel) * scale * ST.get().point_size


@ST.styled("ora", after=_tag)
def ora_dotplot(table: pd.DataFrame, top: int = 15, title: str = "", x: str = "gene_ratio",
                label_len: int = 60, dot_scale: float = 1.0) -> go.Figure:
    d = _ora_prepare(table).head(top).sort_values(x, kind="stable")  # the top terms, ordered along the x axis
    fig = go.Figure(go.Scatter(
        x=d[x], y=ora_labels(d, label_len), mode="markers", showlegend=False,
        marker=dict(size=dot_sizes(d["n_overlap"], dot_scale), sizemode="diameter",
                    color=d["neg_log10_padj"], colorscale=ST.get().seq_scale, cmin=0,
                    cmax=max(2.0, float(d["neg_log10_padj"].max()) if len(d) else 2.0),
                    colorbar=dict(title="-log10 padj"), line=dict(width=0.5, color=ST.ink())),
        customdata=np.stack([d["overlap"], d["padj"], d["genes"]], axis=-1),
        hovertemplate="%{y}<br>overlap %{customdata[0]}<br>padj %{customdata[1]:.2e}<extra></extra>",
    ))
    fig.update_xaxes(title=ORA_X.get(x, x))
    fig = _layout(fig, ora_title(d, title), height=max(360, 26 * len(d) + 120))
    size_legend(fig, d["n_overlap"], lambda v: dot_sizes(v, dot_scale), "Genes in term")
    return heat_side(fig)


@ST.styled("ora", after=_tag)
def ora_barplot(table: pd.DataFrame, top: int = 15, title: str = "", x: str = "neg_log10_padj",
                label_len: int = 60) -> go.Figure:
    d = _ora_prepare(table).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d[x], y=ora_labels(d, label_len), orientation="h",
        marker=dict(color=d["neg_log10_padj"], colorscale=ST.get().seq_scale, colorbar=dict(title="-log10 padj"),
                    cmin=0, cmax=max(2.0, float(d["neg_log10_padj"].max()) if len(d) else 2.0)),
        text=d["n_overlap"], textposition="inside",
        customdata=np.stack([d["overlap"], d["padj"]], axis=-1),
        hovertemplate="%{y}<br>overlap %{customdata[0]}<br>padj %{customdata[1]:.2e}<extra></extra>",
    ))
    fig.update_xaxes(title=ORA_X.get(x, x))
    return _layout(fig, ora_title(d, title), height=max(360, 26 * len(d) + 120))


@ST.styled("ora", after=_tag)
def ora_compare(tables: Mapping[str, pd.DataFrame], top: int = 8, title: str = "", label_len: int = 55) -> go.Figure:
    """Dot plot of several gene lists side by side (e.g. up vs down, or heatmap clusters)."""
    terms: list[str] = []
    for t in tables.values():
        if not t.empty:
            terms += [x for x in t.sort_values("padj").head(top)["term"] if x not in terms]
    rows = []
    for name, t in tables.items():
        if t.empty:
            continue
        sub = t.set_index("term").reindex(terms).dropna(subset=["padj"])
        for term, r in sub.iterrows():
            rows.append(dict(list=name, term=term, gene_ratio=r["gene_ratio"], padj=r["padj"], n=r["n_overlap"]))
    d = pd.DataFrame(rows, columns=["list", "term", "gene_ratio", "padj", "n"])
    lab = _by_term(terms, label_len)
    fig = go.Figure(go.Scatter(
        x=d["list"], y=[lab[str(t)] for t in d["term"]], mode="markers", showlegend=False,
        marker=dict(size=np.clip(d["gene_ratio"].astype(float), 0.005, None) ** 0.5 * 60 * ST.get().point_size,
                    color=-np.log10(d["padj"].astype(float).clip(lower=1e-300)), colorscale=ST.get().seq_scale,
                    colorbar=dict(title="-log10 padj"), line=dict(width=0.5, color=ST.ink())),
        customdata=np.stack([d["padj"], d["n"]], axis=-1) if len(d) else None,
        hovertemplate="%{y}<br>%{x}<br>padj %{customdata[0]:.2e} · %{customdata[1]} genes<extra></extra>",
    ))
    fig.update_yaxes(categoryorder="array", categoryarray=[lab[str(t)] for t in terms][::-1])
    fig.update_xaxes(title="")
    fig = _layout(fig, title or "Enrichment by gene list", height=max(380, 24 * len(terms) + 140))
    size_legend(fig, d["gene_ratio"].astype(float),
                lambda v: np.clip(np.asarray(v, dtype=float), 0.005, None) ** 0.5 * 60 * ST.get().point_size,
                "Gene ratio")
    return heat_side(fig)


@ST.styled("ora", after=_tag)
def term_network(table: pd.DataFrame, sim: pd.DataFrame, pos: np.ndarray, threshold: float = 0.2,
                 color: str = "padj", title: str = "", label_len: int = 40) -> go.Figure:
    """Enrichment map: terms as nodes (size = genes, colour = significance or NES), edges = shared genes."""
    from labseq.analysis.terms import edges

    t = table.set_index("term").reindex(sim.index)
    fig = go.Figure()
    ex, ey = [], []
    for i, j, _w in edges(sim, threshold):
        ex += [pos[i, 0], pos[j, 0], None]
        ey += [pos[i, 1], pos[j, 1], None]
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#4a505a" if ST.dark_plots() else "#c9ccd1", width=1), hoverinfo="skip",
                             showlegend=False))
    size_col = "n_overlap" if "n_overlap" in t.columns else "size"
    sizes = np.clip(pd.to_numeric(t[size_col], errors="coerce").fillna(5).values, 3, None) ** 0.5 * 4 * ST.get().point_size
    if color == "NES":
        cvals = t["NES"].values
        cs, cmid, ctitle = ST.get().div_scale, 0, "NES"
    else:
        pcol = "padj" if "padj" in t.columns else "fdr"
        cvals = -np.log10(t[pcol].astype(float).clip(lower=1e-300)).values
        cs, cmid, ctitle = ST.get().seq_scale, None, f"-log10 {pcol}"
    fig.add_trace(go.Scatter(
        x=pos[:, 0], y=pos[:, 1], mode="markers+text", text=unique_labels(sim.index, label_len),
        textposition="top center", textfont=dict(size=ST.get().font_size * 0.7),
        marker=dict(size=sizes, color=cvals, colorscale=cs, cmid=cmid, colorbar=dict(title=ctitle),
                    line=dict(width=0.6, color=ST.ink())),
        customdata=list(sim.index), hovertemplate="%{customdata}<extra></extra>", showlegend=False))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, titled("Enrichment map", title), height=620)


@ST.styled("ora", after=_tag)
def gene_concept_heatmap(m: pd.DataFrame, title: str = "", label_len: int = 50) -> go.Figure:
    """Terms x genes; cell colour = log2FC of the gene where it belongs to the term."""
    lim = float(np.nanmax(np.abs(m.values))) if np.isfinite(m.values).any() else 1
    fig = go.Figure(go.Heatmap(z=m.values, x=list(m.columns), y=unique_labels(m.index, label_len),
                               colorscale=ST.get().div_scale, zmid=0, zmin=-lim, zmax=lim,
                               colorbar=dict(title="log2FC"), hoverongaps=False,
                               hovertemplate="%{x}<br>%{y}<br>log2FC %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    # every gene keeps its label: vertical, and smaller when there are many columns (no collisions)
    fsz = max(6.0, min(ST.get().font_size * 0.75, 760 / max(len(m.columns), 1) * 0.8))
    fig.update_xaxes(tickangle=-90, tickfont=dict(size=fsz), tickmode="array", tickvals=list(m.columns),
                     ticktext=list(m.columns))
    fig.update_layout(plot_bgcolor="#1b1f27" if ST.dark_plots() else "#f4f5f7")
    fig = _layout(fig, titled("Genes in top terms", title), height=max(360, 24 * len(m) + 200))
    return heat_side(fig)


@ST.styled("gsea", after=_tag)
def gsea_bar(table: pd.DataFrame, top: int = 10, title: str = "", label_len: int = 60, fdr: float = 0.05) -> go.Figure:
    d = table.dropna(subset=["NES"])
    up_ = d[d["NES"] > 0].sort_values("fdr").head(top)
    dn = d[d["NES"] < 0].sort_values("fdr").head(top)
    d = pd.concat([up_, dn]).sort_values("NES")
    fig = go.Figure(go.Bar(
        x=d["NES"], y=unique_labels(d["term"], label_len), orientation="h",
        marker_color=[up() if v > 0 else down() for v in d["NES"]],
        marker_opacity=[1.0 if f < fdr else 0.4 for f in d["fdr"]],
        customdata=d["fdr"], hovertemplate="%{y}<br>NES %{x:.2f}<br>FDR %{customdata:.3f}<extra></extra>",
    ))
    fig.update_xaxes(title=f"Normalised enrichment score (faded: FDR ≥ {fdr:g})")
    return _layout(fig, titled("GSEA", title), height=max(360, 24 * len(d) + 120))


def _le_count(t: pd.DataFrame) -> pd.Series:
    if "leading_edge" not in t.columns:
        return pd.Series(5, index=t.index)
    return t["leading_edge"].astype(str).map(lambda s: len([x for x in s.split(";") if x]))


@ST.styled("gsea", after=_tag)
def gsea_dotplot(table: pd.DataFrame, top: int = 10, title: str = "", label_len: int = 60) -> go.Figure:
    """Top terms per direction: x = NES, colour = FDR, size = leading-edge genes."""
    d = table.dropna(subset=["NES"])
    d = pd.concat([d[d["NES"] > 0].sort_values("fdr").head(top), d[d["NES"] < 0].sort_values("fdr").head(top)])
    d = d.sort_values("NES")
    le = _le_count(d)
    fig = go.Figure(go.Scatter(
        x=d["NES"], y=unique_labels(d["term"], label_len), mode="markers",
        marker=dict(size=np.clip(le, 1, None) ** 0.5 * 4 * ST.get().point_size,
                    color=-np.log10(d["fdr"].clip(lower=1e-4)), colorscale=ST.get().seq_scale, cmin=0, cmax=4,
                    colorbar=dict(title="-log10 FDR"), line=dict(width=0.5, color=ST.ink())),
        customdata=np.stack([d["fdr"], le], axis=-1),
        hovertemplate="%{y}<br>NES %{x:.2f}<br>FDR %{customdata[0]:.3f}<br>%{customdata[1]} leading-edge genes"
                      "<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=ST.faint(), width=1))
    fig.update_xaxes(title="NES (normalised enrichment score)")
    fig = _layout(fig, titled("GSEA", title), height=max(360, 24 * len(d) + 120))
    size_legend(fig, le, lambda v: np.clip(np.asarray(v, dtype=float), 1, None) ** 0.5 * 4 * ST.get().point_size,
                "Leading-edge genes")
    return heat_side(fig)


@ST.styled("gsea", after=_tag)
def gsea_curve(res: list[float], hits: list[int], n_genes: int, term: str, nes: float, fdr: float,
               ranking: pd.Series | None = None) -> go.Figure:
    """Classic enrichment plot: running score, gene hits and (if given) the ranked metric."""
    return gsea_curves({term: {"res": res, "hits": hits}}, n_genes, {term: (nes, fdr)}, ranking)


@ST.styled("gsea", after=_tag)
def gsea_curves(curves: Mapping[str, Mapping], n_genes: int, stats: Mapping[str, tuple[float, float]],
                ranking: pd.Series | None = None, title: str = "") -> go.Figure:
    """One or several enrichment curves overlaid (like gseaplot2), with hit ticks and ranked metric."""
    rows = 3 if ranking is not None else 2
    hts = [0.6, 0.06 * len(curves) + 0.08, 0.26] if rows == 3 else [0.8, 0.2]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, row_heights=hts, vertical_spacing=0.02)
    pal = ST.get().colors if len(curves) > 1 else ["#3a9a6a"]
    for k, (term, cv) in enumerate(curves.items()):
        col = pal[k % len(pal)]
        nes, fdr = stats.get(term, (np.nan, np.nan))
        name = f"{_short(term, 50)} (NES {nes:.2f}, FDR {fmt_q(fdr)})"
        fig.add_trace(go.Scatter(x=np.arange(len(cv["res"])), y=cv["res"], mode="lines", line=dict(color=col, width=2),
                                 name=name, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=cv["hits"], y=[k] * len(cv["hits"]), mode="markers", showlegend=False,
                                 hoverinfo="skip", marker=dict(symbol="line-ns", size=12,
                                                               line=dict(width=1, color=col))), row=2, col=1)
    fig.add_hline(y=0, line=dict(color=ST.faint(), width=1), row=1, col=1)
    fig.update_yaxes(title="Enrichment score", row=1, col=1)
    fig.update_yaxes(visible=False, row=2, col=1)
    if ranking is not None:
        r = ranking.values
        fig.add_trace(go.Scatter(x=np.arange(len(r)), y=r, mode="lines", fill="tozeroy", line=dict(color="#999", width=0.5),
                                 fillcolor="rgba(150,150,150,0.5)", showlegend=False, hoverinfo="skip"), row=3, col=1)
        fig.update_yaxes(title="Rank metric", row=3, col=1)
    fig.update_xaxes(title=f"Rank in gene list (n = {n_genes})", row=rows, col=1)
    if len(curves) == 1:
        term = next(iter(curves))
        nes, fdr = stats.get(term, (np.nan, np.nan))
        ttl = title or f"{_short(term, 80)}<br><sup>NES {nes:.2f} · FDR {fmt_q(fdr)}</sup>"
        fig = _layout(fig, ttl, height=460, showlegend=False)
    else:
        fig = _layout(fig, title or "Enrichment plots", height=480 + 20 * len(curves))
        fig.update_layout(legend=dict(orientation="h", y=-0.2, x=0))
    return fig


@ST.styled("gsea", after=_tag)
def gsea_ridge(table: pd.DataFrame, ranking: pd.Series, top: int = 10, title: str = "", label_len: int = 50,
               core_only: bool = True, sets: Mapping[str, list[str]] | None = None,
               xlabel: str = "Rank metric of leading-edge genes") -> go.Figure:
    """Distribution of the ranking metric of each term's (leading-edge) genes, as horizontal violins."""
    from labseq.analysis.terms import term_genes

    d = table.dropna(subset=["NES"]).sort_values("fdr").head(top).sort_values("NES")
    rk = pd.Series(ranking.values, index=ranking.index.astype(str).str.upper())
    genes = term_genes(d) if core_only else {t: set(map(str, (sets or {}).get(t, []))) for t in d["term"]}
    fig = go.Figure()
    lab = _by_term(d["term"], label_len)
    for _, r in d.iterrows():
        gs = genes.get(r["term"]) or set()
        vals = rk.reindex([g.upper() for g in gs]).dropna()
        col = up() if r["NES"] > 0 else down()
        fig.add_trace(go.Violin(x=vals, y=[lab[str(r["term"])]] * len(vals), orientation="h", side="positive",
                                line_color=col, fillcolor=col, opacity=0.6, points=False, width=1.6,
                                name=lab[str(r["term"])], showlegend=False,
                                hovertemplate=f"{r['term']}<br>NES {r['NES']:.2f}<extra></extra>"))
    for nm, c in (("enriched among up genes (NES > 0)", up()), ("enriched among down genes (NES < 0)", down())):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm,
                                 marker=dict(color=c, size=10, symbol="square")))
    fig.add_vline(x=0, line=dict(color=ST.faint(), width=1))
    fig.update_xaxes(title=xlabel)
    fig = _layout(fig, title or "Leading-edge gene distributions", height=max(380, 34 * len(d) + 170))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", xref="container", x=0.99, xanchor="right",
                                                   yref="container", y=0.99, yanchor="top"))
    return fig


# --------------------------------------------------------------------------- generic pieces

def _bottom_px(fig: go.Figure, font: float) -> int:
    """Height in pixels of the names under a heatmap (slanted or upright), estimated from their length."""
    need = 0.0
    for name in [k for k in fig.layout.to_plotly_json() if k.startswith("xaxis")]:
        ax = fig.layout[name]
        if ax.visible is False or ax.showticklabels is False:
            continue
        labels = ax.ticktext
        if labels is None:
            labels = [v for t in fig.data if isinstance(t, go.Heatmap) and t.x is not None and
                      (t.xaxis or "x") == name.replace("axis", "") for v in t.x if isinstance(v, str)]
        size = float(ax.tickfont.size or font)
        turn = abs(np.sin(np.radians(float(ax.tickangle)))) if ax.tickangle is not None else 1.0
        longest = max((len(str(v)) for v in labels), default=0)
        need = max(need, longest * size * 0.56 * turn + size * 1.2 + 8 + (size * 1.6 if ax.title.text else 0))
    return int(need)


def heat_side(fig: go.Figure, names_px: int = 0, legend_px: int = 0) -> go.Figure:
    """One place for the colour bar and the group legend of every heatmap: both in a column on the right, the
    colour bar on top and the legend (titled, e.g. Group / Direction) below it, so neither touches the title, the
    row names or each other. ``names_px``: room taken by row names drawn on the right of the plot."""
    bars = [t.colorbar for t in fig.data if isinstance(t, go.Heatmap) and t.showscale is not False]
    bars += [t.marker.colorbar for t in fig.data if isinstance(t, (go.Scatter, go.Scattergl, go.Bar))
             and t.marker is not None and t.marker.colorscale is not None and t.marker.showscale is not False
             and t.marker.color is not None and not isinstance(t.marker.color, str)]
    leg = [t for t in fig.data if isinstance(t, (go.Scatter, go.Scattergl)) and t.showlegend is not False and t.name]
    groups = {t.legendgroup or t.name for t in leg}
    legend_h = 22 * len(leg) + 24 * len({t.legendgrouptitle.text for t in leg if t.legendgrouptitle.text}) + 10
    font = fig.layout.legend.font.size or fig.layout.font.size or 12
    titles = [t.legendgrouptitle.text for t in leg if t.legendgrouptitle.text]
    leg_w = int(max([len(str(t.name)) * font * 0.52 + 42 for t in leg] +
                    [len(re.sub("<[^>]+>", "", str(x))) * (font + 1) * 0.56 + 12 for x in titles], default=0))
    cb_lines = [x for cb in bars for x in str(cb.title.text or "").split("<br>")]
    cb_w = max([46] + [int(len(x) * font * 0.6) + 14 for x in cb_lines]) if bars else 0
    side = max(legend_px or 0, leg_w, cb_w)
    gap = 12  # between the plot (or its row names) and the column with colour bar and legend
    m = fig.layout.margin
    t_, b_ = max(int(m.t or 0), 70), max(int(m.b or 0), 50)
    h = int(fig.layout.height or 450)
    under = _bottom_px(fig, font)  # room for the names under the plot: the plot area keeps its height
    h, b_ = h + max(0, under - b_), max(b_, under)
    cb_px = 150 if leg else 220
    need = (cb_px + 20 if bars else 0) + (legend_h if leg else 0)
    if h - t_ - b_ < need:  # short heatmap (few rows): make it tall enough for the colour bar and legend
        h = need + t_ + b_
    ph = h - t_ - b_
    # The bar's left side lines up with the legend below. Beside row names both are placed from the right edge (plotly
    # counts xpad on both sides of the bar, which fits next to the names); without names both hang on the plot, and
    # plotly adds their width to the margin
    if names_px:
        where = dict(xref="container", x=0.995, xanchor="right", xpad=max(4, side - cb_w))
        room = names_px + gap + side + 4
    else:
        where = dict(xref="paper", x=1.0, xanchor="left", xpad=gap)
        room = 10 if bars or leg else gap
    for cb in bars:
        cb.update(**where, yref="paper", y=1.0, yanchor="top", ypad=0, lenmode="pixels", len=min(cb_px, ph), thickness=14, outlinewidth=0)
    below = min(cb_px, ph) + 30 if bars else 0
    if names_px:  # in pixels from the top of the figure
        at = dict(xref="container", x=0.995, xanchor="right", yref="container", y=1.0 - (t_ + below) / h)
    else:
        at = dict(xref="paper", x=1.0, xanchor="left", yref="paper", y=1.0 - below / ph)
    fig.update_layout(legend=dict(orientation="v", **at,
                                  yanchor="top", groupclick="toggleitem", tracegroupgap=8, title=None,
                                  bgcolor="rgba(0,0,0,0)"),
                      showlegend=bool(leg) if groups else fig.layout.showlegend, height=h,
                      margin=dict(r=int(room), t=t_, b=b_))
    fig.update_yaxes(automargin=True)
    fig.update_xaxes(automargin=True)
    return fig


def size_legend(fig: go.Figure, counts, size_of: Callable, title: str = "Genes") -> go.Figure:
    """A legend for dot size: three example dots (smallest, middle, largest count) under ``title``."""
    v = pd.to_numeric(pd.Series(list(counts)), errors="coerce").dropna()
    if v.empty:
        return fig
    lo, hi = float(v.min()), float(v.max())
    refs = sorted({_nice(x) for x in (lo, (lo * hi) ** 0.5 if lo > 0 else (lo + hi) / 2, hi)})
    allv = np.r_[v.to_numpy(), refs]
    sz = np.asarray(size_of(allv))[len(v):]
    for r, d in zip(refs, sz, strict=True):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{r:,.0f}" if r >= 1 else f"{r:.2g}",
                                 legendgroup="size", legendgrouptitle_text=title, hoverinfo="skip",
                                 marker=dict(size=float(d), color="rgba(150,150,150,0.55)",
                                             line=dict(width=0.6, color=ST.ink()))))
    for t in fig.data:  # no 'trace 0' entries once the legend is on
        if not t.name and t.showlegend is None:
            t.showlegend = False
    fig.update_layout(showlegend=True, legend=dict(itemsizing="trace"))
    return fig


def _nice(x: float) -> float:
    """Round to 1, 2 or 5 times a power of ten (legend values)."""
    if x <= 0 or not np.isfinite(x):
        return float(x)
    e = 10 ** np.floor(np.log10(x))
    return float(min((1, 2, 5, 10), key=lambda m: abs(m * e - x)) * e)


def _names_px(labels, size: float, show: bool = True) -> int:
    """Width that row names drawn beside a heatmap take (about 0.6 em per character)."""
    if not show or not len(labels):
        return 0
    return int(max(len(str(x)) for x in labels) * size * 0.6) + 12


def heat_order(m: pd.DataFrame, text: pd.DataFrame | None, cluster_rows: bool, cluster_cols: bool):
    """Values and cell texts in the drawn order. Row names may repeat (two genes with one symbol)."""
    m = m.astype(float)
    if text is not None:
        text = (text if text.index.equals(m.index) and text.columns.equals(m.columns)
                else text.reindex(index=m.index, columns=m.columns))
    if cluster_rows and len(m) >= 3:
        o = _cluster_order(np.nan_to_num(m.values))
        m, text = m.iloc[o], None if text is None else text.iloc[o]
    if cluster_cols and m.shape[1] >= 3:
        o = _cluster_order(np.nan_to_num(m.values.T))
        m, text = m.iloc[:, o], None if text is None else text.iloc[:, o]
    return m, text


def _matrix_heatmap(m: pd.DataFrame, title: str, center: bool, cbar: str, text: pd.DataFrame | None,
                    samples: pd.DataFrame | None, annotate: list[str] | None, label_len: int,
                    cluster_rows: bool, cluster_cols: bool, zmax: float | None = None) -> go.Figure:
    m, text = heat_order(m, text, cluster_rows, cluster_cols)
    s = ST.get()
    lim = zmax or (float(np.nanquantile(np.abs(m.values), 0.98)) if np.isfinite(m.values).any() else 1.0) or 1.0
    annot = _annotation_codes(samples, list(m.columns), annotate or [])
    rows = len(annot) + 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.004,
                        row_heights=[0.04] * len(annot) + [1 - 0.04 * len(annot)])
    for i, (name, v, levels, colors) in enumerate(annot):
        codes = [levels.index(val) for val in v]
        fig.add_trace(go.Heatmap(z=[codes], x=list(m.columns), y=[name], colorscale=_discrete_scale(colors),
                                 showscale=False, zmin=-0.5, zmax=len(levels) - 0.5, customdata=[list(v)],
                                 hovertemplate=f"%{{x}}<br>{name}: %{{customdata}}<extra></extra>"), row=i + 1, col=1)
        for lvl, col in zip(levels, colors, strict=True):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=lvl, legendgroup=name,
                                     legendgrouptitle_text=name, marker=dict(color=col, size=10, symbol="square")))
    fig.add_trace(go.Heatmap(
        z=m.values, x=unique_labels(m.columns, 30) if not annot else list(m.columns),
        y=unique_labels(m.index, label_len),
        colorscale=s.div_scale if center else s.seq_scale, zmid=0 if center else None,
        zmin=-lim if center else None, zmax=lim if center else None, colorbar=dict(title=cbar),
        text=text.values if text is not None else None, texttemplate="%{text}" if text is not None else None,
        hovertemplate="%{y}<br>%{x}<br>%{z:.2f}<extra></extra>"), row=rows, col=1)
    fig.update_yaxes(autorange="reversed", row=rows, col=1)
    fig.update_xaxes(tickangle=-45, row=rows, col=1)
    fig = _layout(fig, title, height=max(320, 22 * len(m) + 160 + 18 * len(annot)))
    for i in range(len(annot)):  # annotation bar names: small, one per row, never on top of each other
        fig.update_yaxes(tickfont=dict(size=10), ticks="", row=i + 1, col=1)
    return heat_side(fig)


@ST.styled("activity", after=_tag)
def matrix_heatmap(m: pd.DataFrame, title: str = "", center: bool = True, cbar: str = "score",
                   text: pd.DataFrame | None = None, samples: pd.DataFrame | None = None,
                   annotate: list[str] | None = None, label_len: int = 50, cluster_rows: bool = True,
                   cluster_cols: bool = False) -> go.Figure:
    """Rows x columns of scores (TF activity per sample, gene-set scores, module-trait correlations…)."""
    return _matrix_heatmap(m, title, center, cbar, text, samples, annotate, label_len, cluster_rows, cluster_cols,
                           1.0 if cbar == "r" else None)


# the same heatmap drawn with the settings of co-expression module plots
module_heatmap = ST.styled("modules", after=_tag)(matrix_heatmap.__wrapped__)


@ST.styled("compare", after=_tag)
def lfc_heatmap(m: pd.DataFrame, title: str = "", cluster_cols: bool = False) -> go.Figure:
    """log2 fold changes of genes (rows, labelled by symbol) across comparisons (columns)."""
    return _matrix_heatmap(m, title or "Fold changes across comparisons", True, "log2FC", None, None, None, 40,
                           True, cluster_cols)


def _bars_by_sample(values: pd.Series, groups: pd.Series | None, ylab: str, title: str, height: int = 340):
    colors = None
    if groups is not None:
        cmap = group_colors(groups)
        colors = [cmap[str(groups.get(s_, ""))] if s_ in groups.index else ns() for s_ in values.index]
    fig = go.Figure(go.Bar(x=list(values.index), y=values.values, marker_color=colors or ST.get().colors[0],
                           hovertemplate="%{x}<br>%{y:.3g}<extra></extra>"))
    fig.update_yaxes(title=ylab)
    return _layout(fig, title, height=height)


# --------------------------------------------------------------------------- more QC

@ST.styled("qc", after=_tag)
def qc_metric(stats: pd.DataFrame, column: str, groups: pd.Series | None = None, label: str = "") -> go.Figure:
    v = stats[column] / (1e6 if column == "total_reads" else 1)
    return _bars_by_sample(v, groups, label or column, label or column)


@ST.styled("qc", after=_tag)
def scree(variance: pd.Series, title: str = "") -> go.Figure:
    v = variance * 100
    fig = go.Figure(go.Bar(x=list(v.index), y=v.values, marker_color=ST.get().colors[0], name="% variance",
                           hovertemplate="%{x}<br>%{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(v.index), y=np.cumsum(v.values), mode="lines+markers", name="cumulative",
                             line=dict(color=ST.faint())))
    fig.update_yaxes(title="% of variance", range=[0, 105])
    return _layout(fig, title or "Variance explained (scree plot)", height=340)


@ST.styled("qc", after=_tag)
def loadings_bar(top: pd.DataFrame, pc: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=top["loading"], y=top["gene_name"], orientation="h",
                           marker_color=[up() if v > 0 else down() for v in top["loading"]],
                           hovertemplate="%{y}<br>loading %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title=f"Loading on {pc}")
    fig.update_yaxes(categoryorder="array", categoryarray=list(top["gene_name"]))
    return _layout(fig, f"Genes driving {pc}", height=max(360, 16 * len(top) + 120))


@ST.styled("qc", after=_tag)
def count_distributions(raw: pd.DataFrame, norm: pd.DataFrame, groups: pd.Series | None = None) -> go.Figure:
    """Box plots of log2(count + 1) per sample, before and after normalisation."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Raw counts", "Normalised counts"], shared_yaxes=True,
                        horizontal_spacing=0.03)
    cmap = group_colors(groups) if groups is not None else {}
    for c, mat in ((1, raw), (2, norm)):
        lg = np.log2(mat + 1)
        for s_ in lg.columns:
            col = cmap.get(str(groups.get(s_, "")), ST.get().colors[0]) if groups is not None else ST.get().colors[0]
            q = np.nanpercentile(lg[s_], [5, 25, 50, 75, 95])
            fig.add_trace(go.Box(x=[s_], q1=[q[1]], median=[q[2]], q3=[q[3]], lowerfence=[q[0]], upperfence=[q[4]],
                                 marker_color=col, line=dict(width=1), showlegend=False, name=s_,
                                 hoverinfo="skip"), row=1, col=c)
    fig.update_yaxes(title="log2(count + 1), genes 5–95%", col=1)
    fig.update_xaxes(tickangle=-90)
    return _layout(fig, "Count distributions", height=420)


@ST.styled("qc", after=_tag)
def mean_sd_plot(points: pd.DataFrame, trend: pd.DataFrame, label: str = "") -> go.Figure:
    pts = points.sample(min(len(points), 8000), random_state=0)
    fig = go.Figure(go.Scattergl(x=pts["rank"], y=pts["sd"], mode="markers", name="genes",
                                 marker=dict(size=_ps(3), color=ns(), opacity=_op(0.4)), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=trend["rank"], y=trend["sd"], mode="lines", name="running median",
                             line=dict(color=up(), width=2.5)))
    fig.update_xaxes(title="Rank of mean expression")
    fig.update_yaxes(title=f"Standard deviation{' (' + label + ')' if label else ''}")
    return _layout(fig, "Mean–variance (flat = variance stabilised)", height=380)


@ST.styled("qc", after=_tag)
def sex_plot(table: pd.DataFrame) -> go.Figure:
    cols = {"female": ST.get().colors[1 % len(ST.get().colors)], "male": ST.get().colors[0], "unclear": ns(),
            "unknown": ns()}
    fig = go.Figure()
    for pred, sub in table.groupby("predicted"):
        bad = sub.get("mismatch", pd.Series(False, index=sub.index)).fillna(False).astype(bool)
        fig.add_trace(go.Scatter(x=sub["xist"], y=sub["y_genes"], mode="markers+text", name=str(pred),
                                 text=[f"{s_} ⚠" if b else s_ for s_, b in zip(sub.index, bad, strict=True)],
                                 textposition="top center", textfont=dict(size=ST.get().font_size * 0.7),
                                 marker=dict(size=_ps(11), color=cols.get(pred, ns()),
                                             line=dict(width=[2.5 if b else 0.5 for b in bad], color=up()))))
    fig.update_xaxes(title="Xist / Tsix (log2 normalised)")
    fig.update_yaxes(title="Y-chromosome genes (log2 normalised)")
    return _layout(fig, "Male or Female check", height=420)


# --------------------------------------------------------------------------- DE diagnostics

@ST.styled("volcano", after=_tag)
def pvalue_hist(table: pd.DataFrame, title: str = "") -> go.Figure:
    p = table["pvalue"].dropna()
    fig = go.Figure(go.Histogram(x=p, xbins=dict(start=0, end=1, size=0.025), marker_color=ST.get().colors[0],
                                 hovertemplate="p %{x}<br>%{y} genes<extra></extra>"))
    fig.update_xaxes(title="p-value", range=[0, 1])
    fig.update_yaxes(title="Genes")
    return _layout(fig, title or "p-value histogram", height=340)


@ST.styled("ma", after=_tag)
def dispersion_plot(disp: pd.DataFrame, title: str = "") -> go.Figure:
    d = disp.dropna(subset=["baseMean"])
    d = d[d["baseMean"] > 0].sample(min(len(d), 10000), random_state=0)
    fig = go.Figure()
    for col, name, color in (("genewise", "gene-wise", ns()), ("final", "final (shrunk)", down())):
        if col in d and d[col].notna().any():
            fig.add_trace(go.Scattergl(x=d["baseMean"], y=d[col], mode="markers", name=name,
                                       marker=dict(size=dot_size(len(d)), color=color, opacity=_op(0.5))))
    if "fitted" in d and d["fitted"].notna().any():  # the trend as a line, not as more dots
        f = d.sort_values("baseMean")
        fig.add_trace(go.Scatter(x=f["baseMean"], y=f["fitted"], mode="lines", name="fitted trend",
                                 line=dict(color=up(), width=2.5)))
    fig.update_xaxes(type="log", title="Mean of normalised counts")
    fig.update_yaxes(type="log", title="Dispersion")
    return _layout(fig, title or "Dispersion estimates", height=400)


@ST.styled("volcano", after=_tag)
def de_summary(summ: pd.DataFrame, title: str = "", untested: list[str] | None = None) -> go.Figure:
    """Up and down genes per comparison (summ: index = comparison, columns up, down). ``untested``: rows that say so instead of showing 0."""
    grey = list(untested or [])
    fig = go.Figure()
    fig.add_trace(go.Bar(y=list(summ.index), x=summ["up"], name="Up", orientation="h", marker_color=up(),
                         text=summ["up"], textposition="outside"))
    # a hair below 0 keeps the "0" of an empty bar on its own side
    fig.add_trace(go.Bar(y=list(summ.index), x=-summ["down"].clip(lower=1e-9), name="Down", orientation="h", marker_color=down(),
                         text=summ["down"], textposition="outside", customdata=summ["down"],
                         hovertemplate="%{y}<br>%{customdata} down<extra></extra>"))
    if grey:
        fig.add_trace(go.Scatter(y=grey, x=[0] * len(grey), mode="text", text=["not tested"] * len(grey), textposition="middle center", showlegend=False, hoverinfo="skip",
                                 textfont=dict(color="#808080", size=ST.get().font_size * 0.85)))
        fig.update_yaxes(categoryorder="array", categoryarray=[*grey, *summ.index])
    fig.update_layout(barmode="relative")
    fig.update_xaxes(title="Genes (down ← → up)")
    return _layout(fig, title or "Significant genes per comparison", height=max(300, 40 * (len(summ) + len(grey)) + 140))


# --------------------------------------------------------------------------- comparisons, more

@ST.styled("compare", after=_tag)
def rrho_map(mat: np.ndarray, edges: np.ndarray, name_a: str, name_b: str, title: str = "") -> go.Figure:
    fig = go.Figure(go.Heatmap(z=mat, x=list(edges), y=list(edges), colorscale=ST.get().seq_scale,
                               colorbar=dict(title="-log10 p"),
                               hovertemplate="first %{x} genes · second %{y} genes<br>-log10 p %{z:.1f}<extra></extra>"))
    n = int(edges[-1] + edges[0]) if len(edges) else 0
    fig.update_xaxes(title=f"{name_a}: up  →  down (rank)")
    fig.update_yaxes(title=f"{name_b}: up  →  down (rank)")
    for x, y, t in ((0.02, 0.02, "up / up"), (0.98, 0.98, "down / down"), (0.98, 0.02, "down / up"),
                    (0.02, 0.98, "up / down")):
        fig.add_annotation(xref="paper", yref="paper", x=x, y=y, text=t, showarrow=False,
                           xanchor="left" if x < 0.5 else "right", yanchor="bottom" if y < 0.5 else "top",
                           font=dict(color="white"))
    _ = n
    return _layout(fig, title or "Rank-rank overlap (RRHO)", height=480)


@ST.styled("compare", after=_tag)
def trend_lines(mat: pd.DataFrame, clusters: pd.Series, title: str = "", scaled: bool = True,
                ylab: str = "") -> go.Figure:
    """One panel per gene cluster: each gene's profile (thin) and the cluster mean (thick)."""
    m = mat.fillna(0)
    if scaled:
        sd = m.std(axis=1).replace(0, 1)
        m = m.sub(m.mean(axis=1), axis=0).div(sd, axis=0)
    ks = sorted(clusters.dropna().unique())
    nc = min(3, len(ks)) or 1
    nr = int(np.ceil(len(ks) / nc)) or 1
    fig = make_subplots(rows=nr, cols=nc, subplot_titles=[f"Cluster {k} ({int((clusters == k).sum())} genes)"
                                                          for k in ks], shared_yaxes=True)
    x = unique_labels(m.columns, 25)
    cols = cluster_colors(len(ks))
    for i, k in enumerate(ks):
        r, c = i // nc + 1, i % nc + 1
        sub = m.loc[clusters[clusters == k].index.intersection(m.index)]
        for g in sub.index[:300]:
            fig.add_trace(go.Scatter(x=x, y=sub.loc[g].values, mode="lines", line=dict(color=cols[i], width=0.6),
                                     opacity=0.35, showlegend=False, hoverinfo="skip"), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=sub.mean().values, mode="lines+markers", line=dict(color=ST.ink(), width=3),
                                 showlegend=False, name=f"cluster {k}"), row=r, col=c)
    fig.update_yaxes(title=ylab or ("z-score" if scaled else "log2FC"), col=1)
    return _layout(fig, title or "Gene trends", height=300 * nr + 80)


@ST.styled("gsea", after=_tag)
def gsea_compare(tables: Mapping[str, pd.DataFrame], top: int = 8, title: str = "", label_len: int = 55
                 ) -> go.Figure:
    """GSEA results of several comparisons side by side: colour = NES, size = -log10 FDR."""
    terms: list[str] = []
    for t in tables.values():
        if not t.empty:
            terms += [x for x in t.sort_values("fdr").head(top)["term"] if x not in terms]
    rows = []
    for name, t in tables.items():
        sub = t.set_index("term").reindex(terms).dropna(subset=["NES"])
        for term, r in sub.iterrows():
            rows.append(dict(list=name, term=term, NES=r["NES"], fdr=r["fdr"]))
    d = pd.DataFrame(rows, columns=["list", "term", "NES", "fdr"])
    lim = float(np.nanmax(np.abs(d["NES"]))) if len(d) else 2
    lab = _by_term(terms, label_len)
    fig = go.Figure(go.Scatter(
        x=d["list"], y=[lab[str(t)] for t in d["term"]], mode="markers",
        marker=dict(size=np.clip(-np.log10(d["fdr"].astype(float).clip(lower=1e-4)), 0.3, None) * 7 * ST.get().point_size,
                    color=d["NES"], colorscale=ST.get().div_scale, cmid=0, cmin=-lim, cmax=lim,
                    colorbar=dict(title="NES"), line=dict(width=0.5, color=ST.ink())),
        customdata=np.stack([d["NES"], d["fdr"]], axis=-1) if len(d) else None,
        hovertemplate="%{y}<br>%{x}<br>NES %{customdata[0]:.2f} · FDR %{customdata[1]:.3f}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=[lab[str(t)] for t in terms][::-1])
    return _layout(fig, title or "GSEA across comparisons", height=max(380, 24 * len(terms) + 140))


# --------------------------------------------------------------------------- activity, networks, modules

@ST.styled("activity", after=_tag)
def activity_bar(table: pd.DataFrame, top: int = 15, title: str = "", value: str = "score") -> go.Figure:
    """Top sources by significance, split into positive (active) and negative scores."""
    d = table.dropna(subset=[value])
    d = pd.concat([d[d[value] > 0].sort_values("pvalue").head(top), d[d[value] < 0].sort_values("pvalue").head(top)])
    d = d.sort_values(value)
    fig = go.Figure(go.Bar(x=d[value], y=d["source"], orientation="h",
                           marker_color=[up() if v > 0 else down() for v in d[value]],
                           marker_opacity=[1.0 if p < 0.05 else 0.45 for p in d["padj"]],
                           customdata=np.stack([d["padj"], d["n_targets"]], axis=-1),
                           hovertemplate="%{y}<br>score %{x:.2f}<br>padj %{customdata[0]:.2e}"
                                         "<br>%{customdata[1]} targets<extra></extra>"))
    fig.update_xaxes(title="Activity score (t-value; faded: padj ≥ 0.05)")
    fig.update_yaxes(categoryorder="array", categoryarray=list(d["source"]))
    return _layout(fig, titled("Strongest activities", title), height=max(340, 20 * len(d) + 120))


@ST.styled("activity", after=_tag)
def target_scatter(tt: pd.DataFrame, source: str) -> go.Figure:
    d = tt.dropna(subset=["log2FoldChange"])
    fig = go.Figure(go.Scatter(x=d["weight"], y=d["log2FoldChange"], mode="markers+text", text=d["gene_name"],
                               textposition="top center", textfont=dict(size=ST.get().font_size * 0.65),
                               marker=dict(size=_ps(8), color=np.where(d["agrees"], up(), ns()),
                                           opacity=_op(0.85)),
                               hovertemplate="%{text}<br>weight %{x:.2f}<br>log2FC %{y:.2f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=ST.faint(), width=1))
    fig.add_vline(x=0, line=dict(color=ST.faint(), width=1))
    fig.update_xaxes(title=f"Weight in {source}'s network (+ activates, − represses)")
    fig.update_yaxes(title="log2 fold change")
    return _layout(fig, f"Targets of {source}", height=440)


def _act_top(table: pd.DataFrame, top: int) -> pd.DataFrame:
    d = table.dropna(subset=["score"])
    return pd.concat([d[d["score"] > 0].sort_values("pvalue").head(top),
                      d[d["score"] < 0].sort_values("pvalue").head(top)]).sort_values("score")


@ST.styled("activity", after=_tag)
def activity_volcano(table: pd.DataFrame, labels: int = 12, title: str = "") -> go.Figure:
    """Every TF / pathway: activity score against significance; the strongest are named."""
    d = table.dropna(subset=["score"]).copy()
    d["nl"] = -np.log10(d["padj"].clip(lower=1e-300))
    col = np.where(d["padj"] >= 0.05, ns(), np.where(d["score"] > 0, up(), down()))
    lab = set(_act_top(d, labels // 2 or 1)["source"])
    fig = go.Figure(go.Scatter(
        x=d["score"], y=d["nl"], mode="markers+text", text=[x if x in lab else "" for x in d["source"]],
        textposition="top center", textfont=dict(size=ST.get().font_size * 0.7),
        marker=dict(size=_ps(4 + 6 * np.sqrt(d["n_targets"] / max(1, d["n_targets"].max()))), color=col,
                    opacity=_op(0.85), line=dict(width=0.4, color=ST.ink())),
        customdata=np.stack([d["source"], d["padj"], d["n_targets"]], axis=-1),
        hovertemplate="%{customdata[0]}<br>score %{x:.2f}<br>padj %{customdata[1]:.2e}<br>%{customdata[2]} targets"
                      "<extra></extra>"))
    fig.data[0].showlegend = False
    for nm, c in (("more active", up()), ("less active", down()), ("not significant", ns())):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm, marker=dict(color=c, size=9)))
    fig.add_hline(y=-np.log10(0.05), line=dict(color=ST.faint(), dash="dot", width=1),
                  annotation_text="adjusted p = 0.05", annotation_position="top left",
                  annotation_font=dict(size=10, color=ST.faint()))
    fig.add_vline(x=0, line=dict(color=ST.faint(), width=1))
    fig.update_xaxes(title="Activity score (t-value; dot size = targets)")
    fig.update_yaxes(title="−log10 adjusted p", rangemode="tozero")
    fig.update_yaxes(range=[0, max(float(d["nl"].max()) * 1.2, -np.log10(0.05) * 1.3)])
    return _layout(fig, titled("Activity volcano", title), height=480, showlegend=True)


@ST.styled("activity", after=_tag)
def activity_dots(table: pd.DataFrame, top: int = 15, title: str = "") -> go.Figure:
    """Lollipop of the top sources: position = score, dot size = number of targets, colour = significance."""
    d = _act_top(table, top)
    nl = -np.log10(d["padj"].clip(lower=1e-300))
    fig = go.Figure()
    for _, r in d.iterrows():
        fig.add_shape(type="line", x0=0, x1=r["score"], y0=r["source"], y1=r["source"],
                      line=dict(color=ST.faint(), width=1.2))
    fig.add_trace(go.Scatter(
        x=d["score"], y=d["source"], mode="markers",
        marker=dict(size=_ps(6 + 14 * np.sqrt(d["n_targets"] / max(1, d["n_targets"].max()))), color=nl,
                    colorscale=ST.get().seq_scale, colorbar=dict(title="−log10 padj"), line=dict(width=0.5,
                                                                                               color=ST.ink())),
        customdata=np.stack([d["padj"], d["n_targets"]], axis=-1),
        hovertemplate="%{y}<br>score %{x:.2f}<br>padj %{customdata[0]:.2e}<br>%{customdata[1]} targets"
                      "<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=ST.faint(), width=1))
    fig.update_xaxes(title="Activity score (t-value); dot size = targets in the data")
    fig.update_yaxes(categoryorder="array", categoryarray=list(d["source"]))
    return _layout(fig, titled("Strongest activities (dots)", title), height=max(340, 20 * len(d) + 120), showlegend=False)


@ST.styled("activity", after=_tag)
def activity_groups(smp: pd.DataFrame, sources: list[str], groups: pd.Series, title: str = "") -> go.Figure:
    """Per-sample activity of a few TFs / pathways, one panel each, samples grouped as in the design."""
    sources = [x for x in sources if x in smp.index][:8]
    n = max(1, len(sources))
    cols = min(4, n)
    fig = make_subplots(rows=-(-n // cols), cols=cols, subplot_titles=sources, horizontal_spacing=0.06,
                        vertical_spacing=0.14)
    g = groups.reindex(smp.columns).astype(str)
    levels = list(dict.fromkeys(g))
    gc = group_colors(levels)
    for i, src in enumerate(sources):
        r_, c_ = i // cols + 1, i % cols + 1
        for lv in levels:
            y = smp.loc[src, g.index[g == lv]]
            fig.add_trace(go.Box(y=y, x=[lv] * len(y), name=lv, boxpoints="all", jitter=0.4, pointpos=0,
                                 marker=dict(color=gc.get(lv), size=_ps(6)), line=dict(color=gc.get(lv)),
                                 fillcolor="rgba(0,0,0,0)", text=list(y.index), showlegend=i == 0, legendgroup=lv,
                                 hovertemplate="%{text}<br>%{y:.2f}<extra>" + lv + "</extra>"), row=r_, col=c_)
        fig.add_hline(y=0, line=dict(color=ST.faint(), width=1), row=r_, col=c_)
    fig.update_yaxes(title_text="Activity (per sample)", col=1)
    return _layout(fig, titled("Activity per group", title), height=300 * (-(-n // cols)) + 80)


@ST.styled("activity", after=_tag)
def target_network(tt: pd.DataFrame, source: str, top: int = 40) -> go.Figure:
    """A TF / pathway and its most changed targets: targets around it, coloured by fold change; solid lines =
    activates, dashed = represses."""
    d = tt.dropna(subset=["log2FoldChange"]).sort_values("padj").head(top).reset_index(drop=True)
    n = len(d)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = 1 + 0.25 * (np.arange(n) % 2)
    x, y = rad * np.cos(ang), rad * np.sin(ang)
    fig = go.Figure()
    for i in range(n):
        w = d["weight"].iloc[i]
        fig.add_trace(go.Scatter(x=[0, x[i]], y=[0, y[i]], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=up() if d["agrees"].iloc[i] else ST.faint(),
                                           width=0.6 + 1.6 * min(1.0, abs(w)), dash="solid" if w > 0 else "dash")))
    lim = float(np.nanmax(np.abs(d["log2FoldChange"]))) if n else 1.0
    nl = -np.log10(d["padj"].fillna(1).clip(lower=1e-300))
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers+text", text=d["gene_name"], textposition="top center",
        textfont=dict(size=ST.get().font_size * 0.65), showlegend=False,
        marker=dict(size=_ps(8 + 10 * np.sqrt(nl / max(1.0, float(nl.max())))), color=d["log2FoldChange"],
                    colorscale=ST.get().div_scale, cmin=-lim, cmax=lim, colorbar=dict(title="log2FC"),
                    line=dict(width=0.5, color=ST.ink())),
        customdata=np.stack([d["weight"], d["padj"]], axis=-1),
        hovertemplate="%{text}<br>log2FC %{marker.color:.2f}<br>padj %{customdata[1]:.2e}<br>weight "
                      "%{customdata[0]:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", text=[f"<b>{source}</b>"], textposition="middle center",
                             marker=dict(size=_ps(46), color=ST.get().colors[0], opacity=0.25), showlegend=False,
                             hoverinfo="skip"))
    fig.update_xaxes(visible=False, range=[-1.6, 1.6])
    fig.update_yaxes(visible=False, range=[-1.6, 1.6], scaleanchor="x")
    return _layout(fig, f"{source} and its {n} most changed targets", height=560)


@ST.styled("modules", after=_tag)
def soft_threshold(fit: pd.DataFrame, power: int) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Scale-free fit (R²)", "Mean connectivity"])
    fig.add_trace(go.Scatter(x=fit["power"], y=fit["r2"], mode="lines+markers+text", text=fit["power"],
                             textposition="top center", line=dict(color=ST.get().colors[0]), showlegend=False),
                  row=1, col=1)
    fig.add_hline(y=0.8, line=dict(color=up(), dash="dot", width=1), row=1, col=1, annotation_text="R² 0.8 (target)",
                  annotation_position="top left", annotation_font=dict(size=10, color=ST.faint()))
    fig.add_trace(go.Scatter(x=fit["power"], y=fit["mean_k"], mode="lines+markers", line=dict(color=ST.get().colors[0]),
                             showlegend=False), row=1, col=2)
    for c in (1, 2):
        fig.add_vline(x=power, line=dict(color=ST.faint(), dash="dot", width=1), row=1, col=c)
        fig.update_xaxes(title="Soft-threshold power", row=1, col=c)
    fig.update_yaxes(type="log", row=1, col=2)
    lo = min(0.0, float(fit["r2"].min()))
    fig.update_yaxes(range=[lo - 0.08, 1.12], row=1, col=1)
    return _layout(fig, f"Choosing the power (dotted line: {power})", height=360)


# --------------------------------------------------------------------------- WGCNA

def _pfmt(p: float) -> str:
    return "p = n/a" if not np.isfinite(p) else (f"p = {p:.1g}" if p > 1e-300 else "p < 1e-300")


def _module_colors(mods) -> tuple[list[int], list[str]]:
    from labseq.analysis.coexpression import color_hex

    levels = sorted({int(m) for m in mods})
    return levels, [color_hex(m) for m in levels]


@ST.styled("modules", after=_tag)
def network(edges: pd.DataFrame, nodes: list[str], pos: np.ndarray, values: Mapping[str, float],
            degree: Mapping[str, float], hubs: list[str], title: str = "", cbar: str = "kME",
            labels: Mapping[str, str] | None = None, center: bool = False, size_label: str = "connectivity",
            colors: Mapping[str, str] | None = None) -> go.Figure:
    """Gene network: node colour = ``values`` (e.g. kME), node size = ``degree``, hubs outlined and labelled."""
    idx = {n: i for i, n in enumerate(nodes)}
    labels = labels or {}
    ex, ey = [], []
    for a, b in edges[["a", "b"]].itertuples(index=False):
        if a in idx and b in idx:
            ex += [pos[idx[a], 0], pos[idx[b], 0], None]
            ey += [pos[idx[a], 1], pos[idx[b], 1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#4a505a" if ST.dark_plots() else "#c9ccd1",
                                                                  width=0.8), hoverinfo="skip", showlegend=False))
    vals = np.array([values.get(n, 0.0) for n in nodes], dtype=float)
    sizes = np.array([degree.get(n, 0) for n in nodes], dtype=float)
    rel = sizes / (sizes.max() or 1)
    hub = set(hubs)
    names = [labels.get(n, n) for n in nodes]
    if center:
        lim = float(np.nanmax(np.abs(vals))) if len(vals) else 1
        crange = dict(cmid=0, cmin=-lim, cmax=lim, colorscale=ST.get().div_scale)
    else:
        crange = dict(colorscale=ST.get().seq_scale)
    fig.add_trace(go.Scatter(
        x=pos[:, 0], y=pos[:, 1], mode="markers+text",
        text=[nm if (n in hub or len(nodes) <= 60) else "" for n, nm in zip(nodes, names, strict=True)],
        textposition="top center", textfont=dict(size=ST.get().font_size * 0.75 * ST.get().label_size / 0.85),
        marker=dict(size=(8 + rel * 22) * ST.get().point_size,
                    line=dict(width=[2.5 if n in hub else 0.5 for n in nodes], color=ST.ink()),
                    **(dict(color=[colors.get(n, "#999999") for n in nodes]) if colors
                       else dict(color=vals, colorbar=dict(title=cbar), **crange))),
        customdata=np.stack([names, np.round(sizes, 2), np.round(vals, 3)], axis=-1),
        hovertemplate="%{customdata[0]}<br>" + size_label + " %{customdata[1]}<br>" + cbar
                      + " %{customdata[2]}<extra></extra>", showlegend=False))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, title or "Gene network", height=640)


def dendro_coords(z: np.ndarray) -> tuple[list[list[float]], list[list[float]], list[int]]:
    """Dendrogram line coordinates (icoord, dcoord, leaves) like scipy's ``dendrogram(no_plot=True)``, computed
    without recursion: scipy's version recurses once per tree level and overflows the stack for large gene trees."""
    from scipy.cluster.hierarchy import leaves_list

    z = np.asarray(z, dtype=float)
    n = len(z) + 1
    leaves = [int(x) for x in leaves_list(z)]
    x = np.zeros(2 * n - 1)
    h = np.zeros(2 * n - 1)
    x[leaves] = 5 + 10 * np.arange(n)
    ic, dc = [], []
    for i, (a, b, dist, _cnt) in enumerate(z):  # children always come before their parent
        a, b = int(a), int(b)
        ic.append([x[a], x[a], x[b], x[b]])
        dc.append([h[a], dist, dist, h[b]])
        x[n + i] = (x[a] + x[b]) / 2
        h[n + i] = dist
    return ic, dc, leaves


@ST.styled("modules", after=_tag)
def module_dendrogram(z: np.ndarray, bars: Mapping[str, np.ndarray], title: str = "") -> go.Figure:
    """Gene tree (1 - TOM) with one colour bar per module assignment (e.g. dynamic tree cut, merged)."""
    icoord, dcoord, leaves = dendro_coords(z)
    xs, ys = [], []
    for ic, dc in zip(icoord, dcoord, strict=True):
        xs += [*ic, None]
        ys += [*dc, None]
    nb = len(bars)
    fig = make_subplots(rows=1 + nb, cols=1, shared_xaxes=True, vertical_spacing=0.01,
                        row_heights=[0.78] + [0.22 / max(nb, 1)] * nb)
    fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(color=ST.ink(), width=0.6), hoverinfo="skip",
                               showlegend=False), row=1, col=1)
    xpos = [5 + 10 * i for i in range(len(leaves))]
    for r, (name, mods) in enumerate(bars.items(), start=2):
        m = np.asarray(mods)[leaves]
        levels, cols = _module_colors(m)
        codes = [levels.index(int(x)) for x in m]
        from labseq.analysis.coexpression import color_name

        fig.add_trace(go.Heatmap(z=[codes], x=xpos, y=[name], colorscale=_discrete_scale(cols), showscale=False,
                                 zmin=-0.5, zmax=len(levels) - 0.5,
                                 customdata=[[f"M{int(x)} {color_name(int(x))}" if x > 0 else "grey (no module)"
                                              for x in m]],
                                 hovertemplate="%{customdata}<extra></extra>"), row=r, col=1)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(title="1 - TOM", row=1, col=1)
    return _layout(fig, title or "Gene dendrogram and module colours", height=480)


@ST.styled("modules", after=_tag)
def module_sizes(sizes: pd.Series, title: str = "") -> go.Figure:
    """Genes per module (index: module number), bars in module colours."""
    from labseq.analysis.coexpression import color_hex, color_name

    s = sizes.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=[f"M{m} {color_name(m)}" for m in s.index], orientation="h",
                           marker=dict(color=[color_hex(m) for m in s.index], line=dict(color=ST.ink(), width=0.5)),
                           hovertemplate="%{y}: %{x} genes<extra></extra>", showlegend=False))
    fig.update_xaxes(title="Genes")
    return _layout(fig, title or "Module sizes", height=max(260, 28 * len(s) + 120))


def _hub_names(fig: go.Figure, x: pd.Series, y: pd.Series, names: pd.Series, lim: tuple[float, float]) -> None:
    """Names of the hub genes (they sit close together at high kME), moved apart, each with a line to its dot."""
    if not len(names):
        return
    top = names.index
    pos = repel(x[top].values, y[top].values, [str(n) for n in names], xlim=lim, ylim=lim,
                obstacles=(x.values, y.values), char_w=0.011 * ST.get().label_size / 0.85,
                line_h=0.045 * ST.get().label_size / 0.85)
    for i, (tx, ty) in zip(top, pos, strict=True):
        fig.add_annotation(x=x[i], y=y[i], ax=tx, ay=ty, axref="x", ayref="y", text=str(names[i]), showarrow=True,
                           arrowhead=0, arrowwidth=0.7, arrowcolor=ST.faint(), bgcolor=ST.label_bg(),
                           font=dict(size=ST.get().font_size * ST.get().label_size))


@ST.styled("modules", after=_tag)
def mm_vs_gs(df: pd.DataFrame, module: str, trait: str, color: str, n_labels: int = 10,
             title: str = "", highlight: list[str] | None = None) -> go.Figure:
    """Module membership (|kME|) vs gene significance (|r| with a trait) for the genes of one module.

    ``df``: gene_name, kME, GS."""
    from scipy.stats import pearsonr

    x, y = df["kME"].abs(), df["GS"].abs()
    r, p = pearsonr(x, y) if len(df) > 2 else (np.nan, np.nan)
    top = df.assign(s=x * y).sort_values("s", ascending=False)["gene_name"].head(n_labels)
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(color=color, size=7 * ST.get().point_size, opacity=0.8 * ST.get().opacity,
                    line=dict(color=ST.ink(), width=0.5)),
        customdata=df["gene_name"], hovertemplate="%{customdata}<br>|kME| %{x:.2f}<br>|GS| %{y:.2f}<extra></extra>",
        showlegend=False))
    _hub_names(fig, x, y, top, (0, 1.02))
    _mark_genes(fig, df, highlight, True)
    fig.update_xaxes(title=f"Module membership in {module} (|kME|)", range=[0, 1.02])
    fig.update_yaxes(title=f"Gene significance for {trait} (|r|)", range=[0, 1.02])
    return _layout(fig, title or f"{module}: membership vs significance (r = {r:.2f}, {_pfmt(p)})", height=480)


def tom_order(tom: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """Leaf order and tree of the genes in a TOM sample, clustered on 1 - TOM (average linkage)."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    if len(tom) <= 2:
        return np.arange(len(tom)), None
    d = np.clip(1 - tom.values.astype(float), 0, 1)
    np.fill_diagonal(d, 0)
    z = linkage(squareform((d + d.T) / 2, checks=False), method="average")
    return leaves_list(z), z


def tom_values(tom: pd.DataFrame, order: np.ndarray, power: float = 1.0) -> np.ndarray:
    """TOM in plot order, optionally sharpened as in WGCNA's TOMplot (which draws dissTOM^7):
    1 - (1 - TOM)^power, so weak overlaps fade and module blocks stand out."""
    t = tom.values.astype(float)[np.ix_(order, order)]
    if power and power != 1:
        t = 1 - (1 - np.clip(t, 0, 1)) ** power
    np.fill_diagonal(t, np.nan)
    return t


def tom_label(power: float) -> str:
    return "TOM" if not power or power == 1 else f"1 - (1 - TOM)^{power:g}"


@ST.styled("modules", after=_tag)
def tom_heatmap(tom: pd.DataFrame, modules: pd.Series, title: str = "", power: float = 1.0,
                dendro: bool = False) -> go.Figure:
    """Topological overlap of a sample of module genes, clustered, with module colour bars (WGCNA's TOMplot).

    ``power``: sharpen the contrast as TOMplot does; ``dendro``: draw the gene tree above the heatmap."""
    order, z = tom_order(tom)
    t = tom_values(tom, order, power)
    m = modules.reindex(tom.index).values[order]
    levels, cols = _module_colors(m)
    codes = [levels.index(int(x)) for x in m]
    tree = dendro and z is not None
    rows = 3 if tree else 2
    fig = make_subplots(rows=rows, cols=2, row_heights=([0.16] if tree else []) + [0.035, 0.805 if tree else 0.965],
                        column_widths=[0.035, 0.965], horizontal_spacing=0.005, vertical_spacing=0.005,
                        shared_xaxes=True)
    r0 = 2 if tree else 1
    idx = list(range(len(order)))
    if tree:
        icoord, dcoord, _ = dendro_coords(z)
        xs, ys = [], []
        for ic, dc in zip(icoord, dcoord, strict=True):
            xs += [(v - 5) / 10 for v in ic] + [None]
            ys += [*dc, None]
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(color=ST.ink(), width=0.6),
                                   hoverinfo="skip", showlegend=False), row=1, col=2)
    fig.add_trace(go.Heatmap(z=[codes], x=idx, colorscale=_discrete_scale(cols), showscale=False, zmin=-0.5,
                             zmax=len(levels) - 0.5, hoverinfo="skip"), row=r0, col=2)
    fig.add_trace(go.Heatmap(z=[[c] for c in codes], y=idx, colorscale=_discrete_scale(cols), showscale=False,
                             zmin=-0.5, zmax=len(levels) - 0.5, hoverinfo="skip"), row=r0 + 1, col=1)
    names = np.array(tom.index)[order]
    fig.add_trace(go.Heatmap(z=t, x=idx, y=idx, colorscale=ST.get().seq_scale, zmin=0,
                             zmax=float(np.nanquantile(t, 0.99)) if np.isfinite(t).any() else 1,
                             colorbar=dict(title=tom_label(power)), customdata=np.broadcast_to(names, t.shape),
                             hovertemplate="%{customdata}<br>%{z:.3f}<extra></extra>"), row=r0 + 1, col=2)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_yaxes(autorange="reversed", row=r0 + 1)
    fig.update_yaxes(autorange="reversed", row=r0, col=1)
    return _layout(fig, title or f"Topological overlap ({len(tom)} sampled module genes)", height=680 if tree else 620)


@ST.styled("modules", after=_tag)
def tom_mds(mds: pd.DataFrame, title: str = "", labels: Mapping[str, str] | None = None) -> go.Figure:
    """Classical MDS of the TOM dissimilarity: one point per gene, coloured by module (grey: no module)."""
    from labseq.analysis.coexpression import color_hex, color_name

    fig = go.Figure()
    labels = labels or {}
    for m in sorted(mds["module"].unique(), key=lambda x: (x == 0, x)):
        d = mds[mds["module"] == m]
        grey = int(m) == 0
        fig.add_trace(go.Scattergl(
            x=d["x"], y=d["y"], mode="markers", name="grey (no module)" if grey else f"M{int(m)} {color_name(int(m))}",
            marker=dict(color=color_hex(int(m)), size=(4 if grey else 6) * ST.get().point_size,
                        opacity=(0.35 if grey else 0.85) * ST.get().opacity,
                        line=dict(width=0.3 if ST.get().outline else 0, color=ST.ink())),
            customdata=[labels.get(g, g) for g in d["gene_id"]], hovertemplate="%{customdata}<extra></extra>"))
    fig.update_xaxes(title="MDS 1 (1 - TOM)", zeroline=False)
    fig.update_yaxes(title="MDS 2", zeroline=False)
    return _layout(fig, title or f"Genes placed by topological overlap ({len(mds)} genes)", height=560)


# --------------------------------------------------------------------------- WGCNA module views


@ST.styled("modules", after=_tag)
def module_expression(z: pd.DataFrame, eigengene: pd.Series, groups: pd.Series | None, color: str = "#4c72b0",
                      title: str = "", kind: str = "bar", labels: Mapping[str, str] | None = None) -> go.Figure:
    """One module: eigengene per sample on top (bars or a line), a group strip, and the genes x samples z-score
    heatmap below (samples ordered by group, genes by module membership)."""
    samples = list(z.columns)
    eg = eigengene.reindex(samples)
    gl = groups.reindex(samples).astype(str) if groups is not None else None
    rows = [0.25, 0.05, 0.70] if gl is not None else [0.27, 0.73]
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, row_heights=rows, vertical_spacing=0.015)
    colors = np.where(eg.values >= 0, color, "#9aa0a6")
    if kind == "line":
        fig.add_trace(go.Scatter(x=samples, y=eg.values, mode="lines+markers", line=dict(color=color, width=2),
                                 marker=dict(size=6), showlegend=False,
                                 hovertemplate="%{x}<br>eigengene %{y:.2f}<extra></extra>"), row=1, col=1)
    else:
        fig.add_trace(go.Bar(x=samples, y=eg.values, marker_color=colors, showlegend=False,
                             hovertemplate="%{x}<br>eigengene %{y:.2f}<extra></extra>"), row=1, col=1)
    fig.update_yaxes(title_text="eigengene", row=1, col=1)
    r = 2
    if gl is not None:
        cols = group_colors(gl)
        lv = list(cols)
        fig.add_trace(go.Heatmap(z=[[lv.index(g) for g in gl]], x=samples, y=["group"], showscale=False,
                                 colorscale=_discrete_scale([cols[x] for x in lv]) if len(lv) > 1 else
                                 [[0, cols[lv[0]]], [1, cols[lv[0]]]],
                                 zmin=-0.5, zmax=len(lv) - 0.5, customdata=[list(gl)],
                                 hovertemplate="%{x}: %{customdata}<extra></extra>"), row=2, col=1)
        for g in lv:  # legend entries for the groups
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=cols[g], size=10,
                                                                                    symbol="square"),
                                     name=g, showlegend=True), row=1, col=1)
        fig.update_yaxes(showticklabels=False, row=2, col=1)
        r = 3
    ylab = unique_labels(labels.get(g, g) if labels else g for g in z.index)
    fig.add_trace(go.Heatmap(z=z.values, x=samples, y=ylab, colorscale=ST.get().div_scale, zmid=0, zmin=-2.5,
                             zmax=2.5, colorbar=dict(title="z-score", len=0.55, y=0.3),
                             hovertemplate="%{y} · %{x}<br>z %{z:.2f}<extra></extra>"), row=r, col=1)
    fig.update_yaxes(autorange="reversed", showticklabels=len(z) <= 60, row=r, col=1)
    fig.update_xaxes(tickangle=-45, row=r, col=1)
    return _layout(fig, title or "Module expression", height=360 + min(len(z), 60) * 9)


@ST.styled("modules", after=_tag)
def module_trait_map(r: pd.DataFrame, p: pd.DataFrame, title: str = "Module-trait relationships") -> go.Figure:
    """Module x trait correlation heatmap with 'r (p)' in every cell (WGCNA's labeledHeatmap). Click a cell to
    open that module."""
    text = r.round(2).astype(str) + "<br>(" + p.map(lambda v: f"{v:.0e}" if v < 0.001 else f"{v:.3f}") + ")"
    fig = go.Figure(go.Heatmap(z=r.values, x=list(r.columns), y=list(r.index), text=text.values,
                               texttemplate="%{text}", colorscale=ST.get().div_scale, zmid=0, zmin=-1, zmax=1,
                               colorbar=dict(title="r"), customdata=p.values,
                               hovertemplate="%{y} · %{x}<br>r %{z:.2f}<br>adjusted p %{customdata:.2e}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, height=160 + 42 * len(r))


@ST.styled("modules", after=_tag)
def _mark_genes(fig: go.Figure, df: pd.DataFrame, highlight: list[str] | None, absolute: bool) -> None:
    """Ring and label the genes picked in a table (``highlight``: gene IDs)."""
    if not highlight or "gene_id" not in df.columns:
        return
    h = df[df["gene_id"].astype(str).isin([str(g) for g in highlight])]
    if h.empty:
        return
    x, y = (h["kME"].abs(), h["GS"].abs()) if absolute else (h["kME"], h["GS"])
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers+text", text=h["gene_name"], textposition="top center",
        textfont=dict(size=ST.get().font_size * ST.get().label_size * 1.1, color="#d62728"),
        marker=dict(size=13 * ST.get().point_size, color="rgba(0,0,0,0)", line=dict(color="#d62728", width=2.5)),
        customdata=h["gene_name"], hovertemplate="%{customdata} (picked)<extra></extra>", name="picked",
        showlegend=False))


def kme_gs(df: pd.DataFrame, module: str, trait: str, color: str, n_labels: int = 10, title: str = "",
           signed: bool = True, highlight: list[str] | None = None) -> go.Figure:
    """Signed module membership (kME) vs gene significance (r with the trait), hub genes labelled.
    ``highlight``: gene IDs picked in the hub table, ringed and labelled in red."""
    if not signed:
        return mm_vs_gs(df, module, trait, color, n_labels, title, highlight=highlight)
    from scipy.stats import pearsonr

    x, y = df["kME"], df["GS"]
    rr, pp = pearsonr(x, y) if len(df) > 2 else (np.nan, np.nan)
    top = df.assign(s=x.abs() * y.abs()).sort_values("s", ascending=False)["gene_name"].head(n_labels)
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(color=color, size=7 * ST.get().point_size, opacity=0.8 * ST.get().opacity,
                    line=dict(color=ST.ink(), width=0.5)),
        customdata=df["gene_name"], hovertemplate="%{customdata}<br>kME %{x:.2f}<br>GS %{y:.2f}<extra></extra>",
        showlegend=False))
    fig.add_hline(y=0, line=dict(color="#999", width=0.8))
    _hub_names(fig, x, y, top, (-1.02, 1.02))
    _mark_genes(fig, df, highlight, False)
    fig.update_xaxes(title=f"Module membership in {module} (kME)", range=[-1.02, 1.02])
    fig.update_yaxes(title=f"Gene significance for {trait} (r)", range=[-1.02, 1.02])
    return _layout(fig, title or f"{module}: membership vs significance (r = {rr:.2f}, {_pfmt(pp)})", height=480)


# --------------------------------------------------------------------------- GSEA across comparisons


def nes_matrix(tables: Mapping[str, pd.DataFrame], top: int = 10, fdr: float = 0.05) -> tuple[pd.DataFrame,
                                                                                                pd.DataFrame]:
    """NES and FDR of the gene sets that are among the ``top`` (by FDR, up and down) of any comparison."""
    terms: list[str] = []
    for t in tables.values():
        d = t.dropna(subset=["NES"])
        d = d[d["fdr"] < fdr] if (d["fdr"] < fdr).any() else d
        for part in (d[d["NES"] > 0], d[d["NES"] < 0]):
            terms += list(part.sort_values("fdr")["term"].head(top))
    terms = list(dict.fromkeys(terms))
    nes = pd.DataFrame({n: t.set_index("term")["NES"].reindex(terms) for n, t in tables.items()})
    fd = pd.DataFrame({n: t.set_index("term")["fdr"].reindex(terms) for n, t in tables.items()})
    order = nes.mean(axis=1).sort_values().index
    return nes.loc[order], fd.loc[order]


@ST.styled("gsea", after=_tag)
def nes_compare(tables: Mapping[str, pd.DataFrame], top: int = 10, title: str = "", label_len: int = 55,
                fdr: float = 0.05) -> go.Figure:
    """Dot plot: gene sets x comparisons, colour = NES, size = -log10 FDR (empty = not tested)."""
    nes, fd = nes_matrix(tables, top, fdr)
    xs, ys, c, sz, txt = [], [], [], [], []
    lab = _by_term(nes.index, label_len)
    for term in nes.index:
        for comp in nes.columns:
            v = nes.loc[term, comp]
            if pd.isna(v):
                continue
            f = float(fd.loc[term, comp]) if pd.notna(fd.loc[term, comp]) else 1.0
            xs.append(comp)
            ys.append(lab[str(term)])
            c.append(float(v))
            sz.append(6 + 4 * min(4.0, -np.log10(max(f, 1e-4))) * ST.get().point_size)
            txt.append(f"{term}<br>{comp}<br>NES {v:.2f}, FDR {f:.3f}")
    lim = max(1.0, float(np.nanmax(np.abs(c)))) if c else 1.0
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="markers", text=txt, hovertemplate="%{text}<extra></extra>",
                               marker=dict(color=c, size=sz, colorscale=ST.get().div_scale, cmin=-lim, cmax=lim,
                                           colorbar=dict(title="NES"), line=dict(color=ST.ink(), width=0.5))))
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, title or "NES across comparisons (size: -log10 FDR)", height=max(380, 24 * len(nes) + 160))


SHARE_COLORS = {"shared": "#b39ddb", "residual": "#d5d8dc"}


@ST.styled("qc", after=_tag)
def batch_shares(shares: pd.DataFrame, batch: str, group: str | None = None,
                 title: str = "Where the variation comes from") -> go.Figure:
    """Stacked bars: share of each main PC explained by batch, group, both (shared) and neither."""
    cols = [batch] + ([group] if group else []) + ["shared", "residual"]
    colors = {batch: "#e8833a", **({group: "#3b7dd8"} if group else {}), **SHARE_COLORS}
    labels = [f"{pc} ({_pct(w)})" for pc, w in zip(shares.index, shares["weight"], strict=True)]
    fig = go.Figure()
    for c in cols:
        fig.add_trace(go.Bar(x=labels, y=shares[c] * 100, name=c, marker_color=colors[c],
                             hovertemplate="%{x}: %{y:.0f}%<extra>" + c + "</extra>"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="% of the PC", range=[0, 100])
    fig.update_xaxes(title="Principal component (share of all variation)")
    return _layout(fig, title, height=380)


# --------------------------------------------------------------------------- WGCNA: all modules
def _group_strip(fig: go.Figure, gl: pd.Series, row: int, col: int, legend: bool = True) -> None:
    cols = group_colors(gl)
    lv = list(cols)
    fig.add_trace(go.Heatmap(z=[[lv.index(g) for g in gl]], x=list(gl.index), y=["group"], showscale=False,
                             colorscale=_discrete_scale([cols[x] for x in lv]) if len(lv) > 1 else
                             [[0, cols[lv[0]]], [1, cols[lv[0]]]], zmin=-0.5, zmax=len(lv) - 0.5,
                             customdata=[list(gl)], hovertemplate="%{x}: %{customdata}<extra></extra>"),
                  row=row, col=col)
    fig.update_yaxes(showticklabels=False, row=row, col=col)
    if legend:
        for g in lv:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=g, showlegend=True,
                                     marker=dict(color=cols[g], size=10, symbol="square")), row=row, col=col)


@ST.styled("modules", after=_tag)
def modules_heatmap(z: pd.DataFrame, module_of: pd.Series, colors: Mapping[str, str], groups: pd.Series | None = None,
                    title: str = "All modules: expression") -> go.Figure:
    """Genes (in module blocks) x samples z-scores with a module colour bar on the left and groups on top."""
    samples = list(z.columns)
    mods = list(dict.fromkeys(module_of.reindex(z.index)))
    has_g = groups is not None
    fig = make_subplots(rows=2 if has_g else 1, cols=2, column_widths=[0.03, 0.97], horizontal_spacing=0.005,
                        row_heights=[0.05, 0.95] if has_g else [1.0], vertical_spacing=0.01, shared_yaxes=True)
    r = 2 if has_g else 1
    if has_g:
        _group_strip(fig, groups.reindex(samples).astype(str), 1, 2)
    codes = [mods.index(m) for m in module_of.reindex(z.index)]
    fig.add_trace(go.Heatmap(z=[[c] for c in codes], y=list(range(len(z))), x=["module"], showscale=False,
                             colorscale=_discrete_scale([colors[m] for m in mods]) if len(mods) > 1 else
                             [[0, colors[mods[0]]], [1, colors[mods[0]]]], zmin=-0.5, zmax=len(mods) - 0.5,
                             customdata=[[m] for m in module_of.reindex(z.index)],
                             hovertemplate="%{customdata}<extra></extra>"), row=r, col=1)
    fig.add_trace(go.Heatmap(z=z.values, x=samples, y=list(range(len(z))), colorscale=ST.get().div_scale, zmid=0,
                             zmin=-2.5, zmax=2.5, colorbar=dict(title="z-score", len=0.6), customdata=np.array(
                                 [[g] * len(samples) for g in z.index]),
                             hovertemplate="%{customdata} · %{x}<br>z %{z:.2f}<extra></extra>"), row=r, col=2)
    # module boundaries and names
    pos = 0
    for m in mods:
        n = int((module_of.reindex(z.index) == m).sum())
        fig.add_annotation(x=0, y=pos + n / 2, xref="x domain" if not has_g else "x3 domain", yref="y" if not has_g
                           else "y3", text=m, showarrow=False, xanchor="right", font=dict(size=10), xshift=-4)
        pos += n
        if pos < len(z):
            fig.add_hline(y=pos - 0.5, line=dict(color=ST.ink(), width=1), row=r, col=2)
    fig.update_yaxes(autorange="reversed", showticklabels=False, row=r)
    fig.update_xaxes(showticklabels=False, row=r, col=1)
    fig.update_xaxes(tickangle=-45, row=r, col=2)
    fig = _layout(fig, title, height=min(1100, 380 + len(z) * 2))
    fig.update_layout(margin_l=max(int(fig.layout.margin.l or 0), 24 + 6 * max(len(str(m)) for m in mods)))
    return heat_side(fig)


@ST.styled("modules", after=_tag)
def eigengene_heatmap(me: pd.DataFrame, groups: pd.Series | None = None,
                      title: str = "Module eigengenes") -> go.Figure:
    """Modules x samples eigengene values (samples ordered by group)."""
    samples = list(me.columns)
    has_g = groups is not None
    fig = make_subplots(rows=2 if has_g else 1, cols=1, shared_xaxes=True, vertical_spacing=0.01,
                        row_heights=[0.07, 0.93] if has_g else [1.0])
    if has_g:
        _group_strip(fig, groups.reindex(samples).astype(str), 1, 1)
    lim = float(np.nanmax(np.abs(me.values))) or 1.0
    fig.add_trace(go.Heatmap(z=me.values, x=samples, y=list(me.index), colorscale=ST.get().div_scale, zmid=0,
                             zmin=-lim, zmax=lim, colorbar=dict(title="eigengene", len=0.7),
                             hovertemplate="%{y} · %{x}<br>%{z:.2f}<extra></extra>"), row=2 if has_g else 1, col=1)
    fig.update_yaxes(autorange="reversed", row=2 if has_g else 1)
    fig.update_xaxes(tickangle=-45)
    return heat_side(_layout(fig, title, height=200 + 28 * len(me)))


def eigengene_summary(me: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Long table: module, group, mean and standard error of the eigengene."""
    rows = []
    g = groups.reindex(me.columns).astype(str)
    for m in me.index:
        for lv in dict.fromkeys(g):
            v = me.loc[m, g[g == lv].index].astype(float)
            rows.append({"module": m, "group": lv, "mean": v.mean(),
                         "se": v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0, "n": len(v)})
    return pd.DataFrame(rows)


@ST.styled("modules", after=_tag)
def eigengene_lines(me: pd.DataFrame, groups: pd.Series, colors: Mapping[str, str], mode: str = "overlay",
                    title: str = "Module eigengenes by group") -> go.Figure:
    """Group mean ± standard error of each module eigengene: overlaid or one small panel per module."""
    d = eigengene_summary(me, groups)
    mods = list(me.index)
    if mode == "overlay":
        fig = go.Figure()
        for m in mods:
            s = d[d["module"] == m]
            fig.add_trace(go.Scatter(x=s["group"], y=s["mean"], mode="lines+markers", name=m,
                                     line=dict(color=colors.get(m, "#555"), width=2),
                                     error_y=dict(type="data", array=s["se"], visible=True),
                                     hovertemplate=m + "<br>%{x}: %{y:.2f}<extra></extra>"))
        fig.add_hline(y=0, line=dict(color="#999", width=0.8))
        fig.update_yaxes(title="eigengene (mean ± SE)")
        return _layout(fig, title, height=440)
    ncol = min(4, len(mods))
    nrow = int(np.ceil(len(mods) / ncol))
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=mods, shared_yaxes=True, vertical_spacing=0.12)
    for i, m in enumerate(mods):
        s = d[d["module"] == m]
        fig.add_trace(go.Scatter(x=s["group"], y=s["mean"], mode="lines+markers", showlegend=False,
                                 line=dict(color=colors.get(m, "#555"), width=2),
                                 error_y=dict(type="data", array=s["se"], visible=True),
                                 hovertemplate=m + "<br>%{x}: %{y:.2f}<extra></extra>"),
                      row=i // ncol + 1, col=i % ncol + 1)
    return _layout(fig, title, height=120 + 220 * nrow)


def _dendro_order(me: pd.DataFrame) -> tuple[list[int], dict]:
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform

    c = np.corrcoef(me.values.astype(float))
    d = np.clip(1 - c, 0, 2)
    np.fill_diagonal(d, 0)
    z = linkage(squareform(d, checks=False), "average")
    dn = dendrogram(z, no_plot=True)
    return dn["leaves"], dn


@ST.styled("modules", after=_tag)
def eigengene_dendrogram(me: pd.DataFrame, colors: Mapping[str, str],
                         title: str = "Eigengene dendrogram and correlation") -> go.Figure:
    """Dendrogram of the module eigengenes (1 - r, average linkage) over their correlation heatmap."""
    if len(me) < 3:
        return placeholder(ValueError("Pick at least 3 modules for the eigengene dendrogram."))
    leaves, dn = _dendro_order(me)
    order = [me.index[i] for i in leaves]
    c = pd.DataFrame(np.corrcoef(me.values.astype(float)), index=me.index, columns=me.index).loc[order, order]
    fig = make_subplots(rows=2, cols=1, row_heights=[0.3, 0.7], vertical_spacing=0.02)
    for xs, ys in zip(dn["icoord"], dn["dcoord"], strict=True):
        fig.add_trace(go.Scatter(x=[(x - 5) / 10 for x in xs], y=ys, mode="lines", line=dict(color=ST.ink(), width=1),
                                 hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=list(range(len(order))), y=[0] * len(order), mode="markers", showlegend=False,
                             marker=dict(size=12, symbol="square", color=[colors.get(m, "#999") for m in order]),
                             text=order, hovertemplate="%{text}<extra></extra>"), row=1, col=1)
    fig.update_xaxes(visible=False, range=[-0.5, len(order) - 0.5], row=1, col=1)
    fig.update_yaxes(title="1 - r", row=1, col=1)
    fig.add_trace(go.Heatmap(z=c.values, x=list(range(len(order))), y=order, colorscale=ST.get().div_scale, zmid=0,
                             zmin=-1, zmax=1, text=c.round(2).values, texttemplate="%{text}" if len(c) <= 15 else None,
                             colorbar=dict(title="r", len=0.6, y=0.32), customdata=[order] * len(order),
                             hovertemplate="%{y} · %{customdata}<br>r %{z:.2f}<extra></extra>"), row=2, col=1)
    fig.update_xaxes(tickvals=list(range(len(order))), ticktext=order, tickangle=-45, range=[-0.5, len(order) - 0.5],
                     row=2, col=1)
    fig.update_yaxes(autorange="reversed", row=2, col=1)
    return _layout(fig, title, height=300 + 30 * len(order))
