"""Interactive figures (Plotly) shown in the app and embedded in HTML reports.

Every function here has a matplotlib twin in :mod:`labseq.static_plots` with the same
arguments, used for SVG/PDF/PNG export. Colours, fonts and sizes come from the active
:class:`labseq.style.FigureStyle`.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from labseq import style as ST
from labseq.analysis.heatmap import HeatmapData, zscore_rows  # noqa: F401 - re-exported
from labseq.labels import repel

NS = ST.NS_COLOR
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "cross", "star", "hexagon"]


def up() -> str:
    return ST.get().up


def down() -> str:
    return ST.get().down


def _font() -> dict:
    s = ST.get()
    return dict(family=f"{s.font}, Inter, Segoe UI, Helvetica, Arial, sans-serif", size=s.font_size, color="#2b2f36")


def _ps(size: float) -> float:
    return size * ST.get().point_size


def _layout(fig: go.Figure, title: str = "", height: int = 460, **kw) -> go.Figure:
    s = ST.get()
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=s.font_size * s.title_scale)) if title else None,
        template="simple_white", font=_font(), height=height, margin=dict(l=60, r=20, t=50 if title else 20, b=50),
        legend=dict(bgcolor="rgba(255,255,255,0.8)"), colorway=s.colors, **kw,
    )
    return fig


def group_colors(values: pd.Series | list) -> dict[str, str]:
    """Colour per group level, stable across all plots (see FigureStyle.color_for)."""
    levels = list(dict.fromkeys(pd.Series(values).astype(str)))
    s = ST.get()
    return {lvl: s.color_for(lvl) for lvl in levels}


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

def library_sizes(stats: pd.DataFrame, groups: pd.Series | None = None) -> go.Figure:
    colors = None
    if groups is not None:
        cmap = group_colors(groups)
        colors = [cmap[str(groups.get(s, ""))] if s in groups.index else NS for s in stats.index]
    fig = go.Figure(go.Bar(x=stats.index, y=stats["total_reads"] / 1e6, marker_color=colors or ST.get().colors[0],
                           hovertemplate="%{x}<br>%{y:.2f} M reads<extra></extra>"))
    fig.update_yaxes(title="Assigned reads (millions)")
    return _layout(fig, "Reads per sample", height=360)


def pca(scores: pd.DataFrame, variance: pd.Series, samples: pd.DataFrame | None = None,
        color_by: str | None = None, shape_by: str | None = None, x: str = "PC1", y: str = "PC2",
        label: bool = False) -> go.Figure:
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
            x=sub[x], y=sub[y], mode="markers+text" if label else "markers", name=name,
            text=sub["sample"] if label else None, textposition="top center",
            marker=dict(size=_ps(12), color=cmap[c], symbol=smap[sh], line=dict(width=1, color="white")),
            customdata=sub["sample"], hovertemplate="%{customdata}<extra>" + name + "</extra>",
        ))
    fig.update_xaxes(title=f"{x} ({variance[x] * 100:.1f}%)", zeroline=False)
    fig.update_yaxes(title=f"{y} ({variance[y] * 100:.1f}%)", zeroline=False)
    return _layout(fig, "Sample similarity (PCA)", height=480)


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    order = _cluster_order(corr.values)
    c = corr.iloc[order, order]
    fig = go.Figure(go.Heatmap(z=c.values, x=c.columns, y=c.index, colorscale=ST.get().sequential
                               if ST.get().sequential != "viridis" else "Blues", zmax=1,
                               colorbar=dict(title="r"),
                               hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, "Sample correlation", height=max(400, 22 * len(c) + 120))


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
                   char_w: float = 0.011) -> np.ndarray:
    """Label positions (data coordinates) that avoid each other and the points."""
    pad_x = (all_x.max() - all_x.min()) * 0.04 or 1
    pad_y = (all_y.max() - all_y.min()) * 0.06 or 1
    xlim = (float(all_x.min() - pad_x), float(all_x.max() + pad_x))
    ylim = (float(all_y.min() - pad_y), float(all_y.max() + pad_y))
    ls = ST.get().label_size
    return repel(x.values, y.values, texts, xlim=xlim, ylim=ylim, obstacles=(all_x.values, all_y.values),
                 char_w=char_w * ls / 0.85, line_h=0.035 * ls / 0.85)


def highlight_colors(names: list[str]) -> dict[str, str]:
    """Colours for highlighted gene lists: the palette, skipping colours too close to up/down."""
    s = ST.get()
    pal = [c for c in s.colors if c.lower() not in (s.up.lower(), s.down.lower())] or s.colors
    pal = [ST.HIGHLIGHT_COLOR, *pal]
    return {n: pal[i % len(pal)] for i, n in enumerate(names)}


def _de_scatter(d: pd.DataFrame, xcol: str, ycol: str, hover: str, title: str, xlab: str, ylab: str,
                n_labels: int, labels: list[str] | None, highlight: Mapping[str, list[str]] | None,
                alpha: float, lfc: float, label_highlight: bool, dim_others: bool, height: int,
                column: str) -> go.Figure:
    fig = go.Figure()
    hl_ids = set().union(*map(set, highlight.values())) if highlight else set()
    for cls, color in (("Not significant", NS), ("Down", down()), ("Up", up())):
        sub = d[d["cls"] == cls]
        op = 0.6 if cls == "Not significant" else 0.85
        if dim_others and hl_ids:
            op = 0.25
        fig.add_trace(go.Scattergl(
            x=sub[xcol], y=sub[ycol], mode="markers", name=f"{cls} ({len(sub)})",
            marker=dict(size=_ps(5 if cls == "Not significant" else 6), color=color, opacity=op),
            text=sub["gene_name"],
            customdata=np.stack([sub["padj"].fillna(1), sub["baseMean"], sub.index.values], axis=-1),
            hovertemplate=hover,
        ))
    if highlight:
        cols = highlight_colors(list(highlight))
        for name, ids in highlight.items():
            sub = d.loc[[i for i in ids if i in d.index]]
            fig.add_trace(go.Scattergl(
                x=sub[xcol], y=sub[ycol], mode="markers", name=f"{name} ({len(sub)})",
                marker=dict(size=_ps(8), color=cols[name], line=dict(width=0.8, color="#222")),
                text=sub["gene_name"],
                customdata=np.stack([sub["padj"].fillna(1), sub["baseMean"], sub.index.values], axis=-1),
                hovertemplate=hover,
            ))
    extra = list(labels or [])
    if highlight and label_highlight:
        extra += [i for ids in highlight.values() for i in ids][:200]
    lab = top_labels(d, alpha, lfc, n_labels, extra, column)
    if len(lab):
        pos = scatter_labels(d.loc[lab.index, xcol], d.loc[lab.index, ycol], list(lab["gene_name"]),
                             d[xcol], d[ycol])
        fs = ST.get().font_size * ST.get().label_size
        for (gid, r), (tx, ty) in zip(lab.iterrows(), pos, strict=True):
            fig.add_annotation(x=d.loc[gid, xcol], y=d.loc[gid, ycol], ax=tx, ay=ty, axref="x", ayref="y",
                               text=r["gene_name"], showarrow=True, arrowhead=0, arrowwidth=0.7,
                               arrowcolor="#555", font=dict(size=fs), bgcolor="rgba(255,255,255,0.6)")
    fig.update_xaxes(title=xlab)
    fig.update_yaxes(title=ylab)
    return _layout(fig, title, height=height, dragmode="lasso")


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
    fig = _de_scatter(d, column, "nlp", hover, title or "Volcano plot", "log2 fold change", "-log10 p-value",
                      n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others, 540, column)
    if lfc > 0:
        fig.add_vline(x=lfc, line=dict(color="#999", dash="dot", width=1))
        fig.add_vline(x=-lfc, line=dict(color="#999", dash="dot", width=1))
    return fig


def ma_plot(table: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0, title: str = "",
            n_labels: int = 0, labels: list[str] | None = None,
            highlight: Mapping[str, list[str]] | None = None, label_highlight: bool = True,
            dim_others: bool = False, column: str = "log2FoldChange") -> go.Figure:
    d = table.dropna(subset=["pvalue", column]).copy()
    d["cls"] = _de_classes(d, alpha, lfc, column)
    d["lbm"] = np.log10(d["baseMean"] + 1)
    hover = "<b>%{text}</b><br>log2FC %{y:.2f}<br>padj %{customdata[0]:.2e}<br>mean count %{customdata[1]:.0f}<extra></extra>"
    fig = _de_scatter(d, "lbm", column, hover, title or "MA plot", "log10 mean normalised count",
                      "log2 fold change", n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others,
                      480, column)
    fig.add_hline(y=0, line=dict(color="#666", width=1))
    if lfc > 0:
        for v in (lfc, -lfc):
            fig.add_hline(y=v, line=dict(color="#999", dash="dot", width=1))
    return fig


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


def heat_range(hm: HeatmapData, clip: float = 2.5) -> tuple[float | None, float | None, float | None, str]:
    """(zmin, zmax, zmid, colormap) for a heatmap scale."""
    s = ST.get()
    if hm.scale == "zscore":
        return -clip, clip, 0.0, s.diverging
    if hm.scale == "centered":
        m = float(np.nanquantile(np.abs(hm.values.values), 0.98)) or 1.0
        return -m, m, 0.0, s.diverging
    return None, float(np.nanquantile(hm.values.values, 0.99)), None, s.sequential


def heatmap(hm: HeatmapData, samples: pd.DataFrame | None = None, annotate: list[str] | None = None,
            title: str = "", clip: float = 2.5, show_names: bool | None = None) -> go.Figure:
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
                             zmid=zmid, colorbar=dict(title=cbt, len=0.4, y=0.25, x=1.0, xanchor="left",
                                                      xpad=110 if (n <= 100 if show_names is None else show_names)
                                                      else 10),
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
    for i in range(n_ann):
        fig.update_yaxes(showticklabels=True, side="left", ticks="", row=i + 1, col=mc, tickfont=dict(size=10))
        fig.update_xaxes(ticks="", row=i + 1, col=mc)
    fig = _layout(fig, title or "Heatmap", height=int(total + 200))
    names_on = n <= 100 if show_names is None else show_names
    # group legend in one row above the heatmap, out of the way of gene names and the colour bar
    fig.update_layout(legend=dict(orientation="h", x=0, y=1.0, xanchor="left", yanchor="bottom", xref="paper",
                                  groupclick="toggleitem"),
                      margin=dict(t=110, r=150 if names_on else 90))
    return fig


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


def gene_panel(normalized: pd.DataFrame, gene_ids: list[str], gene_names: Mapping[str, str] | pd.Series,
               samples: pd.DataFrame, group_by: str, kind: str = "Box + points", log: bool = True,
               padj: Mapping[str, float] | None = None, pair: tuple[str, str] | None = None,
               ncols: int = 4, order: list[str] | None = None) -> go.Figure:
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
                                         marker=dict(color=cmap[lvl], size=_ps(7), line=dict(width=0.5, color="white")),
                                         text=vals.index, hovertemplate="%{text}<br>%{y:.1f}<extra></extra>",
                                         showlegend=False, legendgroup=lvl), row=r, col=c)
        fig.update_yaxes(type="log" if log else "linear", dtick="D2" if log else None, row=r, col=c)
    fig.update_yaxes(title="Normalised count", col=1)
    if kind.startswith("Bar"):
        fig.update_layout(barmode="overlay")
    fig = _layout(fig, "", height=max(340, 310 * nr), showlegend=len(ids) > 1)
    fig.update_layout(margin=dict(t=70))
    return fig


def gene_expression(normalized: pd.DataFrame, gene_id: str, gene_name: str, samples: pd.DataFrame,
                    group_by: str, kind: str = "Box + points", log: bool = True, padj: float | None = None,
                    pair: tuple[str, str] | None = None) -> go.Figure:
    fig = gene_panel(normalized, [gene_id], {gene_id: gene_name}, samples, group_by, kind, log,
                     {gene_id: padj} if padj is not None else None, pair, ncols=1)
    fig.update_layout(height=400, showlegend=False)
    return fig


# --------------------------------------------------------------------------- comparisons

def upset(inter: pd.DataFrame, set_sizes: Mapping[str, int], title: str = "") -> go.Figure:
    """UpSet plot: bars = genes in exactly that combination of comparisons; dots show the combination."""
    names = list(set_sizes)
    fig = make_subplots(rows=2, cols=2, shared_xaxes="columns", shared_yaxes="rows",
                        row_heights=[0.62, 0.38], column_widths=[0.22, 0.78],
                        vertical_spacing=0.02, horizontal_spacing=0.01)
    s = ST.get()
    xs = list(range(len(inter)))
    fig.add_trace(go.Bar(x=xs, y=inter["size"], marker_color="#333", text=inter["size"], textposition="outside",
                         customdata=inter["label"], hovertemplate="%{customdata}<br>%{y} genes<extra></extra>",
                         showlegend=False), row=1, col=2)
    for j, n in enumerate(names):
        on = inter[n].values.astype(bool)
        fig.add_trace(go.Scatter(x=xs, y=[j] * len(xs), mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=_ps(11), color=np.where(on, "#222", "#ddd"))), row=2, col=2)
    for i, r in inter.iterrows():
        ys = [j for j, n in enumerate(names) if r[n]]
        if len(ys) > 1:
            fig.add_trace(go.Scatter(x=[i, i], y=[min(ys), max(ys)], mode="lines", line=dict(color="#222", width=2),
                                     showlegend=False, hoverinfo="skip"), row=2, col=2)
    fig.add_trace(go.Bar(y=list(range(len(names))), x=[set_sizes[n] for n in names], orientation="h",
                         marker_color=[s.colors[i % len(s.colors)] for i in range(len(names))],
                         hovertemplate="%{x} genes<extra></extra>", showlegend=False), row=2, col=1)
    fig.update_xaxes(autorange="reversed", title="Set size", row=2, col=1)
    fig.update_yaxes(tickvals=list(range(len(names))), ticktext=names, row=2, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=2)
    fig.update_xaxes(showticklabels=False, row=2, col=2)
    fig.update_xaxes(showticklabels=False, row=1, col=2)
    fig.update_yaxes(title="Genes in intersection", showticklabels=True, row=1, col=2)
    fig.update_yaxes(range=[0, float(inter["size"].max()) * 1.18], row=1)  # room for the bar labels
    fig.update_xaxes(visible=False, row=1, col=1)
    fig.update_yaxes(visible=False, row=1, col=1)
    return _layout(fig, title or "Overlap between comparisons (UpSet)", height=max(460, 320 + 28 * len(names)))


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


def venn(counts: Mapping[tuple[str, ...], int], names: list[str], title: str = "") -> go.Figure:
    n = len(names)
    s = ST.get()
    fig = go.Figure()
    for i, nm in enumerate(names):
        cx, cy = VENN_POS[n][i]
        col = s.colors[i % len(s.colors)]
        fig.add_shape(type="circle", x0=cx - 1, x1=cx + 1, y0=cy - 1, y1=cy + 1, line=dict(color=col, width=2),
                      fillcolor=col, opacity=0.25)
        fig.add_annotation(x=cx * 1.9, y=cy + (1.15 if cy >= 0 else -1.15), text=f"<b>{nm}</b>", showarrow=False,
                           font=dict(color=col))
    for combo, c in counts.items():
        idx = tuple(names.index(x) for x in combo)
        x, y = _venn_label_pos(idx, n)
        fig.add_annotation(x=x, y=y, text=f"{c:,}", showarrow=False, font=dict(size=s.font_size * 1.1))
    fig.update_xaxes(visible=False, range=[-2.4, 2.4])
    fig.update_yaxes(visible=False, range=[-2.0, 2.2], scaleanchor="x")
    return _layout(fig, title or "Shared genes (Venn)", height=480)


FC_CATS = ("Neither", "First only", "Second only", "Both")


def fc_scatter(m: pd.DataFrame, name_a: str, name_b: str, n_labels: int = 10, labels: list[str] | None = None,
               title: str = "") -> go.Figure:
    """log2FC in comparison A vs comparison B, coloured by where the gene is significant."""
    s = ST.get()
    colors = {"Neither": NS, "First only": s.colors[0], "Second only": s.colors[1 % len(s.colors)],
              "Both": s.colors[3 % len(s.colors)]}
    names = {"Neither": "Neither", "First only": f"Only {name_a}", "Second only": f"Only {name_b}", "Both": "Both"}
    fig = go.Figure()
    for cat in FC_CATS:
        sub = m[m["category"] == cat]
        fig.add_trace(go.Scattergl(x=sub["lfc_a"], y=sub["lfc_b"], mode="markers", name=f"{names[cat]} ({len(sub)})",
                                   marker=dict(size=_ps(4 if cat == "Neither" else 6), color=colors[cat],
                                               opacity=0.5 if cat == "Neither" else 0.85),
                                   text=sub["gene_name"], customdata=sub.index.values,
                                   hovertemplate="<b>%{text}</b><br>A %{x:.2f}<br>B %{y:.2f}<extra></extra>"))
    lim = float(np.nanmax(np.abs(m[["lfc_a", "lfc_b"]].values))) if len(m) else 1
    fig.add_shape(type="line", x0=-lim, y0=-lim, x1=lim, y1=lim, line=dict(color="#aaa", dash="dot", width=1))
    fig.add_hline(y=0, line=dict(color="#ccc", width=1))
    fig.add_vline(x=0, line=dict(color="#ccc", width=1))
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
                               showarrow=True, arrowhead=0, arrowwidth=0.7, arrowcolor="#555",
                               font=dict(size=s.font_size * s.label_size), bgcolor="rgba(255,255,255,0.6)")
    fig.update_xaxes(title=f"log2FC {name_a}")
    fig.update_yaxes(title=f"log2FC {name_b}")
    return _layout(fig, title or "Fold change vs fold change", height=540, dragmode="lasso")


# --------------------------------------------------------------------------- enrichment

def _short(term: str, n: int = 60) -> str:
    return term if len(term) <= n else term[: n - 1] + "…"


ORA_X = {"gene_ratio": "Gene ratio", "neg_log10_padj": "-log10 adjusted p", "odds_ratio": "Odds ratio",
         "combined_score": "Combined score", "n_overlap": "Genes in term"}


def _ora_prepare(table: pd.DataFrame) -> pd.DataFrame:
    d = table.copy()
    d["neg_log10_padj"] = -np.log10(d["padj"].clip(lower=1e-300))
    return d


def ora_dotplot(table: pd.DataFrame, top: int = 15, title: str = "", x: str = "gene_ratio",
                label_len: int = 60) -> go.Figure:
    d = _ora_prepare(table).head(top).iloc[::-1]
    fig = go.Figure(go.Scatter(
        x=d[x], y=[_short(t, label_len) for t in d["term"]], mode="markers",
        marker=dict(size=np.clip(d["n_overlap"], 3, None) ** 0.5 * 5 * ST.get().point_size,
                    color=d["neg_log10_padj"], colorscale=ST.get().sequential,
                    colorbar=dict(title="-log10 padj"), line=dict(width=0.5, color="#333")),
        customdata=np.stack([d["overlap"], d["padj"], d["genes"]], axis=-1),
        hovertemplate="%{y}<br>overlap %{customdata[0]}<br>padj %{customdata[1]:.2e}<extra></extra>",
    ))
    fig.update_xaxes(title=ORA_X.get(x, x))
    return _layout(fig, title or "Enriched terms", height=max(360, 26 * len(d) + 120))


def ora_barplot(table: pd.DataFrame, top: int = 15, title: str = "", x: str = "neg_log10_padj",
                label_len: int = 60) -> go.Figure:
    d = _ora_prepare(table).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d[x], y=[_short(t, label_len) for t in d["term"]], orientation="h",
        marker=dict(color=d["neg_log10_padj"], colorscale=ST.get().sequential, colorbar=dict(title="-log10 padj")),
        text=d["n_overlap"], textposition="inside",
        customdata=np.stack([d["overlap"], d["padj"]], axis=-1),
        hovertemplate="%{y}<br>overlap %{customdata[0]}<br>padj %{customdata[1]:.2e}<extra></extra>",
    ))
    fig.update_xaxes(title=ORA_X.get(x, x))
    return _layout(fig, title or "Enriched terms", height=max(360, 26 * len(d) + 120))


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
    fig = go.Figure(go.Scatter(
        x=d["list"], y=[_short(t, label_len) for t in d["term"]], mode="markers",
        marker=dict(size=np.clip(d["gene_ratio"].astype(float), 0.005, None) ** 0.5 * 60 * ST.get().point_size,
                    color=-np.log10(d["padj"].astype(float).clip(lower=1e-300)), colorscale=ST.get().sequential,
                    colorbar=dict(title="-log10 padj"), line=dict(width=0.5, color="#333")),
        customdata=np.stack([d["padj"], d["n"]], axis=-1) if len(d) else None,
        hovertemplate="%{y}<br>%{x}<br>padj %{customdata[0]:.2e} · %{customdata[1]} genes<extra></extra>",
    ))
    fig.update_yaxes(categoryorder="array", categoryarray=[_short(t, label_len) for t in terms][::-1])
    fig.update_xaxes(title="")
    return _layout(fig, title or "Enrichment by gene list", height=max(380, 24 * len(terms) + 140))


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
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#c9ccd1", width=1), hoverinfo="skip",
                             showlegend=False))
    size_col = "n_overlap" if "n_overlap" in t.columns else "size"
    sizes = np.clip(pd.to_numeric(t[size_col], errors="coerce").fillna(5).values, 3, None) ** 0.5 * 4 * ST.get().point_size
    if color == "NES":
        cvals = t["NES"].values
        cs, cmid, ctitle = ST.get().diverging, 0, "NES"
    else:
        pcol = "padj" if "padj" in t.columns else "fdr"
        cvals = -np.log10(t[pcol].astype(float).clip(lower=1e-300)).values
        cs, cmid, ctitle = ST.get().sequential, None, f"-log10 {pcol}"
    fig.add_trace(go.Scatter(
        x=pos[:, 0], y=pos[:, 1], mode="markers+text", text=[_short(x, label_len) for x in sim.index],
        textposition="top center", textfont=dict(size=ST.get().font_size * 0.7),
        marker=dict(size=sizes, color=cvals, colorscale=cs, cmid=cmid, colorbar=dict(title=ctitle),
                    line=dict(width=0.6, color="#333")),
        customdata=list(sim.index), hovertemplate="%{customdata}<extra></extra>", showlegend=False))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, title or "Enrichment map", height=620)


def gene_concept_heatmap(m: pd.DataFrame, title: str = "", label_len: int = 50) -> go.Figure:
    """Terms x genes; cell colour = log2FC of the gene where it belongs to the term."""
    lim = float(np.nanmax(np.abs(m.values))) if np.isfinite(m.values).any() else 1
    fig = go.Figure(go.Heatmap(z=m.values, x=list(m.columns), y=[_short(t, label_len) for t in m.index],
                               colorscale=ST.get().diverging, zmid=0, zmin=-lim, zmax=lim,
                               colorbar=dict(title="log2FC"), hoverongaps=False,
                               hovertemplate="%{x}<br>%{y}<br>log2FC %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-60, tickfont=dict(size=ST.get().font_size * 0.75))
    fig.update_layout(plot_bgcolor="#f4f5f7")
    return _layout(fig, title or "Genes in top terms", height=max(360, 24 * len(m) + 180))


def gsea_bar(table: pd.DataFrame, top: int = 10, title: str = "", label_len: int = 60) -> go.Figure:
    d = table.dropna(subset=["NES"])
    up_ = d[d["NES"] > 0].sort_values("fdr").head(top)
    dn = d[d["NES"] < 0].sort_values("fdr").head(top)
    d = pd.concat([up_, dn]).sort_values("NES")
    fig = go.Figure(go.Bar(
        x=d["NES"], y=[_short(t, label_len) for t in d["term"]], orientation="h",
        marker_color=[up() if v > 0 else down() for v in d["NES"]],
        marker_opacity=[1.0 if f < 0.25 else 0.4 for f in d["fdr"]],
        customdata=d["fdr"], hovertemplate="%{y}<br>NES %{x:.2f}<br>FDR %{customdata:.3f}<extra></extra>",
    ))
    fig.update_xaxes(title="Normalised enrichment score (faded: FDR ≥ 0.25)")
    return _layout(fig, title or "GSEA", height=max(360, 24 * len(d) + 120))


def _le_count(t: pd.DataFrame) -> pd.Series:
    if "leading_edge" not in t.columns:
        return pd.Series(5, index=t.index)
    return t["leading_edge"].astype(str).map(lambda s: len([x for x in s.split(";") if x]))


def gsea_dotplot(table: pd.DataFrame, top: int = 10, title: str = "", label_len: int = 60) -> go.Figure:
    """Top terms per direction: x = NES, colour = FDR, size = leading-edge genes."""
    d = table.dropna(subset=["NES"])
    d = pd.concat([d[d["NES"] > 0].sort_values("fdr").head(top), d[d["NES"] < 0].sort_values("fdr").head(top)])
    d = d.sort_values("NES")
    le = _le_count(d)
    fig = go.Figure(go.Scatter(
        x=d["NES"], y=[_short(t, label_len) for t in d["term"]], mode="markers",
        marker=dict(size=np.clip(le, 1, None) ** 0.5 * 4 * ST.get().point_size,
                    color=-np.log10(d["fdr"].clip(lower=1e-4)), colorscale=ST.get().sequential,
                    colorbar=dict(title="-log10 FDR"), line=dict(width=0.5, color="#333")),
        customdata=np.stack([d["fdr"], le], axis=-1),
        hovertemplate="%{y}<br>NES %{x:.2f}<br>FDR %{customdata[0]:.3f}<br>%{customdata[1]} leading-edge genes"
                      "<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="#999", width=1))
    fig.update_xaxes(title="NES")
    return _layout(fig, title or "GSEA", height=max(360, 24 * len(d) + 120))


def gsea_curve(res: list[float], hits: list[int], n_genes: int, term: str, nes: float, fdr: float,
               ranking: pd.Series | None = None) -> go.Figure:
    """Classic enrichment plot: running score, gene hits and (if given) the ranked metric."""
    return gsea_curves({term: {"res": res, "hits": hits}}, n_genes, {term: (nes, fdr)}, ranking)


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
        name = f"{_short(term, 50)} (NES {nes:.2f}, FDR {fdr:.3g})"
        fig.add_trace(go.Scatter(x=np.arange(len(cv["res"])), y=cv["res"], mode="lines", line=dict(color=col, width=2),
                                 name=name, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=cv["hits"], y=[k] * len(cv["hits"]), mode="markers", showlegend=False,
                                 hoverinfo="skip", marker=dict(symbol="line-ns", size=12,
                                                               line=dict(width=1, color=col))), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="#999", width=1), row=1, col=1)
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
        ttl = title or f"{_short(term, 80)}<br><sup>NES {nes:.2f} · FDR {fdr:.3g}</sup>"
        fig = _layout(fig, ttl, height=460, showlegend=False)
    else:
        fig = _layout(fig, title or "Enrichment plots", height=480 + 20 * len(curves))
        fig.update_layout(legend=dict(orientation="h", y=-0.2, x=0))
    return fig


def gsea_ridge(table: pd.DataFrame, ranking: pd.Series, top: int = 10, title: str = "", label_len: int = 50,
               core_only: bool = True) -> go.Figure:
    """Distribution of the ranking metric of each term's (leading-edge) genes, as horizontal violins."""
    from labseq.analysis.terms import term_genes

    d = table.dropna(subset=["NES"]).sort_values("fdr").head(top).sort_values("NES")
    rk = pd.Series(ranking.values, index=ranking.index.astype(str).str.upper())
    genes = term_genes(d) if core_only else {}
    fig = go.Figure()
    for _, r in d.iterrows():
        gs = genes.get(r["term"]) or set()
        vals = rk.reindex([g.upper() for g in gs]).dropna()
        col = up() if r["NES"] > 0 else down()
        fig.add_trace(go.Violin(x=vals, y=[_short(r["term"], label_len)] * len(vals), orientation="h", side="positive",
                                line_color=col, fillcolor=col, opacity=0.6, points=False, width=1.6,
                                name=_short(r["term"], label_len), showlegend=False,
                                hovertemplate=f"{r['term']}<br>NES {r['NES']:.2f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="#999", width=1))
    fig.update_xaxes(title="Rank metric of leading-edge genes")
    return _layout(fig, title or "Leading-edge gene distributions", height=max(380, 34 * len(d) + 140))
