"""Interactive figures (Plotly) shown in the app and embedded in HTML reports.

Every function here has a matplotlib twin in :mod:`labseq.static_plots` with the same
arguments, used for SVG/PDF/PNG export.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

UP = "#c8443b"
DOWN = "#2f6fb0"
NS = "#b9bcc2"
GROUP_COLORS = ["#2f6fb0", "#e08a2c", "#3a9a6a", "#c8443b", "#7b5ea7", "#8c6d4f", "#d36fa8", "#6f7782",
                "#a9a23a", "#33a7b5"]
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "cross", "star", "hexagon"]
FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#2b2f36")


def _layout(fig: go.Figure, title: str = "", height: int = 460, **kw) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15)) if title else None,
        template="simple_white", font=FONT, height=height, margin=dict(l=60, r=20, t=50 if title else 20, b=50),
        legend=dict(bgcolor="rgba(255,255,255,0.8)"), **kw,
    )
    return fig


def group_colors(values: pd.Series) -> dict[str, str]:
    levels = list(dict.fromkeys(values.astype(str)))
    return {lvl: GROUP_COLORS[i % len(GROUP_COLORS)] for i, lvl in enumerate(levels)}


# --------------------------------------------------------------------------- QC

def library_sizes(stats: pd.DataFrame, groups: pd.Series | None = None) -> go.Figure:
    colors = None
    if groups is not None:
        cmap = group_colors(groups)
        colors = [cmap[str(groups.get(s, ""))] if s in groups.index else NS for s in stats.index]
    fig = go.Figure(go.Bar(x=stats.index, y=stats["total_reads"] / 1e6, marker_color=colors or GROUP_COLORS[0],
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
            marker=dict(size=12, color=cmap[c], symbol=smap[sh], line=dict(width=1, color="white")),
            customdata=sub["sample"], hovertemplate="%{customdata}<extra>" + name + "</extra>",
        ))
    fig.update_xaxes(title=f"{x} ({variance[x] * 100:.1f}%)", zeroline=False)
    fig.update_yaxes(title=f"{y} ({variance[y] * 100:.1f}%)", zeroline=False)
    return _layout(fig, "Sample similarity (PCA)", height=480)


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    order = _cluster_order(corr.values)
    c = corr.iloc[order, order]
    fig = go.Figure(go.Heatmap(z=c.values, x=c.columns, y=c.index, colorscale="Blues", zmax=1,
                               colorbar=dict(title="r"),
                               hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, "Sample correlation", height=max(400, 22 * len(c) + 120))


def _cluster_order(x: np.ndarray) -> list[int]:
    if x.shape[0] < 3:
        return list(range(x.shape[0]))
    from scipy.cluster.hierarchy import leaves_list, linkage

    return list(leaves_list(linkage(x, method="average", metric="euclidean")))


# --------------------------------------------------------------------------- DE

def _de_classes(table: pd.DataFrame, alpha: float, lfc: float) -> pd.Series:
    sig = (table["padj"] < alpha) & (table["log2FoldChange"].abs() >= lfc)
    cls = pd.Series("Not significant", index=table.index)
    cls[sig & (table["log2FoldChange"] > 0)] = "Up"
    cls[sig & (table["log2FoldChange"] < 0)] = "Down"
    return cls


def top_labels(table: pd.DataFrame, alpha: float, lfc: float, n: int = 10,
               extra: list[str] | None = None) -> pd.DataFrame:
    cls = _de_classes(table, alpha, lfc)
    sig = table[cls != "Not significant"].sort_values("pvalue")
    lab = sig.head(n)
    if extra:
        hits = table[table["gene_name"].str.upper().isin([g.upper() for g in extra])]
        lab = pd.concat([lab, hits])
    return lab[~lab.index.duplicated()]


def neg_log10_p(p: pd.Series) -> pd.Series:
    """-log10(p) with p = 0 (below float precision) drawn just above the smallest non-zero p."""
    pos = p[p > 0]
    floor = pos.min() / 10 if len(pos) else 1e-300
    return -np.log10(p.clip(lower=floor))


def volcano(table: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0, title: str = "",
            n_labels: int = 10, highlight: list[str] | None = None) -> go.Figure:
    d = table.dropna(subset=["pvalue"]).copy()
    d["nlp"] = neg_log10_p(d["pvalue"])
    d["cls"] = _de_classes(d, alpha, lfc)
    fig = go.Figure()
    for cls, color in (("Not significant", NS), ("Down", DOWN), ("Up", UP)):
        sub = d[d["cls"] == cls]
        fig.add_trace(go.Scattergl(
            x=sub["log2FoldChange"], y=sub["nlp"], mode="markers", name=f"{cls} ({len(sub)})",
            marker=dict(size=5 if cls == "Not significant" else 6, color=color, opacity=0.6 if cls == "Not significant" else 0.85),
            text=sub["gene_name"], customdata=np.stack([sub["padj"].fillna(1), sub["baseMean"]], axis=-1),
            hovertemplate="<b>%{text}</b><br>log2FC %{x:.2f}<br>padj %{customdata[0]:.2e}"
                          "<br>mean count %{customdata[1]:.0f}<extra></extra>",
        ))
    lab = top_labels(d, alpha, lfc, n_labels, highlight)
    for i, (gid, r) in enumerate(lab.iterrows()):
        fig.add_annotation(x=r["log2FoldChange"], y=d.loc[gid, "nlp"], text=r["gene_name"],
                           showarrow=True, arrowhead=0, arrowwidth=0.8, arrowcolor="#555",
                           ax=[0, 30, -30, 20, -20][i % 5], ay=[-20, -32, -32, -44, -44][i % 5],
                           font=dict(size=11), bgcolor="rgba(255,255,255,0.7)")
    fig.add_vline(x=lfc, line=dict(color="#999", dash="dot", width=1))
    fig.add_vline(x=-lfc, line=dict(color="#999", dash="dot", width=1))
    fig.update_xaxes(title="log2 fold change")
    fig.update_yaxes(title="-log10 p-value")
    return _layout(fig, title or "Volcano plot", height=520)


def ma_plot(table: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0, title: str = "") -> go.Figure:
    d = table.dropna(subset=["pvalue"]).copy()
    d["cls"] = _de_classes(d, alpha, lfc)
    fig = go.Figure()
    for cls, color in (("Not significant", NS), ("Down", DOWN), ("Up", UP)):
        sub = d[d["cls"] == cls]
        fig.add_trace(go.Scattergl(x=np.log10(sub["baseMean"] + 1), y=sub["log2FoldChange"], mode="markers",
                                   name=cls, text=sub["gene_name"],
                                   marker=dict(size=5, color=color, opacity=0.7),
                                   hovertemplate="<b>%{text}</b><br>log2FC %{y:.2f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="#666", width=1))
    fig.update_xaxes(title="log10 mean normalised count")
    fig.update_yaxes(title="log2 fold change")
    return _layout(fig, title or "MA plot", height=460)


def zscore_rows(values: pd.DataFrame) -> pd.DataFrame:
    sd = values.std(axis=1).replace(0, np.nan)
    return values.sub(values.mean(axis=1), axis=0).div(sd, axis=0).fillna(0)


def expression_heatmap(values: pd.DataFrame, gene_names: pd.Series, samples: pd.DataFrame | None = None,
                       group_by: str | None = None, title: str = "") -> go.Figure:
    """Row z-scores of log-expression for the given genes; rows clustered, columns ordered by group."""
    z = zscore_rows(values)
    z = z.iloc[_cluster_order(z.values)]
    cols = list(z.columns)
    if samples is not None and group_by:
        g = samples[group_by].astype(str).reindex(cols)
        cols = list(g.sort_values(kind="stable").index)
    z = z[cols]
    labels = [gene_names.get(i, i) for i in z.index]
    fig = go.Figure(go.Heatmap(z=z.values, x=cols, y=labels, colorscale="RdBu_r", zmid=0, zmin=-2.5, zmax=2.5,
                               colorbar=dict(title="z-score"),
                               hovertemplate="%{y} · %{x}<br>z = %{z:.2f}<extra></extra>"))
    if samples is not None and group_by:
        g = samples[group_by].astype(str).reindex(cols)
        cmap = group_colors(g)
        for lvl, color in cmap.items():
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=lvl,
                                     marker=dict(color=color, size=10, symbol="square")))
        shapes = [dict(type="rect", xref="x", yref="paper", x0=i - 0.5, x1=i + 0.5, y0=1.0, y1=1.03,
                       fillcolor=cmap[g[c]], line=dict(width=0)) for i, c in enumerate(cols)]
        fig.update_layout(shapes=shapes, legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom",
                                                     xanchor="left"))
    fig.update_yaxes(autorange="reversed", showticklabels=len(labels) <= 80)
    fig = _layout(fig, title or "Top genes", height=max(420, min(14 * len(labels) + 160, 1400)))
    fig.update_layout(margin=dict(t=90))
    return fig


def gene_expression(normalized: pd.DataFrame, gene_id: str, gene_name: str, samples: pd.DataFrame,
                    group_by: str) -> go.Figure:
    v = normalized.loc[gene_id]
    g = samples[group_by].astype(str).reindex(v.index)
    cmap = group_colors(g)
    fig = go.Figure()
    for lvl in cmap:
        vals = v[g == lvl]
        fig.add_trace(go.Box(y=vals, name=lvl, boxpoints="all", jitter=0.4, pointpos=0, marker_color=cmap[lvl],
                             line=dict(width=1.2), fillcolor="rgba(0,0,0,0)", text=vals.index,
                             hovertemplate="%{text}<br>%{y:.1f}<extra></extra>"))
    fig.update_yaxes(title="Normalised count", type="log")
    return _layout(fig, gene_name, height=380, showlegend=False)


# --------------------------------------------------------------------------- enrichment

def _short(term: str, n: int = 60) -> str:
    return term if len(term) <= n else term[: n - 1] + "…"


def ora_dotplot(table: pd.DataFrame, top: int = 15, title: str = "") -> go.Figure:
    d = table.head(top).iloc[::-1]
    fig = go.Figure(go.Scatter(
        x=d["gene_ratio"], y=[_short(t) for t in d["term"]], mode="markers",
        marker=dict(size=np.clip(d["n_overlap"], 3, None) ** 0.5 * 5, color=-np.log10(d["padj"].clip(lower=1e-300)),
                    colorscale="Viridis", colorbar=dict(title="-log10 padj"), line=dict(width=0.5, color="#333")),
        customdata=np.stack([d["overlap"], d["padj"], d["genes"]], axis=-1),
        hovertemplate="%{y}<br>overlap %{customdata[0]}<br>padj %{customdata[1]:.2e}<extra></extra>",
    ))
    fig.update_xaxes(title="Gene ratio")
    return _layout(fig, title or "Enriched terms", height=max(360, 26 * len(d) + 120))


def gsea_bar(table: pd.DataFrame, top: int = 10, title: str = "") -> go.Figure:
    d = table.dropna(subset=["NES"])
    up = d[d["NES"] > 0].sort_values("fdr").head(top)
    dn = d[d["NES"] < 0].sort_values("fdr").head(top)
    d = pd.concat([up, dn]).sort_values("NES")
    fig = go.Figure(go.Bar(
        x=d["NES"], y=[_short(t) for t in d["term"]], orientation="h",
        marker_color=[UP if v > 0 else DOWN for v in d["NES"]],
        marker_opacity=[1.0 if f < 0.25 else 0.4 for f in d["fdr"]],
        customdata=d["fdr"], hovertemplate="%{y}<br>NES %{x:.2f}<br>FDR %{customdata:.3f}<extra></extra>",
    ))
    fig.update_xaxes(title="Normalised enrichment score (faded: FDR ≥ 0.25)")
    return _layout(fig, title or "GSEA", height=max(360, 24 * len(d) + 120))


def gsea_curve(res: list[float], hits: list[int], n_genes: int, term: str, nes: float, fdr: float) -> go.Figure:
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.03)
    fig.add_trace(go.Scatter(x=np.arange(len(res)), y=res, mode="lines", line=dict(color="#3a9a6a", width=2),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_hline(y=0, line=dict(color="#999", width=1), row=1, col=1)
    fig.add_trace(go.Scatter(x=hits, y=[0] * len(hits), mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(symbol="line-ns", size=14, line=dict(width=1, color="#222"))), row=2, col=1)
    fig.update_yaxes(title="Enrichment score", row=1, col=1)
    fig.update_yaxes(visible=False, row=2, col=1)
    fig.update_xaxes(title=f"Rank in gene list (n = {n_genes})", row=2, col=1)
    return _layout(fig, f"{_short(term, 80)}<br><sup>NES {nes:.2f} · FDR {fdr:.3g}</sup>", height=420)
