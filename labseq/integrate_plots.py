"""Figures for the Integrate page (interactive ``fn`` and publication ``s_fn`` twins with the same arguments)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from labseq import plots as P
from labseq import static_plots as S
from labseq import style as ST
from labseq.analysis.integrate import STATE_COLORS


def _beta_cols():
    s = ST.get()
    return {"up": s.up, "down": s.down, "static": "#9a9a9a"}


@ST.styled("compare", after=P._tag)
def beta_curves(res, name: str = "", title: str = "") -> go.Figure:
    """BETA: cumulative fraction of up / down / unchanged genes by the factor's regulatory potential rank."""
    cols = _beta_cols()
    fig = go.Figure()
    for k, c in res.curves.items():
        p = res.pvalues.get(k)
        lab = f"{k} ({res.n_genes.get(k, 0):,})" + (f", p = {p:.1e}" if p is not None and p == p else "")
        fig.add_trace(go.Scatter(x=c.index, y=c.to_numpy(), mode="lines", name=lab,
                                 line=dict(color=cols[k], width=2 if k != "static" else 1.4,
                                           dash="dash" if k == "static" else None)))
    fig.update_xaxes(title=f"Genes ranked by regulatory potential of {name}" if name else "Regulatory potential rank")
    fig.update_yaxes(title="Cumulative fraction of genes", range=[0, 1.02])
    return P._layout(fig, title or f"Is {name or 'it'} an activator or a repressor?", height=420)


@ST.styled("compare", after=S._finish)
def s_beta_curves(res, name="", title=""):
    cols = _beta_cols()
    fig, ax = S._subplots((4, 3))
    for k, c in res.curves.items():
        p = res.pvalues.get(k)
        lab = f"{k} ({res.n_genes.get(k, 0):,})" + (f", p = {p:.1e}" if p is not None and p == p else "")
        ax.plot(c.index, c.to_numpy(), color=cols[k], lw=1.4, ls="--" if k == "static" else "-", label=lab)
    ax.set_xlabel("Regulatory potential rank")
    ax.set_ylabel("Cumulative fraction of genes")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize="small")
    S._title(ax, title or f"Is {name or 'it'} an activator or a repressor?")
    return fig


def _state_color(name: str, i: int) -> str:
    return STATE_COLORS.get(name) or ST.get().colors[i % len(ST.get().colors)]


@ST.styled("compare", after=P._tag)
def state_sankey(trans: pd.DataFrame, a: str, b: str, title: str = "") -> go.Figure:
    """How regions change chromatin state from condition ``a`` (left) to ``b`` (right)."""
    left = list(dict.fromkeys(trans.sort_values("n", ascending=False)["from"]))
    right = list(dict.fromkeys(trans.sort_values("n", ascending=False)["to"]))
    labels = [f"{x} ({a})" for x in left] + [f"{x} ({b})" for x in right]
    colors = [_state_color(x, i) for i, x in enumerate(left)] + [_state_color(x, i) for i, x in enumerate(right)]
    src = [left.index(f) for f in trans["from"]]
    dst = [len(left) + right.index(t) for t in trans["to"]]
    link_col = [("rgba(150,150,150,0.25)" if f == t else "rgba(230,120,40,0.45)") for f, t in
                zip(trans["from"], trans["to"], strict=True)]
    fig = go.Figure(go.Sankey(node=dict(label=labels, color=colors, pad=12, thickness=14),
                              link=dict(source=src, target=dst, value=trans["n"].tolist(), color=link_col)))
    return P._layout(fig, title or f"Chromatin states: {a} → {b}", height=max(420, 26 * max(len(left), len(right))))


@ST.styled("compare", after=S._finish)
def s_state_sankey(trans, a, b, title=""):
    """Static version: stacked bars of each starting state split by its end state."""
    piv = trans.pivot_table(index="from", columns="to", values="n", aggfunc="sum", fill_value=0)
    piv = piv.loc[piv.sum(axis=1).sort_values().index]
    fig, ax = S._subplots((5, max(2.2, 0.35 * len(piv) + 1)))
    left = np.zeros(len(piv))
    for i, col in enumerate(piv.columns):
        ax.barh(range(len(piv)), piv[col], left=left, color=_state_color(col, i), label=col, lw=0)
        left += piv[col].to_numpy()
    ax.set_yticks(range(len(piv)), list(piv.index))
    ax.set_xlabel(f"Regions (state in {a}, coloured by state in {b})")
    ax.legend(frameon=False, fontsize="x-small", bbox_to_anchor=(1, 1), loc="upper left", title=b)
    S._title(ax, title or f"Chromatin states: {a} → {b}")
    return fig


@ST.styled("compare", after=P._tag)
def state_bars(states: pd.DataFrame, conds: list[str], title: str = "") -> go.Figure:
    fig = go.Figure()
    names = list(dict.fromkeys(v for c in conds for v in states[f"state {c}"]))
    for i, n in enumerate(names):
        fig.add_trace(go.Bar(x=conds, y=[int((states[f"state {c}"] == n).sum()) for c in conds], name=n,
                             marker_color=_state_color(n, i)))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Regions")
    return P._layout(fig, title or "Chromatin states per condition", height=400)


@ST.styled("compare", after=S._finish)
def s_state_bars(states, conds, title=""):
    names = list(dict.fromkeys(v for c in conds for v in states[f"state {c}"]))
    fig, ax = S._subplots((max(2.5, 1.0 * len(conds) + 2), 3))
    bottom = np.zeros(len(conds))
    for i, n in enumerate(names):
        y = np.array([int((states[f"state {c}"] == n).sum()) for c in conds])
        ax.bar(conds, y, bottom=bottom, color=_state_color(n, i), label=n)
        bottom += y
    ax.set_ylabel("Regions")
    ax.legend(frameon=False, fontsize="x-small", bbox_to_anchor=(1, 1), loc="upper left")
    S._title(ax, title or "Chromatin states per condition")
    return fig


def _layout_network(edges: pd.DataFrame, seed: int = 1):
    import networkx as nx

    g = nx.Graph()
    for r in edges.itertuples(index=False):
        g.add_edge(("tf", r.tf), ("gene", r.gene))
    pos = nx.spring_layout(g, seed=seed, k=1.2 / max(np.sqrt(g.number_of_nodes()), 1))
    return g, pos


@ST.styled("compare", after=P._tag)
def tf_network(edges: pd.DataFrame, tf_lfc: Mapping[str, float] | None = None, title: str = "") -> go.Figure:
    """TF -> target network: diamonds = TF motifs (size = number of targets), circles = genes coloured by
    their RNA change."""
    s = ST.get()
    if edges.empty:
        return P.placeholder(ValueError("No TF-target links with these settings."))
    g, pos = _layout_network(edges)
    ex, ey = [], []
    for u, v in g.edges():
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=ST.faint(), width=0.6), hoverinfo="skip",
                               showlegend=False))
    genes = [n for n in g.nodes if n[0] == "gene"]
    lfc = edges.drop_duplicates("gene").set_index("gene")["rna_lfc"]
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in genes], y=[pos[n][1] for n in genes], mode="markers",
                             marker=dict(size=8 * s.point_size, color=[lfc.get(n[1], 0) for n in genes],
                                         colorscale=s.div_scale, cmid=0, colorbar=dict(title="RNA log2FC"),
                                         line=dict(width=0.4, color=ST.ink())),
                             text=[n[1] for n in genes], name="genes",
                             hovertemplate="%{text}<br>RNA log2FC %{marker.color:.2f}<extra></extra>"))
    tfs = [n for n in g.nodes if n[0] == "tf"]
    deg = dict(g.degree())
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in tfs], y=[pos[n][1] for n in tfs], mode="markers+text",
                             marker=dict(symbol="diamond", size=[10 + 2.5 * np.sqrt(deg[n]) for n in tfs],
                                         color=s.colors[1 % len(s.colors)], line=dict(width=0.6, color=ST.ink())),
                             text=[n[1] for n in tfs], textposition="top center", name="TF motifs",
                             customdata=[deg[n] for n in tfs],
                             hovertemplate="%{text}<br>%{customdata} target genes<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return P._layout(fig, title or "TF → target genes", height=620)


@ST.styled("compare", after=S._finish)
def s_tf_network(edges, tf_lfc=None, title=""):
    s = ST.get()
    fig, ax = S._subplots((6, 5))
    if edges.empty:
        ax.text(0.5, 0.5, "No TF-target links", ha="center")
        ax.set_axis_off()
        return fig
    g, pos = _layout_network(edges)
    for u, v in g.edges():
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#bbbbbb", lw=0.4, zorder=1)
    genes = [n for n in g.nodes if n[0] == "gene"]
    lfc = edges.drop_duplicates("gene").set_index("gene")["rna_lfc"]
    vals = np.array([lfc.get(n[1], 0) for n in genes])
    lim = max(float(np.abs(vals).max()), 0.1)
    sc = ax.scatter([pos[n][0] for n in genes], [pos[n][1] for n in genes], c=vals, cmap=s.div_cmap, vmin=-lim,
                    vmax=lim, s=S._ps(14), edgecolors="#333333", linewidths=0.3, zorder=2)
    tfs = [n for n in g.nodes if n[0] == "tf"]
    deg = dict(g.degree())
    ax.scatter([pos[n][0] for n in tfs], [pos[n][1] for n in tfs], marker="D",
               s=[S._ps(20 + 6 * deg[n] ** 0.5) for n in tfs], color=s.colors[1 % len(s.colors)],
               edgecolors="#333333", linewidths=0.4, zorder=3)
    for n in tfs:
        ax.annotate(n[1], pos[n], fontsize="x-small", xytext=(0, 5), textcoords="offset points", ha="center")
    fig.colorbar(sc, ax=ax, label="RNA log2FC", shrink=0.6)
    ax.set_axis_off()
    S._title(ax, title or "TF → target genes")
    return fig




def _arc_rows(links: pd.DataFrame, tss: int, score: str):
    top = float(links[score].max()) or 1.0
    lfc = links["peak_lfc"] if "peak_lfc" in links else pd.Series(np.nan, index=links.index)
    lim = float(np.nanmax(np.abs(lfc.to_numpy(float)))) if lfc.notna().any() else 1.0
    for r, v in zip(links.itertuples(index=False), lfc.to_numpy(float), strict=True):
        x0 = int(getattr(r, "mid", tss + int(getattr(r, "pos_offset", 0) or 0)))
        yield r, x0, float(getattr(r, score)) / top, v, max(lim, 0.5)


LINK_COLOR_MODES = {"lfc": "Element log2FC (up / down colours)", "kind": "Promoter vs distal", "one": "One colour"}
NEUTRAL = "#7d838c"  # mid grey: visible on white and on dark backgrounds


def _mix(a: str, b: str, t: float) -> str:
    import matplotlib.colors as mc

    ca, cb = np.array(mc.to_rgb(a)), np.array(mc.to_rgb(b))
    return mc.to_hex((1 - t) * ca + t * cb)


def _lfc_color(v: float, lim: float, look: dict | None = None) -> str:
    """Up / down colour of the theme, from mid grey (no change) to full colour; never white (unreadable)."""
    look = look or {}
    s = ST.get()
    if not np.isfinite(v):
        return NEUTRAL
    t = max(0.0, min(1.0, abs(v) / lim))
    return _mix(NEUTRAL, look.get("up", s.up) if v > 0 else look.get("down", s.down), 0.35 + 0.65 * t)


def _link_color(r, v: float, lim: float, look: dict | None) -> str:
    look = look or {}
    mode = look.get("mode", "lfc")
    if mode == "one":
        return look.get("color", "#d19a1f")
    if mode == "kind":
        return look.get("promoter", "#7b52ab") if getattr(r, "kind", "distal") == "promoter" else \
            look.get("distal", "#2a9d8f")
    return _lfc_color(v, lim, look)


def _legend_text(look: dict | None) -> str:
    mode = (look or {}).get("mode", "lfc")
    if mode == "kind":
        return "solid = distal element, dashed = promoter · colour = promoter / distal"
    if mode == "one":
        return "solid = distal element, dashed = promoter"
    return "solid = distal element, dashed = promoter · colour = element log2FC (up / down colours, grey = no change)"


@ST.styled("compare", after=P._tag)
def link_arcs(links: pd.DataFrame, gene: str, tss: int, chrom: str, score: str = "abc", title: str = "",
              genes: pd.DataFrame | None = None, peaks: pd.DataFrame | None = None,
              look: dict | None = None) -> go.Figure:
    """Elements linked to one gene: arcs to the TSS (height = score; solid = distal enhancer, dashed = promoter;
    colour = the element's log2FC), with the elements and the genes of the window drawn underneath."""
    from plotly.subplots import make_subplots

    from labseq.chrom_plots import _arc

    if links.empty:
        return P.placeholder(ValueError(f"No linked elements for {gene}."))
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.14, 0.24], vertical_spacing=0.03)
    look = look or {}
    wk, op = float(look.get("width", 1.0)), float(look.get("opacity", 0.9))
    for r, x0, h, v, lim in _arc_rows(links, tss, score):
        x, y = _arc(min(x0, tss), max(x0, tss), h)
        prom = getattr(r, "kind", "distal") == "promoter"
        col = _link_color(r, v, lim, look)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", showlegend=False, opacity=op,
            line=dict(color=col, width=(1.5 + 4 * h) * wk, dash="dash" if prom else "solid"),
            hovertemplate=(f"{r.peak} ({'promoter' if prom else 'distal'})<br>ABC {float(r.abc):.3f}"
                           + (f" · raw {float(r.abc_raw):.3g}" if hasattr(r, "abc_raw") else "")
                           + f"<br>{int(r.distance):+,} bp from the TSS"
                           + (f"<br>log2FC {v:+.2f}" if np.isfinite(v) else "") + "<extra></extra>")), row=1, col=1)
        fig.add_trace(go.Scatter(x=[x0], y=[h], mode="markers+text", text=[str(r.peak)[-12:]],
                                 textposition="top center", textfont=dict(size=9), showlegend=False,
                                 marker=dict(size=6, color=col), hoverinfo="skip"), row=1, col=1)
    fig.add_vline(x=tss, line=dict(color=ST.ink(), width=1.5), row=1, col=1)
    fig.add_annotation(x=tss, y=1.12, text=f"{gene} TSS", showarrow=False, row=1, col=1)
    if peaks is not None and len(peaks):
        lim = float(np.nanmax(np.abs(peaks["lfc"].to_numpy(float)))) if peaks["lfc"].notna().any() else 1.0
        for pk in peaks.itertuples():
            fig.add_shape(type="rect", x0=pk.start, x1=pk.end, y0=0.15, y1=0.85, line_width=0,
                          fillcolor=_lfc_color(float(pk.lfc), max(lim, 0.5), look), row=2, col=1)
        fig.add_trace(go.Scatter(x=((peaks["start"] + peaks["end"]) // 2).to_numpy(), y=[0.5] * len(peaks),
                                 mode="markers", marker=dict(size=10, opacity=0), showlegend=False,
                                 text=[f"{i}<br>log2FC {v:+.2f}" for i, v in zip(peaks.index, peaks["lfc"], strict=True)],
                                 hovertemplate="%{text}<extra></extra>"), row=2, col=1)
    if genes is not None and len(genes):
        for i, g in enumerate(genes.itertuples(index=False)):
            y = 0.3 + 0.4 * (i % 2)
            bold = str(g.gene_name).upper() == gene.upper()
            fig.add_trace(go.Scatter(x=[g.start, g.end], y=[y, y], mode="lines", showlegend=False,
                                     line=dict(color=ST.ink() if bold else NEUTRAL, width=4 if bold else 2),
                                     hovertemplate=f"{g.gene_name} ({g.strand})<extra></extra>"), row=3, col=1)
            fig.add_annotation(x=(g.start + g.end) / 2, y=y + 0.18, text=f"{g.gene_name} {'→' if g.strand == '+' else '←'}",
                               showarrow=False, font=dict(size=9), row=3, col=1)
    fig.update_yaxes(title=f"{score.upper()} (relative)", range=[0, 1.25], row=1, col=1)
    fig.update_yaxes(visible=False, range=[0, 1], row=2, col=1)
    fig.update_yaxes(visible=False, range=[0, 1.2], row=3, col=1)
    fig.update_xaxes(title=f"{chrom} position", row=3, col=1)
    fig.add_annotation(xref="paper", yref="paper", x=1, y=-0.18, showarrow=False, font=dict(size=10),
                       text=_legend_text(look))
    return P._layout(fig, title or f"Regulatory elements linked to {gene}", height=520)


@ST.styled("compare", after=S._finish)
def s_link_arcs(links, gene, tss, chrom, score="abc", title="", genes=None, peaks=None, look=None):
    from labseq.chrom_plots import _arc

    fig, (ax, axp, axg) = S.plt.subplots(3, 1, figsize=(5.5, 3.6), sharex=True,
                                        gridspec_kw={"height_ratios": [4, 0.8, 1.4], "hspace": 0.08})
    if not links.empty:
        for r, x0, h, v, lim in _arc_rows(links, tss, score):
            x, y = _arc(min(x0, tss), max(x0, tss), h)
            ax.plot(x, y, color=_link_color(r, v, lim, look), lw=(0.6 + 2.5 * h) * float((look or {}).get("width", 1.0)),
                    alpha=float((look or {}).get("opacity", 0.9)),
                    ls="--" if getattr(r, "kind", "distal") == "promoter" else "-")
    ax.axvline(tss, color="#333333", lw=1)
    ax.set_ylabel(f"{score.upper()} (relative)")
    ax.set_ylim(0, 1.2)
    if peaks is not None and len(peaks):
        lim = float(np.nanmax(np.abs(peaks["lfc"].to_numpy(float)))) if peaks["lfc"].notna().any() else 1.0
        for pk in peaks.itertuples():
            axp.axvspan(pk.start, pk.end, 0.15, 0.85, color=_lfc_color(float(pk.lfc), max(lim, 0.5), look), lw=0)
    axp.set_yticks([])
    if genes is not None and len(genes):
        for i, g in enumerate(genes.itertuples(index=False)):
            y = 0.3 + 0.4 * (i % 2)
            bold = str(g.gene_name).upper() == gene.upper()
            axg.plot([g.start, g.end], [y, y], color="#222222" if bold else NEUTRAL, lw=3 if bold else 1.5)
            axg.text((g.start + g.end) / 2, y + 0.12, str(g.gene_name), ha="center", fontsize=5)
    axg.set_ylim(0, 1.1)
    axg.set_yticks([])
    axg.set_xlabel(f"{chrom} position")
    S._title(ax, title or f"Regulatory elements linked to {gene}")
    return fig


@ST.styled("compare", after=P._tag)
def gene_arrows(rows: pd.DataFrame, gene: str, title: str = "") -> go.Figure:
    """One gene across datasets: a bar per dataset (log2FC), stars for adjusted p < 0.05."""
    s = ST.get()
    cols = [s.up if v > 0 else s.down for v in rows["lfc"]]
    fig = go.Figure(go.Bar(x=rows["lfc"], y=rows["dataset"], orientation="h", marker_color=cols,
                           text=[("▲ " if v > 0 else "▼ ") + f"{v:+.2f}" + (" *" if p < 0.05 else "")
                                 for v, p in zip(rows["lfc"], rows["padj"].fillna(1), strict=True)],
                           textposition="outside", hovertemplate="%{y}<br>log2FC %{x:.2f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=ST.faint()))
    lim = max(1.0, float(rows["lfc"].abs().max()) * 1.4)
    fig.update_xaxes(title="log2 fold change", range=[-lim, lim])
    fig.update_yaxes(autorange="reversed")
    return P._layout(fig, title or f"{gene} in every dataset", height=max(220, 50 * len(rows) + 100))


@ST.styled("compare", after=S._finish)
def s_gene_arrows(rows, gene, title=""):
    s = ST.get()
    fig, ax = S._subplots((4, max(1.6, 0.4 * len(rows) + 0.8)))
    ax.barh(range(len(rows)), rows["lfc"], color=[s.up if v > 0 else s.down for v in rows["lfc"]])
    for i, (v, p) in enumerate(zip(rows["lfc"], rows["padj"].fillna(1), strict=True)):
        ax.annotate(f"{v:+.2f}" + (" *" if p < 0.05 else ""), (v, i), xytext=(3 if v >= 0 else -3, 0),
                    textcoords="offset points", ha="left" if v >= 0 else "right", va="center", fontsize="small")
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(range(len(rows)), list(rows["dataset"]))
    ax.invert_yaxis()
    lim = max(1.0, float(rows["lfc"].abs().max()) * 1.5)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("log2 fold change")
    S._title(ax, title or f"{gene} in every dataset")
    return fig


# --------------------------------------------------------------------------- clustered summary heatmap
CLUSTER_CHOICES = {"none": "No clustering (ranked)", "rows": "Genes", "cols": "Datasets", "both": "Genes and datasets"}


def _linkage(x: np.ndarray, method: str = "average", metric: str = "euclidean"):
    from scipy.cluster.hierarchy import linkage

    x = np.nan_to_num(np.asarray(x, dtype=float))
    if metric == "correlation":
        # constant rows have no correlation: fall back to euclidean for them
        if (x.std(axis=1) == 0).any():
            metric = "euclidean"
    return linkage(x, method=method, metric=metric)


def cluster_matrix(m: pd.DataFrame, cluster: str = "both", method: str = "average", metric: str = "euclidean"):
    """Reordered matrix with the row and column linkages (None when that side is not clustered)."""
    from scipy.cluster.hierarchy import leaves_list

    zr = zc = None
    if cluster in ("rows", "both") and len(m) >= 3:
        zr = _linkage(m.values, method, metric)
        m = m.iloc[leaves_list(zr)]
    if cluster in ("cols", "both") and m.shape[1] >= 3:
        zc = _linkage(m.values.T, method, metric)
        m = m.iloc[:, leaves_list(zc)]
    elif cluster in ("cols", "both") and m.shape[1] == 2:
        zc = np.array([[0, 1, float(np.linalg.norm(np.nan_to_num(m.values[:, 0] - m.values[:, 1]))), 2]])
    return m, zr, zc


@ST.styled("compare", after=P._tag)
def clustered_lfc_heatmap(m: pd.DataFrame, title: str = "", cluster: str = "both", dendrograms: bool = True,
                          method: str = "average", metric: str = "euclidean") -> go.Figure:
    """Fold changes (genes x datasets), clustered on rows, columns or both, with dendrograms."""
    from plotly.subplots import make_subplots

    m = m.astype(float)
    m, zr, zc = cluster_matrix(m, cluster, method, metric)
    s = ST.get()
    lim = float(np.nanquantile(np.abs(m.values), 0.98)) if np.isfinite(m.values).any() else 1.0
    lim = lim or 1.0
    top = dendrograms and zc is not None
    left = dendrograms and zr is not None
    fig = make_subplots(rows=2, cols=2, shared_xaxes="columns", shared_yaxes="rows",
                        row_heights=[0.14 if top else 0.001, 0.86 if top else 0.999],
                        column_widths=[0.16 if left else 0.001, 0.84 if left else 0.999],
                        horizontal_spacing=0.005, vertical_spacing=0.005)
    nr, nc = m.shape
    fig.add_trace(go.Heatmap(z=m.values, x=list(range(nc)), y=list(range(nr)), colorscale=s.div_scale, zmid=0,
                             zmin=-lim, zmax=lim, colorbar=dict(title="log2FC"),
                             customdata=np.array([[f"{g} · {d}" for d in m.columns] for g in m.index]),
                             hovertemplate="%{customdata}<br>log2FC %{z:.2f}<extra></extra>"), row=2, col=2)
    ink = ST.ink()
    if top:
        ic, dc, _ = P.dendro_coords(zc)
        for xs, ys in zip(ic, dc, strict=True):
            fig.add_trace(go.Scatter(x=(np.array(xs) - 5) / 10, y=ys, mode="lines", line=dict(color=ink, width=1),
                                     hoverinfo="skip", showlegend=False), row=1, col=2)
    if left:
        ic, dc, _ = P.dendro_coords(zr)
        for xs, ys in zip(ic, dc, strict=True):
            fig.add_trace(go.Scatter(x=[-v for v in ys], y=(np.array(xs) - 5) / 10, mode="lines",
                                     line=dict(color=ink, width=1), hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.update_xaxes(tickvals=list(range(nc)), ticktext=[P._short(str(c), 30) for c in m.columns], tickangle=-45,
                     row=2, col=2)
    fig.update_yaxes(tickvals=list(range(nr)), ticktext=[P._short(str(r), 30) for r in m.index], side="right",
                     autorange="reversed", row=2, col=2)
    fig.update_yaxes(autorange="reversed", row=2, col=1)
    for r, c in ((1, 1), (1, 2), (2, 1)):
        fig.update_xaxes(visible=False, showgrid=False, zeroline=False, row=r, col=c)
        fig.update_yaxes(visible=False, showgrid=False, zeroline=False, row=r, col=c)
    fig.update_xaxes(showgrid=False, zeroline=False, row=2, col=2)
    fig.update_yaxes(showgrid=False, zeroline=False, row=2, col=2)
    return P._layout(fig, title or "Changes across datasets", height=max(360, 20 * nr + 220))


@ST.styled("compare", after=S._finish)
def s_clustered_lfc_heatmap(m, title="", cluster="both", dendrograms=True, method="average", metric="euclidean"):
    from scipy.cluster.hierarchy import dendrogram as dg

    m = m.astype(float)
    m, zr, zc = cluster_matrix(m, cluster, method, metric)
    s = ST.get()
    lim = float(np.nanquantile(np.abs(m.values), 0.98)) if np.isfinite(m.values).any() else 1.0
    lim = lim or 1.0
    nr, nc = m.shape
    top = dendrograms and zc is not None
    left = dendrograms and zr is not None
    fig = S._figure((2.2 + 0.45 * nc + (0.8 if left else 0), 1.4 + 0.16 * nr + (0.6 if top else 0)))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.8 if left else 0.01, max(1, 0.45 * nc), 0.15],
                          height_ratios=[0.6 if top else 0.01, max(1, 0.16 * nr)], wspace=0.02, hspace=0.02)
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(m.values, aspect="auto", cmap=s.div_cmap, vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_xticks(range(nc), [str(c) for c in m.columns], rotation=45, ha="right")
    ax.set_yticks(range(nr), [str(r) for r in m.index], fontsize=max(4, 7 - nr / 40))
    ax.yaxis.tick_right()
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_subplot(gs[1, 2])
    fig.colorbar(im, cax=cax, label="log2FC")
    if top:
        axt = fig.add_subplot(gs[0, 1])
        dg(zc, ax=axt, color_threshold=0, above_threshold_color="#444444", no_labels=True)
        axt.axis("off")
    if left:
        axl = fig.add_subplot(gs[1, 0])
        dg(zr, ax=axl, orientation="left", color_threshold=0, above_threshold_color="#444444", no_labels=True)
        axl.invert_yaxis()
        axl.axis("off")
    fig.suptitle(title or "Changes across datasets")
    return fig


# --------------------------------------------------------------------------- motifs in the Summary
def motif_tf_names(label: str) -> list[str]:
    """Gene symbols of a motif label: 'FOS::JUN (MA0099.3)' -> ['FOS', 'JUN']; variants like '(var.2)' dropped."""
    import re

    name = str(label).rsplit(" (", 1)[0]
    name = re.sub(r"\(var\.\d+\)", "", name)
    return [x.strip().upper() for x in name.split("::") if x.strip()]


def tf_rna_change(labels, rna: pd.DataFrame | None) -> pd.DataFrame:
    """RNA-seq log2FC / padj of each motif's TF (the strongest change when the motif names several TFs).
    ``rna``: indexed by upper-case symbol with log2FoldChange and padj."""
    rows = []
    for lab in labels:
        best = (np.nan, np.nan, "")
        if rna is not None:
            for g in motif_tf_names(lab):
                if g in rna.index:
                    v, p = float(rna.at[g, "log2FoldChange"]), float(rna.at[g, "padj"])
                    if not np.isfinite(best[0]) or abs(v) > abs(best[0]):
                        best = (v, p, g)
        rows.append({"motif": lab, "tf_lfc": best[0], "tf_padj": best[1], "tf_gene": best[2]})
    return pd.DataFrame(rows).set_index("motif")


def _motif_frame(table: pd.DataFrame, n_target: int, top: int) -> pd.DataFrame:
    d = table[table["fold"] > 1].head(top).copy()
    d["n_peaks"] = np.round(d["pct_target"] / 100 * n_target).astype(int)
    d["mlog10p"] = -np.log10(d["padj"].clip(lower=1e-300))
    d["short"] = [str(i).rsplit(" (", 1)[0] for i in d.index]
    return d


@ST.styled("chromatin", after=P._tag)
def motif_bubbles(table: pd.DataFrame, n_target: int, top: int = 30, tf: pd.DataFrame | None = None,
                  n_labels: int = 12, title: str = "") -> go.Figure:
    """Enrichment (x) vs significance (y); bubble size = peaks with the motif; colour = family, or the TF's own
    RNA-seq fold change when ``tf`` is given."""
    d = _motif_frame(table, n_target, top)
    if d.empty:
        return P.placeholder(ValueError("No enriched motifs."))
    size = 8 + 30 * np.sqrt(d["n_peaks"] / max(1, d["n_peaks"].max())) * ST.get().point_size
    fig = go.Figure()
    hover = ("%{text}<br>log2 enrichment %{x:.2f}<br>-log10 padj %{y:.1f}<br>%{customdata[0]} peaks"
             "<br>%{customdata[1]}<extra></extra>")
    if tf is not None:
        v = tf["tf_lfc"].reindex(d.index).to_numpy(float)
        lim = float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 1.0
        has = np.isfinite(v)
        if (~has).any():
            fig.add_trace(go.Scatter(x=d["log2_fold"][~has], y=d["mlog10p"][~has], mode="markers",
                                     text=d["short"][~has], name="TF not in RNA-seq",
                                     marker=dict(size=size[~has], color=P.ns(), line=dict(width=0.5, color=ST.ink())),
                                     customdata=np.stack([d["n_peaks"][~has], d["family"][~has]], axis=-1),
                                     hovertemplate=hover))
        if has.any():
            fig.add_trace(go.Scatter(
                x=d["log2_fold"][has], y=d["mlog10p"][has], mode="markers", text=d["short"][has],
                name="TF log2FC (RNA)", marker=dict(size=size[has], color=v[has], colorscale=ST.get().div_scale,
                                                     cmin=-max(lim, 0.5), cmax=max(lim, 0.5),
                                                     colorbar=dict(title="TF log2FC<br>(RNA)"),
                                                     line=dict(width=0.5, color=ST.ink())),
                customdata=np.stack([d["n_peaks"][has], [f"TF {g}: log2FC {x:+.2f}" for g, x in
                                                         zip(tf["tf_gene"].reindex(d.index)[has], v[has],
                                                             strict=True)]], axis=-1),
                hovertemplate=hover))
    else:
        fams = d["family"].fillna("other").astype(str)
        cols = P.group_colors(fams)
        for f in fams.unique():
            sel = (fams == f).to_numpy()
            fig.add_trace(go.Scatter(x=d["log2_fold"][sel], y=d["mlog10p"][sel], mode="markers", text=d["short"][sel],
                                     name=P._short(f, 28), marker=dict(size=size[sel], color=cols[f], opacity=0.85,
                                                                        line=dict(width=0.5, color=ST.ink())),
                                     customdata=np.stack([d["n_peaks"][sel], fams[sel]], axis=-1),
                                     hovertemplate=hover))
    lab = d.head(n_labels)
    fig.add_trace(go.Scatter(x=lab["log2_fold"], y=lab["mlog10p"], mode="text", text=lab["short"],
                             textposition="top center", textfont=dict(size=10, color=ST.ink()), showlegend=False,
                             hoverinfo="skip"))
    fig.update_xaxes(title="log2 enrichment over background")
    fig.update_yaxes(title="-log10 adjusted p")
    return P._layout(fig, title or "Motif enrichment vs significance (size = peaks with the motif)", height=520)


@ST.styled("chromatin", after=S._finish)
def s_motif_bubbles(table, n_target, top=30, tf=None, n_labels=12, title=""):
    d = _motif_frame(table, n_target, top)
    fig, ax = S._subplots((5, 4))
    size = 10 + 200 * np.sqrt(d["n_peaks"] / max(1, d["n_peaks"].max()))
    if tf is not None:
        v = tf["tf_lfc"].reindex(d.index).to_numpy(float)
        lim = max(float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 1.0, 0.5)
        has = np.isfinite(v)
        ax.scatter(d["log2_fold"][~has], d["mlog10p"][~has], s=size[~has], color="#bbbbbb", edgecolors="#333333",
                   linewidths=0.3, label="TF not in RNA-seq")
        sc = ax.scatter(d["log2_fold"][has], d["mlog10p"][has], s=size[has], c=v[has], cmap=ST.get().div_cmap,
                        vmin=-lim, vmax=lim, edgecolors="#333333", linewidths=0.3)
        fig.colorbar(sc, ax=ax, label="TF log2FC (RNA)", shrink=0.6)
    else:
        fams = d["family"].fillna("other").astype(str)
        cols = P.group_colors(fams)
        ax.scatter(d["log2_fold"], d["mlog10p"], s=size, c=[cols[f] for f in fams], edgecolors="#333333",
                   linewidths=0.3, alpha=0.85)
    for r in d.head(n_labels).itertuples():
        ax.annotate(r.short, (r.log2_fold, r.mlog10p), fontsize=5, ha="center", va="bottom",
                    xytext=(0, 3), textcoords="offset points")
    ax.set_xlabel("log2 enrichment over background")
    ax.set_ylabel("-log10 adjusted p")
    S._title(ax, title or "Motif enrichment vs significance")
    return fig


@ST.styled("chromatin", after=P._tag)
def motif_pbars(table: pd.DataFrame, top: int = 20, tf: pd.DataFrame | None = None, title: str = "") -> go.Figure:
    """-log10 adjusted p of the top motifs; bars coloured by family, or by the TF's RNA-seq fold change."""
    d = _motif_frame(table, 1, top).iloc[::-1]
    if d.empty:
        return P.placeholder(ValueError("No enriched motifs."))
    if tf is not None:
        v = tf["tf_lfc"].reindex(d.index).to_numpy(float)
        lim = max(float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 1.0, 0.5)
        marker = dict(color=np.nan_to_num(v), colorscale=ST.get().div_scale, cmin=-lim, cmax=lim,
                      colorbar=dict(title="TF log2FC<br>(RNA)"))
    else:
        fams = d["family"].fillna("other").astype(str)
        cols = P.group_colors(fams)
        marker = dict(color=[cols[f] for f in fams])
    fig = go.Figure(go.Bar(x=d["mlog10p"], y=d["short"], orientation="h", marker=marker,
                           customdata=np.stack([d["family"].astype(str), d["fold"]], axis=-1),
                           hovertemplate="%{y}<br>-log10 padj %{x:.1f}<br>%{customdata[0]}<br>fold "
                                         "%{customdata[1]:.2f}<extra></extra>"))
    fig.add_vline(x=-np.log10(0.05), line=dict(color=ST.faint(), dash="dot"))
    fig.update_xaxes(title="-log10 adjusted p")
    return P._layout(fig, title or "Top motifs", height=max(340, 22 * len(d) + 120))


@ST.styled("chromatin", after=S._finish)
def s_motif_pbars(table, top=20, tf=None, title=""):
    d = _motif_frame(table, 1, top).iloc[::-1]
    fig, ax = S._subplots((4.2, max(2.2, 0.18 * len(d) + 1)))
    if tf is not None:
        from matplotlib import colormaps
        from matplotlib.colors import Normalize

        v = np.nan_to_num(tf["tf_lfc"].reindex(d.index).to_numpy(float))
        lim = max(float(np.abs(v).max()), 0.5)
        cols = colormaps[ST.get().div_cmap](Normalize(-lim, lim)(v))
    else:
        fams = d["family"].fillna("other").astype(str)
        cmap = P.group_colors(fams)
        cols = [cmap[f] for f in fams]
    ax.barh(range(len(d)), d["mlog10p"], color=cols)
    ax.set_yticks(range(len(d)), list(d["short"]))
    ax.axvline(-np.log10(0.05), color="#999999", ls=":", lw=0.8)
    ax.set_xlabel("-log10 adjusted p")
    S._title(ax, title or "Top motifs")
    return fig
