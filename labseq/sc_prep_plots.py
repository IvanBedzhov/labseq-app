"""Plots of the general single-cell pages (quality control, clusters, stability, naming, pseudotime, signalling).

Each plotly function has a matplotlib twin with the same arguments (``s_`` in front) for the downloads. Every plot carries its own
legend or colour bar (what colour, size, line width and bar length mean), in the interactive plot and in the download.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from labseq import static_plots as S
from labseq import style as ST
from labseq.plots import _layout, _tag

KEPT, GONE, LIMIT = "#7a9cc6", "#c0392b", "#c0392b"
STABLE, FLAGGED = "#2b8a3e", "#c0392b"
VIRIDIS = ["#440154", "#3e4989", "#26828e", "#35b779", "#fde725"]
STRENGTH = ["#f3e6f5", "#c99bd3", "#8e4fa8", "#551f72", "#2a0a3e"]


def _fs() -> float:
    return S._label_fs()


def _sample_colors(samples: list[str], group: dict[str, str] | None, colors: dict[str, str]) -> list[str]:
    return [colors.get((group or {}).get(s, s), colors.get(s, "#7a9cc6")) for s in samples]


# ------------------------------------------------------------------------- quality control


@ST.styled("singlecell", after=_tag)
def kept_bars(share: pd.Series, colors: list[str], *, title: str = "", legend: dict[str, str] | None = None,
              xlab: str = "% of the sample's cells kept", xmax: float = 112, digits: int = 0) -> go.Figure:
    """% of each sample's cells that pass all limits (``share``: sample -> 0-100); also used for other shares per row."""
    fig = go.Figure(go.Bar(y=list(share.index), x=share.to_numpy(), orientation="h", marker_color=colors, showlegend=False,
                           text=[f"{v:.{digits}f}%" for v in share], textposition="outside", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    for k, c in (legend or {}).items():
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=c, name=k, showlegend=True))
    fig = _layout(fig, title, height=max(200, 60 + 26 * len(share)))
    fig.update_xaxes(title=xlab, range=[0, xmax])
    fig.update_yaxes(autorange="reversed", type="category")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_kept_bars(share, colors, *, title="", legend=None, xlab="% of the sample's cells kept", xmax=112, digits=0):
    fig, ax = S._subplots((4.2, 0.9 + 0.28 * len(share)))
    ax.barh(range(len(share)), share.to_numpy(), color=colors)
    for i, v in enumerate(share):
        ax.text(v + xmax / 112, i, f"{v:.{digits}f}%", va="center", fontsize=_fs() * 0.85)
    ax.set_yticks(range(len(share)), list(share.index))
    ax.invert_yaxis()
    ax.set(xlim=(0, xmax), xlabel=xlab)
    if legend:
        from matplotlib.patches import Patch
        ax.legend([Patch(color=c) for c in legend.values()], list(legend), frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    S._title(ax, title)
    return fig


@ST.styled("singlecell", after=_tag)
def qc_violins(values: dict[str, np.ndarray], colors: list[str], *, ylab: str, limits: dict[str, float] | None = None, log: bool = False,
               title: str = "", legend: dict[str, str] | None = None) -> go.Figure:
    """One violin per sample with its middle half and median; limits as red dashed lines."""
    fig = go.Figure()
    for (s, v), c in zip(values.items(), colors, strict=True):
        fig.add_trace(go.Violin(y=v, name=s, line_color=c, fillcolor=c, opacity=0.55, box_visible=False, meanline_visible=False, points=False,
                                spanmode="hard", showlegend=False, hoverinfo="y+name"))
        if len(v):
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            fig.add_trace(go.Scatter(x=[s, s], y=[q1, q3], mode="lines", line=dict(color="#222", width=6), showlegend=False,
                                     hovertemplate=f"{s}: middle half {q1:,.1f} to {q3:,.1f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[s], y=[med], mode="markers", marker=dict(color="white", size=7, line=dict(color="#222", width=1)),
                                     showlegend=False, hovertemplate=f"{s}: median {med:,.1f}<extra></extra>"))
    for k, v in (limits or {}).items():
        fig.add_hline(y=v, line=dict(color=LIMIT, dash="dash", width=1.5), layer="above", annotation_text=k, annotation_position="top left",
                      annotation_font_color=LIMIT)
    if limits:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=LIMIT, dash="dash"), name="your limit"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#222", width=6), name="middle half of the cells"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color="white", size=7, line=dict(color="#222", width=1)), name="median"))
    for k, c in (legend or {}).items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=c, size=12, symbol="square", opacity=0.55), name=k))
    fig = _layout(fig, title, height=340)
    fig.update_yaxes(title=ylab, type="log" if log else None)
    fig.update_xaxes(tickangle=-40 if len(values) > 6 else 0, type="category")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_qc_violins(values, colors, *, ylab, limits=None, log=False, title="", legend=None):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, ax = S._subplots((1.4 + 0.45 * len(values), 3.0))
    data = [np.log10(np.maximum(v, 1)) if log else v for v in values.values()]
    parts = ax.violinplot([d if len(d) else [np.nan] for d in data], showextrema=False, widths=0.8)
    for b, c in zip(parts["bodies"], colors, strict=True):
        b.set_facecolor(c)
        b.set_alpha(0.55)
    for i, d in enumerate(data):
        if len(d):
            q1, m, q3 = np.percentile(d, [25, 50, 75])
            ax.plot([i + 1, i + 1], [q1, q3], color="black", lw=3)
            ax.plot(i + 1, m, "o", color="white", ms=3)
    for k, v in (limits or {}).items():
        y = np.log10(max(v, 1)) if log else v
        ax.axhline(y, color=LIMIT, ls="--", lw=1)
        ax.text(0.6, y, k, color=LIMIT, va="bottom", fontsize=_fs() * 0.8)
    ax.set_xticks(range(1, len(values) + 1), list(values), rotation=40 if len(values) > 6 else 0, ha="right" if len(values) > 6 else "center")
    ax.set_ylabel(("log10 " if log else "") + ylab)
    hs = [Line2D([], [], color="black", lw=3), Line2D([], [], marker="o", color="white", markeredgecolor="black", ls="")]
    ls = ["middle half of the cells", "median"]
    if limits:
        hs, ls = [Line2D([], [], color=LIMIT, ls="--"), *hs], ["your limit", *ls]
    for k, c in (legend or {}).items():
        hs.append(Patch(color=c, alpha=0.55))
        ls.append(k)
    ax.legend(hs, ls, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=_fs() * 0.8)
    S._title(ax, title)
    return fig


@ST.styled("singlecell", after=_tag)
def qc_scatter(counts: np.ndarray, genes: np.ndarray, kept: np.ndarray, *, title: str = "", most: int = 60000) -> go.Figure:
    ix = np.random.default_rng(0).permutation(len(counts))[:most]
    fig = go.Figure()
    for flag, c, name in ((True, KEPT, "kept"), (False, GONE, "removed by a limit")):
        m = ix[kept[ix] == flag]
        fig.add_trace(go.Scattergl(x=counts[m], y=genes[m], mode="markers", name=name, marker=dict(color=c, size=3, opacity=0.45 if flag else 0.8),
                                   hovertemplate="%{x:,.0f} reads, %{y:,.0f} genes<extra></extra>"))
    fig = _layout(fig, title, height=380)
    fig.update_xaxes(title="Reads (UMIs) per cell", type="log")
    fig.update_yaxes(title="Genes per cell", type="log")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_qc_scatter(counts, genes, kept, *, title="", most=60000):
    fig, ax = S._subplots((4.2, 3.2))
    for flag, c, name in ((True, KEPT, "kept"), (False, GONE, "removed by a limit")):
        m = kept == flag
        ax.scatter(counts[m], genes[m], s=1.5, c=c, alpha=0.45 if flag else 0.8, lw=0, label=name, rasterized=True)
    ax.set(xscale="log", yscale="log", xlabel="Reads (UMIs) per cell", ylabel="Genes per cell")
    ax.legend(frameon=False, markerscale=5, loc="upper left")
    S._title(ax, title)
    return fig


@ST.styled("singlecell", after=_tag)
def score_hist(scores: np.ndarray, cut: float, *, title: str = "", xlab: str = "Doublet score") -> go.Figure:
    v = scores[np.isfinite(scores)]
    edges = np.linspace(0, max(float(v.max()) if len(v) else 1, cut * 1.1), 60)
    h, _ = np.histogram(v, edges)
    mid = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure(go.Bar(x=mid, y=h, marker_color=np.where(mid > cut, GONE, KEPT), showlegend=False, hovertemplate="score %{x:.2f}: %{y:,} cells<extra></extra>"))
    fig.add_vline(x=cut, line=dict(color="#111", dash="dash", width=1.5), layer="above")
    for k, c in (("below the threshold", KEPT), ("called doublet", GONE)):
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=c, name=k))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#111", dash="dash"), name="threshold"))
    fig = _layout(fig, title, height=320)
    fig.update_layout(bargap=0.05)
    fig.update_xaxes(title=xlab)
    fig.update_yaxes(title="Cells")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_score_hist(scores, cut, *, title="", xlab="Doublet score"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    v = scores[np.isfinite(scores)]
    fig, ax = S._subplots((4.2, 2.8))
    edges = np.linspace(0, max(float(v.max()) if len(v) else 1, cut * 1.1), 60)
    h, _ = np.histogram(v, edges)
    mid = (edges[:-1] + edges[1:]) / 2
    ax.bar(mid, h, width=edges[1] - edges[0], color=np.where(mid > cut, GONE, KEPT))
    ax.axvline(cut, color="#111", ls="--")
    ax.set(xlabel=xlab, ylabel="Cells")
    ax.legend([Patch(color=KEPT), Patch(color=GONE), Line2D([], [], color="#111", ls="--")], ["below the threshold", "called doublet", "threshold"],
              frameon=False)
    S._title(ax, title)
    return fig


# ------------------------------------------------------------------------- clusters


@ST.styled("singlecell", after=_tag)
def pc_elbow(variance: np.ndarray, used: int, *, title: str = "") -> go.Figure:
    x = np.arange(1, len(variance) + 1)
    fig = go.Figure(go.Scatter(x=x, y=100 * variance, mode="lines+markers", line_color="#0072B2", name="principal component",
                               hovertemplate="PC %{x}: %{y:.2f}% of the variation<extra></extra>"))
    fig.add_vline(x=used, line=dict(color=LIMIT, dash="dash"), layer="above")
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=LIMIT, dash="dash"), name="PCs used"))
    fig = _layout(fig, title, height=300)
    fig.update_xaxes(title="Principal component", range=[0, max(len(variance), used) + 1.5])
    fig.update_yaxes(title="% of the variation", rangemode="tozero")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_pc_elbow(variance, used, *, title=""):
    fig, ax = S._subplots((3.6, 2.6))
    x = np.arange(1, len(variance) + 1)
    ax.plot(x, 100 * variance, "o-", color="#0072B2", ms=3, label="principal component")
    ax.axvline(used, color=LIMIT, ls="--", label="PCs used")
    ax.set(xlabel="Principal component", ylabel="% of the variation", ylim=(0, None), xlim=(0, max(len(variance), used) + 1.5))
    ax.legend(frameon=False)
    S._title(ax, title)
    return fig


def _cluster_label(c: str, names: dict[str, str] | None) -> str:
    return f"{c} · {names[c]}" if names and names.get(c) else str(c)


@ST.styled("singlecell", after=_tag)
def stability_bars(t: pd.DataFrame, cutoff: float, *, names: dict[str, str] | None = None, title: str = "") -> go.Figure:
    lab = [_cluster_label(c, names) for c in t.index]
    col = np.where(t["stable"], STABLE, FLAGGED)
    fig = go.Figure(go.Bar(y=lab, x=t["jaccard"], orientation="h", marker_color=col, showlegend=False,
                           error_x=dict(type="data", symmetric=False, array=t["high"] - t["jaccard"], arrayminus=t["jaccard"] - t["low"], color="#555", thickness=1),
                           customdata=np.column_stack([t["cells"], t["low"], t["high"]]),
                           hovertemplate="cluster %{y}: %{x:.2f} (10-90%% of runs: %{customdata[1]:.2f}-%{customdata[2]:.2f}), %{customdata[0]:,} cells<extra></extra>"))
    fig.add_vline(x=cutoff, line=dict(color="#111", dash="dash", width=1.5), layer="above")
    for k, c in (("stable", STABLE), ("flagged", FLAGGED)):
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=c, name=k))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#111", dash="dash"), name="your cut-off"))
    fig = _layout(fig, title, height=max(260, 70 + 22 * len(t)))
    fig.update_xaxes(title="Comes back with the same cells (Jaccard, median of the runs)", range=[0, 1.02])
    fig.update_yaxes(autorange="reversed", type="category")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_stability_bars(t, cutoff, *, names=None, title=""):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, ax = S._subplots((4.4, 0.9 + 0.24 * len(t)))
    y = np.arange(len(t))
    ax.barh(y, t["jaccard"], color=np.where(t["stable"], STABLE, FLAGGED),
            xerr=[t["jaccard"] - t["low"], t["high"] - t["jaccard"]], error_kw=dict(lw=0.7, ecolor="#555"))
    ax.axvline(cutoff, color="#111", ls="--")
    ax.set_yticks(y, [_cluster_label(c, names) for c in t.index])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.02), xlabel="Comes back with the same cells (Jaccard)")
    ax.legend([Patch(color=STABLE), Patch(color=FLAGGED), Line2D([], [], color="#111", ls="--"), Line2D([], [], color="#555")],
              ["stable", "flagged", "your cut-off", "10-90% of runs"], frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    S._title(ax, title)
    return fig


def _cbar(title: str, **kw) -> dict:
    return dict(title=dict(text=title, side="right"), thickness=12, len=0.7, **kw)


@ST.styled("singlecell", after=_tag)
def square_heat(m: pd.DataFrame, *, bar: str, title: str = "", scale=None, zmin: float = 0, zmax: float = 1, fmt: str = ".0%",
                xlab: str = "", ylab: str = "") -> go.Figure:
    scale = scale or VIRIDIS
    fig = go.Figure(go.Heatmap(z=m.to_numpy(dtype=float), x=[str(c) for c in m.columns], y=[str(r) for r in m.index], colorscale=scale, zmin=zmin,
                               zmax=zmax, colorbar=_cbar(bar, tickformat=fmt), hovertemplate="%{y} → %{x}: %{z:" + fmt + "}<extra></extra>"))
    fig = _layout(fig, title, height=max(320, 120 + 22 * len(m)))
    fig.update_xaxes(title=xlab, type="category", tickangle=-45)
    fig.update_yaxes(title=ylab, type="category", autorange="reversed")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_square_heat(m, *, bar, title="", scale=None, zmin=0, zmax=1, fmt=".0%", xlab="", ylab=""):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("h", scale or VIRIDIS)
    fig, ax = S._subplots((1.8 + 0.28 * m.shape[1], 1.2 + 0.24 * len(m)))
    im = ax.imshow(m.to_numpy(dtype=float), cmap=cmap, vmin=zmin, vmax=zmax, aspect="auto")
    ax.set_xticks(range(m.shape[1]), [str(c) for c in m.columns], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(m)), [str(r) for r in m.index])
    ax.set(xlabel=xlab, ylabel=ylab)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label(bar)
    if fmt.endswith("%"):
        cb.ax.yaxis.set_major_formatter(lambda v, _p: f"{v:.0%}")
    S._title(ax, title)
    return fig


@ST.styled("singlecell", after=_tag)
def naming_heat(scores: pd.DataFrame, best: pd.Series, *, bar: str, title: str = "", center: bool = True) -> go.Figure:
    z = scores.to_numpy(dtype=float)
    lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    text = np.where(scores.columns.to_numpy()[None, :] == best.reindex(scores.index).to_numpy()[:, None], "●", "")
    fig = go.Figure(go.Heatmap(z=z, x=list(scores.columns), y=[str(i) for i in scores.index], text=text, texttemplate="%{text}",
                               colorscale="RdBu_r" if center else VIRIDIS, zmid=0 if center else None, zmin=-lim if center else None, zmax=lim if center else None,
                               colorbar=_cbar(bar), hovertemplate="cluster %{y}, %{x}: %{z:.2f}<extra></extra>"))
    fig = _layout(fig, title, height=max(320, 140 + 22 * len(scores)))
    fig.update_xaxes(type="category", tickangle=-45, title="Cell type (your lists or the reference)")
    fig.update_yaxes(type="category", autorange="reversed", title="Cluster")
    fig.add_annotation(text="● = best match", xref="paper", yref="paper", x=1, y=1.02, showarrow=False, xanchor="right", yanchor="bottom")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_naming_heat(scores, best, *, bar, title="", center=True):
    z = scores.to_numpy(dtype=float)
    lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    fig, ax = S._subplots((2.2 + 0.3 * scores.shape[1], 1.4 + 0.24 * len(scores)))
    im = ax.imshow(z, cmap="RdBu_r" if center else "viridis", vmin=-lim if center else None, vmax=lim if center else None, aspect="auto")
    b = best.reindex(scores.index)
    for i, r in enumerate(scores.index):
        if b.get(r) in scores.columns:
            ax.text(list(scores.columns).index(b[r]), i, "●", ha="center", va="center", fontsize=_fs() * 0.8)
    ax.set_xticks(range(scores.shape[1]), list(scores.columns), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(scores)), [str(i) for i in scores.index])
    ax.set(xlabel="Cell type (your lists or the reference)", ylabel="Cluster")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label(bar)
    ax.text(1, 1.01, "● = best match", transform=ax.transAxes, ha="right", va="bottom", fontsize=_fs() * 0.8)
    S._title(ax, title)
    return fig


# ------------------------------------------------------------------------- pseudotime


def _density(v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    from scipy.stats import gaussian_kde
    v = v[np.isfinite(v)]
    if len(v) < 5 or np.ptp(v) == 0:
        return np.zeros_like(grid)
    return gaussian_kde(v, bw_method=0.15)(grid)


@ST.styled("singlecell", after=_tag)
def along_path(pt: np.ndarray, groups: np.ndarray, order: list[str], colors: dict[str, str], *, title: str = "", legend: str = "") -> go.Figure:
    grid = np.linspace(0, 1, 101)
    fig = go.Figure()
    for g in order:
        v = pt[groups == g]
        fig.add_trace(go.Scatter(x=grid, y=_density(v, grid), mode="lines", name=f"{g} ({np.isfinite(v).sum():,} cells)", line=dict(color=colors.get(g, "#555"), width=2.5)))
    fig = _layout(fig, title, height=320)
    fig.update_layout(legend_title_text=legend)
    fig.update_xaxes(title="Pseudotime (0 = start cells, 1 = furthest)", range=[0, 1])
    fig.update_yaxes(title="Share of the group's cells (density)", rangemode="tozero")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_along_path(pt, groups, order, colors, *, title="", legend=""):
    fig, ax = S._subplots((4.2, 2.6))
    grid = np.linspace(0, 1, 101)
    for g in order:
        v = pt[groups == g]
        ax.plot(grid, _density(v, grid), color=colors.get(g, "#555"), lw=1.8, label=f"{g} ({np.isfinite(v).sum():,} cells)")
    ax.set(xlim=(0, 1), ylim=(0, None), xlabel="Pseudotime (0 = start, 1 = furthest)", ylabel="Density of cells")
    ax.legend(frameon=False, title=legend or None, loc="upper left", bbox_to_anchor=(1.01, 1))
    S._title(ax, title)
    return fig


DASH = ["solid", "dash", "dot", "dashdot"]
MPL_DASH = ["-", "--", ":", "-."]


@ST.styled("singlecell", after=_tag)
def trend_lines(t: pd.DataFrame, genes: list[str], names: dict[str, str], groups: list[str], *, title: str = "", ylab: str = "Expression (log, normalised)") -> go.Figure:
    """Mean expression along the path, one panel per gene; line style = group (condition), band = ± 1 standard error."""
    n = len(genes)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"<i>{names.get(g, g)}</i>" for g in genes], shared_xaxes=True,
                        horizontal_spacing=0.08, vertical_spacing=0.12)
    color = "#0072B2"
    for i, g in enumerate(genes):
        r, c = i // cols + 1, i % cols + 1
        for j, grp in enumerate(groups):
            d = t[(t["gene"] == g) & (t["group"] == grp)].sort_values("pseudotime")
            if d.empty:
                continue
            lo, hi = d["mean"] - d["sem"].fillna(0), d["mean"] + d["sem"].fillna(0)
            fig.add_trace(go.Scatter(x=np.r_[d["pseudotime"], d["pseudotime"][::-1]], y=np.r_[hi, lo[::-1]], fill="toself", line=dict(width=0),
                                     fillcolor="rgba(0,114,178,0.15)", showlegend=False, hoverinfo="skip"), row=r, col=c)
            fig.add_trace(go.Scatter(x=d["pseudotime"], y=d["mean"], mode="lines", line=dict(color=color, dash=DASH[j % 4], width=2.2), name=grp,
                                     legendgroup=grp, showlegend=i == 0, customdata=d["cells"],
                                     hovertemplate=f"{grp}: %{{y:.2f}} at %{{x:.2f}} (%{{customdata}} cells)<extra></extra>"), row=r, col=c)
    fig = _layout(fig, title, height=260 * rows + 60)
    fig.update_xaxes(title="Pseudotime", row=rows)
    fig.update_yaxes(title=ylab, col=1)
    return fig


@ST.styled("singlecell", after=S._finish)
def s_trend_lines(t, genes, names, groups, *, title="", ylab="Expression (log, normalised)"):
    n = len(genes)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axs = S._subplots((2.3 * cols + 0.8, 2.0 * rows + 0.4), rows, cols, squeeze=False, sharex=True)
    for i in range(rows * cols):
        ax = axs[i // cols][i % cols]
        if i >= n:
            ax.axis("off")
            continue
        g = genes[i]
        for j, grp in enumerate(groups):
            d = t[(t["gene"] == g) & (t["group"] == grp)].sort_values("pseudotime")
            if d.empty:
                continue
            ax.fill_between(d["pseudotime"], d["mean"] - d["sem"].fillna(0), d["mean"] + d["sem"].fillna(0), color="#0072B2", alpha=0.15, lw=0)
            ax.plot(d["pseudotime"], d["mean"], color="#0072B2", ls=MPL_DASH[j % 4], lw=1.6, label=grp)
        ax.set_title(names.get(g, g), style="italic", fontsize=_fs())
        if i % cols == 0:
            ax.set_ylabel(ylab)
        if i // cols == rows - 1:
            ax.set_xlabel("Pseudotime")
    h, lb = axs[0][0].get_legend_handles_labels()
    if h:
        fig.legend(h + [__import__("matplotlib").patches.Patch(color="#0072B2", alpha=0.15)], lb + ["± 1 standard error"], frameon=False,
                   loc="upper left", bbox_to_anchor=(1.0, 0.95), fontsize=_fs())
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=_fs() * 1.3)
    return fig


# ------------------------------------------------------------------------- signalling


def _circle(levels: list[str]) -> dict[str, tuple[float, float]]:
    k = len(levels)
    a = np.pi / 2 - 2 * np.pi * np.arange(k) / max(k, 1)
    return {g: (float(np.cos(t)), float(np.sin(t))) for g, t in zip(levels, a, strict=True)}


@ST.styled("singlecell", after=_tag)
def network(counts: pd.DataFrame, colors: dict[str, str], *, min_pairs: int = 2, title: str = "") -> go.Figure:
    """Sender -> receiver; line width = number of specific pairs; a loop = within one cell type. Colour = the sender."""
    levels = list(counts.index)
    pos = _circle(levels)
    v = counts.to_numpy(dtype=float)
    top = max(float(v.max()), 1.0)
    fig = go.Figure()
    for i, s in enumerate(levels):
        for j, r in enumerate(levels):
            n = v[i, j]
            if n < min_pairs:
                continue
            w = 0.6 + 6.4 * n / top
            (x0, y0), (x1, y1) = pos[s], pos[r]
            if s == r:
                t = np.linspace(0, 2 * np.pi, 40)
                cx, cy = x0 * 1.17, y0 * 1.17
                xs, ys = cx + 0.13 * np.cos(t), cy + 0.13 * np.sin(t)
            else:
                mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                nx, ny = -(y1 - y0), x1 - x0  # bend to one side so the two directions do not overlap
                t = np.linspace(0, 1, 30)
                bx, by = mx + 0.15 * nx, my + 0.15 * ny
                xs = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * bx + t ** 2 * x1
                ys = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * by + t ** 2 * y1
                xs, ys = xs[2:-3], ys[2:-3]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=colors.get(s, "#555"), width=w), opacity=0.7, showlegend=False,
                                     hovertemplate=f"{s} → {r}: {int(n)} pairs<extra></extra>"))
            if s != r:
                fig.add_annotation(x=xs[-1], y=ys[-1], ax=xs[-3], ay=ys[-3], xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2,
                                   arrowsize=1, arrowwidth=max(1.0, w * 0.5), arrowcolor=colors.get(s, "#555"), opacity=0.8)
    fig.add_trace(go.Scatter(x=[pos[g][0] for g in levels], y=[pos[g][1] for g in levels], mode="markers", text=levels,
                             marker=dict(size=18, color=[colors.get(g, "#555") for g in levels], line=dict(color="white", width=1.5)),
                             showlegend=False, hovertemplate="%{text}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[1.36 * pos[g][0] for g in levels], y=[1.36 * pos[g][1] for g in levels], mode="text", text=levels, showlegend=False,
                             textposition=[_side(pos[g])[0] for g in levels], hoverinfo="skip"))
    for n in sorted({min_pairs, int(round(top / 2)), int(top)}):
        if n >= min_pairs:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#555", width=0.6 + 6.4 * n / top), name=f"{n} pairs"))
    fig = _layout(fig, title, height=560)
    fig.update_layout(legend_title_text="Line width")
    fig.update_xaxes(visible=False, range=[-1.9, 1.9])
    fig.update_yaxes(visible=False, range=[-1.7, 1.7], scaleanchor="x")
    return fig


def _side(p) -> tuple[str, str, str]:
    """Where a cell type's name goes, outside its loop: to the right on the right side, to the left on the left, above at the top."""
    x, y = p
    if x > 0.3:
        return "middle right", "left", "center"
    if x < -0.3:
        return "middle left", "right", "center"
    return ("top center", "center", "bottom") if y > 0 else ("bottom center", "center", "top")


@ST.styled("singlecell", after=S._finish)
def s_network(counts, colors, *, min_pairs=2, title=""):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyArrowPatch
    levels = list(counts.index)
    pos = _circle(levels)
    v = counts.to_numpy(dtype=float)
    top = max(float(v.max()), 1.0)
    fig, ax = S._subplots((5.2, 4.2))
    for i, s in enumerate(levels):
        for j, r in enumerate(levels):
            n = v[i, j]
            if n < min_pairs:
                continue
            w = 0.4 + 4.0 * n / top
            if s == r:
                x0, y0 = pos[s]
                ax.add_patch(Circle((x0 * 1.17, y0 * 1.17), 0.13, fill=False, color=colors.get(s, "#555"), lw=w, alpha=0.7))
            else:
                ax.add_patch(FancyArrowPatch(pos[s], pos[r], connectionstyle="arc3,rad=0.25", arrowstyle="-|>", mutation_scale=6 + 2 * w,
                                             color=colors.get(s, "#555"), lw=w, alpha=0.7, shrinkA=9, shrinkB=9))
    for g in levels:
        x, y = pos[g]
        ax.scatter([x], [y], s=110, color=colors.get(g, "#555"), edgecolor="white", zorder=3)
        ha, va = _side(pos[g])[1:]
        ax.text(x * 1.36, y * 1.36, g, ha=ha, va=va, fontsize=_fs() * 0.85)
    ax.set(xlim=(-1.95, 1.95), ylim=(-1.75, 1.75), aspect="equal")
    ax.axis("off")
    ns = [n for n in sorted({min_pairs, int(round(top / 2)), int(top)}) if n >= min_pairs]
    ax.legend([Line2D([], [], color="#555", lw=0.4 + 4.0 * n / top) for n in ns], [f"{n} pairs" for n in ns], title="Line width", frameon=False,
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=_fs() * 0.8)
    S._title(ax, title)
    return fig


def _bubble_frame(t: pd.DataFrame, pairs_: list[str], links: list[str]) -> pd.DataFrame:
    d = t.assign(pair=t["ligand"] + " → " + t["receptor"], link=t["sender"] + " → " + t["receiver"])
    return d[d["pair"].isin(pairs_) & d["link"].isin(links)]


BUBBLE_PCT = (10, 50, 100)


def _bubble_px(p: np.ndarray) -> np.ndarray:
    return 4 + 12 * np.sqrt(np.clip(p, 0, 100) / 100)  # at most 16 px: plotly legend dots stop there


@ST.styled("singlecell", after=_tag)
def bubbles(t: pd.DataFrame, pairs_: list[str], links: list[str], *, lim: tuple[float, float], title: str = "") -> go.Figure:
    """Rows = ligand → receptor, columns = sender → receiver; size = % of cells with the less often seen of the two genes,
    colour = strength; a ring = specific (adjusted p < 0.05)."""
    d = _bubble_frame(t, pairs_, links)
    low = np.minimum(d["ligand_pct"], d["receptor_pct"]).to_numpy()
    fig = go.Figure(go.Scatter(x=d["link"], y=d["pair"], mode="markers", showlegend=False,
                               marker=dict(size=_bubble_px(low), color=d["strength"], colorscale=STRENGTH, cmin=lim[0], cmax=lim[1],
                                           colorbar=_cbar("Strength", x=1.02), line=dict(color=np.where(d["padj"] < 0.05, "#111", "rgba(0,0,0,0)"), width=1.2)),
                               customdata=np.column_stack([d["ligand_pct"], d["receptor_pct"], d["padj"]]),
                               hovertemplate="%{y}<br>%{x}<br>strength %{marker.color:.2f}; ligand in %{customdata[0]:.0f}%, receptor in %{customdata[1]:.0f}% of cells; adjusted p %{customdata[2]:.3g}<extra></extra>"))
    for p in BUBBLE_PCT:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=_bubble_px(np.array([p]))[0], color="#8e4fa8"), name=f"{p}% of cells",
                                 legendgroup="size", legendgrouptitle_text="Size (cells with the rarer gene):"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color="white", line=dict(color="#111", width=1.2)),
                             name="specific (adjusted p < 0.05)", legendgroup="ring"))
    fig = _layout(fig, title, height=max(420, 230 + 24 * len(pairs_)))
    fig.update_layout(legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom", groupclick="toggleitem"))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=links, tickangle=-45, title="Sender → receiver")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=pairs_[::-1], title="Ligand → receptor")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_bubbles(t, pairs_, links, *, lim, title=""):
    from matplotlib.colors import LinearSegmentedColormap
    d = _bubble_frame(t, pairs_, links)
    low = np.minimum(d["ligand_pct"], d["receptor_pct"]).to_numpy()
    fig, ax = S._subplots((2.6 + 0.3 * len(links), 1.4 + 0.22 * len(pairs_)))
    xi = {v: i for i, v in enumerate(links)}
    yi = {v: i for i, v in enumerate(pairs_)}
    cmap = LinearSegmentedColormap.from_list("s", STRENGTH)
    sc = ax.scatter(d["link"].map(xi), d["pair"].map(yi), s=(_bubble_px(low) * 0.75) ** 2, c=d["strength"], cmap=cmap, vmin=lim[0], vmax=lim[1],
                    edgecolors=np.where(d["padj"] < 0.05, "#111111", "none"), linewidths=0.8)
    ax.set_xticks(range(len(links)), links, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(pairs_)), pairs_)
    ax.set(xlim=(-0.6, len(links) - 0.4), ylim=(len(pairs_) - 0.4, -0.6), xlabel="Sender → receiver", ylabel="Ligand → receptor")
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Strength (mean log expression)")
    hs = [ax.scatter([], [], s=(_bubble_px(np.array([p]))[0] * 0.75) ** 2, color="#8e4fa8") for p in BUBBLE_PCT]
    hs.append(ax.scatter([], [], s=80, color="white", edgecolors="#111111"))
    ax.legend(hs, [f"{p}% of cells" for p in BUBBLE_PCT] + ["ring: specific (adj. p < 0.05)"], title="Size: cells with the rarer gene", frameon=False,
              loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4, fontsize=_fs() * 0.8)
    S._title(ax, title)
    return fig


@ST.styled("singlecell", after=_tag)
def change_bars(d: pd.DataFrame, a: str, b: str, *, title: str = "") -> go.Figure:
    """One bar per signal: strength in ``a`` minus strength in ``b`` (averaged over animals); dark = adjusted p < 0.05."""
    lab = (d["ligand"] + " → " + d["receptor"] + "  (" + d["sender"] + " → " + d["receiver"] + ")").tolist()
    sig = d["padj"] < 0.05
    col = np.where(d["difference"] > 0, np.where(sig, "#b2182b", "#f4a582"), np.where(sig, "#2166ac", "#92c5de"))
    fig = go.Figure(go.Bar(y=lab, x=d["difference"], orientation="h", marker_color=col, showlegend=False, customdata=d["padj"],
                           hovertemplate="%{y}: %{x:+.2f} (adjusted p %{customdata:.3g})<extra></extra>"))
    for k, c in ((f"stronger in {a}, adjusted p < 0.05", "#b2182b"), (f"stronger in {a}, not significant", "#f4a582"),
                 (f"stronger in {b}, adjusted p < 0.05", "#2166ac"), (f"stronger in {b}, not significant", "#92c5de")):
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=c, name=k))
    fig.add_vline(x=0, line=dict(color="#111", width=1))
    fig = _layout(fig, title, height=max(300, 110 + 22 * len(d)))
    fig.update_xaxes(title=f"Strength in {a} minus {b}   (← stronger in {b} · stronger in {a} →)", tickangle=0)
    fig.update_yaxes(type="category", autorange="reversed")
    return fig


@ST.styled("singlecell", after=S._finish)
def s_change_bars(d, a, b, *, title=""):
    from matplotlib.patches import Patch
    lab = (d["ligand"] + " → " + d["receptor"] + "  (" + d["sender"] + " → " + d["receiver"] + ")").tolist()
    sig = (d["padj"] < 0.05).to_numpy()
    col = np.where(d["difference"] > 0, np.where(sig, "#b2182b", "#f4a582"), np.where(sig, "#2166ac", "#92c5de"))
    fig, ax = S._subplots((3.2, 0.9 + 0.22 * len(d)))
    ax.barh(range(len(d)), d["difference"], color=col)
    ax.axvline(0, color="#111", lw=0.8)
    ax.set_yticks(range(len(d)), lab)
    ax.invert_yaxis()
    ax.set_xlabel(f"Strength in {a} minus {b}\n← stronger in {b} · stronger in {a} →")
    ax.legend([Patch(color=c) for c in ("#b2182b", "#f4a582", "#2166ac", "#92c5de")],
              [f"stronger in {a}, adj. p < 0.05", f"stronger in {a}, n.s.", f"stronger in {b}, adj. p < 0.05", f"stronger in {b}, n.s."],
              frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=_fs())
    S._title(ax, title)
    return fig


# ------------------------------------------------------------------------- several genes: stacked violins


@ST.styled("singlecell", after=_tag)
def stacked_violins(values: dict[str, dict[str, np.ndarray]], genes: list[str], groups: list[str], colors: dict[str, str], *,
                    title: str = "") -> go.Figure:
    """One row per gene, one column per group; each row has its own scale (``values``: gene -> group -> values of the cells)."""
    from plotly.subplots import make_subplots

    n = len(genes)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.012)
    for r, g in enumerate(genes, start=1):
        for i, grp in enumerate(groups):
            v = values[g].get(grp, np.zeros(0))
            if len(v) < 3 or np.ptp(v) == 0:
                fig.add_trace(go.Scatter(x=[i], y=[float(v.mean()) if len(v) else 0.0], mode="markers", marker=dict(color=colors.get(grp, "#888"), size=4),
                                         showlegend=False, hovertemplate=f"{g}, {grp}: all cells %{{y:.2f}}<extra></extra>"), row=r, col=1)
                continue
            fig.add_trace(go.Violin(x0=i, y=v, width=0.8, points=False, line=dict(color=colors.get(grp, "#888"), width=1), fillcolor=colors.get(grp, "#888"),
                                    opacity=0.6, spanmode="hard", scalemode="width", showlegend=False, hoverinfo="skip"), row=r, col=1)
        top = max((float(np.max(values[g][x])) for x in groups if len(values[g].get(x, []))), default=1.0)
        fig.update_yaxes(row=r, col=1, range=[0, max(top, 0.1) * 1.08], nticks=2)
    fig = _layout(fig, title, height=max(300, 130 + 62 * n))
    for r, g in enumerate(genes, start=1):
        ya = fig.layout["yaxis" if r == 1 else f"yaxis{r}"].domain
        fig.add_annotation(x=-0.035, y=(ya[0] + ya[1]) / 2, xref="paper", yref="paper", xanchor="right", showarrow=False, text=f"<i>{g}</i>",
                           font=dict(size=ST.get().font_size * 0.9))
    fig.update_layout(margin=dict(l=40 + 7 * max(len(g) for g in genes)))
    fig.update_xaxes(tickvals=list(range(len(groups))), ticktext=groups, range=[-0.6, len(groups) - 0.4], row=n, col=1,
                     tickangle=-40 if len(groups) > 5 else 0)
    fig.update_yaxes(tickfont_size=ST.get().font_size * 0.7)
    fig.add_annotation(x=1.0, y=1.0, xref="paper", yref="paper", xanchor="right", yanchor="bottom", showarrow=False,
                       text="each row: log expression, own scale", font=dict(size=ST.get().font_size * 0.75, color=ST.faint()))
    return fig


@ST.styled("singlecell", after=S._finish)
def s_stacked_violins(values, genes, groups, colors, *, title=""):
    n = len(genes)
    fig, axs = S._subplots((1.4 + 0.55 * len(groups), 0.35 + 0.42 * n), n, 1, squeeze=False, sharex=True)
    for r, g in enumerate(genes):
        ax = axs[r][0]
        for i, grp in enumerate(groups):
            v = values[g].get(grp, np.zeros(0))
            if len(v) >= 3 and np.ptp(v) > 0:
                b = ax.violinplot([v], [i], widths=0.8, showextrema=False)["bodies"][0]
                b.set(facecolor=colors.get(grp, "#888"), edgecolor=colors.get(grp, "#888"), alpha=0.6, linewidth=0.6)
            elif len(v):
                ax.plot(i, float(v.mean()), "o", ms=2, color=colors.get(grp, "#888"))
        ax.set_ylabel(g, rotation=0, ha="right", va="center", style="italic", fontsize=_fs() * 0.9)
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="y", labelsize=_fs() * 0.6)
        ax.locator_params(axis="y", nbins=2)
        ax.spines[["top", "right"]].set_visible(False)
    long = max((len(x) for x in groups), default=0) > 6
    axs[-1][0].set_xticks(range(len(groups)), groups, rotation=40 if long else 0, ha="right" if long else "center")
    axs[0][0].set_title("each row: log expression, own scale", loc="right", fontsize=_fs() * 0.7, color="#777777")
    fig.subplots_adjust(hspace=0.16)
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=_fs() * 1.3)
    return fig
