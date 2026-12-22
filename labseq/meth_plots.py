"""Figures for the methylation pages: interactive ``fn`` and publication ``s_fn`` twins with the same arguments."""

from __future__ import annotations

import matplotlib
import matplotlib.patches  # noqa: F401
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from labseq import plots as P
from labseq import static_plots as S
from labseq import style as ST
from labseq.analysis import methylation as MA
from labseq.analysis.methylation import STATES

SEGMENT_COLORS = {"UMR": "#1b9e77", "LMR": "#d95f02", "PMD": "#7570b3"}
STATE_COLORS = {"unmethylated": "#d9d9d9", "5mC": "#2166ac", "5hmC": "#e08214", "5mC + 5hmC": "#8e44ad"}
MARK_COLORS = {"total": "#4d4d4d", "5mC": "#2166ac", "5hmC": "#e08214", "5mC+5hmC": "#4d4d4d"}


def _gc(groups) -> dict[str, str]:
    return P.group_colors(list(groups))


# --------------------------------------------------------------------------- QC

@ST.styled("qc", after=P._tag)
def qc_bars(qc: pd.DataFrame, column: str, title: str = "", line: float | None = None, ylab: str = "") -> go.Figure:
    v = qc[column].astype(float)
    cols = [MARK_COLORS.get(str(m), ST.get().colors[0]) for m in qc.get("mark", pd.Series("total", index=qc.index))]
    fig = go.Figure(go.Bar(x=list(qc.index), y=v.to_numpy(), marker_color=cols,
                           hovertemplate="%{x}<br>%{y:.2f}<extra></extra>"))
    if line is not None:
        fig.add_hline(y=line, line=dict(color=ST.get().down, dash="dot", width=1), annotation_text=f"{line:g}",
                      annotation_position="top left", annotation_font=dict(size=10, color=ST.faint()))
    fig.update_yaxes(title=ylab or column)
    return P._layout(fig, title or column, height=360)


@ST.styled("qc", after=S._finish)
def s_qc_bars(qc, column, title="", line=None, ylab=""):
    v = qc[column].astype(float)
    fig, ax = S._subplots((max(3.5, 0.35 * len(qc) + 1.5), 3))
    cols = [MARK_COLORS.get(str(m), ST.get().colors[0]) for m in qc.get("mark", pd.Series("total", index=qc.index))]
    ax.bar(range(len(v)), v.to_numpy(), color=cols)
    ax.set_xticks(range(len(v)), list(qc.index), rotation=60, ha="right")
    if line is not None:
        ax.axhline(line, color=ST.get().down, ls=":", lw=1)
    ax.set_ylabel(ylab or column)
    S._title(ax, title or column)
    return fig


def _mark_dash(marks: pd.Series | None) -> dict:
    kinds = list(dict.fromkeys(marks)) if marks is not None else []
    return {s: [None, "dash", "dot"][min(kinds.index(m), 2)] for s, m in marks.items()} if len(kinds) > 1 else {}


def _with_mark(s, marks: pd.Series | None) -> str:
    return f"{s} ({marks[s]})" if marks is not None and marks.nunique() > 1 and s in marks.index else str(s)


@ST.styled("qc", after=P._tag)
def lines_by_sample(df: pd.DataFrame, title: str, xlab: str, ylab: str, groups: pd.Series | None = None,
                    logy: bool = False, marks: pd.Series | None = None) -> go.Figure:
    """One line per sample, coloured by group; with several ``marks`` (5mC + 5hmC, 5hmC) the later ones are dashed."""
    fig = go.Figure()
    dash = _mark_dash(marks)
    gc = _gc(groups.astype(str)) if groups is not None else {}
    for s in df.columns:
        c = gc.get(str(groups[s])) if groups is not None and s in groups.index else None
        fig.add_trace(go.Scatter(x=df.index, y=df[s], mode="lines", name=_with_mark(s, marks),
                                 line=dict(color=c, width=1.6, dash=dash.get(s))))
    fig.update_xaxes(title=xlab)
    fig.update_yaxes(title=ylab, type="log" if logy else None)
    return P._layout(fig, title, height=380)


@ST.styled("qc", after=S._finish)
def s_lines_by_sample(df, title, xlab, ylab, groups=None, logy=False, marks=None):
    fig, ax = S._subplots((4.2, 3))
    dash = _mark_dash(marks)
    gc = _gc(groups.astype(str)) if groups is not None else {}
    for s in df.columns:
        c = gc.get(str(groups[s])) if groups is not None and s in groups.index else None
        ax.plot(df.index, df[s], lw=1.2, label=_with_mark(s, marks), color=c,
                ls={"dash": "--", "dot": ":"}.get(dash.get(s), "-"))
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.legend(frameon=False, fontsize="x-small")
    S._title(ax, title)
    return fig


@ST.styled("qc", after=P._tag)
def mbias(mb: dict[str, pd.DataFrame], title: str = "M-bias: CpG methylation along the read") -> go.Figure:
    fig = go.Figure()
    for s, d in mb.items():
        for rd, g in d.groupby("read"):
            fig.add_trace(go.Scatter(x=g["position"], y=g["pct"], mode="lines", name=f"{s} {rd}",
                                     line=dict(dash="dot" if rd == "R2" else None, width=1.4)))
    fig.update_xaxes(title="Position in the read (bp)")
    fig.update_yaxes(title="CpG methylation (%)")
    return P._layout(fig, title, height=380)


@ST.styled("qc", after=S._finish)
def s_mbias(mb, title="M-bias: CpG methylation along the read"):
    fig, ax = S._subplots((4.2, 3))
    for s, d in mb.items():
        for rd, g in d.groupby("read"):
            ax.plot(g["position"], g["pct"], lw=1, ls=":" if rd == "R2" else "-", label=f"{s} {rd}")
    ax.set_xlabel("Position in the read (bp)")
    ax.set_ylabel("CpG methylation (%)")
    ax.legend(frameon=False, fontsize="x-small")
    S._title(ax, title)
    return fig


# --------------------------------------------------------------------------- differential

def _dm_classes(t: pd.DataFrame, alpha: float, delta: float) -> pd.Series:
    sig = (t["padj"] < alpha) & (t["delta"].abs() >= delta)
    return pd.Series(np.select([sig & (t["delta"] > 0), sig & (t["delta"] < 0)], ["Hyper", "Hypo"], "n.s."),
                     index=t.index)


def _delta_lim(d: pd.DataFrame, delta: float) -> float:
    """Half the width of a volcano: the largest Δ with some room, at most the possible ±100."""
    return float(min(105, max(d["delta"].abs().max() * 1.15, 2.5 * delta, 10))) if len(d) else 105.0


@ST.styled("volcano", after=P._tag)
def dm_volcano(t: pd.DataFrame, alpha: float = 0.05, delta: float = 10.0, title: str = "", n_labels: int = 10,
               highlight: dict | None = None, labels: list[str] | None = None, dim_others: bool = False,
               shift: float | None = None, relative: bool = False) -> go.Figure:
    """Δ methylation (test − reference, percentage points) against −log10 p. ``shift``: the genome-wide change, drawn
    as a line; ``relative``: Δ after subtracting it (column ``delta_vs_genome``). ``highlight``: list name -> gene
    symbols (regions of those genes drawn on top in their own colour); ``labels``: extra genes to label."""
    d = t.dropna(subset=["pvalue", "delta"]).copy()
    if relative:
        d["delta"] = d["delta_vs_genome"]
    d["nlp"] = P.neg_log10_p(d["pvalue"])
    d["cls"] = _dm_classes(d, alpha, delta)
    s = ST.get()
    cols = {"Hyper": s.up, "Hypo": s.down, "n.s.": P.ns()}
    fig = go.Figure()
    psize = 5 * s.point_size * (1.8 if len(d) < 300 else 1.2 if len(d) < 3000 else 1)  # few points: bigger dots
    drawn = 0
    for cls in ("n.s.", "Hypo", "Hyper"):
        g = d[d["cls"] == cls]
        n = len(g)
        g = P.thin(g)
        drawn += len(g)
        cd = np.c_[g.get("meth_ref", pd.Series(np.nan, index=g.index)), g.get("meth_test", pd.Series(
            np.nan, index=g.index)), g["padj"]]
        fig.add_trace(go.Scattergl(
            x=g["delta"], y=g["nlp"], mode="markers", name=f"{cls} ({n:,})", text=g["gene_name"].astype(str),
            ids=list(g.index.astype(str)), customdata=cd,
            marker=dict(color=P.ns() if dim_others and highlight else cols[cls], size=psize,
                        opacity=s.opacity * (0.4 if dim_others and highlight else 1)),
            hovertemplate="<b>%{text}</b><br>%{customdata[0]:.0f} → %{customdata[1]:.0f} % (Δ " + ("vs genome " if relative else "")
                          + "%{x:+.1f})<br>padj %{customdata[2]:.2e}<extra></extra>"))
    P.thin_note(fig, drawn, len(d))
    sym = d["gene_name"].astype(str).str.upper() if highlight or labels else None
    for i, (hn, genes) in enumerate((highlight or {}).items()):
        g = d[sym.isin({str(x).upper() for x in genes})]
        if len(g):
            fig.add_trace(go.Scattergl(x=g["delta"], y=g["nlp"], mode="markers", name=f"{hn} ({len(g):,})",
                                       text=g["gene_name"].astype(str), ids=list(g.index.astype(str)),
                                       marker=dict(color=s.colors[(i + 2) % len(s.colors)], size=8 * s.point_size,
                                                   line=dict(color="#222222", width=0.6)),
                                       hovertemplate="<b>%{text}</b><br>Δ %{x:+.1f}<extra></extra>"))
    top = d[d["cls"] != "n.s."].nsmallest(n_labels, "pvalue")
    if labels:
        top = pd.concat([top, d[sym.isin({x.upper() for x in labels})].nsmallest(50, "pvalue")])
        top = top[~top.index.duplicated()]
    lim = _delta_lim(d, delta)
    lo_y, hi_y = (float(d["nlp"].min()), float(d["nlp"].max())) if len(d) else (0.0, 1.0)
    if len(top):  # labels kept apart from each other and from the dots (room above the top dots)
        texts = [str(x)[:24] for x in top["gene_name"]]
        pos = P.scatter_labels(top["delta"], top["nlp"], texts, pd.concat([d["delta"], pd.Series([-lim, lim])]),
                               pd.concat([d["nlp"], pd.Series([0.0, 0.0])]), headroom=0.22)
        for (_, r), tx, (ax, ay) in zip(top.iterrows(), texts, pos, strict=True):
            fig.add_annotation(x=r["delta"], y=r["nlp"], ax=ax, ay=ay, axref="x", ayref="y", text=tx,
                               showarrow=True, arrowhead=0, arrowwidth=0.7, arrowcolor=ST.faint(),
                               font=dict(size=s.font_size * s.label_size), bgcolor=ST.label_bg())
        hi_y = max(hi_y, max(p[1] for p in pos))
    if delta > 0:
        for x in (delta, -delta):
            fig.add_vline(x=x, line=dict(color=ST.faint(), dash="dot", width=1), annotation_text=f"{x:+g}",
                          annotation_position="top", annotation_yanchor="bottom", annotation_font=dict(size=10, color=ST.faint()))
    if shift is not None and not relative:
        fig.add_vline(x=shift, line=dict(color=s.colors[2 % len(s.colors)], dash="dash", width=1.5))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"genome-wide change ({shift:+.0f})",
                                 line=dict(color=s.colors[2 % len(s.colors)], dash="dash", width=1.5)))
    n0 = int((d["pvalue"] <= 0).sum())
    if n0:
        fig.add_annotation(xref="paper", yref="paper", x=0, y=1.0, xanchor="left", yanchor="bottom", yshift=2,
                           text=f"{n0:,} with p < 1e-300 drawn on the top line", showarrow=False,
                           font=dict(size=10, color=ST.faint()))
    fig.update_xaxes(title="Δ methylation minus genome-wide change (points)" if relative else
                     "Δ methylation (percentage points)", range=[-lim, lim])
    fig.update_yaxes(title="-log10 p-value", range=[lo_y - 0.03 * (hi_y - lo_y), hi_y + 0.06 * (hi_y - lo_y)])
    return P._layout(fig, P.titled("Volcano", title) if title else "Differential methylation", height=520,
                     dragmode="lasso")


@ST.styled("volcano", after=S._finish)
def s_dm_volcano(t, alpha=0.05, delta=10.0, title="", n_labels=10, highlight=None, labels=None, dim_others=False,
                 shift=None, relative=False):
    d = t.dropna(subset=["pvalue", "delta"]).copy()
    if relative:
        d["delta"] = d["delta_vs_genome"]
    d["nlp"] = P.neg_log10_p(d["pvalue"])
    d["cls"] = _dm_classes(d, alpha, delta)
    s = ST.get()
    cols = {"Hyper": s.up, "Hypo": s.down, "n.s.": P.ns()}
    fig, ax = S._subplots((4.2, 4))
    for cls in ("n.s.", "Hypo", "Hyper"):
        g = d[d["cls"] == cls]
        n, g = len(g), P.thin(g)
        ax.scatter(g["delta"], g["nlp"], s=max(2, 4 * s.point_size), c=P.ns() if dim_others and highlight else cols[cls],
                   alpha=s.opacity, lw=0, label=f"{cls} ({n:,})", rasterized=len(g) > 5000)
    sym = d["gene_name"].astype(str).str.upper()
    for i, (hn, genes) in enumerate((highlight or {}).items()):
        g = d[sym.isin({str(x).upper() for x in genes})]
        if len(g):
            ax.scatter(g["delta"], g["nlp"], s=max(4, 8 * s.point_size), c=s.colors[(i + 2) % len(s.colors)],
                       edgecolors="#222222", linewidths=0.4, label=f"{hn} ({len(g):,})")
    top = d[d["cls"] != "n.s."].nsmallest(n_labels, "pvalue")
    if labels:
        top = pd.concat([top, d[sym.isin({x.upper() for x in labels})].nsmallest(50, "pvalue")])
        top = top[~top.index.duplicated()]
    for x in (delta, -delta):
        ax.axvline(x, color="#999999", ls=":", lw=0.8)
    if shift is not None and not relative:
        ax.axvline(shift, color=s.colors[2 % len(s.colors)], ls="--", lw=1, label=f"genome-wide change ({shift:+.0f})")
    ax.set_xlim(-_delta_lim(d, delta), _delta_lim(d, delta))
    S.label_points(fig, ax, top["delta"], top["nlp"], [str(g)[:24] for g in top["gene_name"]], d["delta"], d["nlp"], 0.9)
    ax.set_xlabel("Δ methylation minus genome-wide change (points)" if relative else "Δ methylation (percentage points)")
    ax.set_ylabel("-log10 p-value")
    S._legend_below(ax)
    S._title(ax, title or "Differential methylation")
    return fig


HEAT_SCALES = {"pct": "% methylation (0-100)", "z": "Row z-score", "centred": "Difference from the row mean"}


def _heat_prep(beta: pd.DataFrame, groups: pd.Series, scale: str = "pct", cluster_rows: bool = True,
               cluster_cols: bool = False, means: bool = False, row_split: pd.Series | None = None):
    """Matrix to draw (rows x columns), the column groups and the row annotation, with the heatmap options."""
    b = beta.dropna(thresh=max(2, beta.shape[1] // 2))
    if b.empty:
        raise ValueError("No region has values in enough samples.")
    g = groups.astype(str).reindex(b.columns)
    if means:
        b = b.T.groupby(g.to_numpy()).mean().T
        g = pd.Series(b.columns.astype(str), index=b.columns)
    cols = sorted(b.columns, key=lambda c: (str(g.get(c, "")), str(c)))
    b = b[cols]
    if scale == "z":
        sd = b.std(axis=1).replace(0, np.nan)
        b = b.sub(b.mean(axis=1), axis=0).div(sd, axis=0)
    elif scale == "centred":
        b = b.sub(b.mean(axis=1), axis=0)
    filled = b.fillna(b.mean(axis=1).mean() if scale == "pct" else 0).to_numpy()
    rs = row_split.reindex(b.index).fillna("") if row_split is not None else None
    if cluster_rows and len(b) > 2:
        if rs is not None:  # cluster within each block (e.g. hyper, then hypo)
            order = []
            for lvl in pd.unique(rs):
                idx = np.flatnonzero((rs == lvl).to_numpy())
                sub = filled[idx]
                order += list(idx[P._cluster_order(sub)] if len(idx) > 2 else idx)
        else:
            order = P._cluster_order(filled)
        b = b.iloc[order]
    elif rs is not None:
        b = b.loc[rs.sort_values(kind="stable").index]
    if cluster_cols and b.shape[1] > 2:
        b = b.iloc[:, P._cluster_order(np.nan_to_num(b.to_numpy().T))]
    rs = rs.reindex(b.index) if rs is not None else None
    return b, g, rs


def _heat_limits(scale: str, b: pd.DataFrame):
    if scale == "pct":
        return 0.0, 100.0, "% meth"
    lim = float(np.nanquantile(np.abs(b.to_numpy()), 0.98)) if np.isfinite(b.to_numpy()).any() else 1.0
    return -(lim or 1.0), (lim or 1.0), ("z-score" if scale == "z" else "Δ from mean (%)")


@ST.styled("heatmap", after=P._tag)
def meth_heatmap(beta: pd.DataFrame, groups: pd.Series, title: str = "", scale: str = "pct",
                 cluster_rows: bool = True, cluster_cols: bool = False, means: bool = False,
                 row_split: pd.Series | None = None, labels: bool | None = None) -> go.Figure:
    """% methylation per region (rows) and sample or group mean (columns): 0 = blue, 100 = red. Options: row
    z-score / centring, clustering of rows (within ``row_split`` blocks, e.g. hyper / hypo) and columns, group
    means, row labels."""
    b, g, rs = _heat_prep(beta, groups, scale, cluster_rows, cluster_cols, means, row_split)
    cols = list(b.columns)
    lo, hi, cb = _heat_limits(scale, b)
    x = [str(c) for c in cols]
    xi = list(range(len(cols)))  # numeric columns: the Direction strip can sit left of them at -0.9
    fig = go.Figure(go.Heatmap(z=b.to_numpy(), x=xi, y=P.unique_labels(b.index), zmin=lo, zmax=hi,
                               colorscale="RdBu_r", colorbar=dict(title=cb), customdata=[x] * len(b),
                               hovertemplate="%{y}<br>%{customdata}: %{z:.1f}<extra></extra>"))
    gc = _gc(g.reindex(cols))
    for i, c in enumerate(cols):
        fig.add_shape(type="rect", xref="x", yref="paper", x0=i - 0.5, x1=i + 0.5, y0=1.0, y1=1.0,
                      fillcolor=gc.get(str(g.get(c)), "#999999"), line=dict(width=0), opacity=1, layer="above",
                      name="groupbar")
    fig.add_annotation(x=-0.5, y=1.0, xref="x", yref="paper", text="Group", showarrow=False, xanchor="right",
                       yanchor="middle", xshift=-6, font=dict(size=11), name="grouplabel")
    for lvl, col in zip(dict.fromkeys(g.reindex(cols).astype(str)), [gc[k] for k in dict.fromkeys(
            g.reindex(cols).astype(str))], strict=True):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=lvl, legendgroup="group",
                                 legendgrouptitle_text="Group", marker=dict(color=col, size=10, symbol="square")))
    tickvals, ticktext = x, x
    if rs is not None:
        rc = {"hyper": UP, "hypo": DOWN}
        ys = list(b.index.astype(str))
        for lvl in pd.unique(rs):
            idx = [ys[i] for i in np.flatnonzero((rs == lvl).to_numpy())]
            fig.add_trace(go.Scatter(x=[-0.9] * len(idx), y=idx, mode="markers", name=str(lvl),
                                     legendgroup="direction", legendgrouptitle_text="Direction",
                                     marker=dict(symbol="square", size=8, color=rc.get(str(lvl), "#999999")),
                                     hoverinfo="skip"))
        tickvals, ticktext = [-0.9, *range(len(x))], ["Direction", *x]
    fig.update_xaxes(tickmode="array", tickvals=tickvals if rs is not None else xi, ticktext=ticktext,
                     range=[-1.4 if rs is not None else -0.5, len(x) - 0.5], showgrid=False, zeroline=False,
                     tickangle=-30 if max(map(len, ticktext)) > 8 else 0)
    show = labels if labels is not None else len(b) <= 60
    size = max(7, min(11, 900 / max(len(b), 1)))
    fig.update_yaxes(showticklabels=show, range=[len(b) - 0.5, -0.5], tickfont=dict(size=size),
                     dtick=1 if show else None, ticks="outside" if show else "")
    fig = P._layout(fig, title or "Methylation of the changed regions", height=min(1400, 300 + (12 if show else 7)
                                                                                  * len(b)))
    fig.update_layout(margin=dict(t=100, l=70))
    fig = P.heat_side(fig)
    ph = fig.layout.height - fig.layout.margin.t - fig.layout.margin.b
    y0, y1 = 1 + 8 / ph, 1 + 26 / ph  # the group bar: 18 px high, 8 px above the heatmap
    fig.update_shapes(dict(y0=y0, y1=y1), selector=dict(name="groupbar"))
    fig.update_annotations(dict(y=(y0 + y1) / 2), selector=dict(name="grouplabel"))
    return fig


@ST.styled("heatmap", after=S._finish)
def s_meth_heatmap(beta, groups, title="", scale="pct", cluster_rows=True, cluster_cols=False, means=False,
                   row_split=None, labels=None):
    b, g, rs = _heat_prep(beta, groups, scale, cluster_rows, cluster_cols, means, row_split)
    cols = list(b.columns)
    lo, hi, cb = _heat_limits(scale, b)
    fig, ax = S._subplots((max(3, 0.4 * len(cols) + 1.8), 4.5))
    im = ax.imshow(b.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=lo, vmax=hi, interpolation="nearest")
    gc = _gc(g.reindex(cols))
    for i, c in enumerate(cols):
        ax.add_patch(matplotlib.patches.Rectangle((i - 0.5, -0.5 - max(1, len(b) * 0.03)), 1, max(1, len(b) * 0.03),
                                                  color=gc.get(str(g.get(c)), "#999999"), clip_on=False))
    if rs is not None:
        rc = {"hyper": UP, "hypo": DOWN}
        for i, v in enumerate(rs.astype(str)):
            ax.add_patch(matplotlib.patches.Rectangle((-0.5 - 0.6, i - 0.5), 0.5, 1, color=rc.get(v, "#999999"),
                                                      clip_on=False))
    ax.set_xticks(range(len(cols)), [str(c) for c in cols], rotation=60, ha="right")
    show = labels if labels is not None else len(b) <= 60
    ax.set_yticks(range(len(b)) if show else [], list(b.index.astype(str)) if show else [], fontsize="xx-small")
    fig.colorbar(im, ax=ax, label=cb, shrink=0.6)
    if rs is not None and show:  # names go left of the hyper / hypo strip, which is 0.6 columns wide
        ax.tick_params(axis="y", length=0, pad=0.6 * ax.get_window_extent().width / len(cols) * 72 / fig.dpi + 3)
    strip = max(1, len(b) * 0.03) * ax.get_window_extent().height / len(b) * 72 / fig.dpi
    S._title(ax, title or "Methylation of the changed regions", pad=strip + 5)
    handles = [matplotlib.patches.Patch(color=gc[k], label=k) for k in dict.fromkeys(g.reindex(cols).astype(str))
               if k in gc]
    if rs is not None:
        handles += [matplotlib.patches.Patch(color=rc[k], label=k) for k in rc if (rs.astype(str) == k).any()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 0.95), frameon=False, fontsize="small")
    return fig


# --------------------------------------------------------------------------- regions

def _two_lines(name: str, br: str = "<br>", width: int = 18) -> str:
    """A long name on two or three short lines, so that axis labels don't take the room of the plot."""
    import textwrap

    return br.join(textwrap.wrap(str(name), width, break_long_words=False)) or str(name)


@ST.styled("qc", after=P._tag)
def region_boxes(levels: dict[str, pd.DataFrame], groups: pd.Series, title: str = "",
                 ylab: str = "% methylation (mean of replicates)", pct: bool = True) -> go.Figure:
    """Box plots of % methylation (or another value, ``pct=False``) per region set (x) and group (colour)."""
    fig = go.Figure()
    gs = list(dict.fromkeys(groups.astype(str)))
    gc = _gc(gs)
    for g in gs:
        xs, ys = [], []
        for name, lev in levels.items():
            cols = [c for c in lev.columns if str(groups.get(c)) == g]
            v = lev[cols].mean(axis=1).dropna().to_numpy()
            xs += [_two_lines(name)] * len(v)
            ys += list(v)
        fig.add_trace(go.Box(x=xs, y=ys, name=g, marker_color=gc[g], boxpoints=False))
    fig.update_layout(boxmode="group")
    fig.update_yaxes(title=ylab, range=[0, 100] if pct else None)
    return P._layout(fig, title or "Methylation by region type", height=420)


@ST.styled("qc", after=S._finish)
def s_region_boxes(levels, groups, title="", ylab="% methylation (mean of replicates)", pct=True):
    gs = list(dict.fromkeys(groups.astype(str)))
    gc = _gc(gs)
    names = list(levels)
    fig, ax = S._subplots((max(3.5, 1.1 * len(names) + 1), 3.2))
    w = 0.8 / max(len(gs), 1)
    for j, g in enumerate(gs):
        data = []
        for name in names:
            lev = levels[name]
            cols = [c for c in lev.columns if str(groups.get(c)) == g]
            data.append(lev[cols].mean(axis=1).dropna().to_numpy())
        pos = np.arange(len(names)) + (j - (len(gs) - 1) / 2) * w
        bp = S.boxplot(ax, data, positions=pos, widths=w * 0.9, patch_artist=True)
        for b_ in bp["boxes"]:
            b_.set_facecolor(gc[g])
        ax.plot([], [], color=gc[g], lw=6, label=g)
    long = max(map(len, names), default=0) > 14
    ax.set_xticks(range(len(names)), [_two_lines(x, "\n") for x in names], rotation=45 if long else 30, ha="right")
    if pct:
        ax.set_ylim(0, 100)
    ax.set_ylabel(ylab)
    ax.legend(frameon=False, fontsize="x-small")
    S._title(ax, title or "Methylation by region type")
    return fig


@ST.styled("chromatin", after=P._tag)
def metaplot(mp: pd.DataFrame, scaled: bool, title: str = "", ylab: str = "% methylation",
             start: str = "start", end: str = "end", flank: str = "flank", smooth: int = 1) -> go.Figure:
    """Mean methylation along scaled regions (``scaled``: flank | start..end | flank) or around centres. Bins
    without CpGs are bridged (no gaps); ``smooth``: running mean over that many bins."""
    fig = go.Figure()
    key = "group" if "series" not in mp else "series"
    gc = _gc(mp[key].astype(str).unique())
    for g, d in mp.groupby(key, sort=False):
        d = d.sort_values("position")
        y = d["pct"].rolling(smooth, center=True, min_periods=1).mean() if smooth > 1 else d["pct"]
        fig.add_trace(go.Scatter(x=d["position"], y=y, mode="lines", name=str(g), connectgaps=True,
                                 line=dict(color=gc.get(str(g)), width=2, dash=d["dash"].iloc[0] if "dash" in d
                                           else None)))
    if scaled:
        fig.update_xaxes(tickvals=[-1, 0, 1, 2], ticktext=[f"−{flank}", start, end, f"+{flank}"], range=[-1, 2])
        for x in (0, 1):
            fig.add_vline(x=x, line=dict(color=ST.faint(), dash="dot", width=1))
    else:
        fig.update_xaxes(title="Distance from the centre (bp)")
        fig.add_vline(x=0, line=dict(color=ST.faint(), dash="dot", width=1))
    fig.update_yaxes(title=ylab)
    return P._layout(fig, title or "Methylation profile", height=400)


@ST.styled("chromatin", after=S._finish)
def s_metaplot(mp, scaled, title="", ylab="% methylation", start="start", end="end", flank="flank", smooth=1):
    fig, ax = S._subplots((4, 3))
    key = "group" if "series" not in mp else "series"
    gc = _gc(mp[key].astype(str).unique())
    for g, d in mp.groupby(key, sort=False):
        d = d.sort_values("position")
        y = d["pct"].rolling(smooth, center=True, min_periods=1).mean() if smooth > 1 else d["pct"]
        ok = y.notna()  # bins without CpGs are bridged, as on screen
        ax.plot(d["position"][ok], y[ok], lw=1.5, label=str(g), color=gc.get(str(g)),
                ls={"dash": "--", "dot": ":"}.get(d["dash"].iloc[0], "-") if "dash" in d else "-")
    if scaled:
        ax.set_xticks([-1, 0, 1, 2], [f"−{flank}", start, end, f"+{flank}"])
        for x in (0, 1):
            ax.axvline(x, color="#999999", ls=":", lw=0.8)
    else:
        ax.set_xlabel("Distance from the centre (bp)")
        ax.axvline(0, color="#999999", ls=":", lw=0.8)
    ax.set_ylabel(ylab)
    ax.legend(frameon=False, fontsize="x-small")
    S._title(ax, title or "Methylation profile")
    return fig


# --------------------------------------------------------------------------- 5mC + 5hmC

@ST.styled("compare", after=P._tag)
def state_bars(counts: pd.DataFrame, title: str = "") -> go.Figure:
    """Stacked % of regions per state; rows of ``counts`` = bars (group or region type), columns = states."""
    pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    fig = go.Figure()
    for stt in STATES:
        if stt in pct:
            fig.add_trace(go.Bar(x=list(pct.index.astype(str)), y=pct[stt], name=stt, marker_color=STATE_COLORS[stt],
                                 customdata=counts[stt], hovertemplate="%{x}<br>" + stt +
                                 ": %{y:.1f} % (%{customdata:,})<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="% of regions", range=[0, 100])
    return P._layout(fig, title or "5mC / 5hmC states", height=420)


@ST.styled("compare", after=S._finish)
def s_state_bars(counts, title=""):
    pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    fig, ax = S._subplots((max(3, 0.7 * len(pct) + 1.5), 3.2))
    bottom = np.zeros(len(pct))
    for stt in STATES:
        if stt in pct:
            ax.bar(range(len(pct)), pct[stt].fillna(0), bottom=bottom, color=STATE_COLORS[stt], label=stt)
            bottom += pct[stt].fillna(0).to_numpy()
    ax.set_xticks(range(len(pct)), list(pct.index.astype(str)), rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of regions")
    ax.legend(frameon=False, fontsize="x-small", bbox_to_anchor=(1, 1), loc="upper left")
    S._title(ax, title or "5mC / 5hmC states")
    return fig


@ST.styled("compare", after=P._tag)
def transition_map(t: pd.DataFrame, a: str, b: str, title: str = "") -> go.Figure:
    z = t.to_numpy()
    txt = [[f"{v:,}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=np.log10(z + 1), x=list(t.columns), y=list(t.index), text=txt,
                               texttemplate="%{text}", colorscale="Blues", showscale=False,
                               hovertemplate=f"{a}: %{{y}}<br>{b}: %{{x}}<br>%{{text}} regions<extra></extra>"))
    fig.update_xaxes(title=f"State in {b}")
    fig.update_yaxes(title=f"State in {a}", autorange="reversed")
    return P._layout(fig, title or f"State changes {a} → {b}", height=420)


@ST.styled("compare", after=S._finish)
def s_transition_map(t, a, b, title=""):
    z = t.to_numpy()
    fig, ax = S._subplots((3.8, 3.4))
    ax.imshow(np.log10(z + 1), cmap="Blues")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z[i, j]:,}", ha="center", va="center", fontsize="x-small")
    ax.set_xticks(range(len(t.columns)), list(t.columns), rotation=30, ha="right")
    ax.set_yticks(range(len(t.index)), list(t.index))
    ax.set_xlabel(f"State in {b}")
    ax.set_ylabel(f"State in {a}")
    S._title(ax, title or f"State changes {a} → {b}")
    return fig


@ST.styled("compare", after=P._tag)
def joint_scatter(d: pd.DataFrame, cut: float, title: str = "", xlab: str = "Δ 5mC (percentage points)",
                  ylab: str = "Δ 5hmC (percentage points)", xcol: str = "d5mC", ycol: str = "d5hmC") -> go.Figure:
    """Δ of one measure vs another per region, coloured by quadrant."""
    fig = go.Figure()
    q = d["quadrant"].astype(str)
    order = q.value_counts().index
    pal = ST.get().colors
    for i, name in enumerate(order):
        g = d[q == name]
        grey = "=" in name and name.count("=") == 2 or name in ("neither", "")
        fig.add_trace(go.Scattergl(x=g[xcol], y=g[ycol], mode="markers", name=f"{name} ({len(g):,})",
                                   text=g.get("label", pd.Series(g.index, index=g.index)).astype(str),
                                   ids=list(g.index.astype(str)),
                                   marker=dict(size=P.dot_size(len(d)), opacity=ST.get().opacity,
                                               color=P.ns() if grey else pal[i % len(pal)]),
                                   hovertemplate="<b>%{text}</b><br>%{x:+.1f}, %{y:+.1f}<extra></extra>"))
    for v in (cut, -cut):
        fig.add_vline(x=v, line=dict(color=ST.faint(), dash="dot", width=1), annotation_text=f"{v:+g}",
                      annotation_position="bottom", annotation_font=dict(size=10, color=ST.faint()))
        fig.add_hline(y=v, line=dict(color=ST.faint(), dash="dot", width=1), annotation_text=f"{v:+g}",
                      annotation_position="top left", annotation_font=dict(size=10, color=ST.faint()))
    fig.update_xaxes(title=xlab)
    fig.update_yaxes(title=ylab)
    return P._layout(fig, title or "Change of 5mC vs change of 5hmC", height=520, dragmode="lasso")


@ST.styled("compare", after=S._finish)
def s_joint_scatter(d, cut, title="", xlab="Δ 5mC (percentage points)", ylab="Δ 5hmC (percentage points)",
                    xcol="d5mC", ycol="d5hmC"):
    fig, ax = S._subplots((4.2, 4))
    q = d["quadrant"].astype(str)
    pal = ST.get().colors
    for i, name in enumerate(q.value_counts().index):
        g = d[q == name]
        grey = "=" in name and name.count("=") == 2 or name in ("neither", "")
        ax.scatter(g[xcol], g[ycol], s=max(2, 4 * ST.get().point_size), lw=0, alpha=ST.get().opacity,
                   c=P.ns() if grey else pal[i % len(pal)], label=f"{name} ({len(g):,})", rasterized=len(g) > 5000)
    for v in (cut, -cut):
        ax.axvline(v, color="#999999", ls=":", lw=0.8)
        ax.axhline(v, color="#999999", ls=":", lw=0.8)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.legend(frameon=False, fontsize="xx-small", bbox_to_anchor=(1, 1), loc="upper left")
    S._title(ax, title or "Change of 5mC vs change of 5hmC")
    return fig


# =========================================================================== 0.7.0: more views

UP, DOWN = "#c0392b", "#2c7bb6"  # hyper, hypo


def _sig_class(t: pd.DataFrame, alpha: float, delta: float) -> pd.Series:
    d = t["delta"] if "delta" in t else t["log2FoldChange"]
    sig = (t["padj"] < alpha) & (d.abs() >= delta)
    return pd.Series(np.where(sig & (d > 0), "hyper", np.where(sig, "hypo", "ns")), index=t.index)


# --------------------------------------------------------------------------- distributions

@ST.styled("qc", after=P._tag)
def violins(long: pd.DataFrame, title: str = "", ylab: str = "% methylation", kind: str = "violin") -> go.Figure:
    """One violin (or density line) per sample; ``long`` has sample, group, value."""
    gc = _gc(long["group"].astype(str).unique())
    fig = go.Figure()
    for s, d in long.groupby("sample", sort=False):
        g = str(d["group"].iloc[0])
        if kind == "density":
            h, e = np.histogram(d["value"], bins=50, range=(0, 100), density=True)
            fig.add_trace(go.Scatter(x=(e[:-1] + e[1:]) / 2, y=h, mode="lines", name=str(s),
                                     line=dict(color=gc[g], width=1.6)))
        else:
            fig.add_trace(go.Violin(y=d["value"], name=str(s), line_color=gc[g], fillcolor=gc[g], opacity=0.6,
                                    box_visible=True, meanline_visible=False, points=False, spanmode="hard"))
    if kind == "density":
        fig.update_xaxes(title=ylab)
        fig.update_yaxes(title="density")
    else:
        fig.update_yaxes(title=ylab, range=[0, 100])
    return P._layout(fig, title or "Methylation per sample", height=400, showlegend=kind == "density")


@ST.styled("qc", after=S._finish)
def s_violins(long, title="", ylab="% methylation", kind="violin"):
    gc = _gc(long["group"].astype(str).unique())
    names = list(dict.fromkeys(long["sample"]))
    fig, ax = S._subplots((max(3.5, 0.5 * len(names) + 1.5), 3.2))
    if kind == "density":
        for s in names:
            d = long[long["sample"] == s]
            h, e = np.histogram(d["value"], bins=50, range=(0, 100), density=True)
            ax.plot((e[:-1] + e[1:]) / 2, h, lw=1.2, color=gc[str(d["group"].iloc[0])], label=str(s))
        ax.set_xlabel(ylab)
        ax.set_ylabel("density")
        ax.legend(frameon=False, fontsize="xx-small")
    else:
        data = [long.loc[long["sample"] == s, "value"].to_numpy() for s in names]
        vp = ax.violinplot(data, showextrema=False)
        for b_, s in zip(vp["bodies"], names, strict=True):
            b_.set_facecolor(gc[str(long.loc[long["sample"] == s, "group"].iloc[0])])
            b_.set_alpha(0.7)
        S.boxplot(ax, data, widths=0.12)
        ax.set_xticks(range(1, len(names) + 1), names, rotation=60, ha="right")
        ax.set_ylim(0, 100)
        ax.set_ylabel(ylab)
    S._title(ax, title or "Methylation per sample")
    return fig


# --------------------------------------------------------------------------- DMR views

@ST.styled("de", after=P._tag)
def delta_ma(t: pd.DataFrame, alpha: float = 0.05, delta: float = 10.0, title: str = "") -> go.Figure:
    """Mean methylation of the two groups (x) against Δ (y): where in the methylation range the changes are."""
    d = t.dropna(subset=["delta"])
    cls = _sig_class(d, alpha, delta)
    x = (d["meth_ref"] + d["meth_test"]) / 2
    drawn = 0
    fig = go.Figure()
    for k, col, nm in (("ns", P.ns(), "not changed"), ("hyper", UP, "hypermethylated"), ("hypo", DOWN, "hypomethylated")):
        g = P.thin(d[cls == k])
        drawn += len(g)
        fig.add_trace(go.Scattergl(x=x[g.index], y=g["delta"], mode="markers", name=f"{nm} ({int((cls == k).sum()):,})",
                                   text=g["gene_name"].astype(str), ids=list(g.index.astype(str)),
                                   marker=dict(size=P.dot_size(len(d)), color=col, opacity=ST.get().opacity),
                                   hovertemplate="<b>%{text}</b><br>mean %{x:.0f} %, Δ %{y:+.1f}<extra></extra>"))
    P.thin_note(fig, drawn, len(d))
    for v in (delta, -delta):
        fig.add_hline(y=v, line=dict(color=ST.faint(), dash="dot", width=1), annotation_text=f"Δ {v:+g}",
                      annotation_position="top left", annotation_font=dict(size=10, color=ST.faint()))
    fig.update_xaxes(title="Mean methylation of the two groups (%)", range=[0, 100])
    fig.update_yaxes(title="Δ methylation (percentage points)")
    return P._layout(fig, P.titled("Δ vs mean methylation", title), height=460, dragmode="lasso")


@ST.styled("de", after=S._finish)
def s_delta_ma(t, alpha=0.05, delta=10.0, title=""):
    d = t.dropna(subset=["delta"])
    cls = _sig_class(d, alpha, delta)
    x = (d["meth_ref"] + d["meth_test"]) / 2
    fig, ax = S._subplots((4.2, 3.4))
    for k, col, nm in (("ns", P.ns(), "not changed"), ("hyper", UP, "hyper"), ("hypo", DOWN, "hypo")):
        g = P.thin(d[cls == k])
        ax.scatter(x[g.index], g["delta"], s=max(2, 4 * ST.get().point_size), c=col, lw=0, alpha=ST.get().opacity,
                   label=f"{nm} ({int((cls == k).sum()):,})", rasterized=len(g) > 5000)
    for v in (delta, -delta):
        ax.axhline(v, color="#999999", ls=":", lw=0.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Mean methylation (%)")
    ax.set_ylabel("Δ methylation (pp)")
    ax.legend(frameon=False, fontsize="x-small")
    S._title(ax, P.titled("Δ vs mean methylation", title))
    return fig


@ST.styled("qc", after=P._tag)
def size_hist(t: pd.DataFrame, alpha: float = 0.05, delta: float = 10.0, col: str = "length",
              title: str = "") -> go.Figure:
    """Histogram of region length (bp) or CpGs per region for hyper- and hypomethylated regions."""
    d = t.dropna(subset=["delta"]).copy()
    d["length"] = d["end"] - d["start"]
    cls = _sig_class(d, alpha, delta)
    fig = go.Figure()
    sig = d.loc[cls.isin(["hyper", "hypo"]), col].astype(float)
    sig = sig[sig > 0]
    if sig.empty:
        return P.placeholder(ValueError("No changed regions at these cut-offs."))
    if col == "length":  # bins on a log scale (plotly's own bins on a log axis come out empty)
        lv = np.log10(sig)
        edges = np.linspace(lv.min(), lv.max() + 1e-9, 31)
    else:  # CpGs: up to the 99th percentile, so a few huge regions don't leave a long empty tail
        hi = max(float(np.quantile(sig, 0.99)), float(sig.min()) + 1)
        edges = np.linspace(float(sig.min()) - 0.5, hi + 0.5, min(40, int(hi - sig.min()) + 2))
    for k, c, nm in (("hyper", UP, "hypermethylated"), ("hypo", DOWN, "hypomethylated")):
        v = d.loc[cls == k, col].astype(float)
        v = v[v > 0]
        if not len(v):
            continue
        x = np.log10(v) if col == "length" else v.clip(upper=edges[-1] - 1e-9)
        n, _ = np.histogram(x, edges)
        mid = (edges[:-1] + edges[1:]) / 2
        fig.add_trace(go.Bar(x=mid, y=n, width=np.diff(edges), name=f"{nm} ({len(v):,})", marker_color=c,
                             opacity=0.7, marker_line_width=0,
                             hovertemplate=("%{customdata}" if col == "length" else "%{x:.0f} CpGs") +
                             ": %{y} regions<extra></extra>",
                             customdata=[f"{10 ** a:,.0f}-{10 ** b:,.0f} bp" for a, b in zip(edges[:-1], edges[1:],
                                                                                         strict=True)]))
    fig.update_layout(barmode="overlay", bargap=0)
    if col == "length":
        ticks = [v for v in (10, 20, 50, 100, 200, 500, 1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6)
                 if edges[0] - 0.05 <= np.log10(v) <= edges[-1] + 0.05]
        fig.update_xaxes(title="Length (bp, log scale)", tickvals=np.log10(ticks),
                         ticktext=[f"{v / 1e3:g} kb" if v >= 1e3 else f"{v:g}" for v in ticks])
    else:
        fig.update_xaxes(title="CpGs per region" + (" (last bar: that many or more)" if sig.max() > edges[-1]
                                                     else ""))
    fig.update_yaxes(title="regions")
    return P._layout(fig, title or ("Size of the changed regions" if col == "length" else "CpGs per changed region"),
                     height=360)


@ST.styled("qc", after=S._finish)
def s_size_hist(t, alpha=0.05, delta=10.0, col="length", title=""):
    d = t.dropna(subset=["delta"]).copy()
    d["length"] = d["end"] - d["start"]
    cls = _sig_class(d, alpha, delta)
    fig, ax = S._subplots((4, 3))
    for k, c, nm in (("hyper", UP, "hyper"), ("hypo", DOWN, "hypo")):
        v = d.loc[cls == k, col]
        if len(v):
            bins = np.logspace(np.log10(max(v.min(), 1)), np.log10(v.max() + 1), 40) if col == "length" else 40
            ax.hist(v, bins=bins, color=c, alpha=0.7, label=f"{nm} ({len(v):,})")
    if col == "length":
        ax.set_xscale("log")
    ax.set_xlabel("Length (bp)" if col == "length" else "CpGs per region")
    ax.set_ylabel("regions")
    ax.legend(frameon=False, fontsize="x-small")
    S._title(ax, title or "Size of the changed regions")
    return fig


def _genome_x(t: pd.DataFrame, sizes: dict[str, int]):
    from labseq.core.genomes import natural_key

    chroms = sorted(set(sizes) & set(t["chrom"].astype(str).unique()), key=natural_key)
    off, x0 = {}, 0
    for c in chroms:
        off[c] = x0
        x0 += sizes[c]
    return chroms, off


@ST.styled("de", after=P._tag)
def manhattan(t: pd.DataFrame, sizes: dict[str, int], alpha: float = 0.05, delta: float = 10.0,
              title: str = "") -> go.Figure:
    """-log10 p of every tested region along the genome; changed regions coloured by direction."""
    d = t.dropna(subset=["pvalue"])
    chroms, off = _genome_x(d, sizes)
    d = d[d["chrom"].astype(str).isin(chroms)]
    one = len(chroms) == 1  # one chromosome (e.g. the example): positions in Mb along it
    x = (d["start"] + d["end"]) / 2e6 if one else d["chrom"].astype(str).map(off) + (d["start"] + d["end"]) / 2
    y = -np.log10(d["pvalue"].clip(lower=1e-300))
    cls = _sig_class(d, alpha, delta)
    alt = d["chrom"].astype(str).map({c: i % 2 for i, c in enumerate(chroms)})
    drawn = 0
    fig = go.Figure()
    for k, col in ((0, "#9aa3ad"), (1, "#5d6670")):
        m = P.thin(d[(cls == "ns") & (alt == k)]).index
        drawn += len(m)
        fig.add_trace(go.Scattergl(x=x[m], y=y[m], mode="markers", showlegend=False, hoverinfo="skip",
                                   marker=dict(size=3, color=col, opacity=0.5)))
    for k, col, nm in (("hyper", UP, "hypermethylated"), ("hypo", DOWN, "hypomethylated")):
        n = int((cls == k).sum())
        m = P.thin(d[cls == k]).index
        drawn += len(m)
        fig.add_trace(go.Scattergl(x=x[m], y=y[m], mode="markers", name=f"{nm} ({n:,})",
                                   text=d.loc[m, "gene_name"].astype(str),
                                   marker=dict(size=5, color=col), hovertemplate="<b>%{text}</b><extra></extra>"))
    P.thin_note(fig, drawn, len(d))
    if one:
        span = float(x.max() - x.min()) if len(x) else 1.0
        fig.update_xaxes(title=f"{chroms[0]} position (Mb)", range=[float(x.min()) - 0.02 * span,
                                                                    float(x.max()) + 0.02 * span] if len(x) else None)
    else:
        mids = [off[c] + sizes[c] / 2 for c in chroms]
        fig.update_xaxes(tickvals=mids, ticktext=[c.replace("chr", "") for c in chroms], title="Chromosome",
                         range=[0, off[chroms[-1]] + sizes[chroms[-1]]] if chroms else None)
    fig.update_yaxes(title="-log10 p-value")
    return P._layout(fig, P.titled("Manhattan plot", title) if title else "Changed regions along the genome",
                     height=380)


@ST.styled("de", after=S._finish)
def s_manhattan(t, sizes, alpha=0.05, delta=10.0, title=""):
    d = t.dropna(subset=["pvalue"])
    chroms, off = _genome_x(d, sizes)
    d = d[d["chrom"].astype(str).isin(chroms)]
    one = len(chroms) == 1  # one chromosome: positions in Mb along the part with data
    x = (d["start"] + d["end"]) / 2e6 if one else d["chrom"].astype(str).map(off) + (d["start"] + d["end"]) / 2
    y = -np.log10(d["pvalue"].clip(lower=1e-300))
    cls = _sig_class(d, alpha, delta)
    alt = d["chrom"].astype(str).map({c: i % 2 for i, c in enumerate(chroms)})
    fig, ax = S._subplots((7, 2.6))
    for k, col in ((0, "#9aa3ad"), (1, "#5d6670")):
        m = P.thin(d[(cls == "ns") & (alt == k)]).index
        ax.scatter(x[m], y[m], s=2, c=col, lw=0, rasterized=True)
    for k, col in (("hyper", UP), ("hypo", DOWN)):
        m = P.thin(d[cls == k]).index
        ax.scatter(x[m], y[m], s=4, c=col, lw=0, label=f"{k}methylated ({int((cls == k).sum()):,})", rasterized=True)
    if one:
        ax.set_xlabel(f"{chroms[0]} position (Mb)")
    else:
        ax.set_xticks([off[c] + sizes[c] / 2 for c in chroms], [c.replace("chr", "") for c in chroms],
                      fontsize="x-small")
        ax.set_xlabel("Chromosome")
    ax.set_ylabel("-log10 p-value")
    ax.legend(frameon=False, fontsize="x-small", loc="upper left", bbox_to_anchor=(1.0, 1), markerscale=2)
    S._title(ax, title or "Changed regions along the genome")
    return fig


@ST.styled("de", after=P._tag)
def karyogram(t: pd.DataFrame, sizes: dict[str, int], alpha: float = 0.05, delta: float = 10.0,
              title: str = "", bin_mb: float = 1.0) -> go.Figure:
    """Each chromosome as a bar: hypermethylated regions as red ticks above, hypomethylated blue below; the grey
    shade behind is the number of changed regions per ``bin_mb`` Mb (density)."""
    from labseq.core.genomes import natural_key

    d = t.dropna(subset=["delta"])
    cls = _sig_class(d, alpha, delta)
    d = d[cls != "ns"].assign(cls=cls[cls != "ns"])
    chroms = sorted(set(sizes) & set(t["chrom"].astype(str).unique()), key=natural_key)
    fig = go.Figure()
    bw = bin_mb * 1e6
    for i, c in enumerate(chroms):
        y = -i
        fig.add_shape(type="rect", x0=0, x1=sizes[c] / 1e6, y0=y - 0.18, y1=y + 0.18,
                      line=dict(color="#9aa3ad", width=1), fillcolor="rgba(0,0,0,0)")
        dc = d[d["chrom"].astype(str) == c]
        if len(dc):
            h, e = np.histogram((dc["start"] + dc["end"]) / 2, bins=np.arange(0, sizes[c] + bw, bw))
            fig.add_trace(go.Bar(x=(e[:-1] + e[1:]) / 2e6, y=[0.36] * len(h), base=y - 0.18, width=bin_mb,
                                 marker=dict(color=h, colorscale="Greys", cmin=0, cmax=max(h.max(), 1), opacity=0.5),
                                 showlegend=False, hovertemplate=f"{c} %{{x:.0f}} Mb: %{{customdata}} regions"
                                 "<extra></extra>", customdata=h))
        for k, col, off in (("hyper", UP, 0.32), ("hypo", DOWN, -0.32)):
            v = dc[dc["cls"] == k]
            if len(v):
                v = P.thin(v, 4000)  # ticks of 1.5 px: more would only cover each other
                xm = (v["start"] + v["end"]) / 2e6
                fig.add_trace(go.Scattergl(x=xm, y=[y + off] * len(v), mode="markers", showlegend=i == 0,
                                           name="hypermethylated" if k == "hyper" else "hypomethylated",
                                           text=v["gene_name"].astype(str),
                                           marker=dict(symbol="line-ns-open", size=9, color=col, line=dict(width=1.5)),
                                           hovertemplate="<b>%{text}</b> %{x:.2f} Mb<extra></extra>"))
    fig.update_yaxes(tickvals=[-i for i in range(len(chroms))], ticktext=chroms, showgrid=False)
    fig.update_xaxes(title="Position (Mb)")
    tested = t.dropna(subset=["delta"])
    if len(chroms) == 1 and len(tested):  # one chromosome with data on part of it: show that part
        lo, hi = float(tested["start"].min()) / 1e6, float(tested["end"].max()) / 1e6
        if hi - lo < 0.6 * sizes[chroms[0]] / 1e6:
            pad = 0.03 * (hi - lo)
            fig.update_xaxes(range=[lo - pad, hi + pad], title=f"Position (Mb; only {lo:.0f}-{hi:.0f} Mb has data)")
    fig.add_trace(go.Bar(x=[None], y=[None], name="changed regions per Mb (grey shade)",
                         marker=dict(color="#9aa3ad", opacity=0.5)))
    return P._layout(fig, P.titled("Karyogram", title) if title else "Changed regions on the chromosomes",
                     height=max(300, 60 + 34 * len(chroms)), barmode="overlay")


@ST.styled("de", after=S._finish)
def s_karyogram(t, sizes, alpha=0.05, delta=10.0, title="", bin_mb=1.0):
    from labseq.core.genomes import natural_key

    d = t.dropna(subset=["delta"])
    cls = _sig_class(d, alpha, delta)
    d = d[cls != "ns"].assign(cls=cls[cls != "ns"])
    chroms = sorted(set(sizes) & set(t["chrom"].astype(str).unique()), key=natural_key)
    fig, ax = S._subplots((6, max(1.6, 0.32 * len(chroms) + 0.6)))
    for i, c in enumerate(chroms):
        y = -i
        ax.add_patch(__import__("matplotlib").patches.Rectangle((0, y - 0.18), sizes[c] / 1e6, 0.36, fill=False,
                                                                 ec="#9aa3ad", lw=0.6))
        dc = d[d["chrom"].astype(str) == c]
        for k, col, off in (("hyper", UP, 0.3), ("hypo", DOWN, -0.3)):
            v = dc[dc["cls"] == k]
            if len(v):
                ax.vlines((v["start"] + v["end"]) / 2e6, y + off - 0.1, y + off + 0.1, color=col, lw=0.6)
    ax.set_yticks([-i for i in range(len(chroms))], chroms, fontsize="x-small")
    ax.set_xlim(0, max(sizes[c] for c in chroms) / 1e6 if chroms else 1)
    ax.set_ylim(-len(chroms) + 0.4, 0.6)
    ax.set_xlabel("Position (Mb)")
    tested = t.dropna(subset=["delta"])
    if len(chroms) == 1 and len(tested):  # as on the screen: the part of the chromosome with data
        lo, hi = float(tested["start"].min()) / 1e6, float(tested["end"].max()) / 1e6
        if hi - lo < 0.6 * sizes[chroms[0]] / 1e6:
            pad = 0.03 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_xlabel(f"Position (Mb; only {lo:.0f}-{hi:.0f} Mb has data)")
    ax.plot([], [], color=UP, label="hypermethylated")
    ax.plot([], [], color=DOWN, label="hypomethylated")
    ax.legend(frameon=False, fontsize="x-small", loc="upper left", bbox_to_anchor=(1.0, 1))
    S._title(ax, title or "Changed regions on the chromosomes")
    return fig


# --------------------------------------------------------------------------- profile heatmaps

HEAT_PALETTES = {"Blue-white-red": "RdBu_r", "Viridis": "Viridis", "Magma": "Magma", "Greys": "Greys"}
_MPL_CMAPS = {"Viridis": "viridis", "Magma": "magma"}


def _bin_ticks(scaled: bool, cols, start: str, end: str) -> tuple[list, list]:
    if scaled:
        return [-1, 0, 1, 2], ["", start, end, ""]
    x = np.asarray(cols, float)
    lo, hi = float(x.min()), float(x.max())
    return [lo, 0, hi], [f"{lo / 1000:+.1f} kb".replace("+", "−", 1) if lo < 0 else f"{lo / 1000:.1f} kb", "centre",
                         f"+{hi / 1000:.1f} kb"]


@ST.styled("chromatin", after=P._tag)
def profile_heatmap(mats: dict[str, pd.DataFrame], scaled: bool, title: str = "", start: str = "start",
                    end: str = "end", split: pd.Series | None = None, delta: tuple[str, ...] = (),
                    zrange: tuple[float, float] = (0, 100), scale: str = "RdBu_r", names: pd.Series | None = None,
                    profile: bool = True, dmax: float | None = None) -> go.Figure:
    """deepTools-style: one panel per group (rows = regions, same order everywhere) x bins, with the mean profile
    (± standard error) on top, per split level when the rows are split (clusters, expression groups, DMR status…).
    Panels named in ``delta`` are differences (percentage points, diverging scale with its own colour bar)."""
    from plotly.subplots import make_subplots

    panels = list(mats)
    if not panels or not len(mats[panels[0]]):
        return P.placeholder(ValueError("No regions with methylation data to draw."))
    rows_idx = mats[panels[0]].index
    n = len(rows_idx)
    lev = list(dict.fromkeys(split.tolist())) if split is not None else ["all regions"]
    pal = P.cluster_colors(max(1, len(lev))) if split is not None else [ST.ink()]
    nr = 2 if profile else 1
    heads = [_two_lines(p_, width=max(9, 72 // len(panels))) for p_ in panels]  # headings must not meet
    lines = max(h.count("<br>") + 1 for h in heads)
    fig = make_subplots(rows=nr, cols=len(panels), subplot_titles=heads, shared_xaxes=True,
                        row_heights=[0.22, 0.78] if profile else None, vertical_spacing=0.03,
                        horizontal_spacing=0.025)
    hr = nr  # heatmap row
    txt = (names.reindex(rows_idx).astype(str).to_numpy() if names is not None
           else np.asarray([str(i) for i in rows_idx]))
    dlim = dmax or max(5.0, float(np.nanpercentile(np.abs(np.concatenate(
        [mats[d].to_numpy(float).ravel() for d in delta])), 98)) if delta else 5.0)
    first_meth = next((p_ for p_ in panels if p_ not in delta), None)
    first_delta = next((p_ for p_ in panels if p_ in delta), None)
    for i, g in enumerate(panels):
        m = mats[g]
        x = m.columns.astype(float)
        isd = g in delta
        fig.add_trace(go.Heatmap(
            z=m.to_numpy(), x=x, y=np.arange(n), zmin=-dlim if isd else zrange[0], zmax=dlim if isd else zrange[1],
            colorscale="RdBu_r" if isd else scale, zmid=0 if isd else None,
            showscale=g in (first_meth, first_delta),
            colorbar=dict(title="Δ (pp)" if isd else "% meth", thickness=14, outlinewidth=0, xref="container",
                          x=0.995, xanchor="right", yref="paper", lenmode="pixels",
                          len=130, y=0.6 if isd else 0.95, yanchor="top"),
            customdata=np.repeat(txt[:, None], len(x), axis=1),
            hovertemplate=f"{g}<br>%{{customdata}}<br>bin %{{x}}<br>%{{z:.0f}}" + (" pp" if isd else " %")
                          + "<extra></extra>"), row=hr, col=i + 1)
        if profile:
            for j, lv in enumerate(lev):
                sub = m if split is None else m.loc[split.index[split == lv]]
                mu, se = MA.mean_profile(sub)
                col = pal[j % len(pal)]
                fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[mu + se, (mu - se)[::-1]], fill="toself",
                                         line=dict(width=0), fillcolor=col, opacity=0.18, hoverinfo="skip",
                                         showlegend=False, legendgroup=str(lv)), row=1, col=i + 1)
                fig.add_trace(go.Scatter(x=x, y=mu, mode="lines", line=dict(color=col, width=1.6), name=str(lv),
                                         legendgroup=str(lv), showlegend=split is not None and i == 0,
                                         legendgrouptitle_text="Rows" if split is not None and i == 0 and j == 0
                                         else None,
                                         hovertemplate=f"{lv}<br>%{{x}}: %{{y:.1f}}<extra></extra>"),
                              row=1, col=i + 1)
            fig.update_yaxes(range=[-dlim, dlim] if isd else [zrange[0], zrange[1]], row=1, col=i + 1,
                             showticklabels=i == 0 or isd and g == first_delta, zeroline=isd)
        tv, tt = _bin_ticks(scaled, m.columns, start, end)
        fig.update_xaxes(tickvals=tv, ticktext=tt, row=hr, col=i + 1)
    fig.update_yaxes(title="mean %", row=1, col=1) if profile else None
    fig.update_yaxes(showticklabels=False, ticks="", autorange="reversed", row=hr)
    def ax(i: int) -> str:  # axis suffix of the heatmap in panel i
        k = (hr - 1) * len(panels) + i + 1
        return "" if k == 1 else str(k)

    fig.update_yaxes(matches=f"y{ax(0)}", row=hr)
    if split is not None:  # split boundaries, a colour strip and the level names on the left
        pos = 0
        for j, lv in enumerate(lev):
            k = int((split == lv).sum())
            if pos:
                for i in range(len(panels)):
                    fig.add_shape(type="line", xref=f"x{ax(i)} domain", x0=0, x1=1, yref=f"y{ax(i)}",
                                  y0=pos - 0.5, y1=pos - 0.5, line=dict(color=ST.ink(), width=1.2))
            fig.add_shape(type="rect", xref=f"x{ax(0)} domain", x0=-0.05, x1=-0.015, yref=f"y{ax(0)}",
                          y0=pos - 0.5, y1=pos + k - 0.5, line_width=0, fillcolor=pal[j % len(pal)])
            fig.add_annotation(xref=f"x{ax(0)} domain", x=-0.07, xanchor="right", yref=f"y{ax(0)}",
                               y=pos + (k - 1) / 2, showarrow=False, text=f"{lv}<br>({k:,})", font=dict(size=10),
                               align="right")
            pos += k
    fig.add_annotation(xref="paper", yref="paper", x=0, y=-0.08, xanchor="left", showarrow=False, font=dict(size=10),
                       text=f"{n:,} regions (rows)")
    fig = P._layout(fig, title or "Methylation across the regions", height=640 if profile else 560)
    lm = 40 + (max(len(str(v)) for v in lev) * 7 if split is not None else 0)
    fig.update_layout(margin=dict(l=lm, r=150, t=66 + 16 * lines, b=60),
                      legend=dict(xref="container", x=0.995, xanchor="right", yref="paper", y=0.27, yanchor="top"))
    return fig


@ST.styled("chromatin", after=S._finish)
def s_profile_heatmap(mats, scaled, title="", start="start", end="end", split=None, delta=(), zrange=(0, 100),
                      scale="RdBu_r", names=None, profile=True, dmax=None):
    panels = list(mats)
    fig = S._figure((1.8 * len(panels) + 1.4, 5.6 if profile else 4.5))
    gs = fig.add_gridspec(2 if profile else 1, len(panels), height_ratios=[1, 3.6] if profile else None,
                          hspace=0.06, wspace=0.08)
    lev = list(dict.fromkeys(split.tolist())) if split is not None else ["all regions"]
    pal = P.cluster_colors(max(1, len(lev))) if split is not None else ["#222222"]
    dlim = dmax or (max(5.0, float(np.nanpercentile(np.abs(np.concatenate(
        [mats[d].to_numpy(float).ravel() for d in delta])), 98))) if delta else 5.0)
    im = imd = None
    for i, g in enumerate(panels):
        m = mats[g]
        x = m.columns.astype(float)
        isd = g in delta
        ax = fig.add_subplot(gs[-1, i])
        h = ax.imshow(m.to_numpy(), aspect="auto", cmap="RdBu_r" if isd else _MPL_CMAPS.get(scale, scale),
                      vmin=-dlim if isd else zrange[0], vmax=dlim if isd else zrange[1], interpolation="nearest",
                      extent=(x.min(), x.max(), len(m), 0))
        imd, im = (h, im) if isd else (imd, h)
        ax.set_yticks([])
        tv, tt = _bin_ticks(scaled, m.columns, start, end)
        ax.set_xticks(tv, tt, fontsize="x-small")
        if split is not None:
            pos = 0
            for j, lv in enumerate(lev):
                k = int((split == lv).sum())
                if pos:
                    ax.axhline(pos, color="#222222", lw=0.8)
                if i == 0:
                    ax.text(x.min() - 0.03 * (x.max() - x.min()), pos + k / 2, f"{lv} ({k:,})", ha="right",
                            va="center", fontsize="xx-small", color=pal[j % len(pal)])
                pos += k
        if profile:
            axp = fig.add_subplot(gs[0, i], sharex=ax)
            for j, lv in enumerate(lev):
                sub = m if split is None else m.loc[split.index[split == lv]]
                mu, se = MA.mean_profile(sub)
                axp.fill_between(x, mu - se, mu + se, color=pal[j % len(pal)], alpha=0.2, lw=0)
                axp.plot(x, mu, color=pal[j % len(pal)], lw=1, label=str(lv))
            axp.set_ylim(*((-dlim, dlim) if isd else zrange))
            axp.tick_params(labelbottom=False, labelsize="xx-small")
            if isd and i:  # its own scale, on the free side; the other panels share the first one's
                axp.yaxis.tick_right()
                axp.tick_params(labelright=i == len(panels) - 1 or panels[i + 1] not in delta)
            elif i:
                axp.tick_params(labelleft=False)
            axp.set_title(_two_lines(g, "\n", max(9, 72 // len(panels))), fontsize="small")
            if i == 0:
                axp.set_ylabel("mean %", fontsize="x-small")
        else:
            ax.set_title(_two_lines(g, "\n", max(9, 72 // len(panels))), fontsize="small")
    if im is not None:
        fig.colorbar(im, ax=fig.axes, label="% methylation", shrink=0.45, anchor=(0, 1))
    if imd is not None:
        fig.colorbar(imd, ax=fig.axes, label="Δ (pp)", shrink=0.3, anchor=(0, 0))
    fig.suptitle(title or "Methylation across the regions", fontsize="small")
    return fig


# --------------------------------------------------------------------------- annotation / enrichment

@ST.styled("compare", after=P._tag)
def stacked_share(counts: pd.DataFrame, title: str = "", colors: dict | None = None, ylab: str = "% of regions"
                  ) -> go.Figure:
    """Stacked % bars: rows of ``counts`` = bars, columns = categories (in order)."""
    pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    pal = ST.get().colors
    fig = go.Figure()
    for i, c in enumerate(pct.columns):
        fig.add_trace(go.Bar(x=list(pct.index.astype(str)), y=pct[c], name=str(c), customdata=counts[c],
                             marker_color=(colors or {}).get(c, pal[i % len(pal)]),
                             hovertemplate="%{x}<br>" + str(c) + ": %{y:.1f} % (%{customdata:,})<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title=ylab, range=[0, 100])
    return P._layout(fig, title or "Where the regions are", height=420)


@ST.styled("compare", after=S._finish)
def s_stacked_share(counts, title="", colors=None, ylab="% of regions"):
    pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    pal = ST.get().colors
    fig, ax = S._subplots((max(3, 0.8 * len(pct) + 2), 3.2))
    bottom = np.zeros(len(pct))
    for i, c in enumerate(pct.columns):
        v = pct[c].fillna(0).to_numpy()
        ax.bar(range(len(pct)), v, bottom=bottom, color=(colors or {}).get(c, pal[i % len(pal)]), label=str(c))
        bottom += v
    ax.set_xticks(range(len(pct)), list(pct.index.astype(str)), rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel(ylab)
    ax.legend(frameon=False, fontsize="xx-small", bbox_to_anchor=(1, 1), loc="upper left")
    S._title(ax, title or "Where the regions are")
    return fig


@ST.styled("enrich", after=P._tag)
def enrich_bars(df: pd.DataFrame, label: str, value: str = "log2 obs/exp", padj: str = "padj", title: str = "",
                color_by: str | None = None, top: int = 30) -> go.Figure:
    """Horizontal bars of log2 observed / expected per category; stars for padj < 0.05."""
    d = df.sort_values(padj).head(top).sort_values(value)
    pal = ST.get().colors
    if color_by and color_by in d:
        keys = list(dict.fromkeys(d[color_by].astype(str)))
        te = P.te_class_colors(keys)
        cols = [te.get(v, pal[keys.index(v) % len(pal)]) for v in d[color_by].astype(str)]
    else:
        cols = [UP if v > 0 else DOWN for v in d[value]]

    def kcol(k: str) -> str:  # hyper / gained = the app's "up" colour, hypo / lost = "down", else the palette
        low = k.lower()
        if low.startswith(("hyper", "up", "gain")):
            return UP
        if low.startswith(("hypo", "down", "lost", "loss")):
            return DOWN
        return te.get(k, pal[keys.index(k) % len(pal)])

    star = ["*" if p < 0.05 else "" for p in d[padj]]
    ylab = [f"{a}{s}" for a, s in zip(d[label].astype(str), star, strict=True)]
    cd = np.c_[d[padj], d.get("peaks", d.get("n", pd.Series(0, index=d.index)))]
    hover = "%{y}<br>log2 obs/exp %{x:+.2f}<br>padj %{customdata[0]:.2g}<br>%{customdata[1]} regions<extra></extra>"
    fig = go.Figure()
    if color_by and color_by in d:  # one trace per class: the colours get a legend
        cls = d[color_by].astype(str).to_numpy()
        for k in keys:
            m = cls == k
            fig.add_trace(go.Bar(x=d[value][m], y=np.array(ylab)[m], orientation="h", name=k,
                                 marker_color=kcol(k), customdata=cd[m],
                                 hovertemplate=hover))
        fig.update_yaxes(categoryorder="array", categoryarray=ylab)
    else:
        fig.add_trace(go.Bar(x=d[value], y=ylab, orientation="h", marker_color=cols, customdata=cd,
                             hovertemplate=hover, showlegend=False))
    fig.add_vline(x=0, line=dict(color=ST.faint(), width=1))
    fig.update_xaxes(title="log2 observed / expected" + (" · * adjusted p < 0.05" if any(star) else ""))
    return P._layout(fig, title or "Enrichment", height=max(300, 22 * len(d) + 120),
                     showlegend=bool(color_by and color_by in d), barmode="overlay")


@ST.styled("enrich", after=S._finish)
def s_enrich_bars(df, label, value="log2 obs/exp", padj="padj", title="", color_by=None, top=30):
    d = df.sort_values(padj).head(top).sort_values(value)
    pal = ST.get().colors
    if color_by and color_by in d:
        keys = list(dict.fromkeys(d[color_by].astype(str)))
        te = P.te_class_colors(keys)
        cols = [te.get(v, pal[keys.index(v) % len(pal)]) for v in d[color_by].astype(str)]
    else:
        cols = [UP if v > 0 else DOWN for v in d[value]]
    fig, ax = S._subplots((4, max(2, 0.2 * len(d) + 0.8)))
    ax.barh(range(len(d)), d[value], color=cols)
    ax.set_yticks(range(len(d)), [f"{a}{'*' if p < 0.05 else ''}" for a, p in zip(d[label], d[padj], strict=True)],
                  fontsize="x-small")
    ax.axvline(0, color="#999999", lw=0.8)
    if color_by and color_by in d:
        colour = dict(zip(d[color_by].astype(str), cols, strict=True))
        ax.legend(handles=[matplotlib.patches.Patch(color=colour[k], label=k) for k in keys], frameon=False,
                  fontsize="x-small", loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_xlabel("log2 observed / expected\n* adjusted p < 0.05")
    S._title(ax, title or "Enrichment")
    return fig


# --------------------------------------------------------------------------- locus views

@ST.styled("chromatin", after=P._tag)
def lollipop(lev: pd.DataFrame, groups: pd.Series, title: str = "") -> go.Figure:
    """CpG lollipops: one row per sample, one circle per CpG coloured by % methylation (white 0, black 100)."""
    fig = go.Figure()
    samples = sorted(lev.columns, key=lambda c: (str(groups.get(c, "")), str(c)))
    xs = lev.index.to_numpy()
    crowded = len(xs) > 90  # circles would merge: draw each CpG as a thin tick (a barcode) instead
    for i, s in enumerate(samples):
        v = lev[s]
        ok = v.notna()
        fig.add_trace(go.Scatter(x=xs[ok], y=[i] * int(ok.sum()), mode="markers", showlegend=False,
                                 marker=dict(size=22 if crowded else 10, symbol="line-ns" if crowded else "circle",
                                             color=v[ok], colorscale=[[0, "#e8e8e8"], [1, "black"]], cmin=0,
                                             cmax=100,
                                             line=dict(color=v[ok] if crowded else "#333333", width=2 if crowded else 1,
                                                       colorscale=[[0, "#e8e8e8"], [1, "black"]], cmin=0, cmax=100),
                                             showscale=i == 0, colorbar=dict(title="% meth")),
                                 hovertemplate=f"{s}<br>%{{x:,}}: %{{marker.color:.0f}} %<extra></extra>"))
    fig.update_yaxes(tickvals=list(range(len(samples))), ticktext=samples, autorange="reversed")
    fig.update_xaxes(title=f"Position ({len(xs):,} CpGs" + ("; zoom in for single CpGs)" if crowded else ")"),
                     tickformat=",")
    fig = P._layout(fig, title or "CpG methylation per sample", height=max(260, 90 + 36 * len(samples)))
    return P.heat_side(fig)


@ST.styled("chromatin", after=S._finish)
def s_lollipop(lev, groups, title=""):
    samples = sorted(lev.columns, key=lambda c: (str(groups.get(c, "")), str(c)))
    fig, ax = S._subplots((6, max(1.5, 0.3 * len(samples) + 0.8)))
    xs = lev.index.to_numpy()
    sc = None
    for i, s in enumerate(samples):
        v = lev[s]
        ok = v.notna().to_numpy()
        ax.hlines(i, xs.min(), xs.max(), color="#cccccc", lw=0.5, zorder=0)
        sc = ax.scatter(xs[ok], [i] * int(ok.sum()), c=v[ok], cmap="Greys", vmin=0, vmax=100, s=30,
                        edgecolors="#333333", linewidths=0.5)
    ax.set_yticks(range(len(samples)), samples, fontsize="x-small")
    ax.invert_yaxis()
    ax.set_xlabel("Position")
    if sc is not None:
        fig.colorbar(sc, ax=ax, label="% methylation", shrink=0.7)
    S._title(ax, title or "CpG methylation per sample")
    return fig


@ST.styled("chromatin", after=P._tag)
def read_plot(m: pd.DataFrame, title: str = "") -> go.Figure:
    """Reads as rows: black = methylated CpG, white = unmethylated (as bisulfite read views in IGV)."""
    fig = go.Figure()
    xs = m.columns.to_numpy()
    yy, xx, cc = [], [], []
    for i, (_r, row) in enumerate(m.iterrows()):
        ok = row.notna().to_numpy()
        if not ok.any():
            continue
        x = xs[ok]
        fig.add_shape(type="line", x0=float(x.min()), x1=float(x.max()), y0=i, y1=i,
                      line=dict(color="#bbbbbb", width=1), layer="below")
        yy += [i] * int(ok.sum())
        xx += list(x)
        cc += list(row[ok].to_numpy())
    fig.add_trace(go.Scattergl(x=xx, y=yy, mode="markers", showlegend=False,
                               marker=dict(size=6, color=["#111111" if c else "#ffffff" for c in cc],
                                           line=dict(color="#333333", width=0.8)),
                               hovertemplate="%{x:,}<extra></extra>"))
    fig.update_yaxes(title=f"Reads ({len(m):,})", showticklabels=False, autorange="reversed")
    fig.update_xaxes(title="Position (CpG)", tickformat=",")
    return P._layout(fig, title or "Methylation on single reads", height=max(260, min(900, 60 + 6 * len(m))))


@ST.styled("chromatin", after=S._finish)
def s_read_plot(m, title=""):
    fig, ax = S._subplots((6, max(2, min(8, 0.05 * len(m) + 1))))
    xs = m.columns.to_numpy()
    for i, (_r, row) in enumerate(m.iterrows()):
        ok = row.notna().to_numpy()
        if not ok.any():
            continue
        x = xs[ok]
        ax.hlines(i, x.min(), x.max(), color="#bbbbbb", lw=0.4, zorder=0)
        v = row[ok].to_numpy()
        ax.scatter(x, [i] * len(x), s=8, c=["#111111" if c else "#ffffff" for c in v], edgecolors="#333333",
                   linewidths=0.3)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_ylabel(f"Reads ({len(m):,})")
    ax.set_xlabel("Position")
    S._title(ax, title or "Methylation on single reads")
    return fig


# --------------------------------------------------------------------------- scatter / dots

@ST.styled("compare", after=P._tag)
def xy_scatter(d: pd.DataFrame, x: str, y: str, color: str | None = None, title: str = "", xlab: str = "",
               ylab: str = "", label: str | None = None, hlines=(), vlines=(), log_x: bool = False) -> go.Figure:
    """Generic scatter coloured by a category column; lasso-selectable (point ids = index)."""
    fig = go.Figure()
    pal = ST.get().colors
    cats = list(dict.fromkeys(d[color].astype(str))) if color else [""]
    for i, c in enumerate(cats):
        g = d[d[color].astype(str) == c] if color else d
        grey = c in ("neither", "not changed", "ns", "unchanged")
        fig.add_trace(go.Scattergl(x=g[x], y=g[y], mode="markers", name=f"{c} ({len(g):,})" if color else "",
                                   ids=list(g.index.astype(str)),
                                   text=(g[label].astype(str) if label else g.index.astype(str)),
                                   marker=dict(size=P.dot_size(len(d)), opacity=ST.get().opacity,
                                               color=P.ns() if grey else pal[i % len(pal)]),
                                   hovertemplate="<b>%{text}</b><br>%{x:.3g}, %{y:.3g}<extra></extra>"))
    for v in hlines:
        fig.add_hline(y=v, line=dict(color=ST.faint(), dash="dot", width=1))
    for v in vlines:
        fig.add_vline(x=v, line=dict(color=ST.faint(), dash="dot", width=1))
    fig.update_xaxes(title=xlab or x, type="log" if log_x else None)
    fig.update_yaxes(title=ylab or y)
    return P._layout(fig, title, height=500, dragmode="lasso", showlegend=bool(color))


@ST.styled("compare", after=S._finish)
def s_xy_scatter(d, x, y, color=None, title="", xlab="", ylab="", label=None, hlines=(), vlines=(), log_x=False):
    fig, ax = S._subplots((4.4, 3.8))
    pal = ST.get().colors
    cats = list(dict.fromkeys(d[color].astype(str))) if color else [""]
    for i, c in enumerate(cats):
        g = d[d[color].astype(str) == c] if color else d
        grey = c in ("neither", "not changed", "ns", "unchanged")
        ax.scatter(g[x], g[y], s=max(2, 4 * ST.get().point_size), lw=0, alpha=ST.get().opacity,
                   c=P.ns() if grey else pal[i % len(pal)], label=f"{c} ({len(g):,})" if color else None,
                   rasterized=len(g) > 5000)
    for v in hlines:
        ax.axhline(v, color="#999999", ls=":", lw=0.8)
    for v in vlines:
        ax.axvline(v, color="#999999", ls=":", lw=0.8)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlab or x)
    ax.set_ylabel(ylab or y)
    if color:
        ax.legend(frameon=False, fontsize="xx-small", bbox_to_anchor=(1, 1), loc="upper left")
    S._title(ax, title)
    return fig


@ST.styled("qc", after=P._tag)
def grouped_bars(d: pd.DataFrame, x: str, y: str, color: str, title: str = "", ylab: str = "",
                 band: tuple[float, float] | None = None, error: str | None = None, xlab: str = "") -> go.Figure:
    """Bars of ``y`` per ``x`` and ``color`` (e.g. TE family x condition); optional shaded band (expected range).
    A numeric ``x`` (e.g. divergence %) keeps a numeric axis (a histogram), not one label per bar."""
    gc = _gc(d[color].astype(str).unique())
    numeric = pd.api.types.is_numeric_dtype(d[x])
    fig = go.Figure()
    for g, sub in d.groupby(color, sort=False):
        fig.add_trace(go.Bar(x=sub[x] if numeric else sub[x].astype(str), y=sub[y], name=str(g),
                             marker_color=gc[str(g)],
                             error_y=dict(type="data", array=sub[error]) if error and error in sub else None))
    if band:
        fig.add_hrect(y0=band[0], y1=band[1], fillcolor="#95a5a6", opacity=0.15, line_width=0)
    single = not numeric and not d[x].duplicated().any()  # colour only marks a class: one full-width bar per x
    if single:
        fig.update_xaxes(categoryorder="array", categoryarray=list(d[x].astype(str)))
    fig.update_layout(barmode="overlay" if single else "group", bargap=0.05 if numeric else None,
                      showlegend=d[color].nunique() > 1 or None)
    fig.update_yaxes(title=ylab or y)
    if xlab or numeric:
        fig.update_xaxes(title=xlab or x)
    if not numeric:
        n = d[x].nunique()
        longest = max((len(str(v)) for v in d[x]), default=0)
        fig.update_xaxes(tickangle=-45 if n * max(longest, 3) > 90 else 0)
    return P._layout(fig, title, height=420)


@ST.styled("qc", after=S._finish)
def s_grouped_bars(d, x, y, color, title="", ylab="", band=None, error=None, xlab=""):
    gc = _gc(d[color].astype(str).unique())
    if pd.api.types.is_numeric_dtype(d[x]) and d[color].nunique() == 1:  # a histogram: numeric axis
        fig, ax = S._subplots((4.6, 3.0))
        ax.bar(d[x], d[y], width=0.95, color=gc[str(d[color].iloc[0])])
        ax.set_xlabel(xlab or x)
        ax.set_ylabel(ylab or y)
        S._title(ax, title)
        return fig
    if not d[x].duplicated().any() and d[color].nunique() > 1:  # colour only marks a class: one full bar per x
        fig, ax = S._subplots((max(3.5, 0.32 * len(d) + 1.5), 3.2))
        ax.bar(range(len(d)), d[y], color=[gc[v] for v in d[color].astype(str)])
        ax.set_xticks(range(len(d)), list(d[x].astype(str)), rotation=45, ha="right", fontsize="x-small")
        ax.set_ylabel(ylab or y)
        ax.legend(handles=[matplotlib.patches.Patch(color=c, label=k) for k, c in gc.items()], frameon=False,
                  fontsize="x-small", loc="upper left", bbox_to_anchor=(1.0, 1))
        S._title(ax, title)
        return fig
    xs = list(dict.fromkeys(d[x].astype(str)))
    gs = list(dict.fromkeys(d[color].astype(str)))
    fig, ax = S._subplots((max(3.5, 0.45 * len(xs) * max(1, len(gs) / 2) + 1.5), 3.2))
    w = 0.8 / max(len(gs), 1)
    for j, g in enumerate(gs):
        sub = d[d[color].astype(str) == g].set_index(d[d[color].astype(str) == g][x].astype(str))
        v = sub[y].reindex(xs)
        err = sub[error].reindex(xs) if error and error in sub else None
        ax.bar(np.arange(len(xs)) + (j - (len(gs) - 1) / 2) * w, v, width=w, color=gc[g], label=g, yerr=err)
    if band:
        ax.axhspan(band[0], band[1], color="#95a5a6", alpha=0.15, lw=0)
    ax.set_xticks(range(len(xs)), xs, rotation=45, ha="right", fontsize="x-small")
    ax.set_ylabel(ylab or y)
    ax.legend(frameon=False, fontsize="x-small", loc="upper left", bbox_to_anchor=(1.0, 1))
    S._title(ax, title)
    return fig


def _span(v: pd.Series, q: float = 0.995) -> tuple[float, float]:
    """Axis range that holds all but the most extreme 0.5 % (a few outliers would otherwise squeeze the data)."""
    v = pd.to_numeric(v, errors="coerce").dropna()
    if v.empty:
        return 0.0, 1.0
    lo, hi = float(v.quantile(1 - q)), float(v.quantile(q))
    return (lo, hi) if hi > lo else (float(v.min()), float(v.max()) + 1e-9)


@ST.styled("qc", after=P._tag)
def density2d(d: pd.DataFrame, x: str, y: str, title: str = "", xlab: str = "", ylab: str = "") -> go.Figure:
    lo, hi = _span(d[x])
    inside = d[(d[x] >= lo) & (d[x] <= hi)]
    fig = go.Figure(go.Histogram2d(x=inside[x], y=inside[y], nbinsx=50, nbinsy=50, colorscale="Viridis",
                                   colorbar=dict(title="regions"), zsmooth=False,
                                   hovertemplate="x %{x}<br>y %{y}<br>%{z} regions<extra></extra>"))
    if len(inside) < len(d):
        fig.add_annotation(xref="paper", yref="paper", x=1, y=1, xanchor="right", yanchor="bottom",
                           showarrow=False, font=dict(size=10),
                           text=f"{len(d) - len(inside):,} regions beyond {hi:.3g} not drawn")
    fig.update_xaxes(title=xlab or x)
    fig.update_yaxes(title=ylab or y)
    return P._layout(fig, title, height=440)


@ST.styled("qc", after=S._finish)
def s_density2d(d, x, y, title="", xlab="", ylab=""):
    fig, ax = S._subplots((4.2, 3.4))
    lo, hi = _span(d[x])
    d = d[(d[x] >= lo) & (d[x] <= hi)]
    h = ax.hist2d(d[x], d[y], bins=(50, 50), cmap="viridis", cmin=1)
    fig.colorbar(h[3], ax=ax, label="regions", shrink=0.7)
    ax.set_xlabel(xlab or x)
    ax.set_ylabel(ylab or y)
    S._title(ax, title)
    return fig


@ST.styled("compare", after=P._tag)
def line_groups(d: pd.DataFrame, x: str, y: str, series: str, title: str = "", xlab: str = "", ylab: str = "",
                dash: str | None = None) -> go.Figure:
    """Lines of ``y`` against ``x`` per ``series`` (optionally dashed by a second column)."""
    gc = _gc(d[series].astype(str).unique())
    fig = go.Figure()
    keys = [series] + ([dash] if dash else [])
    styles = ["solid", "dash", "dot", "dashdot"]
    dvals = list(dict.fromkeys(d[dash].astype(str))) if dash else []
    for k, sub in d.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        sub = sub.sort_values(x)
        fig.add_trace(go.Scatter(x=sub[x], y=sub[y], mode="lines+markers", name=" · ".join(map(str, k)),
                                 line=dict(color=gc[str(k[0])], dash=styles[dvals.index(str(k[1])) % 4] if dash
                                           else "solid")))
    fig.update_xaxes(title=xlab or x)
    fig.update_yaxes(title=ylab or y)
    return P._layout(fig, title, height=420)


@ST.styled("compare", after=S._finish)
def s_line_groups(d, x, y, series, title="", xlab="", ylab="", dash=None):
    gc = _gc(d[series].astype(str).unique())
    fig, ax = S._subplots((4.4, 3.2))
    keys = [series] + ([dash] if dash else [])
    styles = ["-", "--", ":", "-."]
    dvals = list(dict.fromkeys(d[dash].astype(str))) if dash else []
    for k, sub in d.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        sub = sub.sort_values(x)
        ax.plot(sub[x], sub[y], marker="o", ms=3, lw=1.2, color=gc[str(k[0])],
                ls=styles[dvals.index(str(k[1])) % 4] if dash else "-", label=" · ".join(map(str, k)))
    ax.set_xlabel(xlab or x)
    ax.set_ylabel(ylab or y)
    ax.legend(frameon=False, fontsize="xx-small", bbox_to_anchor=(1, 1), loc="upper left")
    S._title(ax, title)
    return fig


# --------------------------------------------------------------------------- full plot toolkit scatter

GREY_LEVELS = ("neither", "not changed", "ns", "unchanged", "other", "no DMR")


@ST.styled("compare", after=P._tag)
def rich_scatter(d: pd.DataFrame, x: str, y: str, color: str | None = None, title: str = "", xlab: str = "",
                 ylab: str = "", name: str | None = None, labels: list[str] | tuple = (),
                 cutoffs: list[tuple[str, float, str]] | tuple = (), log_x: bool = False, size: float = 1.0,
                 opacity: float | None = None, contours: bool = False, margins: bool = False,
                 numeric_color: bool = False, color_title: str = "", diverging: bool = False) -> go.Figure:
    """The full scatter toolkit (as the RNA-seq volcano): colour by a category (legend with counts) or a number
    (colour bar), named points on hover, labelled points (kept apart), labelled cut-off lines, dot size and
    opacity, density contours, box plots of each category in the margins, lasso / click picking (ids = index)."""
    from plotly.subplots import make_subplots

    d = d.dropna(subset=[x, y])
    if d.empty:
        return P.placeholder(ValueError("No points to draw."))
    if margins:
        fig = make_subplots(rows=2, cols=2, shared_xaxes="columns", shared_yaxes="rows", row_heights=[0.18, 0.82],
                            column_widths=[0.84, 0.16], horizontal_spacing=0.01, vertical_spacing=0.01)
        rc = dict(row=2, col=1)
    else:
        fig = go.Figure()
        rc = {}
    pal = ST.get().colors
    op = opacity if opacity is not None else ST.get().opacity
    ms = P.dot_size(len(d)) * float(size)
    txt = d[name].astype(str) if name else pd.Series(d.index.astype(str), index=d.index)
    hov = "<b>%{text}</b><br>" + (xlab or x) + " %{x:.3g}<br>" + (ylab or y) + " %{y:.3g}"
    groups: list[tuple[str, pd.DataFrame, str]] = []
    has_na = False
    if color and not numeric_color:
        cats = list(dict.fromkeys(d[color].astype(str)))
        cats = [c for c in cats if c not in GREY_LEVELS] + [c for c in cats if c in GREY_LEVELS]
        if set(cats) <= set(SEGMENT_COLORS):  # segment types keep their colours, whichever comes first in a group
            cats = [c for c in SEGMENT_COLORS if c in cats]
        k = 0
        for c in cats:
            col = P.ns() if c in GREY_LEVELS else SEGMENT_COLORS.get(c, pal[k % len(pal)])
            k += c not in GREY_LEVELS
            groups.append((c, d[d[color].astype(str) == c], col))
        for c, g, col in groups:
            fig.add_trace(go.Scattergl(x=g[x], y=g[y], mode="markers", name=f"{c} ({len(g):,})",
                                       ids=list(g.index.astype(str)), customdata=list(g.index.astype(str)),
                                       text=txt.loc[g.index], legendgroup=c,
                                       marker=dict(size=ms, opacity=op, color=col, line=dict(width=0)),
                                       hovertemplate=hov + f"<br>{c}<extra></extra>"), **rc)
    else:
        cv = d[color] if color else None
        if cv is not None and cv.isna().any() and cv.notna().any():  # grey, and named in the legend
            na = d[cv.isna()]
            fig.add_trace(go.Scattergl(x=na[x], y=na[y], mode="markers", ids=list(na.index.astype(str)),
                                       customdata=list(na.index.astype(str)), text=txt.loc[na.index],
                                       name=f"no value ({len(na):,})", showlegend=True,
                                       marker=dict(size=ms, opacity=op, color=P.ns(), line=dict(width=0)),
                                       hovertemplate=hov + f"<br>no {color_title or color}<extra></extra>"), **rc)
            d = d[cv.notna()]
            cv, txt = d[color], txt.loc[d.index]
            has_na = True
        lim = float(np.nanpercentile(np.abs(cv), 98)) if (cv is not None and diverging) else None
        fig.add_trace(go.Scattergl(
            x=d[x], y=d[y], mode="markers", ids=list(d.index.astype(str)), customdata=list(d.index.astype(str)),
            text=txt, showlegend=False,
            marker=dict(size=ms, opacity=op, line=dict(width=0),
                        color=cv if cv is not None else ST.ink(),
                        colorscale=("RdBu_r" if diverging else ST.get().seq_scale) if cv is not None else None,
                        cmin=-lim if lim else None, cmax=lim if lim else None,
                        colorbar=dict(title=color_title or color) if cv is not None else None),
            hovertemplate=hov + (f"<br>{color_title or color} %{{marker.color:.3g}}" if cv is not None else "")
                          + "<extra></extra>"), **rc)
        groups = [("all", d, ST.ink())]
    if contours and len(d) >= 20:
        xs = np.log10(d[x].clip(lower=1e-9)) if log_x else d[x]
        fig.add_trace(go.Histogram2dContour(x=10 ** xs if log_x else xs, y=d[y], ncontours=8, showscale=False,
                                            contours=dict(coloring="none"), line=dict(color=ST.faint(), width=1),
                                            hoverinfo="skip", showlegend=False, name="density"), **rc)
    for axis, v, label in cutoffs:
        line = dict(color=ST.faint(), dash="dot", width=1)
        kw = dict(annotation_text=label, annotation_font=dict(size=10, color=ST.faint()))
        if axis == "x":
            fig.add_vline(x=v, line=line, **rc)
            # own annotation: on a log axis it takes log10(x), which add_vline's annotation gets wrong
            fig.add_annotation(x=float(np.log10(v)) if log_x else v, xref="x3" if margins else "x",
                               yref="y3 domain" if margins else "y domain", y=1, yanchor="bottom",
                               showarrow=False, text=label, font=kw["annotation_font"])
        else:
            fig.add_hline(y=v, line=line, annotation_position="top left", **kw, **rc)
    want = {str(s).upper() for s in labels}
    if want and name:
        top = d[d[name].astype(str).str.upper().isin(want)]
        if len(top):
            xx = np.log10(d[x].clip(lower=1e-9)) if log_x else d[x]
            tx = np.log10(top[x].clip(lower=1e-9)) if log_x else top[x]
            texts = [str(s)[:24] for s in top[name]]
            pos = P.scatter_labels(tx, top[y], texts, xx, d[y], headroom=0.1)
            xr, yr = "x", "y"
            if margins:
                xr, yr = "x3", "y3"
            # annotations on a log axis take log10 positions, as scatter_labels returns them
            for (_, r), t_, (ax_, ay_), tv in zip(top.iterrows(), texts, pos, tx, strict=True):
                fig.add_annotation(x=float(tv), y=r[y], ax=float(ax_), ay=ay_, axref=xr, ayref=yr, xref=xr,
                                   yref=yr, text=t_, showarrow=True, arrowhead=0, arrowwidth=0.8,
                                   arrowcolor=ST.faint(), font=dict(size=10 * ST.get().label_size))
            fig.add_trace(go.Scattergl(x=top[x], y=top[y], mode="markers", showlegend=False, hoverinfo="skip",
                                       marker=dict(size=ms + 4, color="rgba(0,0,0,0)",
                                                   line=dict(width=1.4, color=ST.ink()))), **rc)
    if margins:
        for c, g, col in groups:
            fig.add_trace(go.Box(x=g[x], name=c, marker_color=col, showlegend=False, boxpoints=False,
                                 orientation="h", legendgroup=c, hoverinfo="x"), row=1, col=1)
            fig.add_trace(go.Box(y=g[y], name=c, marker_color=col, showlegend=False, boxpoints=False,
                                 legendgroup=c, hoverinfo="y"), row=2, col=2)
        fig.update_yaxes(showticklabels=False, row=1, col=1)
        fig.update_xaxes(showticklabels=False, row=2, col=2)
        fig.update_xaxes(type="log" if log_x else None, row=1, col=1)
        fig.update_xaxes(title=xlab or x, type="log" if log_x else None, row=2, col=1)
        fig.update_yaxes(title=ylab or y, row=2, col=1)
    else:
        fig.update_xaxes(title=xlab or x, type="log" if log_x else None)
        fig.update_yaxes(title=ylab or y)
    fig = P._layout(fig, title, height=560 if margins else 500, dragmode="lasso",
                    showlegend=(bool(color) and not numeric_color) or has_na)
    return P.heat_side(fig) if numeric_color and color else fig


@ST.styled("compare", after=S._finish)
def s_rich_scatter(d, x, y, color=None, title="", xlab="", ylab="", name=None, labels=(), cutoffs=(), log_x=False,
                   size=1.0, opacity=None, contours=False, margins=False, numeric_color=False, color_title="",
                   diverging=False):
    d = d.dropna(subset=[x, y])
    fig, ax = S._subplots((4.6, 3.8))
    pal = ST.get().colors
    op = opacity if opacity is not None else ST.get().opacity
    s = max(2.0, 4 * ST.get().point_size * float(size))
    if color and not numeric_color:
        cats = list(dict.fromkeys(d[color].astype(str)))
        cats = [c for c in cats if c not in GREY_LEVELS] + [c for c in cats if c in GREY_LEVELS]
        if set(cats) <= set(SEGMENT_COLORS):  # segment types keep their colours, whichever comes first in a group
            cats = [c for c in SEGMENT_COLORS if c in cats]
        k = 0
        for c in cats:
            g = d[d[color].astype(str) == c]
            col = P.ns() if c in GREY_LEVELS else SEGMENT_COLORS.get(c, pal[k % len(pal)])
            k += c not in GREY_LEVELS
            ax.scatter(g[x], g[y], s=s, lw=0, alpha=op, c=col, label=f"{c} ({len(g):,})", rasterized=len(g) > 5000)
        ax.legend(frameon=False, fontsize="xx-small", bbox_to_anchor=(1, 1), loc="upper left")
    else:
        if color and d[color].isna().any() and d[color].notna().any():
            na, d = d[d[color].isna()], d[d[color].notna()]
            ax.scatter(na[x], na[y], s=s, lw=0, alpha=op, color=P.ns(), label=f"no value ({len(na):,})")
            ax.legend(frameon=False, fontsize="xx-small", bbox_to_anchor=(0, -0.16), loc="upper left")
        sc = ax.scatter(d[x], d[y], s=s, lw=0, alpha=op, c=d[color] if color else "#333333",
                        cmap="RdBu_r" if diverging else ST.get().seq_cmap, rasterized=len(d) > 5000)
        if color:
            fig.colorbar(sc, ax=ax, label=color_title or color, shrink=0.7)
    for axis, v, label in cutoffs:
        if axis == "x":
            ax.axvline(v, color="#999999", ls=":", lw=0.8)
            ax.text(v, ax.get_ylim()[1], label, fontsize="xx-small", color="#777777", ha="center", va="bottom")
        else:
            ax.axhline(v, color="#999999", ls=":", lw=0.8)
            ax.text(ax.get_xlim()[1], v, label, fontsize="xx-small", color="#777777", ha="left", va="center")
    want = {str(v).upper() for v in labels}
    if log_x:
        ax.set_xscale("log")
    if want and name:
        lab = d[d[name].astype(str).str.upper().isin(want)]
        S.label_points(fig, ax, lab[x], lab[y], list(lab[name]), d[x], d[y], 0.9)
    ax.set_xlabel(xlab or x)
    ax.set_ylabel(ylab or y)
    # the names of vertical cut-offs stand just above the plot, the title above them
    S._title(ax, title, pad=6 + 1.2 * ST.get().export_font_size if any(a == "x" for a, *_ in cutoffs) else 6)
    return fig
