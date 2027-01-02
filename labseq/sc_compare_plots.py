"""Plots for Compare groups with one sample per group (fold changes without a test) and for its diagnostics. Each plotly function has a
matplotlib twin with the same arguments (``s_`` in front)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from labseq import plots as P
from labseq import static_plots as S
from labseq import style as ST
from labseq.plots import _layout, _op, _ps, _tag

AXES = {"change": ("log10 mean normalised count", "log2 fold change (not tested)"), "pct": ("% of cells with the gene, {r}", "% of cells with the gene, {t}")}


def _frame(table: pd.DataFrame, kind: str, big: pd.Index) -> pd.DataFrame:
    d = table.dropna(subset=["log2FoldChange"])
    x, y = (np.log10(d["baseMean"] + 1), d["log2FoldChange"]) if kind == "change" else (d["pct_reference"], d["pct_target"])
    c = np.where(~d.index.isin(big), "small", np.where(d["log2FoldChange"] > 0, "up", "down"))
    return pd.DataFrame({"x": x, "y": y, "cls": c, "gene_name": d["gene_name"].astype(str), "lfc": d["log2FoldChange"], "pt": d["pct_target"],
                         "pr": d["pct_reference"]}, index=d.index)


def _classes(target: str) -> tuple:
    return (("small", "small change or few cells", P.ns(), 5), ("down", f"lower in {target}", P.down(), 7), ("up", f"higher in {target}", P.up(), 7))


def _to_label(d: pd.DataFrame, n: int, labels, highlight) -> list[str]:
    big = d[d["cls"] != "small"]
    return list(dict.fromkeys([*(labels or []), *[i for v in (highlight or {}).values() for i in v][:100],
                               *big["lfc"].abs().sort_values(ascending=False).index[:n]]).keys() & set(d.index)) if len(d) else []


@ST.styled("ma", after=_tag)
def fold_scatter(table: pd.DataFrame, kind: str, big: pd.Index, target: str, reference: str, *, title: str = "", n_labels: int = 12, labels=None,
                 highlight=None) -> go.Figure:
    """One dot per gene without a test. ``kind``: change = fold change against the mean count; pct = % of cells in both groups. ``big``: the
    genes to colour (:func:`labseq.analysis.singlecell.largest`)."""
    d = _frame(table, kind, big)
    fig = go.Figure()
    drawn = 0
    hov = "<b>%{text}</b><br>log2FC %{customdata[0]:.2f}, not tested<br>" + f"{target}: " + "%{customdata[1]:.0f}% of cells<br>" + f"{reference}: " + "%{customdata[2]:.0f}% of cells<extra></extra>"

    def dots(x, name, color, size, op, line=None):
        fig.add_trace(go.Scattergl(x=x["x"], y=x["y"], mode="markers", name=name, text=x["gene_name"], marker=dict(size=_ps(size), color=color, opacity=_op(op), line=line),
                                   customdata=np.column_stack([x["lfc"], x["pt"], x["pr"], x.index.to_numpy()]).astype(object), hovertemplate=hov))
    for cls, name, color, size in _classes(target):
        full = d[d["cls"] == cls]
        x = P.thin(full.assign(pvalue=-full["lfc"].abs()))
        drawn += len(x)
        dots(x, f"{name} ({len(full):,})", color, size, 0.5 if cls == "small" else 0.85)
    P.thin_note(fig, drawn, len(d))
    for (name, ids), c in zip((highlight or {}).items(), P.highlight_colors(list(highlight or {})).values(), strict=True):
        x = d.loc[[i for i in ids if i in d.index]]
        dots(x, f"{name} ({len(x)})", c, 9, 1, dict(width=0.8, color=ST.ink()))
    lab = _to_label(d, n_labels, labels, highlight)
    if lab:
        pos = P.scatter_labels(d.loc[lab, "x"], d.loc[lab, "y"], list(d.loc[lab, "gene_name"]), d["x"], d["y"])
        for i, (tx, ty) in zip(lab, pos, strict=True):
            fig.add_annotation(x=d["x"][i], y=d["y"][i], ax=tx, ay=ty, axref="x", ayref="y", text=d["gene_name"][i], showarrow=True, arrowhead=0, arrowwidth=0.7,
                               arrowcolor=ST.faint(), bgcolor=ST.label_bg(), font=dict(size=ST.get().font_size * ST.get().label_size))
    if kind == "change":
        fig.add_hline(y=0, line=dict(color=ST.faint(), width=1))
    else:
        fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(color=ST.faint(), width=1, dash="dot"))
    xl, yl = (a.format(r=reference, t=target) for a in AXES[kind])
    fig.update_xaxes(title=xl)
    fig.update_yaxes(title=yl)
    return _layout(fig, title, height=540, dragmode="lasso")


@ST.styled("ma", after=S._finish)
def s_fold_scatter(table, kind, big, target, reference, *, title="", n_labels=12, labels=None, highlight=None):
    d = _frame(table, kind, big)
    fig, ax = S._subplots((4.2, 4))
    for cls, name, color, size in _classes(target):
        x = d[d["cls"] == cls]
        ax.scatter(x["x"], x["y"], s=_ps(4 if cls == "small" else size), c=color, alpha=_op(0.5 if cls == "small" else 0.8), lw=0, label=f"{name} ({len(x):,})", rasterized=True)
    for (name, ids), c in zip((highlight or {}).items(), P.highlight_colors(list(highlight or {})).values(), strict=True):
        x = d.loc[[i for i in ids if i in d.index]]
        ax.scatter(x["x"], x["y"], s=_ps(14), c=c, edgecolor="#222", lw=0.4, label=f"{name} ({len(x)})", zorder=3)
    if kind == "change":
        ax.axhline(0, color="#999", lw=0.6)
        ax.margins(0.08, 0.14)
    else:
        ax.plot([0, 100], [0, 100], color="#999", lw=0.6, ls=":")
        ax.margins(0.06, 0.06)
    ax.set(xlim=ax.get_xlim(), ylim=ax.get_ylim())
    lab = _to_label(d, n_labels, labels, highlight)
    if lab:
        S.label_points(fig, ax, d.loc[lab, "x"], d.loc[lab, "y"], list(d.loc[lab, "gene_name"]), d["x"], d["y"])
    xl, yl = (a.format(r=reference, t=target) for a in AXES[kind])
    ax.set(xlabel=xl, ylabel=yl)
    S._title(ax, title)
    S._legend_below(ax)
    return fig


def _rank_rows(d: pd.DataFrame, n: int) -> pd.DataFrame:
    x = d.sort_values("log2FoldChange", ascending=False)
    up, down = x[x["log2FoldChange"] > 0].head(n), x[x["log2FoldChange"] < 0].tail(n)
    out = pd.concat([up, down])
    nm = out["gene_name"].astype(str)
    return out.assign(label=np.where(nm.duplicated(keep=False), nm + " (" + out.index.astype(str) + ")", nm))


@ST.styled("ma", after=_tag)
def ranked_bars(big: pd.DataFrame, n: int, target: str, reference: str, *, title: str = "") -> go.Figure:
    """The ``n`` largest changes each way: bar = log2 fold change, text = % of cells in the two groups."""
    d = _rank_rows(big, n)
    txt = [f"{a:.0f}% / {b:.0f}%" for a, b in zip(d["pct_target"], d["pct_reference"], strict=True)]
    fig = go.Figure(go.Bar(y=d["label"], x=d["log2FoldChange"], orientation="h", marker_color=[P.up() if v > 0 else P.down() for v in d["log2FoldChange"]], text=txt,
                           textposition="outside", cliponaxis=False, showlegend=False, hovertemplate="%{y}: log2FC %{x:.2f}, not tested<extra></extra>"))
    for name, c in ((f"higher in {target}", P.up()), (f"lower in {target}", P.down())):
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=c, name=name))
    m = float(d["log2FoldChange"].abs().max()) * 1.3
    fig = _layout(fig, title, height=max(320, 130 + 20 * len(d)))
    fig.update_xaxes(title=f"log2 fold change, {target} against {reference} (not tested)", range=[-m, m], zeroline=True)
    fig.update_yaxes(type="category", autorange="reversed", tickfont=dict(size=min(ST.get().font_size, 12)))
    return fig


@ST.styled("ma", after=S._finish)
def s_ranked_bars(big, n, target, reference, *, title=""):
    from matplotlib.patches import Patch

    d = _rank_rows(big, n)
    fig, ax = S._subplots((4.2, 0.9 + 0.17 * len(d)))
    ax.barh(range(len(d)), d["log2FoldChange"], color=[P.up() if v > 0 else P.down() for v in d["log2FoldChange"]])
    m = float(d["log2FoldChange"].abs().max())
    for i, (v, a, b) in enumerate(zip(d["log2FoldChange"], d["pct_target"], d["pct_reference"], strict=True)):
        ax.text(v + np.sign(v) * 0.02 * m, i, f"{a:.0f}% / {b:.0f}%", va="center", ha="left" if v > 0 else "right", fontsize=S._label_fs() * 0.75)
    ax.set_yticks(range(len(d)), d["label"], style="italic")
    ax.axvline(0, color="#999", lw=0.6)
    ax.set(xlim=(-1.35 * m, 1.35 * m), ylim=(len(d) - 0.4, -0.6), xlabel=f"log2 fold change, {target} against {reference}\n(not tested)")
    ax.legend([Patch(color=P.up()), Patch(color=P.down())], [f"higher in {target}", f"lower in {target}"], frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    S._title(ax, title)
    return fig


@ST.styled("qc", after=_tag)
def sample_bars(v: pd.Series, groups: pd.Series, *, ylab: str, title: str = "") -> go.Figure:
    """One bar per replicate, coloured by its group, with the colours in a legend."""
    g = groups.reindex(v.index).astype(str)
    cmap = P.group_colors(g)
    fig = go.Figure([go.Bar(x=list(v.index[g == k]), y=v[g == k], marker_color=c, name=k, hovertemplate="%{x}<br>%{y:.3g}<extra></extra>") for k, c in cmap.items()])
    fig = _layout(fig, title, height=340)
    fig.update_yaxes(title=ylab)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(v.index), title="Replicate")
    return fig


@ST.styled("qc", after=S._finish)
def s_sample_bars(v, groups, *, ylab, title=""):
    from matplotlib.patches import Patch

    g = groups.reindex(v.index).astype(str)
    cmap = P.group_colors(g)
    fig, ax = S._subplots((max(3, 0.3 * len(v) + 1.5), 2.8))
    ax.bar(range(len(v)), v.to_numpy(), color=[cmap[x] for x in g])
    ax.set_xticks(range(len(v)), list(v.index), rotation=45, ha="right", rotation_mode="anchor")
    ax.set(ylabel=ylab, xlabel="Replicate")
    ax.legend([Patch(color=c) for c in cmap.values()], list(cmap), frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    S._title(ax, title)
    return fig
