"""Figures for the methylation pages: interactive ``fn`` and publication ``s_fn`` twins with the same arguments."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from labseq import plots as P
from labseq import static_plots as S
from labseq import style as ST
from labseq.analysis.methylation import STATES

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
        fig.add_hline(y=line, line=dict(color=ST.get().down, dash="dot", width=1))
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


@ST.styled("qc", after=P._tag)
def lines_by_sample(df: pd.DataFrame, title: str, xlab: str, ylab: str, groups: pd.Series | None = None,
                    logy: bool = False) -> go.Figure:
    fig = go.Figure()
    gc = _gc(groups.astype(str)) if groups is not None else {}
    for s in df.columns:
        c = gc.get(str(groups[s])) if groups is not None and s in groups.index else None
        fig.add_trace(go.Scatter(x=df.index, y=df[s], mode="lines", name=str(s), line=dict(color=c, width=1.6)))
    fig.update_xaxes(title=xlab)
    fig.update_yaxes(title=ylab, type="log" if logy else None)
    return P._layout(fig, title, height=380)


@ST.styled("qc", after=S._finish)
def s_lines_by_sample(df, title, xlab, ylab, groups=None, logy=False):
    fig, ax = S._subplots((4.2, 3))
    gc = _gc(groups.astype(str)) if groups is not None else {}
    for s in df.columns:
        c = gc.get(str(groups[s])) if groups is not None and s in groups.index else None
        ax.plot(df.index, df[s], lw=1.2, label=str(s), color=c)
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


@ST.styled("volcano", after=P._tag)
def dm_volcano(t: pd.DataFrame, alpha: float = 0.05, delta: float = 10.0, title: str = "", n_labels: int = 10
               ) -> go.Figure:
    """Δ methylation (test − reference, percentage points) against −log10 p."""
    d = t.dropna(subset=["pvalue", "delta"]).copy()
    d["nlp"] = P.neg_log10_p(d["pvalue"])
    d["cls"] = _dm_classes(d, alpha, delta)
    s = ST.get()
    cols = {"Hyper": s.up, "Hypo": s.down, "n.s.": P.ns()}
    fig = go.Figure()
    for cls in ("n.s.", "Hypo", "Hyper"):
        g = d[d["cls"] == cls]
        n = len(g)
        fig.add_trace(go.Scattergl(
            x=g["delta"], y=g["nlp"], mode="markers", name=f"{cls} ({n:,})", text=g["gene_name"].astype(str),
            ids=list(g.index.astype(str)), customdata=np.c_[g["meth_ref"], g["meth_test"], g["padj"]],
            marker=dict(color=cols[cls], size=s.point_size, opacity=s.opacity),
            hovertemplate="<b>%{text}</b><br>%{customdata[0]:.0f} → %{customdata[1]:.0f} % (Δ %{x:+.1f})"
                          "<br>padj %{customdata[2]:.2e}<extra></extra>"))
    top = d[d["cls"] != "n.s."].nsmallest(n_labels, "pvalue")
    for _, r in top.iterrows():
        fig.add_annotation(x=r["delta"], y=r["nlp"], text=str(r["gene_name"])[:24], showarrow=True, arrowhead=0,
                           arrowwidth=0.7, arrowcolor=ST.faint(), font=dict(size=s.font_size * s.label_size),
                           bgcolor=ST.label_bg())
    if delta > 0:
        for x in (delta, -delta):
            fig.add_vline(x=x, line=dict(color=ST.faint(), dash="dot", width=1))
    fig.update_xaxes(title="Δ methylation (percentage points)", range=[-105, 105])
    fig.update_yaxes(title="-log10 p-value")
    return P._layout(fig, title or "Differential methylation", height=520, dragmode="lasso")


@ST.styled("volcano", after=S._finish)
def s_dm_volcano(t, alpha=0.05, delta=10.0, title="", n_labels=10):
    d = t.dropna(subset=["pvalue", "delta"]).copy()
    d["nlp"] = P.neg_log10_p(d["pvalue"])
    d["cls"] = _dm_classes(d, alpha, delta)
    s = ST.get()
    cols = {"Hyper": s.up, "Hypo": s.down, "n.s.": P.ns()}
    fig, ax = S._subplots((4.2, 4))
    for cls in ("n.s.", "Hypo", "Hyper"):
        g = d[d["cls"] == cls]
        ax.scatter(g["delta"], g["nlp"], s=max(2, s.point_size), c=cols[cls], alpha=s.opacity, lw=0,
                   label=f"{cls} ({len(g):,})", rasterized=len(g) > 5000)
    for _, r in d[d["cls"] != "n.s."].nsmallest(n_labels, "pvalue").iterrows():
        ax.annotate(str(r["gene_name"])[:24], (r["delta"], r["nlp"]), fontsize="x-small")
    for x in (delta, -delta):
        ax.axvline(x, color="#999999", ls=":", lw=0.8)
    ax.set_xlim(-105, 105)
    ax.set_xlabel("Δ methylation (percentage points)")
    ax.set_ylabel("-log10 p-value")
    ax.legend(frameon=False, fontsize="x-small")
    S._title(ax, title or "Differential methylation")
    return fig


@ST.styled("heatmap", after=P._tag)
def meth_heatmap(beta: pd.DataFrame, groups: pd.Series, title: str = "") -> go.Figure:
    """% methylation per region (rows, clustered) and sample (columns, by group): 0 = blue, 100 = red."""
    b = beta.dropna(thresh=max(2, beta.shape[1] // 2))
    if b.empty:
        raise ValueError("No region has values in enough samples.")
    order = P._cluster_order(b.fillna(b.mean(axis=1).mean()).to_numpy()) if len(b) > 2 else list(range(len(b)))
    b = b.iloc[order]
    cols = sorted(b.columns, key=lambda c: (str(groups.get(c, "")), str(c)))
    b = b[cols]
    fig = go.Figure(go.Heatmap(z=b.to_numpy(), x=[str(c) for c in cols], y=list(b.index.astype(str)),
                               zmin=0, zmax=100, colorscale="RdBu_r", colorbar=dict(title="% meth"),
                               hovertemplate="%{y}<br>%{x}: %{z:.0f} %<extra></extra>"))
    gc = _gc(groups.astype(str).reindex(cols))
    fig.add_trace(go.Scatter(x=[str(c) for c in cols], y=[None] * len(cols), mode="markers", showlegend=False))
    for i, c in enumerate(cols):
        fig.add_shape(type="rect", xref="x", yref="paper", x0=i - 0.5, x1=i + 0.5, y0=1.0, y1=1.03,
                      fillcolor=gc.get(str(groups.get(c)), "#999999"), line=dict(width=0))
    fig.update_yaxes(showticklabels=len(b) <= 60)
    return P._layout(fig, title or "Methylation of the changed regions", height=min(900, 260 + 6 * len(b)))


@ST.styled("heatmap", after=S._finish)
def s_meth_heatmap(beta, groups, title=""):
    b = beta.dropna(thresh=max(2, beta.shape[1] // 2))
    order = P._cluster_order(b.fillna(b.mean(axis=1).mean()).to_numpy()) if len(b) > 2 else list(range(len(b)))
    b = b.iloc[order]
    cols = sorted(b.columns, key=lambda c: (str(groups.get(c, "")), str(c)))
    b = b[cols]
    fig, ax = S._subplots((max(3, 0.4 * len(cols) + 1.5), 4.5))
    im = ax.imshow(b.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=0, vmax=100, interpolation="nearest")
    ax.set_xticks(range(len(cols)), [str(c) for c in cols], rotation=60, ha="right")
    ax.set_yticks([] if len(b) > 60 else range(len(b)), [] if len(b) > 60 else list(b.index.astype(str)),
                  fontsize="xx-small")
    fig.colorbar(im, ax=ax, label="% methylation", shrink=0.6)
    S._title(ax, title or "Methylation of the changed regions")
    return fig


# --------------------------------------------------------------------------- regions

@ST.styled("qc", after=P._tag)
def region_boxes(levels: dict[str, pd.DataFrame], groups: pd.Series, title: str = "") -> go.Figure:
    """Box plots of % methylation per region set (x) and group (colour)."""
    fig = go.Figure()
    gs = list(dict.fromkeys(groups.astype(str)))
    gc = _gc(gs)
    for g in gs:
        xs, ys = [], []
        for name, lev in levels.items():
            cols = [c for c in lev.columns if str(groups.get(c)) == g]
            v = lev[cols].mean(axis=1).dropna().to_numpy()
            xs += [name] * len(v)
            ys += list(v)
        fig.add_trace(go.Box(x=xs, y=ys, name=g, marker_color=gc[g], boxpoints=False))
    fig.update_layout(boxmode="group")
    fig.update_yaxes(title="% methylation (mean of replicates)", range=[0, 100])
    return P._layout(fig, title or "Methylation by region type", height=420)


@ST.styled("qc", after=S._finish)
def s_region_boxes(levels, groups, title=""):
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
        bp = ax.boxplot(data, positions=pos, widths=w * 0.9, showfliers=False, patch_artist=True)
        for b_ in bp["boxes"]:
            b_.set_facecolor(gc[g])
        ax.plot([], [], color=gc[g], lw=6, label=g)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% methylation")
    ax.legend(frameon=False, fontsize="x-small")
    S._title(ax, title or "Methylation by region type")
    return fig


@ST.styled("chromatin", after=P._tag)
def metaplot(mp: pd.DataFrame, scaled: bool, title: str = "", ylab: str = "% methylation",
             start: str = "start", end: str = "end") -> go.Figure:
    fig = go.Figure()
    key = "group" if "series" not in mp else "series"
    gc = _gc(mp[key].astype(str).unique())
    for g, d in mp.groupby(key, sort=False):
        fig.add_trace(go.Scatter(x=d["position"], y=d["pct"], mode="lines", name=str(g),
                                 line=dict(color=gc.get(str(g)), width=2, dash=d["dash"].iloc[0] if "dash" in d
                                           else None)))
    if scaled:
        fig.update_xaxes(tickvals=[-1, 0, 1, 2], ticktext=["−flank", start, end, "+flank"])
        for x in (0, 1):
            fig.add_vline(x=x, line=dict(color=ST.faint(), dash="dot", width=1))
    else:
        fig.update_xaxes(title="Distance from the centre (bp)")
        fig.add_vline(x=0, line=dict(color=ST.faint(), dash="dot", width=1))
    fig.update_yaxes(title=ylab)
    return P._layout(fig, title or "Methylation profile", height=400)


@ST.styled("chromatin", after=S._finish)
def s_metaplot(mp, scaled, title="", ylab="% methylation", start="start", end="end"):
    fig, ax = S._subplots((4, 3))
    key = "group" if "series" not in mp else "series"
    gc = _gc(mp[key].astype(str).unique())
    for g, d in mp.groupby(key, sort=False):
        ax.plot(d["position"], d["pct"], lw=1.5, label=str(g), color=gc.get(str(g)),
                ls={"dash": "--", "dot": ":"}.get(d["dash"].iloc[0], "-") if "dash" in d else "-")
    if scaled:
        ax.set_xticks([-1, 0, 1, 2], ["−flank", start, end, "+flank"])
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
                                   marker=dict(size=ST.get().point_size, opacity=ST.get().opacity,
                                               color=P.ns() if grey else pal[i % len(pal)]),
                                   hovertemplate="<b>%{text}</b><br>%{x:+.1f}, %{y:+.1f}<extra></extra>"))
    for v in (cut, -cut):
        fig.add_vline(x=v, line=dict(color=ST.faint(), dash="dot", width=1))
        fig.add_hline(y=v, line=dict(color=ST.faint(), dash="dot", width=1))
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
        ax.scatter(g[xcol], g[ycol], s=max(2, ST.get().point_size), lw=0, alpha=ST.get().opacity,
                   c=P.ns() if grey else pal[i % len(pal)], label=f"{name} ({len(g):,})", rasterized=len(g) > 5000)
    for v in (cut, -cut):
        ax.axvline(v, color="#999999", ls=":", lw=0.8)
        ax.axhline(v, color="#999999", ls=":", lw=0.8)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.legend(frameon=False, fontsize="xx-small", bbox_to_anchor=(1, 1), loc="upper left")
    S._title(ax, title or "Change of 5mC vs change of 5hmC")
    return fig
