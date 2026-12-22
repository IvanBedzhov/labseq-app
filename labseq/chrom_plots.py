"""Figures for the chromatin pages: interactive (Plotly, ``fn``) and publication (matplotlib, ``s_fn``) twins with
the same arguments. Colours and fonts come from the Figure studio (plot kind "chromatin")."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from labseq import plots as P
from labseq import static_plots as S
from labseq import style as ST
from labseq.analysis.peaks import ANNOT_ORDER, TSS_LABELS
from labseq.analysis.signal import nanmean


def _colors(names: list[str], groups: Mapping[str, str] | None = None) -> dict[str, str]:
    if groups:
        gc = P.group_colors(pd.Series([groups.get(n, n) for n in names]))
        return {n: gc[str(groups.get(n, n))] for n in names}
    known = ST.get().group_order
    if names and all(str(n) in known for n in names):  # the names are groups themselves: their fixed colours
        gc = P.group_colors(list(names))
        return {n: gc[str(n)] for n in names}
    pal = ST.get().colors
    return {n: pal[i % len(pal)] for i, n in enumerate(names)}


ANNOT_COLORS = ["#08519c", "#6baed6", "#41ab5d", "#a1d99b", "#fdae6b", "#d9d9d9", "#969696"]


# --------------------------------------------------------------------------- QC


@ST.styled("qc", after=P._tag)
def fragment_sizes(ins: Mapping[str, pd.Series], groups: Mapping[str, str] | None = None, max_len: int = 800,
                   log: bool = False, title: str = "") -> go.Figure:
    fig = go.Figure()
    cols = _colors(list(ins), groups)
    for s, h in ins.items():
        h = h[h.index <= max_len]
        y = h / h.sum() if h.sum() else h
        fig.add_trace(go.Scatter(x=h.index, y=y.values, mode="lines", name=s, line=dict(color=cols[s], width=1.4),
                                 hovertemplate=f"{s}<br>%{{x}} bp: %{{y:.4f}}<extra></extra>"))
    for x, lab in ((147, "mono-nucleosome"), (294, "di-nucleosome")):
        fig.add_vline(x=x, line=dict(color=ST.faint(), dash="dot", width=1))
        fig.add_annotation(x=x, y=1, yref="paper", text=lab, showarrow=False, font=dict(color=ST.faint(), size=10),
                           xanchor="left")
    fig.update_xaxes(title="Fragment length (bp)")
    fig.update_yaxes(title="Fraction of fragments", type="log" if log else "linear")
    return P._layout(fig, title or "Fragment sizes", height=420)


@ST.styled("qc", after=S._finish)
def s_fragment_sizes(ins, groups=None, max_len=800, log=False, title=""):
    fig, ax = S._subplots((5, 3))
    cols = _colors(list(ins), groups)
    for s, h in ins.items():
        h = h[h.index <= max_len]
        ax.plot(h.index, h / h.sum() if h.sum() else h, color=cols[s], lw=1, label=s)
    for x in (147, 294):
        ax.axvline(x, color="#999999", ls=":", lw=0.8)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("Fragment length (bp)")
    ax.set_ylabel("Fraction of fragments")
    ax.legend(frameon=False, fontsize="small")
    S._title(ax, title or "Fragment sizes")
    return fig


@ST.styled("qc", after=P._tag)
def tss_profiles(profiles: Mapping[str, np.ndarray], flank: int = 2000, groups: Mapping[str, str] | None = None,
                 title: str = "") -> go.Figure:
    fig = go.Figure()
    cols = _colors(list(profiles), groups)
    for s, prof in profiles.items():
        x = np.linspace(-flank, flank, len(prof))
        edge = np.r_[prof[:10], prof[-10:]].mean() or 1
        fig.add_trace(go.Scatter(x=x, y=prof / edge, mode="lines", name=s, line=dict(color=cols[s], width=1.5)))
    fig.update_xaxes(title="Distance to TSS (bp)")
    fig.update_yaxes(title="Signal relative to flanks")
    return P._layout(fig, title or "TSS enrichment", height=400)


@ST.styled("qc", after=S._finish)
def s_tss_profiles(profiles, flank=2000, groups=None, title=""):
    fig, ax = S._subplots((4.5, 3))
    cols = _colors(list(profiles), groups)
    for s, prof in profiles.items():
        edge = np.r_[prof[:10], prof[-10:]].mean() or 1
        ax.plot(np.linspace(-flank, flank, len(prof)), prof / edge, color=cols[s], lw=1, label=s)
    ax.set_xlabel("Distance to TSS (bp)")
    ax.set_ylabel("Signal relative to flanks")
    ax.legend(frameon=False, fontsize="small")
    S._title(ax, title or "TSS enrichment")
    return fig


@ST.styled("qc", after=P._tag)
def peak_widths(peaks: Mapping[str, pd.DataFrame], groups: Mapping[str, str] | None = None,
                title: str = "") -> go.Figure:
    fig = go.Figure()
    cols = _colors(list(peaks), groups)
    for s, p in peaks.items():
        fig.add_trace(go.Box(y=np.log10((p["end"] - p["start"]).clip(lower=1)), name=s, marker_color=cols[s],
                             boxpoints=False))
    fig.update_yaxes(title="Peak width (log10 bp)")
    return P._layout(fig, title or "Peak widths", height=400, showlegend=False)


@ST.styled("qc", after=S._finish)
def s_peak_widths(peaks, groups=None, title=""):
    fig, ax = S._subplots((max(3, 0.45 * len(peaks) + 1.5), 3))
    cols = _colors(list(peaks), groups)
    data = [np.log10((p["end"] - p["start"]).clip(lower=1)) for p in peaks.values()]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    for patch, s in zip(bp["boxes"], peaks, strict=True):
        patch.set_facecolor(cols[s])
    ax.set_xticks(range(1, len(peaks) + 1), list(peaks), rotation=90)
    ax.set_ylabel("Peak width (log10 bp)")
    S._title(ax, title or "Peak widths")
    return fig


# --------------------------------------------------------------------------- annotation


@ST.styled("chromatin", after=P._tag)
def annotation_bars(counts: pd.DataFrame, title: str = "") -> go.Figure:
    """counts: peak sets (rows) x features (ANNOT_ORDER): stacked percentage bars."""
    pct = counts.div(counts.sum(axis=1).replace(0, 1), axis=0) * 100
    fig = go.Figure()
    for i, f in enumerate([c for c in ANNOT_ORDER if c in pct.columns]):
        fig.add_trace(go.Bar(y=list(pct.index), x=pct[f], name=f, orientation="h",
                             marker_color=ANNOT_COLORS[i % len(ANNOT_COLORS)], customdata=counts[f],
                             hovertemplate=f"{f}<br>%{{y}}: %{{x:.1f}}%% (%{{customdata}} peaks)<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="% of peaks", range=[0, 100])
    return P._layout(fig, title or "Where the peaks are", height=max(300, 60 * len(pct) + 160))


@ST.styled("chromatin", after=S._finish)
def s_annotation_bars(counts, title=""):
    pct = counts.div(counts.sum(axis=1).replace(0, 1), axis=0) * 100
    fig, ax = S._subplots((5.5, max(1.6, 0.45 * len(pct) + 1)))
    left = np.zeros(len(pct))
    for i, f in enumerate([c for c in ANNOT_ORDER if c in pct.columns]):
        ax.barh(list(pct.index), pct[f], left=left, color=ANNOT_COLORS[i % len(ANNOT_COLORS)], label=f)
        left += pct[f].to_numpy()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of peaks")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize="small", loc="upper left", bbox_to_anchor=(1.01, 1))
    S._title(ax, title or "Where the peaks are")
    return fig


@ST.styled("chromatin", after=P._tag)
def tss_distance_bars(bins: pd.DataFrame, title: str = "") -> go.Figure:
    """bins: peak sets (rows) x distance bins (TSS_LABELS), as % of each set."""
    pct = bins.div(bins.sum(axis=1).replace(0, 1), axis=0) * 100
    fig = go.Figure()
    cols = _colors(list(pct.index))
    for n in pct.index:
        fig.add_trace(go.Bar(x=TSS_LABELS, y=pct.loc[n], name=n, marker_color=cols[n],
                             hovertemplate=f"{n}<br>%{{x}}: %{{y:.1f}}%<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Distance to the nearest TSS (upstream negative)")
    fig.update_yaxes(title="% of peaks")
    return P._layout(fig, title or "Distance to TSS", height=420)


@ST.styled("chromatin", after=S._finish)
def s_tss_distance_bars(bins, title=""):
    pct = bins.div(bins.sum(axis=1).replace(0, 1), axis=0) * 100
    fig, ax = S._subplots((6, 3))
    cols = _colors(list(pct.index))
    w = 0.8 / max(1, len(pct))
    x = np.arange(len(TSS_LABELS))
    for i, n in enumerate(pct.index):
        ax.bar(x + i * w - 0.4 + w / 2, pct.loc[n], width=w, color=cols[n], label=n)
    ax.set_xticks(x, TSS_LABELS, rotation=45, ha="right")
    ax.set_ylabel("% of peaks")
    ax.legend(frameon=False, fontsize="small")
    S._title(ax, title or "Distance to TSS")
    return fig


# --------------------------------------------------------------------------- signal profiles / heatmaps


def _xticks(sm) -> tuple[list[float], list[str]]:
    if sm.mode == "scale-regions":
        nb_up = max(1, sm.upstream // sm.bin_size)
        return ([0, nb_up, nb_up + sm.body_bins, nb_up + sm.body_bins + max(1, sm.downstream // sm.bin_size)],
                [f"-{sm.upstream / 1000:g} kb", "start", "end", f"+{sm.downstream / 1000:g} kb"])
    x = sm.x
    return [float(x[0]), 0, float(x[-1])], [f"-{sm.upstream / 1000:g} kb", "centre", f"+{sm.downstream / 1000:g} kb"]


def _profile_traces(sm, samples, clusters, groups, by_group):
    lines = []
    cl = clusters if clusters is not None else np.zeros(len(sm.regions), int)
    for c in sorted(np.unique(cl)):
        rows = cl == c
        if by_group and groups:
            gs = list(dict.fromkeys(groups.get(s, s) for s in samples))
            for g in gs:
                mem = [s for s in samples if groups.get(s, s) == g]
                lines.append((c, g, nanmean([sm.profile(s, rows) for s in mem], axis=0)))
        else:
            for s in samples:
                lines.append((c, s, sm.profile(s, rows)))
    return lines


@ST.styled("chromatin", after=P._tag)
def profile_plot(sm, samples: list[str], clusters: np.ndarray | None = None, groups: Mapping[str, str] | None = None,
                 by_group: bool = False, title: str = "", ylab: str = "Mean signal (CPM)",
                 external: Mapping[str, str] | None = None) -> go.Figure:
    """Mean signal per sample (or group). ``external`` tracks get one row each below, with their own y-axis."""
    external = {n: t for n, t in (external or {}).items() if n in sm.values}
    lines = _profile_traces(sm, samples, clusters, groups, by_group)
    ncl = len(np.unique(clusters)) if clusters is not None else 1
    names = list(dict.fromkeys(n for _, n, _ in lines))
    cols = _colors(names, {n: n for n in names} if by_group and groups else groups)
    nrow = 1 + len(external)
    titles = ([f"Cluster {i + 1} ({int((clusters == i).sum())})" for i in range(ncl)] if ncl > 1 else [""])
    titles += [("<br>".join(_wrap(t, 60)) if i == 0 else "") for t in external.values() for i in range(ncl)]
    fig = make_subplots(rows=nrow, cols=ncl, shared_xaxes=True, horizontal_spacing=0.03, vertical_spacing=0.12,
                        row_heights=[0.6] + [0.4 / max(1, len(external))] * len(external) if external else None,
                        subplot_titles=titles if (ncl > 1 or external) else None)
    shown = set()
    for c, n, y in lines:
        fig.add_trace(go.Scatter(x=sm.x, y=y, mode="lines", name=n, legendgroup=n, showlegend=n not in shown,
                                 line=dict(color=cols[n], width=1.6),
                                 hovertemplate=f"{n}<br>%{{x}}: %{{y:.3g}}<extra></extra>"), row=1, col=int(c) + 1)
        shown.add(n)
    cl = clusters if clusters is not None else np.zeros(len(sm.regions), int)
    for r, n in enumerate(external, start=2):
        for c in sorted(np.unique(cl)):
            fig.add_trace(go.Scatter(x=sm.x, y=sm.profile(n, cl == c), mode="lines", name=f"{n} (external)",
                                     legendgroup=n, showlegend=bool(c == 0), line=dict(color="#5b3f8c", width=1.4,
                                                                                dash="dot"),
                                     hovertemplate=f"{n} (external)<br>%{{x}}: %{{y:.3g}}<extra></extra>"),
                          row=r, col=int(c) + 1)
        fig.update_yaxes(title_text="external", row=r, col=1)
    tv, tt = _xticks(sm)
    fig.update_xaxes(tickvals=tv, ticktext=tt)
    if ncl > 1:
        for c in range(2, ncl + 1):
            fig.update_yaxes(matches="y", row=1, col=c)
    fig.update_yaxes(title=ylab, row=1, col=1)
    return P._layout(fig, title or "Signal profile", height=420 + 170 * len(external))


@ST.styled("chromatin", after=S._finish)
def s_profile_plot(sm, samples, clusters=None, groups=None, by_group=False, title="", ylab="Mean signal (CPM)",
                   external=None):
    external = {n: t for n, t in (external or {}).items() if n in sm.values}
    lines = _profile_traces(sm, samples, clusters, groups, by_group)
    ncl = len(np.unique(clusters)) if clusters is not None else 1
    names = list(dict.fromkeys(n for _, n, _ in lines))
    cols = _colors(names, {n: n for n in names} if by_group and groups else groups)
    nrow = 1 + len(external)
    fig, axes = S._subplots((min(2.4 * ncl + 1.5, 9), 2.8 + 1.4 * len(external)), nrow, ncl, sharex=True,
                            squeeze=False, gridspec_kw={"height_ratios": [2] + [1] * len(external)})
    for c in range(1, ncl):
        axes[0][c].sharey(axes[0][0])
    tv, tt = _xticks(sm)
    cl = clusters if clusters is not None else np.zeros(len(sm.regions), int)
    for r, (n, t) in enumerate(external.items(), start=1):
        for c in sorted(np.unique(cl)):
            ax = axes[r][int(c)]
            ax.plot(sm.x, sm.profile(n, cl == c), color="#5b3f8c", lw=1.0, ls=":")
            ax.set_xticks(tv, tt)
        axes[r][0].set_ylabel("external", fontsize="x-small")
        axes[r][0].set_title("\n".join(_wrap(t, 70)), fontsize="x-small", loc="left")
    for c, n, y in lines:
        ax = axes[0][int(c)]
        ax.plot(sm.x, y, color=cols[n], lw=1.1, label=n if c == 0 else None)
    for i, ax in enumerate(axes[0]):
        ax.set_xticks(tv, tt)
        if ncl > 1:
            ax.set_title(f"Cluster {i + 1} ({int((clusters == i).sum())})", fontsize="small")
    axes[0][0].set_ylabel(ylab)
    axes[0][0].legend(frameon=False, fontsize="small")
    fig.suptitle(title or "Signal profile", x=0.02, ha="left", fontsize=ST.get().export_font_size * ST.get().title_scale)
    return fig


def _heat_order(sm, samples, clusters, sort_by: str = "mean"):
    """Row order: by cluster, then by mean signal of all samples (``mean``), of one panel (its name), or kept
    in the regions' order (``none``)."""
    if sort_by in sm.values and sort_by not in ("mean", "none"):
        score = nanmean(sm.values[sort_by], axis=1)
    else:
        score = nanmean([nanmean(sm.values[s], axis=1) for s in samples], axis=0)
    cl = clusters if clusters is not None else np.zeros(len(score), int)
    if sort_by == "none":
        return np.lexsort((np.arange(len(score)), cl)), cl
    return np.lexsort((-score, cl)), cl


def _vmax(sm, samples, order, zmax, pct: float = 98) -> float:
    if zmax:
        return float(zmax)
    return float(np.nanquantile(np.concatenate([sm.values[s][order].ravel() for s in samples]), pct / 100)) or 1.0


def _wrap(text: str, width: int) -> list[str]:
    import textwrap

    return textwrap.wrap(str(text), width) or [""]


EXTERNAL_SCALE = "Purples"
EXTERNAL_CMAP = "Purples"


def _ext_vmax(sm, name, order) -> float:
    v = sm.values[name][order].ravel()
    return float(np.quantile(v, 0.98)) if len(v) else 1.0


def group_matrix(sm, samples: list[str], groups: Mapping[str, str] | None):
    """``sm`` with one panel per group (the mean of its samples' matrices) instead of one per sample, and the panel
    names. External tracks are kept as they are."""
    from dataclasses import replace

    if not groups:
        return sm, list(samples)
    gs = list(dict.fromkeys(str(groups.get(s, s)) for s in samples))
    vals = {k: v for k, v in sm.values.items() if k not in samples}
    for g in gs:
        mem = [s for s in samples if str(groups.get(s, s)) == g]
        vals[g] = nanmean([sm.values[s] for s in mem], axis=0)
    out = replace(sm, values=vals)
    if hasattr(sm, "ref_points"):
        out.ref_points = sm.ref_points
    return out, gs


@ST.styled("chromatin", after=P._tag)
def signal_heatmap(sm, samples: list[str], clusters: np.ndarray | None = None, zmax: float | None = None,
                   title: str = "", max_rows: int = 3000, external: Mapping[str, str] | None = None,
                   sort_by: str = "mean", pct: float = 98) -> go.Figure:
    """deepTools plotHeatmap-style: one panel per sample, regions sorted by mean signal (within clusters).
    ``external``: extra panels (name -> title) from external tracks, each on its own purple colour scale and never
    used for the sorting."""
    external = {n: t for n, t in (external or {}).items() if n in sm.values}
    order, cl = _heat_order(sm, samples, clusters, sort_by)
    vmax = _vmax(sm, samples, order, zmax, pct)  # from every region, as in the export
    if len(order) > max_rows:  # thin for the screen; the export keeps every region
        order = order[np.linspace(0, len(order) - 1, max_rows).astype(int)]
    panels = list(samples) + list(external)
    n = len(panels)
    titles = list(samples) + ["<br>".join(_wrap(t, 28)) for t in external.values()]
    fig = make_subplots(rows=2, cols=n, shared_xaxes=True, shared_yaxes=True, row_heights=[0.22, 0.78],
                        vertical_spacing=0.02, horizontal_spacing=0.012, subplot_titles=titles)
    pal = P.cluster_colors(max(1, len(np.unique(cl))))
    for j, s in enumerate(panels):
        ext = s in external
        for c in np.unique(cl):
            rows = cl == c
            fig.add_trace(go.Scatter(x=sm.x, y=sm.profile(s, rows), mode="lines", showlegend=False,
                                     line=dict(color=pal[int(c) % len(pal)] if clusters is not None else
                                               ("#5b3f8c" if ext else ST.ink()), width=1.3)), row=1, col=j + 1)
        if ext:
            dom = fig.layout[f"xaxis{j + 1 if j else ''}"].domain
            fig.add_trace(go.Heatmap(z=sm.values[s][order], x=sm.x, y=np.arange(len(order)), zmin=0,
                                     zmax=_ext_vmax(sm, s, order) or 1, colorscale=EXTERNAL_SCALE, showscale=True,
                                     colorbar=dict(title="ext.", len=0.25, y=0.12, x=dom[1] + 0.002, thickness=8,
                                                   tickfont=dict(size=9)),
                                     hovertemplate=f"{s} (external)<br>%{{x}}<br>%{{z:.2f}}<extra></extra>"),
                          row=2, col=j + 1)
        else:
            fig.add_trace(go.Heatmap(z=sm.values[s][order], x=sm.x, y=np.arange(len(order)), zmin=0, zmax=vmax,
                                     colorscale=ST.get().seq_scale, showscale=j == len(samples) - 1,
                                     colorbar=dict(title="signal", len=0.7, y=0.38),
                                     hovertemplate=f"{s}<br>%{{x}}<br>%{{z:.2f}}<extra></extra>"), row=2, col=j + 1)
    tv, tt = _xticks(sm)
    for j in range(n):  # neighbouring panels would print "+2 kb-2 kb": the outer labels only at the far ends
        t_ = list(tt)
        if j > 0:
            t_[0] = ""
        if j < n - 1:
            t_[-1] = ""
        fig.update_xaxes(tickvals=tv, ticktext=t_, row=2, col=j + 1)
    fig.update_yaxes(autorange="reversed", showticklabels=False, row=2)
    if external:
        fig.add_annotation(text="Purple panels: external tracks, each on its own scale; not comparable in magnitude "
                                "with your samples and not used for sorting or clustering.", xref="paper",
                           yref="paper", x=0, y=-0.07, showarrow=False, xanchor="left", font=dict(size=11))
    fig.update_annotations(font_size=ST.get().font_size * 0.9)
    return P._layout(fig, title or f"Signal at {len(sm.regions):,} regions", height=760)


@ST.styled("chromatin", after=S._finish)
def s_signal_heatmap(sm, samples, clusters=None, zmax=None, title="", max_rows=3000, external=None, sort_by="mean",
                     pct=98):
    external = {n: t for n, t in (external or {}).items() if n in sm.values}
    order, cl = _heat_order(sm, samples, clusters, sort_by)
    vmax = _vmax(sm, samples, order, zmax, pct)
    panels = list(samples) + list(external)
    n = len(panels)
    fig = S._figure((min(1.5 * n + 1.2, 11), 6.4 if external else 6))
    widths = [1] * len(samples) + [0.08] + ([0.35] if external else []) + [1, 0.08] * len(external)
    gs = fig.add_gridspec(2, len(widths), height_ratios=[1, 4], width_ratios=widths, hspace=0.05, wspace=0.08)
    pal = P.cluster_colors(max(1, len(np.unique(cl))))
    tv, tt = _xticks(sm)
    im = None
    first_top = None
    for j, s in enumerate(panels):
        ext = s in external
        col = j if not ext else len(samples) + 2 + 2 * (j - len(samples))
        # the samples' profiles share one y scale (as on screen); each external track keeps its own
        top = fig.add_subplot(gs[0, col], sharey=None if ext or first_top is None else first_top)
        if not ext and first_top is None:
            first_top = top
        for c in np.unique(cl):
            top.plot(sm.x, sm.profile(s, cl == c), lw=0.9,
                     color=pal[int(c) % len(pal)] if clusters is not None else ("#5b3f8c" if ext else "#222222"))
        top.set_xticks([])
        top.set_title("\n".join(_wrap(external[s], 24)) if ext else s, fontsize="x-small" if ext else "small")
        if j and not ext:
            top.tick_params(labelleft=False)
        ax = fig.add_subplot(gs[1, col])
        if ext:
            e_im = ax.imshow(sm.values[s][order], aspect="auto", cmap=EXTERNAL_CMAP, vmin=0,
                             vmax=_ext_vmax(sm, s, order) or 1, interpolation="nearest",
                             extent=(sm.x[0], sm.x[-1], len(order), 0))
            fig.colorbar(e_im, cax=fig.add_subplot(gs[1, col + 1]), label="external")
        else:
            im = ax.imshow(sm.values[s][order], aspect="auto", cmap=ST.get().seq_cmap, vmin=0, vmax=vmax,
                           interpolation="nearest", extent=(sm.x[0], sm.x[-1], len(order), 0))
        ax.set_xticks(tv, tt, fontsize="x-small")
        ax.set_yticks([])
    if im is not None:
        fig.colorbar(im, cax=fig.add_subplot(gs[1, len(samples)]), label="signal")
    if external:
        fig.text(0.02, 0.005, "Purple: external tracks, each on its own scale; not comparable in magnitude with your "
                              "samples and not used for sorting or clustering.", fontsize="x-small")
    fig.suptitle(title or f"Signal at {len(sm.regions):,} regions", x=0.02, ha="left",
                 fontsize=ST.get().export_font_size * ST.get().title_scale)
    return fig


# --------------------------------------------------------------------------- motifs


@ST.styled("chromatin", after=P._tag)
def motif_dots(table: pd.DataFrame, top: int = 20, title: str = "") -> go.Figure:
    d = table.head(top).iloc[::-1]
    fig = go.Figure(go.Scatter(showlegend=False,
        x=d["log2_fold"], y=list(d.index), mode="markers",
        marker=dict(size=np.clip(d["pct_target"], 2, None) ** 0.5 * 4 * ST.get().point_size,
                    color=-np.log10(d["padj"].clip(lower=1e-300)), colorscale=ST.get().seq_scale, cmin=0,
                    cmax=max(2.0, float(-np.log10(d["padj"].clip(lower=1e-300)).max()) if len(d) else 2.0),
                    colorbar=dict(title="-log10 padj"), line=dict(width=0.5, color=ST.ink())),
        customdata=np.stack([d["pct_target"], d["pct_background"], d["padj"], d["consensus"]], axis=-1),
        hovertemplate="%{y}<br>%{customdata[0]:.1f}% of targets vs %{customdata[1]:.1f}% of background"
                      "<br>padj %{customdata[2]:.2e}<br>%{customdata[3]}<extra></extra>"))
    fig.update_xaxes(title="log2 enrichment over background")
    none = len(d) and bool((d["padj"] >= 0.05).all())
    ttl = title or "Enriched motifs"
    if none:
        ttl += "<br><sup>Nothing significant: every motif has adjusted p ≥ 0.05</sup>"
    fig = P._layout(fig, ttl, height=max(360, 24 * len(d) + 120))
    P.size_legend(fig, d["pct_target"], lambda v: np.clip(np.asarray(v, dtype=float), 2, None) ** 0.5 * 4
                  * ST.get().point_size, "% of target regions")
    return P.heat_side(fig)


@ST.styled("chromatin", after=S._finish)
def s_motif_dots(table, top=20, title=""):
    d = table.head(top).iloc[::-1]
    fig, ax = S._subplots((4.5, max(2.2, 0.2 * len(d) + 1)))
    score = -np.log10(d["padj"].clip(lower=1e-300))
    sc = ax.scatter(d["log2_fold"], range(len(d)), s=np.clip(d["pct_target"], 2, None) * 1.5,
                    c=score, vmin=0, vmax=max(2.0, float(score.max()) if len(d) else 2.0), cmap=ST.get().seq_cmap, edgecolors="#333333",
                    linewidths=0.3)
    ax.set_yticks(range(len(d)), list(d.index))
    ax.set_xlabel("log2 enrichment over background")
    fig.colorbar(sc, ax=ax, label="-log10 padj", shrink=0.6)
    note = "\nNothing significant: every motif has adjusted p ≥ 0.05" if len(d) and (d["padj"] >= 0.05).all() else ""
    S._title(ax, (title or "Enriched motifs") + note)
    return fig


def logo_matrix(counts: np.ndarray) -> np.ndarray:
    """Information content per base (4 x L) for a sequence logo."""
    p = (counts + 0.01) / (counts + 0.01).sum(axis=0, keepdims=True)
    ic = 2 + (p * np.log2(p)).sum(axis=0)
    return p * ic


@ST.styled("chromatin", after=P._tag)
def motif_logo(counts: np.ndarray, name: str = "") -> go.Figure:
    h = logo_matrix(counts)
    cols = {"A": "#109648", "C": "#255C99", "G": "#F7B32B", "T": "#D62839"}
    fig = go.Figure()
    for i, b in enumerate("ACGT"):
        fig.add_trace(go.Bar(x=np.arange(1, h.shape[1] + 1), y=h[i], name=b, marker_color=cols[b],
                             text=[b] * h.shape[1], textposition="inside", insidetextanchor="middle",
                             textfont=dict(color="white")))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="bits", range=[0, 2])
    fig.update_xaxes(title="position")
    return P._layout(fig, name, height=240)


# --------------------------------------------------------------------------- tracks (static genome view)


def _tracks_data(window: pd.DataFrame, peaks: Mapping[str, pd.DataFrame], genes, chrom, start, end):
    gsub = None
    if genes is not None:
        g = genes.genes
        gsub = g[(g["chrom"] == chrom) & (g["end"] > start) & (g["start"] < end)]
    psub = {n: p[(p["chrom"] == chrom) & (p["end"] > start) & (p["start"] < end)] for n, p in peaks.items()}
    return gsub, psub


def _gene_rows(gsub: pd.DataFrame, view: float | None = None) -> dict:
    """Stack genes so neither models nor their labels overlap: gene_id -> row (0, 1, 2...)."""
    rows, ends = {}, []
    if view is None:
        view = float(gsub["end"].max() - gsub["start"].min()) if len(gsub) else 1.0
    for gid, g in gsub.sort_values("start").iterrows():
        lw = len(str(g.get("gene_name", gid))) * view / 75  # label width in bp at the figure's size
        mid = (g["start"] + g["end"]) / 2
        a, b = min(g["start"], mid - lw / 2), max(g["end"], mid + lw / 2)
        for i, e in enumerate(ends):
            if a > e:
                rows[gid], ends[i] = i, b
                break
        else:
            rows[gid] = len(ends)
            ends.append(b)
    return rows


@ST.styled("chromatin", after=P._tag)
def tracks(window: pd.DataFrame, chrom: str, start: int, end: int, peaks: Mapping[str, pd.DataFrame] | None = None,
           genes=None, groups: Mapping[str, str] | None = None, shared_scale: bool = True,
           title: str = "", highlights: list | None = None, scale_bar: bool = True) -> go.Figure:
    """Genome-browser style figure: one signal track per sample (or group mean), peak sets as boxes, genes with
    exons and strand, optional shaded regions."""
    peaks = peaks or {}
    gsub, psub = _tracks_data(window, peaks, genes, chrom, start, end)
    n_sig = window.shape[1]
    n_gene_rows = (max(_gene_rows(gsub, end - start).values()) + 1) if gsub is not None and len(gsub) else 1
    n_rows = n_sig + len(psub) + (1 if gsub is not None else 0)
    heights = [1.0] * n_sig + [0.25] * len(psub) + ([0.35 * n_gene_rows + 0.2] if gsub is not None else [])
    fig = make_subplots(rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.012, row_heights=heights)
    cols = _colors(list(window.columns), groups)
    ymax = float(np.nanmax(window.to_numpy())) * 1.05 if shared_scale and window.size else None
    fs = ST.get().font_size
    names: list[tuple[int, str, float, str]] = []  # (row, label, font size, colour): drawn left of each track
    for i, s in enumerate(window.columns):
        y = window[s].to_numpy()
        top = ymax or float(np.nanmax(y)) * 1.05 or 1
        fig.add_trace(go.Scatter(x=window.index, y=y, mode="lines", fill="tozeroy", line=dict(
            color=cols[s], width=0.6, shape="hv"), name=s, showlegend=False,
            hovertemplate=f"{s}<br>%{{x:,}}: %{{y:.2f}}<extra></extra>"), row=i + 1, col=1)
        fig.update_yaxes(row=i + 1, col=1, range=[0, top], nticks=3, showticklabels=not scale_bar)
        names.append((i + 1, s, fs * 0.8, cols[s]))
        if scale_bar:
            fig.add_annotation(x=start, y=top, xanchor="left", yanchor="top", text=f"[0-{top:.3g}]",
                               showarrow=False, font=dict(size=fs * 0.7, color=ST.ink()), row=i + 1, col=1)
    for (a, b, color) in highlights or []:
        for i in range(n_sig):
            fig.add_vrect(x0=max(start, a), x1=min(end, b), fillcolor=color, opacity=0.15, line_width=0,
                          row=i + 1, col=1)
    r = n_sig
    for name, p in psub.items():
        r += 1
        for _, row in p.iterrows():
            fig.add_shape(type="rect", x0=max(start, row["start"]), x1=min(end, row["end"]), y0=0.15, y1=0.85,
                          fillcolor=ST.ink(), line=dict(width=0), row=r, col=1)
        fig.add_trace(go.Scatter(x=[start], y=[0.5], mode="markers", marker=dict(opacity=0), showlegend=False,
                                 hoverinfo="skip"), row=r, col=1)
        fig.update_yaxes(range=[0, 1], showticklabels=False, row=r, col=1)
        names.append((r, name, fs * 0.7, ST.ink()))
    if gsub is not None:
        r += 1
        ex = genes.exons
        grow = _gene_rows(gsub, end - start)
        for gid, g in gsub.iterrows():
            y = n_gene_rows - grow[gid] - 0.5
            fig.add_shape(type="line", x0=max(start, g["start"]), x1=min(end, g["end"]), y0=y, y1=y,
                          line=dict(color=ST.ink(), width=1), row=r, col=1)
            for _, e in ex[ex["gene_id"] == gid].iterrows():
                fig.add_shape(type="rect", x0=max(start, e["start"]), x1=min(end, e["end"]), y0=y - 0.18, y1=y + 0.18,
                              fillcolor=ST.ink(), line=dict(width=0), row=r, col=1)
            arrow = "→" if g["strand"] == "+" else "←"
            fig.add_annotation(x=(max(start, g["start"]) + min(end, g["end"])) / 2, y=y + 0.3, text=f"<i>{g['gene_name']}</i> {arrow}",
                               showarrow=False, font=dict(size=fs * 0.8, color=ST.ink()), row=r, col=1)
        fig.add_trace(go.Scatter(x=[start], y=[0.5], mode="markers", marker=dict(opacity=0), showlegend=False,
                                 hoverinfo="skip"), row=r, col=1)
        fig.update_yaxes(range=[0, n_gene_rows + 0.1], showticklabels=False, row=r, col=1)
        names.append((r, "genes", fs * 0.7, ST.ink()))
    fig.update_xaxes(range=[start, end], row=n_rows, col=1, title=f"{chrom} (bp)")
    fig = P._layout(fig, title or f"{chrom}:{start:,}-{end:,}",
                    height=95 * n_sig + 40 * len(psub) + 60 * n_gene_rows + 140)
    return track_names(fig, names)


def track_names(fig: go.Figure, names: list[tuple[int, str, float, str]], max_chars: int = 28) -> go.Figure:
    """Track names written level, left of each track (rotated axis titles of short tracks run into each other)."""
    if not names:
        return fig
    width = 0
    for row, text, size, color in names:
        ax = fig.get_subplot(row, 1).yaxis.plotly_name.replace("axis", "")
        t = text if len(text) <= max_chars else text[: max_chars - 1] + "…"
        fig.add_annotation(xref="paper", x=0, xanchor="right", xshift=-6, yref=f"{ax} domain", y=0.5,
                           yanchor="middle", text=t, showarrow=False, hovertext=text,
                           font=dict(size=size, color=color))
        width = max(width, int(len(t) * size * 0.56))
    fig.update_layout(margin=dict(l=max(60, width + 16)))
    return fig


def _scalebar(ax, start: int, end: int) -> None:
    """A genomic length bar (e.g. 10 kb) in the top track, instead of an x axis."""
    span = end - start
    nice = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000,
            1_000_000, 2_000_000, 5_000_000]
    L = max([n for n in nice if n <= span / 4] or [nice[0]])
    x1 = end - span * 0.02
    lab = f"{L // 1_000_000} Mb" if L >= 1_000_000 else f"{L // 1000} kb" if L >= 1000 else f"{L} bp"
    y = 1.12
    ax.plot([x1 - L, x1], [y, y], transform=ax.get_xaxis_transform(), color="#222222", lw=1.2, clip_on=False)
    ax.text(x1 - L / 2, y + 0.04, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize="x-small", clip_on=False)


def _s_tracks_axes(axes, window, chrom, start, end, psub, gsub, genes, cols, ymax, highlights, scale_bar,
                   label=True) -> None:
    from matplotlib.patches import Rectangle

    n_sig = window.shape[1]
    x = window.index.to_numpy()
    for i, s in enumerate(window.columns):
        ax = axes[i]
        y = window[s].to_numpy()
        ax.fill_between(x, y, step="post", color=cols[s], lw=0)
        top = ymax or (float(np.nanmax(y)) * 1.05 if len(y) and np.nanmax(y) > 0 else 1)
        ax.set_ylim(0, top)
        for (a, b, color) in highlights or []:
            ax.axvspan(max(start, a), min(end, b), color=color, alpha=0.15, lw=0)
        if scale_bar:
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.text(0.005, 0.95, f"[0-{top:.3g}]", transform=ax.transAxes, ha="left", va="top", fontsize="xx-small")
        else:
            ax.set_yticks([0, top], ["0", f"{top:.3g}"], fontsize="x-small")
        if label:
            ax.set_ylabel(s, rotation=0, ha="right", va="center", fontsize="small", color=cols[s])
        ax.spines["bottom"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", length=0, labelbottom=False)
    r = n_sig
    for name, p in psub.items():
        ax = axes[r]
        r += 1
        for _, row in p.iterrows():
            ax.add_patch(Rectangle((row["start"], 0.15), row["end"] - row["start"], 0.7, color="#222222", lw=0))
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        if label:
            ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize="x-small")
        for sp in ("left", "bottom", "top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="x", length=0, labelbottom=False)
    if gsub is not None:
        ax = axes[r]
        ex = genes.exons
        grow = _gene_rows(gsub, end - start)
        n_gr = max(grow.values()) + 1 if grow else 1
        for gid, g in gsub.iterrows():
            y = n_gr - grow[gid] - 0.5
            a, b = max(start, g["start"]), min(end, g["end"])
            ax.plot([a, b], [y, y], color="#222222", lw=0.8)
            # strand chevrons along the intron line
            n_ch = max(1, int((b - a) / (end - start) * 25))
            for xx in np.linspace(a, b, n_ch + 2)[1:-1]:
                ax.text(xx, y, ">" if g["strand"] == "+" else "<", ha="center", va="center", fontsize=5,
                        color="#222222")
            for _, e in ex[ex["gene_id"] == gid].iterrows():
                ax.add_patch(Rectangle((max(start, e["start"]), y - 0.18), min(end, e["end"]) - max(start, e["start"]),
                                       0.36, color="#222222", lw=0))
            ax.text((a + b) / 2, y + 0.24, g["gene_name"], ha="center", va="bottom", fontsize="x-small", style="italic")
        ax.set_ylim(0, n_gr + 0.1)
        ax.set_yticks([])
        for sp in ("left", "top", "right"):
            ax.spines[sp].set_visible(False)
        if scale_bar:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", length=0, labelbottom=False)
    for ax in axes:
        ax.set_xlim(start, end)
    last = axes[-1]
    if scale_bar:
        _scalebar(axes[0], start, end)
    else:
        last.set_xlabel(f"{chrom} (bp)")


@ST.styled("chromatin", after=S._finish)
def s_tracks(window, chrom, start, end, peaks=None, genes=None, groups=None, shared_scale=True, title="",
             highlights=None, scale_bar=True):
    peaks = peaks or {}
    gsub, psub = _tracks_data(window, peaks, genes, chrom, start, end)
    n_sig = window.shape[1]
    n_gr = (max(_gene_rows(gsub, end - start).values()) + 1) if gsub is not None and len(gsub) else 1
    heights = [1.0] * n_sig + [0.25] * len(psub) + ([0.3 * n_gr + 0.15] if gsub is not None else [])
    fig = S._figure((6, 0.6 * n_sig + 0.22 * len(psub) + 0.35 * n_gr + 0.8))
    axes = np.atleast_1d(fig.subplots(len(heights), 1, sharex=True, gridspec_kw={"height_ratios": heights,
                                                                                  "hspace": 0.08}))
    cols = _colors(list(window.columns), groups)
    ymax = float(np.nanmax(window.to_numpy())) * 1.05 if shared_scale and window.size else None
    _s_tracks_axes(axes, window, chrom, start, end, psub, gsub, genes, cols, ymax, highlights, scale_bar)
    S._title(axes[0], title or f"{chrom}:{start:,}-{end:,}")
    return fig


@ST.styled("chromatin", after=P._tag)
def track_panels(panels, peaks=None, genes=None, groups=None, show_names=None, title="") -> go.Figure:
    """Several regions side by side (bookmarks), same tracks and scale in each column."""
    peaks = peaks or {}
    show_names = show_names or {}
    n = len(panels)
    names = list(panels[0][4].columns)
    fig = make_subplots(rows=len(names), cols=n, shared_yaxes=True, horizontal_spacing=0.02, vertical_spacing=0.02,
                        column_titles=[p[0] for p in panels])
    cols = _colors(names, groups)
    ymax = max(float(np.nanmax(p[4].to_numpy())) for p in panels if p[4].size) * 1.05
    for j, (_n, c, s, e, win) in enumerate(panels):
        for i, smp in enumerate(names):
            fig.add_trace(go.Scatter(x=win.index, y=win[smp], mode="lines", fill="tozeroy", showlegend=False,
                                     line=dict(color=cols[smp], width=0.6, shape="hv"), name=smp), row=i + 1, col=j + 1)
            fig.update_yaxes(range=[0, ymax], row=i + 1, col=j + 1, title=dict(text=smp if j == 0 else "", font=dict(
                size=ST.get().font_size * 0.75)))
        fig.update_xaxes(range=[s, e], row=len(names), col=j + 1,
                         title=f"{show_names.get(c, c)}:{s + 1:,}-{e:,}")
    return P._layout(fig, title or "Bookmarked regions", height=90 * len(names) + 160)


@ST.styled("chromatin", after=S._finish)
def s_track_panels(panels, peaks=None, genes=None, groups=None, show_names=None, title=""):
    peaks = peaks or {}
    names = list(panels[0][4].columns)
    has_genes = genes is not None
    n_rows = len(names) + len(peaks) + (1 if has_genes else 0)
    g_rows = 1
    if has_genes:
        for _n, c, s, e, win in panels:
            gsub, _ = _tracks_data(win, {}, genes, c, s, e)
            if gsub is not None and len(gsub):
                g_rows = max(g_rows, max(_gene_rows(gsub, e - s).values()) + 1)
    g_h = 0.35 + 0.3 * g_rows
    heights = [1.0] * len(names) + [0.25] * len(peaks) + ([g_h] if has_genes else [])
    fig = S._figure((2.4 * len(panels) + 1, 0.6 * len(names) + 0.22 * len(peaks) + 0.5 + 0.6 * g_h))
    axes = np.atleast_2d(fig.subplots(n_rows, len(panels), sharey="row", gridspec_kw={
        "height_ratios": heights, "hspace": 0.08, "wspace": 0.08}))
    if axes.shape[0] != n_rows:
        axes = axes.T
    cols = _colors(names, groups)
    ymax = max(float(np.nanmax(p[4].to_numpy())) for p in panels if p[4].size) * 1.05
    for j, (n, c, s, e, win) in enumerate(panels):
        gsub, psub = _tracks_data(win, peaks, genes, c, s, e)
        _s_tracks_axes(axes[:, j], win, c, s, e, psub, gsub, genes, cols, ymax, None, True, label=(j == 0))
        axes[0, j].set_title(n, fontsize="small", pad=14)
    if has_genes:  # the gene row shares y across panels: fit the panel with the most stacked genes
        axes[-1, 0].set_ylim(0, g_rows + 0.1)
    if title:
        fig.suptitle(title)
    return fig


# --------------------------------------------------------------------------- sashimi


def _arc(a: float, b: float, h: float, n: int = 30):
    t = np.linspace(0, np.pi, n)
    return a + (b - a) * (1 - np.cos(t)) / 2, h * np.sin(t)


@ST.styled("chromatin", after=P._tag)
def sashimi(rows, chrom: str, start: int, end: int, genes=None, title: str = "") -> go.Figure:
    """Sashimi plot: RNA-seq coverage with splice junctions as arcs labelled with their read counts."""
    n = len(rows)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.03, subplot_titles=[r[0] for r in rows])
    cols = _colors([r[0] for r in rows])
    for i, (name, cov, j) in enumerate(rows):
        top = float(np.nanmax(cov.to_numpy())) if cov is not None and len(cov) else 1.0
        if cov is not None:
            fig.add_trace(go.Scatter(x=cov.index, y=cov.to_numpy(), mode="lines", fill="tozeroy", showlegend=False,
                                     line=dict(color=cols[name], width=0.5, shape="hv")), row=i + 1, col=1)
        mx = float(j["reads"].max()) if len(j) else 1
        for k, r in enumerate(j.itertuples()):
            h = top * (0.35 + 0.5 * r.reads / mx) * (1 if k % 2 == 0 else -0.6)
            xs, ys = _arc(r.start, r.end, h)
            base = top * 0.05 if h > 0 else 0
            fig.add_trace(go.Scatter(x=xs, y=ys + base, mode="lines", showlegend=False, hoverinfo="text",
                                     text=f"{int(r.reads)} reads", line=dict(color=cols[name], width=0.6 + 3 * r.reads / mx)),
                          row=i + 1, col=1)
            fig.add_annotation(x=(r.start + r.end) / 2, y=h + base, text=str(int(r.reads)), showarrow=False,
                               font=dict(size=ST.get().font_size * 0.7), row=i + 1, col=1)
    fig.update_xaxes(range=[start, end], row=n, col=1, title=f"{chrom} (bp)")
    return P._layout(fig, title or "Sashimi plot", height=170 * n + 120)


@ST.styled("chromatin", after=S._finish)
def s_sashimi(rows, chrom, start, end, genes=None, title=""):
    n = len(rows)
    fig = S._figure((6, 1.4 * n + 0.6))
    axes = np.atleast_1d(fig.subplots(n, 1, sharex=True, gridspec_kw={"hspace": 0.25}))
    cols = _colors([r[0] for r in rows])
    for ax, (name, cov, j) in zip(axes, rows, strict=True):
        top = float(np.nanmax(cov.to_numpy())) if cov is not None and len(cov) else 1.0
        if cov is not None:
            ax.fill_between(cov.index.to_numpy(), cov.to_numpy(), step="post", color=cols[name], lw=0)
        mx = float(j["reads"].max()) if len(j) else 1
        for k, r in enumerate(j.itertuples()):
            h = top * (0.35 + 0.5 * r.reads / mx) * (1 if k % 2 == 0 else -0.6)
            xs, ys = _arc(r.start, r.end, h)
            ax.plot(xs, ys + (top * 0.05 if h > 0 else 0), color=cols[name], lw=0.5 + 2.5 * r.reads / mx)
            ax.text((r.start + r.end) / 2, h + (top * 0.05 if h > 0 else 0), str(int(r.reads)), ha="center",
                    va="bottom" if h > 0 else "top", fontsize="xx-small")
        ax.set_title(name, fontsize="small", loc="left")
        ax.set_yticks([0, top], ["0", f"{top:.3g}"], fontsize="x-small")
        ax.axhline(0, color="#222222", lw=0.5)
    axes[-1].set_xlim(start, end)
    axes[-1].set_xlabel(f"{chrom} (bp)")
    if title:
        fig.suptitle(title)
    return fig


# --------------------------------------------------------------------------- integration


@ST.styled("compare", after=P._tag)
def quadrant_scatter(m: pd.DataFrame, rna_name: str, chrom_name: str, n_labels: int = 12,
                     labels: list[str] | None = None, title: str = "") -> go.Figure:
    fig = P.fc_scatter(m, f"RNA: {rna_name}", f"chromatin: {chrom_name}", n_labels, labels,
                       title or "RNA vs chromatin change")
    return fig


@ST.styled("compare", after=S._finish)
def s_quadrant_scatter(m, rna_name, chrom_name, n_labels=12, labels=None, title=""):
    return S.fc_scatter(m, f"RNA: {rna_name}", f"chromatin: {chrom_name}", n_labels, labels,
                        title or "RNA vs chromatin change")


# --------------------------------------------------------------------------- more motif / TF activity plots

LOGO_COLORS = {"A": "#109648", "C": "#255C99", "G": "#F7B32B", "T": "#D62839"}


def draw_logo(ax, counts: np.ndarray, colors: Mapping[str, str] | None = None) -> None:
    """Draw a sequence logo (letters stacked by information content) into a matplotlib axis."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    colors = colors or LOGO_COLORS
    h = logo_matrix(np.asarray(counts, float))
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    for j in range(h.shape[1]):
        y = 0.0
        for i in np.argsort(h[:, j]):
            v = float(h[i, j])
            if v <= 0.01:
                continue
            b = "ACGT"[i]
            tp = TextPath((0, 0), b, size=1, prop=fp)
            ext = tp.get_extents()
            t = (Affine2D().translate(-ext.x0, -ext.y0).scale(0.9 / max(ext.width, 1e-6), v / max(ext.height, 1e-6))
                 .translate(j + 0.05, y))
            ax.add_patch(PathPatch(t.transform_path(tp), color=colors[b], lw=0))
            y += v
    ax.set_xlim(0, h.shape[1])
    ax.set_ylim(0, 2)
    ax.set_axis_off()


def logo_png(counts: np.ndarray, height_px: int = 40) -> str:
    """A small transparent PNG logo as a data URI (for logos beside interactive bars)."""
    import base64
    import io

    import matplotlib.pyplot as plt

    w = max(1.0, 0.12 * np.asarray(counts).shape[1])
    fig = plt.figure(figsize=(w, height_px / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    draw_logo(ax, counts)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=200)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _ranked(table: pd.DataFrame, top: int) -> pd.DataFrame:
    d = table[table["fold"] > 1].head(top).copy()
    d["neg_log10_padj"] = -np.log10(d["padj"].clip(lower=1e-300))
    return d


@ST.styled("chromatin", after=P._tag)
def motif_ranked(table: pd.DataFrame, logos: Mapping[str, np.ndarray], top: int = 15, title: str = "") -> go.Figure:
    """Top enriched motifs as ranked bars (-log10 adjusted p) with each motif's logo beside its bar."""
    d = _ranked(table, top)
    labels = list(d.index)
    s = ST.get()
    fig = go.Figure(go.Bar(x=d["neg_log10_padj"], y=list(range(len(d))), orientation="h", marker_color=s.colors[0],
                           customdata=np.stack([labels, d["fold"], d["pct_target"], d["consensus"]], axis=-1),
                           hovertemplate="%{customdata[0]}<br>-log10 padj %{x:.1f}<br>fold %{customdata[1]:.2f}"
                                         "<br>%{customdata[2]:.1f}% of targets<br>%{customdata[3]}<extra></extra>"))
    for i, lab in enumerate(labels):
        if lab in logos:
            fig.add_layout_image(source=logo_png(logos[lab]), xref="paper", yref="y", x=1.01, y=i, sizex=0.25,
                                 sizey=0.9, xanchor="left", yanchor="middle", sizing="contain")
    fig.update_yaxes(tickvals=list(range(len(d))), ticktext=labels, autorange="reversed")
    fig.update_xaxes(title="-log10 adjusted p")
    fig = P._layout(fig, title or "Top enriched motifs", height=max(320, 34 * len(d) + 120))
    fig.update_layout(margin=dict(r=190))
    return fig


@ST.styled("chromatin", after=S._finish)
def s_motif_ranked(table, logos, top=15, title=""):
    d = _ranked(table, top)
    n = len(d)
    fig = S._figure((5.5, max(2.0, 0.32 * n + 0.8)))
    gs = fig.add_gridspec(max(n, 1), 2, width_ratios=[3, 1.4], wspace=0.05, hspace=0.15)
    ax = fig.add_subplot(gs[:, 0])
    ax.barh(range(n), d["neg_log10_padj"], color=ST.get().colors[0])
    ax.set_yticks(range(n), list(d.index))
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlabel("-log10 adjusted p")
    longest = max([np.asarray(logos[x]).shape[1] for x in d.index if x in logos] or [10])
    for i, lab in enumerate(d.index):
        lax = fig.add_subplot(gs[i, 1])
        if lab in logos:
            draw_logo(lax, logos[lab])
            lax.set_xlim(0, longest)  # one scale for all logos: longer motifs look longer
        else:
            lax.set_axis_off()
    fig.subplots_adjust(left=min(0.6, 0.06 + 0.0125 * max((len(str(x)) for x in d.index), default=10)), right=0.98)
    S._title(ax, title or "Top enriched motifs")
    return fig


def _volcano_data(table: pd.DataFrame, alpha: float):
    d = table.copy()
    d["neg_log10_p"] = -np.log10(d["pvalue"].clip(lower=1e-300))
    d["sig"] = (d["padj"] < alpha) & (d["fold"] > 1)
    d["dep"] = (d["padj"] < alpha) & (d["fold"] < 1)
    return d


@ST.styled("chromatin", after=P._tag)
def motif_volcano(table: pd.DataFrame, n_labels: int = 10, alpha: float = 0.05, title: str = "") -> go.Figure:
    """Every motif: enrichment (x) against significance (y); enriched and depleted motifs coloured."""
    d = _volcano_data(table, alpha)
    s = ST.get()
    fig = go.Figure()
    for mask, name, col in ((~(d["sig"] | d["dep"]), "not significant", ST.faint()), (d["sig"], "enriched", s.up),
                            (d["dep"], "depleted", s.down)):
        x = d[mask]
        fig.add_trace(go.Scatter(x=x["log2_fold"], y=x["neg_log10_p"], mode="markers", name=name,
                                 marker=dict(color=col, size=6 * s.point_size), text=list(x.index),
                                 hovertemplate="%{text}<br>log2 fold %{x:.2f}<br>-log10 p %{y:.1f}<extra></extra>"))
    lab = d[d["sig"] | d["dep"]].sort_values("pvalue").head(n_labels)
    for _, r in lab.iterrows():
        fig.add_annotation(x=r["log2_fold"], y=r["neg_log10_p"], text=str(r["motif"]), showarrow=True, arrowhead=0,
                           ax=20, ay=-15, font=dict(size=10))
    fig.update_xaxes(title="log2 enrichment over background")
    fig.update_yaxes(title="-log10 p")
    return P._layout(fig, title or "Motif volcano", height=460)


@ST.styled("chromatin", after=S._finish)
def s_motif_volcano(table, n_labels=10, alpha=0.05, title=""):
    d = _volcano_data(table, alpha)
    s = ST.get()
    fig, ax = S._subplots((4.2, 3.4))
    for mask, name, col in ((~(d["sig"] | d["dep"]), "not significant", "#bbbbbb"), (d["sig"], "enriched", s.up),
                            (d["dep"], "depleted", s.down)):
        x = d[mask]
        ax.scatter(x["log2_fold"], x["neg_log10_p"], s=S._ps(8), color=col, label=name, lw=0)
    lab = d[d["sig"] | d["dep"]].sort_values("pvalue").head(n_labels)
    S.label_points(fig, ax, lab["log2_fold"], lab["neg_log10_p"], list(lab["motif"]), d["log2_fold"],
                   d["neg_log10_p"], 0.9)
    ax.set_xlabel("log2 enrichment over background")
    ax.set_ylabel("-log10 p")
    ax.legend(frameon=False, fontsize="small")
    S._title(ax, title or "Motif volcano")
    return fig


def _position_hist(offsets: Mapping[str, np.ndarray], width: int, bin_size: int):
    edges = np.arange(-width // 2, width // 2 + bin_size, bin_size)
    mids = (edges[:-1] + edges[1:]) / 2
    out = {}
    for n, o in offsets.items():
        h, _ = np.histogram(np.asarray(o), bins=edges)
        out[n] = h / max(len(o), 1) * 100
    return mids, out


@ST.styled("chromatin", after=P._tag)
def motif_position(offsets: Mapping[str, np.ndarray], width: int = 400, bin_size: int = 10,
                   title: str = "") -> go.Figure:
    """Where motif matches sit relative to peak summits/centres (one line per motif or peak set)."""
    mids, h = _position_hist(offsets, width, bin_size)
    cols = _colors(list(h))
    fig = go.Figure()
    for n, y in h.items():
        fig.add_trace(go.Scatter(x=mids, y=y, mode="lines", name=n, line=dict(color=cols[n], width=1.6, shape="spline"),
                                 hovertemplate=f"{n}<br>%{{x:.0f}} bp: %{{y:.1f}}% of sites<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=ST.faint(), dash="dot"))
    fig.update_xaxes(title="Distance of the motif from the summit / centre (bp)")
    fig.update_yaxes(title="% of matches")
    return P._layout(fig, title or "Motif position around summits", height=380)


@ST.styled("chromatin", after=S._finish)
def s_motif_position(offsets, width=400, bin_size=10, title=""):
    mids, h = _position_hist(offsets, width, bin_size)
    cols = _colors(list(h))
    fig, ax = S._subplots((4.2, 2.8))
    for n, y in h.items():
        ax.plot(mids, y, color=cols[n], lw=1.2, label=n)
    ax.axvline(0, color="#999999", ls=":", lw=0.8)
    ax.set_xlabel("Distance from summit / centre (bp)")
    ax.set_ylabel("% of matches")
    ax.legend(frameon=False, fontsize="small")
    S._title(ax, title or "Motif position around summits")
    return fig


@ST.styled("activity", after=P._tag)
def variability(var: pd.Series, n_labels: int = 10, title: str = "") -> go.Figure:
    """chromVAR variability: motifs ranked by how much their activity differs between samples."""
    v = var.sort_values(ascending=False)
    names = [str(i).rsplit(" (", 1)[0] for i in v.index]
    s = ST.get()
    fig = go.Figure(go.Scatter(x=np.arange(1, len(v) + 1), y=v.to_numpy(), mode="markers", text=list(v.index),
                               marker=dict(color=[s.colors[0]] * n_labels + [ST.faint()] * max(0, len(v) - n_labels),
                                           size=6 * s.point_size),
                               hovertemplate="%{text}<br>rank %{x}<br>variability %{y:.2f}<extra></extra>"))
    for i in range(min(n_labels, len(v))):
        fig.add_annotation(x=i + 1, y=float(v.iloc[i]), text=names[i], showarrow=False, xanchor="left", xshift=6,
                           font=dict(size=10))
    fig.update_xaxes(title="Rank")
    fig.update_yaxes(title="Variability (SD of z-scores across samples)")
    return P._layout(fig, title or "Most variable TF motifs", height=400)


@ST.styled("activity", after=S._finish)
def s_variability(var, n_labels=10, title=""):
    v = var.sort_values(ascending=False)
    fig, ax = S._subplots((4, 3))
    col = [ST.get().colors[0]] * n_labels + ["#bbbbbb"] * max(0, len(v) - n_labels)
    ax.scatter(np.arange(1, len(v) + 1), v.to_numpy(), s=S._ps(8), color=col[:len(v)], lw=0)
    for i in range(min(n_labels, len(v))):
        ax.annotate(str(v.index[i]).rsplit(" (", 1)[0], (i + 1, v.iloc[i]), fontsize="x-small", xytext=(4, 0),
                    textcoords="offset points", va="center")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Variability (SD of z)")
    S._title(ax, title or "Most variable TF motifs")
    return fig


@ST.styled("activity", after=P._tag)
def activity_box(values: pd.DataFrame, groups: pd.Series, kind: str = "box", title: str = "") -> go.Figure:
    """chromVAR z-scores of a few motifs (rows) per sample, as box or violin plots by group."""
    gcol = P.group_colors(groups)
    fig = go.Figure()
    order = list(dict.fromkeys(groups.astype(str)))
    for g in order:
        samples = [s_ for s_ in values.columns if str(groups.get(s_)) == g]
        x, y, t = [], [], []
        for m in values.index:
            x += [str(m).rsplit(" (", 1)[0]] * len(samples)
            y += list(values.loc[m, samples].to_numpy())
            t += samples
        common = dict(x=x, y=y, name=g, marker_color=gcol[g], text=t, legendgroup=g,
                      hovertemplate="%{text}<br>z %{y:.2f}<extra>" + g + "</extra>")
        if kind == "violin":
            fig.add_trace(go.Violin(**common, points="all", box_visible=True, meanline_visible=False))
        else:
            fig.add_trace(go.Box(**common, boxpoints="all", jitter=0.4, pointpos=0))
    fig.update_layout(boxmode="group", violinmode="group")
    fig.add_hline(y=0, line=dict(color=ST.faint(), dash="dot"))
    fig.update_yaxes(title="TF activity (chromVAR z)")
    return P._layout(fig, title or "TF activity by group", height=420)


@ST.styled("activity", after=S._finish)
def s_activity_box(values, groups, kind="box", title=""):
    gcol = P.group_colors(groups)
    order = list(dict.fromkeys(groups.astype(str)))
    fig, ax = S._subplots((max(3.2, 1.1 * len(values) + 1.5), 3))
    w = 0.8 / max(len(order), 1)
    for gi, g in enumerate(order):
        samples = [s_ for s_ in values.columns if str(groups.get(s_)) == g]
        data = [values.loc[m, samples].to_numpy(float) for m in values.index]
        pos = np.arange(len(values)) + (gi - (len(order) - 1) / 2) * w
        if kind == "violin" and all(len(d_) > 1 for d_ in data):
            parts = ax.violinplot(data, positions=pos, widths=w * 0.9, showextrema=False)
            for b in parts["bodies"]:
                b.set_facecolor(gcol[g])
                b.set_alpha(0.6)
        else:
            bp = ax.boxplot(data, positions=pos, widths=w * 0.8, patch_artist=True, showfliers=False)
            for b in bp["boxes"]:
                b.set_facecolor(gcol[g])
                b.set_alpha(0.6)
        for p_, d_ in zip(pos, data, strict=True):
            ax.scatter(np.full(len(d_), p_), d_, s=S._ps(8), color=gcol[g], edgecolors="#333333", lw=0.3, zorder=3)
        ax.plot([], [], "s", color=gcol[g], label=g)
    ax.axhline(0, color="#999999", ls=":", lw=0.8)
    ax.set_xticks(range(len(values)), [str(m).rsplit(" (", 1)[0] for m in values.index], rotation=30, ha="right")
    ax.set_ylabel("TF activity (chromVAR z)")
    ax.legend(frameon=False, fontsize="small")
    S._title(ax, title or "TF activity by group")
    return fig


@ST.styled("chromatin", after=P._tag)
def footprint(profiles: Mapping[str, pd.Series], motif_width: int = 0, title: str = "") -> go.Figure:
    """Aggregate Tn5 insertions around motif matches (TF footprint), one line per group."""
    cols = _colors(list(profiles))
    fig = go.Figure()
    for n, y in profiles.items():
        fig.add_trace(go.Scatter(x=y.index, y=y.to_numpy(), mode="lines", name=n, line=dict(color=cols[n], width=1.4),
                                 hovertemplate=f"{n}<br>%{{x}} bp: %{{y:.3f}}<extra></extra>"))
    if motif_width:
        fig.add_vrect(x0=-motif_width / 2, x1=motif_width / 2, fillcolor=ST.faint(), opacity=0.2, line_width=0)
    fig.update_xaxes(title="Distance from the motif centre (bp)")
    fig.update_yaxes(title="Insertions (relative to flanks)")
    return P._layout(fig, title or "TF footprint", height=380)


@ST.styled("chromatin", after=S._finish)
def s_footprint(profiles, motif_width=0, title=""):
    cols = _colors(list(profiles))
    fig, ax = S._subplots((4.2, 2.8))
    for n, y in profiles.items():
        ax.plot(y.index, y.to_numpy(), color=cols[n], lw=1, label=n)
    if motif_width:
        ax.axvspan(-motif_width / 2, motif_width / 2, color="#cccccc", alpha=0.4, lw=0)
    ax.set_xlabel("Distance from the motif centre (bp)")
    ax.set_ylabel("Insertions (relative to flanks)")
    ax.legend(frameon=False, fontsize="small")
    S._title(ax, title or "TF footprint")
    return fig
