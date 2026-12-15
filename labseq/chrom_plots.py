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


def _colors(names: list[str], groups: Mapping[str, str] | None = None) -> dict[str, str]:
    if groups:
        gc = P.group_colors(pd.Series([groups.get(n, n) for n in names]))
        return {n: gc[str(groups.get(n, n))] for n in names}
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
                lines.append((c, g, np.mean([sm.profile(s, rows) for s in mem], axis=0)))
        else:
            for s in samples:
                lines.append((c, s, sm.profile(s, rows)))
    return lines


@ST.styled("chromatin", after=P._tag)
def profile_plot(sm, samples: list[str], clusters: np.ndarray | None = None, groups: Mapping[str, str] | None = None,
                 by_group: bool = False, title: str = "", ylab: str = "Mean signal (CPM)") -> go.Figure:
    lines = _profile_traces(sm, samples, clusters, groups, by_group)
    ncl = len(np.unique(clusters)) if clusters is not None else 1
    names = list(dict.fromkeys(n for _, n, _ in lines))
    cols = _colors(names, None if by_group else groups) if not by_group else _colors(names)
    fig = make_subplots(rows=1, cols=ncl, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[f"Cluster {i + 1} ({int((clusters == i).sum())})" for i in range(ncl)]
                        if ncl > 1 else None)
    shown = set()
    for c, n, y in lines:
        fig.add_trace(go.Scatter(x=sm.x, y=y, mode="lines", name=n, legendgroup=n, showlegend=n not in shown,
                                 line=dict(color=cols[n], width=1.6),
                                 hovertemplate=f"{n}<br>%{{x}}: %{{y:.3g}}<extra></extra>"), row=1, col=int(c) + 1)
        shown.add(n)
    tv, tt = _xticks(sm)
    fig.update_xaxes(tickvals=tv, ticktext=tt)
    fig.update_yaxes(title=ylab, row=1, col=1)
    return P._layout(fig, title or "Signal profile", height=420)


@ST.styled("chromatin", after=S._finish)
def s_profile_plot(sm, samples, clusters=None, groups=None, by_group=False, title="", ylab="Mean signal (CPM)"):
    lines = _profile_traces(sm, samples, clusters, groups, by_group)
    ncl = len(np.unique(clusters)) if clusters is not None else 1
    names = list(dict.fromkeys(n for _, n, _ in lines))
    cols = _colors(names, None if by_group else groups) if not by_group else _colors(names)
    fig, axes = S._subplots((min(2.4 * ncl + 1.5, 9), 2.8), 1, ncl, sharey=True, squeeze=False)
    tv, tt = _xticks(sm)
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


def _heat_order(sm, samples, clusters):
    score = np.mean([sm.values[s].mean(axis=1) for s in samples], axis=0)
    cl = clusters if clusters is not None else np.zeros(len(score), int)
    return np.lexsort((-score, cl)), cl


@ST.styled("chromatin", after=P._tag)
def signal_heatmap(sm, samples: list[str], clusters: np.ndarray | None = None, zmax: float | None = None,
                   title: str = "", max_rows: int = 3000) -> go.Figure:
    """deepTools plotHeatmap-style: one panel per sample, regions sorted by mean signal (within clusters)."""
    order, cl = _heat_order(sm, samples, clusters)
    if len(order) > max_rows:  # thin for the screen; the export keeps every region
        order = order[np.linspace(0, len(order) - 1, max_rows).astype(int)]
    vmax = zmax or float(np.quantile(np.concatenate([sm.values[s][order].ravel() for s in samples]), 0.98)) or 1
    fig = make_subplots(rows=2, cols=len(samples), shared_xaxes=True, shared_yaxes=True, row_heights=[0.22, 0.78],
                        vertical_spacing=0.02, horizontal_spacing=0.012, subplot_titles=samples)
    pal = P.cluster_colors(max(1, len(np.unique(cl))))
    for j, s in enumerate(samples):
        for c in np.unique(cl):
            rows = cl == c
            fig.add_trace(go.Scatter(x=sm.x, y=sm.profile(s, rows), mode="lines", showlegend=False,
                                     line=dict(color=pal[int(c) % len(pal)] if clusters is not None else ST.ink(),
                                               width=1.3)), row=1, col=j + 1)
        fig.add_trace(go.Heatmap(z=sm.values[s][order], x=sm.x, y=np.arange(len(order)), zmin=0, zmax=vmax,
                                 colorscale=ST.get().seq_scale, showscale=j == len(samples) - 1,
                                 colorbar=dict(title="signal", len=0.7, y=0.38),
                                 hovertemplate=f"{s}<br>%{{x}}<br>%{{z:.2f}}<extra></extra>"), row=2, col=j + 1)
    tv, tt = _xticks(sm)
    fig.update_xaxes(tickvals=tv, ticktext=tt, row=2)
    fig.update_yaxes(autorange="reversed", showticklabels=False, row=2)
    fig.update_annotations(font_size=ST.get().font_size * 0.9)
    return P._layout(fig, title or f"Signal at {len(sm.regions):,} regions", height=760)


@ST.styled("chromatin", after=S._finish)
def s_signal_heatmap(sm, samples, clusters=None, zmax=None, title="", max_rows=3000):
    order, cl = _heat_order(sm, samples, clusters)
    vmax = zmax or float(np.quantile(np.concatenate([sm.values[s][order].ravel() for s in samples]), 0.98)) or 1
    n = len(samples)
    fig = S._figure((min(1.5 * n + 1, 9), 6))
    gs = fig.add_gridspec(2, n + 1, height_ratios=[1, 4], width_ratios=[1] * n + [0.08], hspace=0.05, wspace=0.08)
    pal = P.cluster_colors(max(1, len(np.unique(cl))))
    tv, tt = _xticks(sm)
    im = None
    for j, s in enumerate(samples):
        top = fig.add_subplot(gs[0, j])
        for c in np.unique(cl):
            top.plot(sm.x, sm.profile(s, cl == c), lw=0.9,
                     color=pal[int(c) % len(pal)] if clusters is not None else "#222222")
        top.set_xticks([])
        top.set_title(s, fontsize="small")
        if j:
            top.set_yticklabels([])
        ax = fig.add_subplot(gs[1, j])
        im = ax.imshow(sm.values[s][order], aspect="auto", cmap=ST.get().seq_cmap, vmin=0, vmax=vmax,
                       interpolation="nearest", extent=(sm.x[0], sm.x[-1], len(order), 0))
        ax.set_xticks(tv, tt, fontsize="x-small")
        ax.set_yticks([])
    if im is not None:
        fig.colorbar(im, cax=fig.add_subplot(gs[1, n]), label="signal")
    fig.suptitle(title or f"Signal at {len(sm.regions):,} regions", x=0.02, ha="left",
                 fontsize=ST.get().export_font_size * ST.get().title_scale)
    return fig


# --------------------------------------------------------------------------- motifs


@ST.styled("chromatin", after=P._tag)
def motif_dots(table: pd.DataFrame, top: int = 20, title: str = "") -> go.Figure:
    d = table.head(top).iloc[::-1]
    fig = go.Figure(go.Scatter(
        x=d["log2_fold"], y=list(d.index), mode="markers",
        marker=dict(size=np.clip(d["pct_target"], 2, None) ** 0.5 * 4 * ST.get().point_size,
                    color=-np.log10(d["padj"].clip(lower=1e-300)), colorscale=ST.get().seq_scale,
                    colorbar=dict(title="-log10 padj"), line=dict(width=0.5, color=ST.ink())),
        customdata=np.stack([d["pct_target"], d["pct_background"], d["padj"], d["consensus"]], axis=-1),
        hovertemplate="%{y}<br>%{customdata[0]:.1f}% of targets vs %{customdata[1]:.1f}% of background"
                      "<br>padj %{customdata[2]:.2e}<br>%{customdata[3]}<extra></extra>"))
    fig.update_xaxes(title="log2 enrichment over background")
    return P._layout(fig, title or "Enriched motifs", height=max(360, 24 * len(d) + 120))


@ST.styled("chromatin", after=S._finish)
def s_motif_dots(table, top=20, title=""):
    d = table.head(top).iloc[::-1]
    fig, ax = S._subplots((4.5, max(2.2, 0.2 * len(d) + 1)))
    sc = ax.scatter(d["log2_fold"], range(len(d)), s=np.clip(d["pct_target"], 2, None) * 1.5,
                    c=-np.log10(d["padj"].clip(lower=1e-300)), cmap=ST.get().seq_cmap, edgecolors="#333333",
                    linewidths=0.3)
    ax.set_yticks(range(len(d)), list(d.index))
    ax.set_xlabel("log2 enrichment over background")
    fig.colorbar(sc, ax=ax, label="-log10 padj", shrink=0.6)
    S._title(ax, title or "Enriched motifs")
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


@ST.styled("chromatin", after=P._tag)
def tracks(window: pd.DataFrame, chrom: str, start: int, end: int, peaks: Mapping[str, pd.DataFrame] | None = None,
           genes=None, groups: Mapping[str, str] | None = None, shared_scale: bool = True,
           title: str = "") -> go.Figure:
    """Genome-browser style figure: one signal track per sample, peak sets as boxes, genes with exons."""
    peaks = peaks or {}
    gsub, psub = _tracks_data(window, peaks, genes, chrom, start, end)
    n_sig = window.shape[1]
    n_rows = n_sig + len(psub) + (1 if gsub is not None else 0)
    heights = [1.0] * n_sig + [0.25] * len(psub) + ([0.6] if gsub is not None else [])
    fig = make_subplots(rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.01, row_heights=heights)
    cols = _colors(list(window.columns), groups)
    ymax = float(window.to_numpy().max()) * 1.05 if shared_scale and window.size else None
    for i, s in enumerate(window.columns):
        fig.add_trace(go.Scatter(x=window.index, y=window[s], mode="lines", fill="tozeroy", line=dict(
            color=cols[s], width=0.6, shape="hv"), name=s, showlegend=False,
            hovertemplate=f"{s}<br>%{{x:,}}: %{{y:.2f}}<extra></extra>"), row=i + 1, col=1)
        fig.update_yaxes(title=dict(text=s, font=dict(size=ST.get().font_size * 0.8)), row=i + 1, col=1,
                         range=[0, ymax] if ymax else None, nticks=3)
    r = n_sig
    for name, p in psub.items():
        r += 1
        for _, row in p.iterrows():
            fig.add_shape(type="rect", x0=max(start, row["start"]), x1=min(end, row["end"]), y0=0.15, y1=0.85,
                          fillcolor=ST.ink(), line=dict(width=0), row=r, col=1)
        fig.add_trace(go.Scatter(x=[start], y=[0.5], mode="markers", marker=dict(opacity=0), showlegend=False,
                                 hoverinfo="skip"), row=r, col=1)
        fig.update_yaxes(range=[0, 1], showticklabels=False, title=dict(text=name, font=dict(
            size=ST.get().font_size * 0.7)), row=r, col=1)
    if gsub is not None:
        r += 1
        ex = genes.exons
        for k, (gid, g) in enumerate(gsub.iterrows()):
            y = 0.25 + 0.5 * (k % 2)
            fig.add_shape(type="line", x0=max(start, g["start"]), x1=min(end, g["end"]), y0=y, y1=y,
                          line=dict(color=ST.ink(), width=1), row=r, col=1)
            for _, e in ex[ex["gene_id"] == gid].iterrows():
                fig.add_shape(type="rect", x0=e["start"], x1=e["end"], y0=y - 0.12, y1=y + 0.12,
                              fillcolor=ST.ink(), line=dict(width=0), row=r, col=1)
            arrow = "→" if g["strand"] == "+" else "←"
            fig.add_annotation(x=(max(start, g["start"]) + min(end, g["end"])) / 2, y=y + 0.2, text=f"{g['gene_name']} {arrow}",
                               showarrow=False, font=dict(size=ST.get().font_size * 0.8, color=ST.ink()), row=r, col=1)
        fig.add_trace(go.Scatter(x=[start], y=[0.5], mode="markers", marker=dict(opacity=0), showlegend=False,
                                 hoverinfo="skip"), row=r, col=1)
        fig.update_yaxes(range=[0, 1.1], showticklabels=False, title=dict(text="genes", font=dict(
            size=ST.get().font_size * 0.7)), row=r, col=1)
    fig.update_xaxes(range=[start, end], row=n_rows, col=1, title=f"{chrom} (bp)")
    return P._layout(fig, title or f"{chrom}:{start:,}-{end:,}", height=110 * n_sig + 40 * len(psub) + 160)


@ST.styled("chromatin", after=S._finish)
def s_tracks(window, chrom, start, end, peaks=None, genes=None, groups=None, shared_scale=True, title=""):
    peaks = peaks or {}
    gsub, psub = _tracks_data(window, peaks, genes, chrom, start, end)
    n_sig = window.shape[1]
    heights = [1.0] * n_sig + [0.25] * len(psub) + ([0.6] if gsub is not None else [])
    fig = S._figure((6, 0.7 * n_sig + 0.25 * len(psub) + 1.2))
    axes = fig.subplots(len(heights), 1, sharex=True, gridspec_kw={"height_ratios": heights, "hspace": 0.12})
    axes = np.atleast_1d(axes)
    cols = _colors(list(window.columns), groups)
    ymax = float(window.to_numpy().max()) * 1.05 if shared_scale and window.size else None
    x = window.index.to_numpy()
    for i, s in enumerate(window.columns):
        ax = axes[i]
        ax.fill_between(x, window[s].to_numpy(), step="post", color=cols[s], lw=0)
        if ymax:
            ax.set_ylim(0, ymax)
        ax.set_yticks([0, ax.get_ylim()[1]], ["0", f"{ax.get_ylim()[1]:.1f}"], fontsize="x-small")
        ax.set_ylabel(s, rotation=0, ha="right", va="center", fontsize="small")
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
    r = n_sig
    for name, p in psub.items():
        ax = axes[r]
        r += 1
        for _, row in p.iterrows():
            ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                (row["start"], 0.15), row["end"] - row["start"], 0.7, color="#222222", lw=0))
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize="x-small")
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(False)
    if gsub is not None:
        from matplotlib.patches import Rectangle

        ax = axes[r]
        ex = genes.exons
        for k, (gid, g) in enumerate(gsub.iterrows()):
            y = 0.25 + 0.5 * (k % 2)
            ax.plot([max(start, g["start"]), min(end, g["end"])], [y, y], color="#222222", lw=0.8)
            for _, e in ex[ex["gene_id"] == gid].iterrows():
                ax.add_patch(Rectangle((e["start"], y - 0.12), e["end"] - e["start"], 0.24, color="#222222", lw=0))
            ax.text((max(start, g["start"]) + min(end, g["end"])) / 2, y + 0.17,
                    f"{g['gene_name']} {'→' if g['strand'] == '+' else '←'}", ha="center", fontsize="x-small",
                    style="italic")
        ax.set_ylim(0, 1.1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlim(start, end)
    axes[-1].set_xlabel(f"{chrom} (bp)")
    S._title(axes[0], title or f"{chrom}:{start:,}-{end:,}")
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
