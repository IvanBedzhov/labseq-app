"""Publication-style static figures (matplotlib) for SVG / PDF / PNG export.

Same arguments as the interactive versions in :mod:`labseq.plots`. Fonts, sizes, colours and
the journal width come from the active :class:`labseq.style.FigureStyle`. Text stays text in
SVG and PDF, so figures can be edited in Illustrator or Inkscape.

Every function draws into the figure returned by :func:`_figure`, which is normally a new
figure but can be a panel of a multi-panel figure (see :func:`compose`).
"""

from __future__ import annotations

import io
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap, TwoSlopeNorm  # noqa: E402

from labseq import plots as P  # noqa: E402
from labseq import style as ST  # noqa: E402
from labseq.analysis.heatmap import HeatmapData  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",  # keep text editable in Illustrator/Inkscape
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MPL_MARKERS = ["o", "s", "D", "^", "X", "P", "*", "h"]
_PANELS: list = []  # subfigures handed out by compose()


def _figure(figsize: tuple[float, float]):
    """A new figure sized to the journal width, or the next panel when composing a figure."""
    s = ST.get()
    plt.rcParams.update(s.mpl_rc())
    if _PANELS:
        return _PANELS.pop(0)
    return plt.figure(figsize=s.fit(figsize))


def _subplots(figsize: tuple[float, float], *args, **kw):
    fig = _figure(figsize)
    return fig, fig.subplots(*args, **kw)


def _ps(size: float) -> float:
    return size * ST.get().point_size


def _label_fs() -> float:
    s = ST.get()
    return s.export_font_size * s.label_size


def _title(ax, text: str, **kw) -> None:
    if text:
        ax.set_title(text, loc="left", fontsize=ST.get().export_font_size * ST.get().title_scale, **kw)


def to_bytes(fig, fmt: str = "svg", dpi: int | None = None) -> bytes:
    buf = io.BytesIO()
    fmt = "tiff" if fmt == "tif" else fmt
    fig.savefig(buf, format=fmt, dpi=dpi or ST.get().dpi, bbox_inches="tight",
                **({"pil_kwargs": {"compression": "tiff_lzw"}} if fmt == "tiff" else {}))
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------- QC

def library_sizes(stats: pd.DataFrame, groups: pd.Series | None = None):
    fig, ax = _subplots((max(4, 0.3 * len(stats) + 1.5), 3))
    colors = ST.get().colors[0]
    if groups is not None:
        cmap = P.group_colors(groups)
        colors = [cmap.get(str(groups.get(s, "")), P.NS) for s in stats.index]
    ax.bar(stats.index, stats["total_reads"] / 1e6, color=colors)
    ax.set_ylabel("Assigned reads (millions)")
    ax.tick_params(axis="x", rotation=90)
    return fig


def pca(scores, variance, samples=None, color_by=None, shape_by=None, x="PC1", y="PC2", label=False):
    fig, ax = _subplots((4.6, 3.8))
    colors = samples[color_by].astype(str).reindex(scores.index) if (samples is not None and color_by) \
        else pd.Series("all", index=scores.index)
    shapes = samples[shape_by].astype(str).reindex(scores.index) if (samples is not None and shape_by) \
        else pd.Series("", index=scores.index)
    cmap = P.group_colors(colors)
    smap = {v: MPL_MARKERS[i % len(MPL_MARKERS)] for i, v in enumerate(dict.fromkeys(shapes))}
    for (c, sh), sub in scores.groupby([colors.values, shapes.values], sort=False):
        ax.scatter(sub[x], sub[y], s=_ps(45), c=cmap[c], marker=smap[sh], edgecolor="white", linewidth=0.6,
                   label=c if not shape_by else f"{c} · {sh}")
        if label:
            for s, r in sub.iterrows():
                ax.annotate(s, (r[x], r[y]), fontsize=_label_fs(), xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(f"{x} ({variance[x] * 100:.1f}%)")
    ax.set_ylabel(f"{y} ({variance[y] * 100:.1f}%)")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    return fig


def correlation_heatmap(corr):
    order = P._cluster_order(corr.values)
    c = corr.iloc[order, order]
    n = len(c)
    fig, ax = _subplots((0.22 * n + 2.2, 0.22 * n + 1.5))
    seq = ST.get().sequential
    im = ax.imshow(c.values, cmap="Blues" if seq == "viridis" else seq, vmax=1)
    ax.set_xticks(range(n), c.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(n), c.index, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.6, label="r")
    return fig


# --------------------------------------------------------------------------- DE scatter plots

def _char_w(fig, ax) -> float:
    """One character's width as a fraction of the axes width (for label placement)."""
    try:
        w_in = fig.get_figwidth() * ax.get_position().width
    except AttributeError:  # SubFigure
        w_in = 3.5
    return 0.55 * _label_fs() / 72 / max(w_in, 0.5)


def _de_scatter(ax, fig, d, xcol, ycol, n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others,
                column):
    hl_ids = set().union(*map(set, highlight.values())) if highlight else set()
    for cls, color, s in (("Not significant", P.NS, 4), ("Down", P.down(), 7), ("Up", P.up(), 7)):
        sub = d[d["cls"] == cls]
        op = 0.25 if (dim_others and hl_ids) else 0.7
        ax.scatter(sub[xcol], sub[ycol], s=_ps(s), c=color, alpha=op, linewidth=0,
                   label=f"{cls} ({len(sub)})", rasterized=True)
    if highlight:
        cols = P.highlight_colors(list(highlight))
        for name, ids in highlight.items():
            sub = d.loc[[i for i in ids if i in d.index]]
            ax.scatter(sub[xcol], sub[ycol], s=_ps(14), c=cols[name], edgecolor="#222", linewidth=0.4,
                       label=f"{name} ({len(sub)})", zorder=3)
    extra = list(labels or [])
    if highlight and label_highlight:
        extra += [i for ids in highlight.values() for i in ids][:200]
    lab = P.top_labels(d, alpha, lfc, n_labels, extra, column)
    if len(lab):
        pos = P.scatter_labels(d.loc[lab.index, xcol], d.loc[lab.index, ycol], list(lab["gene_name"]),
                               d[xcol], d[ycol], char_w=_char_w(fig, ax))
        for (gid, r), (tx, ty) in zip(lab.iterrows(), pos, strict=True):
            ax.annotate(r["gene_name"], (d.loc[gid, xcol], d.loc[gid, ycol]), xytext=(tx, ty), textcoords="data",
                        fontsize=_label_fs(), ha="center", va="center", zorder=4,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#555", shrinkA=0, shrinkB=1))


def _legend_below(ax) -> None:
    ax.legend(frameon=False, markerscale=1.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
              fontsize=ST.get().export_font_size * 0.8, handletextpad=0.2, columnspacing=1.0)


def volcano(table, alpha=0.05, lfc=1.0, title="", n_labels=10, labels=None, highlight=None, label_highlight=True,
            dim_others=False, column="log2FoldChange"):
    d = table.dropna(subset=["pvalue", column]).copy()
    d["nlp"] = P.neg_log10_p(d["pvalue"])
    d["cls"] = P._de_classes(d, alpha, lfc, column)
    fig, ax = _subplots((4.2, 4))
    _de_scatter(ax, fig, d, column, "nlp", n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others,
                column)
    if lfc > 0:
        for v in (lfc, -lfc):
            ax.axvline(v, color="#999", ls=":", lw=0.8)
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel("-log10 p-value")
    _title(ax, title or "Volcano plot")
    _legend_below(ax)
    return fig


def ma_plot(table, alpha=0.05, lfc=1.0, title="", n_labels=0, labels=None, highlight=None, label_highlight=True,
            dim_others=False, column="log2FoldChange"):
    d = table.dropna(subset=["pvalue", column]).copy()
    d["cls"] = P._de_classes(d, alpha, lfc, column)
    d["lbm"] = np.log10(d["baseMean"] + 1)
    fig, ax = _subplots((4.4, 3.4))
    _de_scatter(ax, fig, d, "lbm", column, n_labels, labels, highlight, alpha, lfc, label_highlight, dim_others,
                column)
    ax.axhline(0, color="#666", lw=0.8)
    if lfc > 0:
        for v in (lfc, -lfc):
            ax.axhline(v, color="#999", ls=":", lw=0.8)
    ax.set_xlabel("log10 mean normalised count")
    ax.set_ylabel("log2 fold change")
    _title(ax, title or "MA plot")
    _legend_below(ax)
    return fig


# --------------------------------------------------------------------------- heatmaps

def heatmap(hm: HeatmapData, samples=None, annotate=None, title="", clip=2.5, show_names=None,
            dendrogram: bool = True):
    annot = P._annotation_codes(samples, list(hm.values.columns), annotate or [])
    n, m = hm.values.shape
    has_cl = hm.clusters is not None
    show_dend = dendrogram and hm.row_linkage is not None
    show_cdend = dendrogram and hm.col_linkage is not None
    fig = _figure((0.22 * m + 3.2, min(0.13 * n + 2.0, 16)))
    show = n <= 100 if show_names is None else show_names
    widths = ([0.6] if show_dend else []) + ([0.12] if has_cl else []) + [max(m * 0.22, 2.0)] \
        + ([0.9] if show else []) + [0.12]
    heights = ([0.5] if show_cdend else []) + [0.14] * len(annot) + [max(min(0.13 * n, 14), 1.5)]
    gs = fig.add_gridspec(len(heights), len(widths), width_ratios=widths, height_ratios=heights,
                          wspace=0.03, hspace=0.04)
    mc = len(widths) - (3 if show else 2)  # main column
    mr = len(heights) - 1  # main row
    ax = fig.add_subplot(gs[mr, mc])
    zmin, zmax, zmid, cmap = P.heat_range(hm, clip)
    norm = TwoSlopeNorm(vmin=zmin, vcenter=zmid, vmax=zmax) if zmid is not None else None
    im = ax.imshow(hm.values.values, cmap=cmap, norm=norm, vmin=None if norm else zmin, vmax=None if norm else zmax,
                   aspect="auto", interpolation="nearest")
    ax.set_xticks(range(m), list(hm.values.columns), rotation=90, fontsize=6)
    if show:
        ax.yaxis.tick_right()
        ax.set_yticks(range(n), hm.row_labels, fontsize=max(4, min(7, 500 / max(n, 1))))
    else:
        ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if show_dend:
        from scipy.cluster.hierarchy import dendrogram as dg

        axd = fig.add_subplot(gs[mr, 0])
        dg(hm.row_linkage, orientation="left", ax=axd, no_labels=True, color_threshold=0,
           above_threshold_color="#555")
        axd.set_ylim(10 * n, 0)  # leaves sit at 5, 15, 25…; row 0 of the heatmap is at the top
        axd.axis("off")
    axc = axa = None
    if show_cdend:
        from scipy.cluster.hierarchy import dendrogram as dg

        axc = fig.add_subplot(gs[0, mc])
        dg(hm.col_linkage, ax=axc, no_labels=True, color_threshold=0, above_threshold_color="#555")
        axc.set_xlim(0, 10 * m)
        axc.axis("off")
    if has_cl:
        axk = fig.add_subplot(gs[mr, mc - 1])
        cl = hm.clusters.values.astype(int)
        k = int(cl.max())
        ccols = P.cluster_colors(k)
        axk.imshow((cl - 1)[:, None], cmap=ListedColormap(ccols), vmin=0, vmax=max(k - 1, 1) if k > 1 else 1,
                   aspect="auto", interpolation="nearest")
        axk.set_ylim(n - 0.5, -0.5)
        axk.set_xticks([])
        axk.set_yticks([])
        for sp in axk.spines.values():
            sp.set_visible(False)
        for c in range(1, k + 1):
            idx = np.where(cl == c)[0]
            axk.text(-0.8, idx.mean(), str(c), ha="right", va="center", fontsize=6)
    handles, labels_ = [], []
    first = 1 if show_cdend else 0
    for i, (name, v, levels, colors) in enumerate(annot):
        axi = fig.add_subplot(gs[first + i, mc], sharex=ax)
        axa = axa or axi
        axi.imshow([[levels.index(x) for x in v]], cmap=ListedColormap(colors), vmin=0,
                   vmax=max(len(levels) - 1, 1) if len(levels) > 1 else 1, aspect="auto", interpolation="nearest")
        axi.set_yticks([0], [name], fontsize=6)
        axi.tick_params(axis="x", bottom=False, labelbottom=False)
        for sp in axi.spines.values():
            sp.set_visible(False)
        handles += [plt.Rectangle((0, 0), 1, 1, color="none")] + [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
        labels_ += [name] + levels
    top_ax = axc if show_cdend else (axa if annot else ax)
    _title(top_ax, title or "Heatmap", pad=12 if (annot and not show_cdend) else 4)
    cax = fig.add_subplot(gs[mr, len(widths) - 1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label({"zscore": "z-score", "log2": "log2 count", "normalized": "count",
                  "centered": "log2 vs mean"}[hm.scale])
    if handles:
        fig.legend(handles, labels_, loc="upper left", bbox_to_anchor=(0.92 if not show else 1.0, 0.98),
                   frameon=False, fontsize=6)
    return fig


def expression_heatmap(values, gene_names, samples=None, group_by=None, title=""):
    from labseq.analysis.heatmap import cluster, zscore_rows

    z = zscore_rows(values)
    z = z.iloc[cluster(z).order]
    cols = list(z.columns)
    if samples is not None and group_by:
        cols = list(samples[group_by].astype(str).reindex(cols).sort_values(kind="stable").index)
    hm = HeatmapData(z[cols], [str(gene_names.get(i, i)) for i in z.index], None, None, None, "zscore")
    return heatmap(hm, samples, [group_by] if group_by else [], title or "Top genes", dendrogram=False)


# --------------------------------------------------------------------------- gene-level views

def gene_panel(normalized, gene_ids, gene_names, samples, group_by, kind="Box + points", log=True, padj=None,
               pair=None, ncols=4, order=None):
    ids = [g for g in gene_ids if g in normalized.index]
    n = max(len(ids), 1)
    nc = min(ncols, n)
    nr = int(np.ceil(n / nc))
    g_all = samples[group_by].astype(str)
    levels = order or list(dict.fromkeys(g_all.reindex(normalized.columns).dropna()))
    cmap = P.group_colors(levels)
    fig = _figure((nc * (0.45 * len(levels) + 0.9), nr * 2.3))
    axes = np.atleast_1d(fig.subplots(nr, nc, squeeze=False)).ravel()
    rng = np.random.default_rng(0)
    for k, ax in enumerate(axes):
        if k >= len(ids):
            ax.axis("off")
            continue
        gid = ids[k]
        v = normalized.loc[gid]
        g = g_all.reindex(v.index)
        data = [v[g == lvl].values for lvl in levels]
        xs = range(len(levels))
        if kind.startswith("Box"):
            ax.boxplot(data, positions=list(xs), widths=0.55, showfliers=False,
                       medianprops=dict(color="#222"), boxprops=dict(color="#666"), whiskerprops=dict(color="#666"),
                       capprops=dict(color="#666"))
        elif kind.startswith("Violin"):
            ok = [i for i, dd in enumerate(data) if len(dd) > 1]
            if ok:
                parts = ax.violinplot([data[i] for i in ok], positions=ok, widths=0.7, showextrema=False)
                for body, i in zip(parts["bodies"], ok, strict=True):
                    body.set_facecolor(cmap[levels[i]])
                    body.set_alpha(0.35)
        else:
            means = [dd.mean() if len(dd) else np.nan for dd in data]
            ses = [dd.std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else 0 for dd in data]
            if kind.startswith("Bar"):
                ax.bar(list(xs), means, yerr=ses, color=[cmap[lv] for lv in levels], alpha=0.5, width=0.65,
                       capsize=2, error_kw=dict(lw=0.8))
            else:
                ax.errorbar(list(xs), means, yerr=ses, fmt="_", ms=14, mew=1.6, color="#222", capsize=3, lw=0.9,
                            zorder=4)
        for i, lvl in enumerate(levels):
            vals = data[i]
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=_ps(12), color=cmap[lvl], zorder=3,
                       edgecolor="white", linewidth=0.3)
        ax.set_xticks(list(xs), levels, rotation=45, ha="right")
        if log:
            ax.set_yscale("log")
        if k % nc == 0:
            ax.set_ylabel("Normalised count")
        name = str(gene_names.get(gid, gid))
        ax.set_title(name, loc="left", fontsize=ST.get().export_font_size * ST.get().title_scale, style="italic")
        if padj and pair and padj.get(gid) is not None and all(p in levels for p in pair):
            i0, i1 = levels.index(pair[0]), levels.index(pair[1])
            ymax = np.nanmax(np.concatenate([data[i0], data[i1]]))
            y = ymax * (1.5 if log else 1.08)
            h = ymax * (0.25 if log else 0.03)
            ax.plot([i0, i0, i1, i1], [y, y + h, y + h, y], color="#222", lw=0.7)
            ax.text((i0 + i1) / 2, y + h * 1.1, P._p_text(padj[gid]).replace("padj ", "p.adj "), ha="center",
                    va="bottom", fontsize=_label_fs())
    return fig


def gene_expression(normalized, gene_id, gene_name, samples, group_by, kind="Box + points", log=True, padj=None,
                    pair=None):
    return gene_panel(normalized, [gene_id], {gene_id: gene_name}, samples, group_by, kind, log,
                      {gene_id: padj} if padj is not None else None, pair, ncols=1)


# --------------------------------------------------------------------------- comparisons

def upset(inter, set_sizes, title=""):
    names = list(set_sizes)
    nb = len(inter)
    fig = _figure((max(4.5, 0.28 * nb + 2.2), 2.6 + 0.22 * len(names)))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, max(nb * 0.28, 2)], height_ratios=[2.2, 0.22 * len(names) + 0.2],
                          wspace=0.02, hspace=0.04)
    axb = fig.add_subplot(gs[0, 1])
    axm = fig.add_subplot(gs[1, 1], sharex=axb)
    axs = fig.add_subplot(gs[1, 0], sharey=axm)
    xs = np.arange(nb)
    bars = axb.bar(xs, inter["size"], color="#333", width=0.6)
    axb.bar_label(bars, fontsize=_label_fs(), padding=1)
    axb.set_ylabel("Genes in intersection")
    axb.tick_params(axis="x", bottom=False, labelbottom=False)
    for j, n in enumerate(names):
        on = inter[n].values.astype(bool)
        axm.scatter(xs, [j] * nb, s=_ps(28), c=np.where(on, "#222", "#dddddd"), zorder=3)
    for i, r in inter.iterrows():
        ys = [j for j, n in enumerate(names) if r[n]]
        if len(ys) > 1:
            axm.plot([i, i], [min(ys), max(ys)], color="#222", lw=1.4, zorder=2)
    axm.set_yticks(range(len(names)), names)
    axm.tick_params(axis="y", left=False, labelleft=False)
    axm.set_xticks([])
    for sp in axm.spines.values():
        sp.set_visible(False)
    cols = ST.get().colors
    axs.barh(range(len(names)), [set_sizes[n] for n in names], color=[cols[i % len(cols)] for i in range(len(names))])
    axs.invert_xaxis()
    axs.set_yticks(range(len(names)), names)
    axs.yaxis.tick_right()
    axs.set_xlabel("Set size")
    axs.spines["left"].set_visible(False)
    axs.spines["right"].set_visible(True)
    axm.set_ylim(-0.6, len(names) - 0.4)
    _title(axb, title or "Overlap between comparisons")
    return fig


def venn(counts, names, title=""):
    from matplotlib.patches import Circle

    n = len(names)
    fig, ax = _subplots((3.6, 3.4))
    cols = ST.get().colors
    for i, nm in enumerate(names):
        cx, cy = P.VENN_POS[n][i]
        c = cols[i % len(cols)]
        ax.add_patch(Circle((cx, cy), 1, facecolor=c, alpha=0.25, edgecolor=c, lw=1.5))
        ax.text(cx * 1.9, cy + (1.15 if cy >= 0 else -1.15), nm, ha="center", va="center", color=c, weight="bold")
    for combo, cnt in counts.items():
        idx = tuple(names.index(x) for x in combo)
        x, y = P._venn_label_pos(idx, n)
        ax.text(x, y, f"{cnt:,}", ha="center", va="center", fontsize=ST.get().export_font_size * 1.1)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.0, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    _title(ax, title)
    return fig


def fc_scatter(m, name_a, name_b, n_labels=10, labels=None, title=""):
    s = ST.get()
    colors = {"Neither": P.NS, "First only": s.colors[0], "Second only": s.colors[1 % len(s.colors)],
              "Both": s.colors[3 % len(s.colors)]}
    names = {"Neither": "Neither", "First only": f"Only {name_a}", "Second only": f"Only {name_b}", "Both": "Both"}
    fig, ax = _subplots((4.2, 4))
    for cat in P.FC_CATS:
        sub = m[m["category"] == cat]
        ax.scatter(sub["lfc_a"], sub["lfc_b"], s=_ps(3 if cat == "Neither" else 7), c=colors[cat],
                   alpha=0.5 if cat == "Neither" else 0.85, linewidth=0, label=f"{names[cat]} ({len(sub)})",
                   rasterized=True)
    lim = float(np.nanmax(np.abs(m[["lfc_a", "lfc_b"]].values))) if len(m) else 1
    ax.plot([-lim, lim], [-lim, lim], color="#aaa", ls=":", lw=0.8)
    ax.axhline(0, color="#ccc", lw=0.6)
    ax.axvline(0, color="#ccc", lw=0.6)
    sig = m[m["category"] != "Neither"]
    lab = sig.reindex((sig["lfc_a"].abs() + sig["lfc_b"].abs()).sort_values(ascending=False).index).head(n_labels)
    if labels:
        u = {x.upper() for x in labels}
        lab = pd.concat([lab, m[m["gene_name"].str.upper().isin(u) | m.index.str.upper().isin(u)]])
        lab = lab[~lab.index.duplicated()]
    if len(lab):
        pos = P.scatter_labels(lab["lfc_a"], lab["lfc_b"], list(lab["gene_name"]), m["lfc_a"], m["lfc_b"],
                               char_w=_char_w(fig, ax))
        for (_gid, r), (tx, ty) in zip(lab.iterrows(), pos, strict=True):
            ax.annotate(r["gene_name"], (r["lfc_a"], r["lfc_b"]), xytext=(tx, ty), textcoords="data",
                        fontsize=_label_fs(), ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#555", shrinkA=0, shrinkB=1))
    ax.set_xlabel(f"log2FC {name_a}")
    ax.set_ylabel(f"log2FC {name_b}")
    _title(ax, title or "Fold change vs fold change")
    _legend_below(ax)
    return fig


# --------------------------------------------------------------------------- enrichment

def _cmap_scatter(ax, fig, x, y, size, color, cmap, label):
    sc = ax.scatter(x, y, s=size, c=color, cmap=cmap, edgecolor="#333", linewidth=0.4)
    fig.colorbar(sc, ax=ax, label=label, shrink=0.7)
    return sc


def ora_dotplot(table, top=15, title="", x="gene_ratio", label_len=60):
    d = P._ora_prepare(table).head(top).iloc[::-1]
    fig, ax = _subplots((6, 0.28 * len(d) + 1.2))
    _cmap_scatter(ax, fig, d[x], range(len(d)), np.clip(d["n_overlap"], 3, None) * 6 * ST.get().point_size,
                  d["neg_log10_padj"], ST.get().sequential, "-log10 padj")
    ax.set_yticks(range(len(d)), [P._short(t, label_len) for t in d["term"]])
    ax.set_xlabel(P.ORA_X.get(x, x))
    _title(ax, title or "Enriched terms")
    return fig


def ora_barplot(table, top=15, title="", x="neg_log10_padj", label_len=60):
    d = P._ora_prepare(table).head(top).iloc[::-1]
    fig, ax = _subplots((6, 0.28 * len(d) + 1.2))
    cm = plt.get_cmap(ST.get().sequential)
    v = d["neg_log10_padj"].values
    norm = plt.Normalize(v.min(), v.max() if v.max() > v.min() else v.min() + 1)
    ax.barh(range(len(d)), d[x], color=cm(norm(v)))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
    fig.colorbar(sm, ax=ax, label="-log10 padj", shrink=0.7)
    for i, n in enumerate(d["n_overlap"]):
        ax.text(0, i, f" {n}", va="center", fontsize=_label_fs(), color="white")
    ax.set_yticks(range(len(d)), [P._short(t, label_len) for t in d["term"]])
    ax.set_xlabel(P.ORA_X.get(x, x))
    _title(ax, title or "Enriched terms")
    return fig


def ora_compare(tables, top=8, title="", label_len=55):
    terms: list[str] = []
    for t in tables.values():
        if not t.empty:
            terms += [x for x in t.sort_values("padj").head(top)["term"] if x not in terms]
    names = list(tables)
    fig, ax = _subplots((1.2 * len(names) + 4.5, 0.26 * len(terms) + 1.4))
    xs, ys, ss, cs = [], [], [], []
    for i, (_name, t) in enumerate(tables.items()):
        if t.empty:
            continue
        sub = t.set_index("term").reindex(terms)
        for j, term in enumerate(terms):
            r = sub.loc[term]
            if pd.isna(r["padj"]):
                continue
            xs.append(i)
            ys.append(len(terms) - 1 - j)
            ss.append(max(float(r["gene_ratio"]), 0.005) * 400 * ST.get().point_size)
            cs.append(-np.log10(max(float(r["padj"]), 1e-300)))
    if xs:
        _cmap_scatter(ax, fig, xs, ys, ss, cs, ST.get().sequential, "-log10 padj")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(terms)), [P._short(t, label_len) for t in terms][::-1])
    ax.set_xlim(-0.6, len(names) - 0.4)
    _title(ax, title or "Enrichment by gene list")
    return fig


def term_network(table, sim, pos, threshold=0.2, color="padj", title="", label_len=40):
    from labseq.analysis.terms import edges

    t = table.set_index("term").reindex(sim.index)
    fig, ax = _subplots((6.5, 5.5))
    for i, j, w in edges(sim, threshold):
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color="#c9ccd1", lw=0.4 + 2 * w, zorder=1)
    size_col = "n_overlap" if "n_overlap" in t.columns else "size"
    sizes = np.clip(pd.to_numeric(t[size_col], errors="coerce").fillna(5).values, 3, None) * 4 * ST.get().point_size
    if color == "NES":
        cvals = t["NES"].values
        lim = float(np.nanmax(np.abs(cvals))) or 1
        sc = ax.scatter(pos[:, 0], pos[:, 1], s=sizes, c=cvals, cmap=ST.get().diverging, vmin=-lim, vmax=lim,
                        edgecolor="#333", linewidth=0.4, zorder=2)
        label = "NES"
    else:
        pcol = "padj" if "padj" in t.columns else "fdr"
        cvals = -np.log10(t[pcol].astype(float).clip(lower=1e-300)).values
        sc = ax.scatter(pos[:, 0], pos[:, 1], s=sizes, c=cvals, cmap=ST.get().sequential, edgecolor="#333",
                        linewidth=0.4, zorder=2)
        label = f"-log10 {pcol}"
    fig.colorbar(sc, ax=ax, label=label, shrink=0.6)
    texts = [P._short(x, label_len) for x in sim.index]
    lp = P.repel(pos[:, 0], pos[:, 1], texts, xlim=(-1.25, 1.25), ylim=(-1.2, 1.25),
                 obstacles=(pos[:, 0], pos[:, 1]), char_w=_char_w(fig, ax) * 0.9, line_h=0.035)
    for (x, y), (tx, ty), txt in zip(pos, lp, texts, strict=True):
        ax.annotate(txt, (x, y), xytext=(tx, ty), textcoords="data", fontsize=_label_fs() * 0.9, ha="center",
                    va="center", zorder=3, arrowprops=dict(arrowstyle="-", lw=0.3, color="#999"))
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.25, 1.3)
    ax.axis("off")
    _title(ax, title or "Enrichment map")
    return fig


def gene_concept_heatmap(m, title="", label_len=50):
    fig, ax = _subplots((0.16 * m.shape[1] + 4, 0.25 * m.shape[0] + 1.6))
    vals = np.ma.masked_invalid(m.values)
    lim = float(np.nanmax(np.abs(m.values))) if np.isfinite(m.values).any() else 1
    ax.set_facecolor("#f4f5f7")
    im = ax.imshow(vals, cmap=ST.get().diverging, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(m.shape[1]), list(m.columns), rotation=90, fontsize=5.5, style="italic")
    ax.set_yticks(range(m.shape[0]), [P._short(t, label_len) for t in m.index])
    fig.colorbar(im, ax=ax, label="log2FC", shrink=0.6)
    _title(ax, title or "Genes in top terms")
    return fig


def gsea_bar(table, top=10, title="", label_len=60):
    d = table.dropna(subset=["NES"])
    up_ = d[d["NES"] > 0].sort_values("fdr").head(top)
    dn = d[d["NES"] < 0].sort_values("fdr").head(top)
    d = pd.concat([up_, dn]).sort_values("NES")
    fig, ax = _subplots((6, 0.26 * len(d) + 1.2))
    ax.barh(range(len(d)), d["NES"], color=[P.up() if v > 0 else P.down() for v in d["NES"]])
    for bar, f in zip(ax.patches, d["fdr"], strict=False):
        bar.set_alpha(1.0 if f < 0.25 else 0.4)
    ax.set_yticks(range(len(d)), [P._short(t, label_len) for t in d["term"]])
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("NES (faded: FDR ≥ 0.25)")
    _title(ax, title or "GSEA")
    return fig


def gsea_dotplot(table, top=10, title="", label_len=60):
    d = table.dropna(subset=["NES"])
    d = pd.concat([d[d["NES"] > 0].sort_values("fdr").head(top), d[d["NES"] < 0].sort_values("fdr").head(top)])
    d = d.sort_values("NES")
    le = P._le_count(d)
    fig, ax = _subplots((6, 0.26 * len(d) + 1.2))
    _cmap_scatter(ax, fig, d["NES"], range(len(d)), np.clip(le, 1, None) * 4 * ST.get().point_size,
                  -np.log10(d["fdr"].clip(lower=1e-4)), ST.get().sequential, "-log10 FDR")
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_yticks(range(len(d)), [P._short(t, label_len) for t in d["term"]])
    ax.set_xlabel("NES")
    _title(ax, title or "GSEA")
    return fig


def gsea_curve(res, hits, n_genes, term, nes, fdr, ranking=None):
    return gsea_curves({term: {"res": res, "hits": hits}}, n_genes, {term: (nes, fdr)}, ranking)


def gsea_curves(curves, n_genes, stats, ranking=None, title=""):
    rows = 3 if ranking is not None else 2
    hts = [4, 0.35 * len(curves) + 0.4, 1.4][:rows] if rows == 3 else [4, 0.35 * len(curves) + 0.4]
    fig = _figure((4.6, 3.4 if rows == 2 else 4.0))
    axes = fig.subplots(rows, 1, sharex=True, gridspec_kw=dict(height_ratios=hts, hspace=0.05))
    a1, a2 = axes[0], axes[1]
    pal = ST.get().colors if len(curves) > 1 else ["#3a9a6a"]
    for k, (term, cv) in enumerate(curves.items()):
        col = pal[k % len(pal)]
        nes, fdr = stats.get(term, (np.nan, np.nan))
        a1.plot(np.arange(len(cv["res"])), cv["res"], color=col, lw=1.4,
                label=f"{P._short(term, 45)} (NES {nes:.2f}, FDR {fdr:.2g})")
        a2.vlines(cv["hits"], k, k + 0.8, color=col, lw=0.5)
    a1.axhline(0, color="#999", lw=0.8)
    a1.set_ylabel("Enrichment score")
    a2.set_yticks([])
    a2.spines["left"].set_visible(False)
    if len(curves) == 1:
        term = next(iter(curves))
        nes, fdr = stats.get(term, (np.nan, np.nan))
        _title(a1, title or f"{P._short(term, 70)}\nNES {nes:.2f} · FDR {fdr:.3g}")
    else:
        _title(a1, title or "Enrichment plots")
        a1.legend(frameon=False, fontsize=ST.get().export_font_size * 0.7, loc="upper right")
    if ranking is not None:
        a3 = axes[2]
        r = ranking.values
        a3.fill_between(np.arange(len(r)), r, color="#999", lw=0, alpha=0.7)
        a3.set_ylabel("Rank metric")
    axes[-1].set_xlabel(f"Rank in gene list (n = {n_genes})")
    return fig


def gsea_ridge(table, ranking, top=10, title="", label_len=50, core_only=True):
    from scipy.stats import gaussian_kde

    from labseq.analysis.terms import term_genes

    d = table.dropna(subset=["NES"]).sort_values("fdr").head(top).sort_values("NES")
    rk = pd.Series(ranking.values, index=ranking.index.astype(str).str.upper())
    genes = term_genes(d) if core_only else {}
    fig, ax = _subplots((5.5, 0.4 * len(d) + 1.4))
    lo, hi = float(np.nanmin(rk.values)), float(np.nanmax(rk.values))
    grid = np.linspace(lo, hi, 300)
    for i, (_, r) in enumerate(d.iterrows()):
        vals = rk.reindex([g.upper() for g in (genes.get(r["term"]) or set())]).dropna().values
        col = P.up() if r["NES"] > 0 else P.down()
        if len(vals) > 2 and np.std(vals) > 0:
            dens = gaussian_kde(vals)(grid)
            dens = dens / dens.max() * 0.9
            ax.fill_between(grid, i, i + dens, color=col, alpha=0.6, lw=0.6, edgecolor="#333")
        else:
            ax.scatter(vals, [i + 0.1] * len(vals), s=6, color=col)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_yticks(np.arange(len(d)) + 0.3, [P._short(t, label_len) for t in d["term"]])
    ax.set_xlabel("Rank metric of leading-edge genes")
    _title(ax, title or "Leading-edge gene distributions")
    return fig


# --------------------------------------------------------------------------- multi-panel figures

def compose(panels: list[Callable[[], object]], ncols: int = 2, width_mm: float | None = None,
            row_height_mm: float | None = None, letters: bool = True, letter_style: str = "A",
            titles: list[str] | None = None):
    """Arrange several figures as panels A, B, C… of one figure, still fully vector.

    Each item of ``panels`` is a figure function from this module (e.g. a report item's ``static``);
    it draws into its own panel instead of a new figure.
    """
    s = ST.get()
    plt.rcParams.update(s.mpl_rc())
    n = len(panels)
    if n == 0:
        raise ValueError("Pick at least one figure.")
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    w_in = (width_mm or s.width_mm or 183) / 25.4
    h_row = (row_height_mm / 25.4) if row_height_mm else w_in / ncols * 0.85
    fig = plt.figure(figsize=(w_in, h_row * nrows), layout=None)
    subs = np.atleast_1d(fig.subfigures(nrows, ncols, squeeze=False)).ravel()
    for i, sub in enumerate(subs):
        if i >= n:
            continue
        _PANELS.clear()
        _PANELS.append(sub)
        try:
            panels[i]()
        finally:
            _PANELS.clear()
        if letters:
            letter = chr(ord("A") + i)
            letter = letter.lower() if letter_style == "a" else letter
            sub.text(0.005, 0.995, letter, ha="left", va="top", fontsize=s.export_font_size * 1.4, weight="bold")
    return fig
