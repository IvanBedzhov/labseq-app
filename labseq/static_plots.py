"""Publication-style static figures (matplotlib) for SVG / PDF / PNG export.

Same arguments as the interactive versions in :mod:`labseq.plots`.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from labseq import plots as P  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",  # keep text editable in Illustrator/Inkscape
    "pdf.fonttype": 42,
})

MPL_MARKERS = ["o", "s", "D", "^", "X", "P", "*", "h"]


def to_bytes(fig, fmt: str = "svg", dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def library_sizes(stats: pd.DataFrame, groups: pd.Series | None = None):
    fig, ax = plt.subplots(figsize=(max(4, 0.3 * len(stats) + 1.5), 3))
    colors = P.GROUP_COLORS[0]
    if groups is not None:
        cmap = P.group_colors(groups)
        colors = [cmap.get(str(groups.get(s, "")), P.NS) for s in stats.index]
    ax.bar(stats.index, stats["total_reads"] / 1e6, color=colors)
    ax.set_ylabel("Assigned reads (millions)")
    ax.tick_params(axis="x", rotation=90)
    return fig


def pca(scores, variance, samples=None, color_by=None, shape_by=None, x="PC1", y="PC2", label=False):
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    colors = samples[color_by].astype(str).reindex(scores.index) if (samples is not None and color_by) \
        else pd.Series("all", index=scores.index)
    shapes = samples[shape_by].astype(str).reindex(scores.index) if (samples is not None and shape_by) \
        else pd.Series("", index=scores.index)
    cmap = P.group_colors(colors)
    smap = {v: MPL_MARKERS[i % len(MPL_MARKERS)] for i, v in enumerate(dict.fromkeys(shapes))}
    for (c, sh), sub in scores.groupby([colors.values, shapes.values], sort=False):
        ax.scatter(sub[x], sub[y], s=45, c=cmap[c], marker=smap[sh], edgecolor="white", linewidth=0.6,
                   label=c if not shape_by else f"{c} · {sh}")
        if label:
            for s, r in sub.iterrows():
                ax.annotate(s, (r[x], r[y]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(f"{x} ({variance[x] * 100:.1f}%)")
    ax.set_ylabel(f"{y} ({variance[y] * 100:.1f}%)")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    return fig


def correlation_heatmap(corr):
    order = P._cluster_order(corr.values)
    c = corr.iloc[order, order]
    n = len(c)
    fig, ax = plt.subplots(figsize=(0.22 * n + 2.2, 0.22 * n + 1.5))
    im = ax.imshow(c.values, cmap="Blues", vmax=1)
    ax.set_xticks(range(n), c.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(n), c.index, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.6, label="r")
    return fig


def volcano(table, alpha=0.05, lfc=1.0, title="", n_labels=10, highlight=None):
    d = table.dropna(subset=["pvalue"]).copy()
    d["nlp"] = P.neg_log10_p(d["pvalue"])
    d["cls"] = P._de_classes(d, alpha, lfc)
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for cls, color, s in (("Not significant", P.NS, 4), ("Down", P.DOWN, 7), ("Up", P.UP, 7)):
        sub = d[d["cls"] == cls]
        ax.scatter(sub["log2FoldChange"], sub["nlp"], s=s, c=color, alpha=0.7, linewidth=0,
                   label=f"{cls} ({len(sub)})", rasterized=True)
    lab = P.top_labels(d, alpha, lfc, n_labels, highlight)
    for i, (gid, r) in enumerate(lab.iterrows()):
        ax.annotate(r["gene_name"], (r["log2FoldChange"], d.loc[gid, "nlp"]), fontsize=6.5,
                    xytext=([3, 8, -20, 8, -20][i % 5], [3, 9, 9, -9, -9][i % 5]), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#555"))
    for v in (lfc, -lfc):
        ax.axvline(v, color="#999", ls=":", lw=0.8)
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel("-log10 p-value")
    ax.set_title(title or "Volcano plot", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7, markerscale=1.5)
    return fig


def ma_plot(table, alpha=0.05, lfc=1.0, title=""):
    d = table.dropna(subset=["pvalue"]).copy()
    d["cls"] = P._de_classes(d, alpha, lfc)
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for cls, color in (("Not significant", P.NS), ("Down", P.DOWN), ("Up", P.UP)):
        sub = d[d["cls"] == cls]
        ax.scatter(np.log10(sub["baseMean"] + 1), sub["log2FoldChange"], s=4, c=color, alpha=0.7, linewidth=0,
                   label=cls, rasterized=True)
    ax.axhline(0, color="#666", lw=0.8)
    ax.set_xlabel("log10 mean normalised count")
    ax.set_ylabel("log2 fold change")
    ax.set_title(title or "MA plot", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7)
    return fig


def expression_heatmap(values, gene_names, samples=None, group_by=None, title=""):
    z = P.zscore_rows(values)
    z = z.iloc[P._cluster_order(z.values)]
    cols = list(z.columns)
    if samples is not None and group_by:
        g = samples[group_by].astype(str).reindex(cols)
        cols = list(g.sort_values(kind="stable").index)
    z = z[cols]
    n, m = z.shape
    fig = plt.figure(figsize=(0.25 * m + 2.5, min(0.14 * n + 1.5, 16)))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.03 * 40 / max(n, 40) + 0.02, 1], width_ratios=[1, 0.04],
                          hspace=0.02, wspace=0.05)
    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(m), cols, rotation=90, fontsize=6)
    if n <= 80:
        ax.set_yticks(range(n), [gene_names.get(i, i) for i in z.index], fontsize=6)
    else:
        ax.set_yticks([])
    if samples is not None and group_by:
        axg = fig.add_subplot(gs[0, 0], sharex=ax)
        g = samples[group_by].astype(str).reindex(cols)
        cmap = P.group_colors(g)
        from matplotlib.colors import ListedColormap

        lv = list(cmap)
        axg.imshow([[lv.index(v) for v in g]], cmap=ListedColormap([cmap[x] for x in lv]), aspect="auto",
                   vmin=0, vmax=max(len(lv) - 1, 1))
        axg.axis("off")
        axg.set_title(title or "Top genes", loc="left", fontsize=10)
        handles = [plt.Rectangle((0, 0), 1, 1, color=cmap[x]) for x in lv]
        fig.legend(handles, lv, loc="upper left", bbox_to_anchor=(1.0, 0.98), frameon=False, fontsize=7)
    else:
        ax.set_title(title or "Top genes", loc="left", fontsize=10)
    fig.colorbar(im, cax=fig.add_subplot(gs[1, 1]), label="z-score")
    return fig


def gene_expression(normalized, gene_id, gene_name, samples, group_by):
    v = normalized.loc[gene_id]
    g = samples[group_by].astype(str).reindex(v.index)
    cmap = P.group_colors(g)
    fig, ax = plt.subplots(figsize=(0.8 * len(cmap) + 1.2, 3))
    rng = np.random.default_rng(0)
    for i, lvl in enumerate(cmap):
        vals = v[g == lvl].values
        ax.boxplot([vals], positions=[i], widths=0.5, showfliers=False,
                   medianprops=dict(color="#222"), boxprops=dict(color="#666"))
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=16, color=cmap[lvl], zorder=3)
    ax.set_xticks(range(len(cmap)), list(cmap), rotation=45, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Normalised count")
    ax.set_title(gene_name, loc="left", fontsize=10, style="italic")
    return fig


def ora_dotplot(table, top=15, title=""):
    d = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(d) + 1.2))
    sc = ax.scatter(d["gene_ratio"], range(len(d)), s=np.clip(d["n_overlap"], 3, None) * 6,
                    c=-np.log10(d["padj"].clip(lower=1e-300)), cmap="viridis", edgecolor="#333", linewidth=0.4)
    ax.set_yticks(range(len(d)), [P._short(t) for t in d["term"]], fontsize=7)
    ax.set_xlabel("Gene ratio")
    ax.set_title(title or "Enriched terms", loc="left", fontsize=10)
    fig.colorbar(sc, ax=ax, label="-log10 padj", shrink=0.7)
    return fig


def gsea_bar(table, top=10, title=""):
    d = table.dropna(subset=["NES"])
    up = d[d["NES"] > 0].sort_values("fdr").head(top)
    dn = d[d["NES"] < 0].sort_values("fdr").head(top)
    d = pd.concat([up, dn]).sort_values("NES")
    fig, ax = plt.subplots(figsize=(6, 0.26 * len(d) + 1.2))
    ax.barh(range(len(d)), d["NES"], color=[P.UP if v > 0 else P.DOWN for v in d["NES"]],
            alpha=None)
    for bar, f in zip(ax.patches, d["fdr"], strict=False):
        bar.set_alpha(1.0 if f < 0.25 else 0.4)
    ax.set_yticks(range(len(d)), [P._short(t) for t in d["term"]], fontsize=7)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("NES (faded: FDR ≥ 0.25)")
    ax.set_title(title or "GSEA", loc="left", fontsize=10)
    return fig


def gsea_curve(res, hits, n_genes, term, nes, fdr):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.5, 3.2), sharex=True, gridspec_kw=dict(height_ratios=[4, 1], hspace=0.05))
    a1.plot(np.arange(len(res)), res, color="#3a9a6a", lw=1.5)
    a1.axhline(0, color="#999", lw=0.8)
    a1.set_ylabel("Enrichment score")
    a1.set_title(f"{P._short(term, 70)}\nNES {nes:.2f} · FDR {fdr:.3g}", loc="left", fontsize=9)
    a2.vlines(hits, 0, 1, color="#222", lw=0.5)
    a2.set_yticks([])
    a2.set_xlabel(f"Rank in gene list (n = {n_genes})")
    return fig
