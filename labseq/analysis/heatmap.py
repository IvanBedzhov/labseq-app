"""Expression matrices for heatmaps: value scale, hierarchical clustering, cluster cuts."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SCALES = {
    "zscore": "Row z-score of log2(normalised + 1)",
    "log2": "log2(normalised count + 1)",
    "normalized": "Normalised count",
    "centered": "log2 centred on the gene mean",
}
LINKAGES = ["average", "complete", "ward", "single", "weighted", "centroid", "median"]
METRICS = {"euclidean": "Euclidean", "correlation": "Pearson correlation (1 - r)",
           "spearman": "Spearman correlation (1 - rho)", "cityblock": "Manhattan", "cosine": "Cosine"}


def zscore_rows(values: pd.DataFrame) -> pd.DataFrame:
    sd = values.std(axis=1).replace(0, np.nan)
    return values.sub(values.mean(axis=1), axis=0).div(sd, axis=0).fillna(0)


def scale_matrix(normalized: pd.DataFrame, scale: str = "zscore") -> pd.DataFrame:
    """Turn normalised counts into the values drawn on the heatmap."""
    if scale == "normalized":
        return normalized.astype(float)
    lg = np.log2(normalized.astype(float) + 1)
    if scale == "log2":
        return lg
    if scale == "centered":
        return lg.sub(lg.mean(axis=1), axis=0)
    if scale == "zscore":
        return zscore_rows(lg)
    raise ValueError(f"Unknown scale '{scale}'")


def _linkage(x: np.ndarray, method: str, metric: str):
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import pdist

    x = np.asarray(x, dtype=float)
    if metric == "spearman":
        x = np.apply_along_axis(lambda r: pd.Series(r).rank().values, 1, x)
        metric = "correlation"
    if method in ("ward", "centroid", "median") and metric != "euclidean":
        # These methods are only defined for Euclidean distances.
        metric = "euclidean"
    d = pdist(x, metric=metric)
    d = np.nan_to_num(d, nan=float(np.nanmax(d)) if np.isfinite(d).any() else 1.0)
    return linkage(d, method=method)


@dataclass
class Clustering:
    order: list[int]  # row order (indices into the input)
    clusters: pd.Series | None  # row name -> cluster number (1..k), None without a cut
    linkage: np.ndarray | None


def cluster(values: pd.DataFrame, method: str = "average", metric: str = "euclidean",
            k: int = 0) -> Clustering:
    """Hierarchical clustering of rows. ``k`` > 1 cuts the tree into k clusters.

    Clusters are numbered from top to bottom in the drawn order, so cluster 1 is the first block.
    """
    n = values.shape[0]
    if n < 3:
        return Clustering(list(range(n)), pd.Series(1, index=values.index) if k > 1 else None, None)
    from scipy.cluster.hierarchy import fcluster, leaves_list

    z = _linkage(values.values, method, metric)
    order = list(leaves_list(z))
    clusters = None
    if k and k > 1:
        raw = pd.Series(fcluster(z, t=min(k, n), criterion="maxclust"), index=values.index)
        # renumber by first appearance in the drawn order
        ordered = raw.iloc[order]
        remap = {c: i + 1 for i, c in enumerate(dict.fromkeys(ordered))}
        clusters = raw.map(remap)
    return Clustering(order, clusters, z)


def unique_labels(names, width: int | None = None) -> list[str]:
    """Axis labels that stay apart: two rows with the same label would be drawn as one. Names longer than ``width``
    are cut at the end, or in the middle when that would make two of them equal; true repeats (two genes with one
    symbol) are numbered."""
    full = [str(x) for x in names]
    out = [x if width is None or len(x) <= width else x[: width - 1] + "…" for x in full]
    raw_of: dict[str, set[str]] = {}
    for x, lab in zip(full, out, strict=True):
        raw_of.setdefault(lab, set()).add(x)
    if width:
        half = (width - 1) // 2
        out = [f"{x[:width - 1 - half]}…{x[-half:]}" if len(raw_of[lab]) > 1 and len(x) > width else lab
               for x, lab in zip(full, out, strict=True)]
    used: set[str] = set()
    for i, lab in enumerate(out):
        k, new = 2, lab
        while new in used:
            new, k = f"{lab} ({k})", k + 1
        used.add(new)
        out[i] = new
    return out


@dataclass
class HeatmapData:
    values: pd.DataFrame  # genes (drawn order) x samples (drawn order)
    row_labels: list[str]
    clusters: pd.Series | None
    row_linkage: np.ndarray | None
    col_linkage: np.ndarray | None
    scale: str
    names: list[str] = field(default_factory=list)  # gene names as they are (labels number repeated ones)


def prepare(normalized: pd.DataFrame, gene_ids: list[str], gene_names: pd.Series, *,
            samples: pd.DataFrame | None = None, scale: str = "zscore",
            cluster_rows: bool = True, cluster_cols: bool = False, method: str = "average",
            metric: str = "euclidean", k: int = 0, order_by: list[str] | None = None) -> HeatmapData:
    """Everything a heatmap needs, computed once and drawn by both the interactive and static versions.

    ``order_by`` sorts samples by these sample-sheet columns when columns are not clustered.
    """
    ids = [g for g in dict.fromkeys(gene_ids) if g in normalized.index]
    if not ids:
        raise ValueError("None of these genes are in the normalised count table.")
    v = scale_matrix(normalized.loc[ids], scale)
    v = v[(v.notna().all(axis=1))]
    clusters = None
    row_z = None
    if cluster_rows and len(v) >= 2:
        c = cluster(v, method, metric, k)
        v = v.iloc[c.order]
        clusters = c.clusters.reindex(v.index) if c.clusters is not None else None
        row_z = c.linkage
    col_z = None
    cols = list(v.columns)
    if cluster_cols and len(cols) >= 3:
        c = cluster(v.T, method, metric, 0)
        cols = [cols[i] for i in c.order]
        col_z = c.linkage
    elif samples is not None and order_by:
        keys = [k_ for k_ in order_by if k_ in samples.columns]
        if keys:
            s = samples.reindex(cols)[keys].astype(str)
            cols = list(s.sort_values(keys, kind="stable").index)
    v = v[cols]
    names = [str(gene_names.get(i, i)) for i in v.index]
    return HeatmapData(v, unique_labels(names), clusters, row_z, col_z, scale, names)


def cluster_table(hm: HeatmapData) -> pd.DataFrame:
    """Gene -> cluster table for export (empty when no cut was made)."""
    if hm.clusters is None:
        return pd.DataFrame(columns=["gene_id", "gene_name", "cluster"])
    return pd.DataFrame({"gene_id": hm.values.index, "gene_name": hm.names or hm.row_labels,
                         "cluster": hm.clusters.values})
