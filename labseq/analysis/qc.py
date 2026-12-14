"""Sample-level QC: library sizes, normalisation, variance-stabilised values, PCA, correlation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def filter_low_counts(counts: pd.DataFrame, min_count: int = 10, min_samples: int | None = None) -> pd.DataFrame:
    """Keep genes with at least ``min_count`` reads in at least ``min_samples`` samples.

    The default for ``min_samples`` is the size of the smallest group, approximated as
    max(2, n_samples // 4) when groups are unknown.
    """
    if min_samples is None:
        min_samples = max(2, counts.shape[1] // 4)
    min_samples = min(min_samples, counts.shape[1])
    keep = (counts >= min_count).sum(axis=1) >= min_samples
    return counts.loc[keep]


def size_factors(counts: pd.DataFrame) -> pd.Series:
    """DESeq2 median-of-ratios size factors (genes with any zero are excluded)."""
    c = counts.loc[(counts > 0).all(axis=1)].astype(float)
    if c.shape[0] < 10:
        lib = counts.sum(axis=0).astype(float)
        return lib / np.exp(np.log(lib).mean())
    log_geo = np.log(c).mean(axis=1)
    ratios = np.log(c).sub(log_geo, axis=0)
    return np.exp(ratios.median(axis=0))


def normalized_counts(counts: pd.DataFrame) -> pd.DataFrame:
    return counts.div(size_factors(counts), axis=1)


def log_normalized(counts: pd.DataFrame, pseudocount: float = 1.0) -> pd.DataFrame:
    return np.log2(normalized_counts(counts) + pseudocount)


def vst(counts: pd.DataFrame) -> pd.DataFrame:
    """Variance-stabilising transform via PyDESeq2 (design-blind, like DESeq2's ``vst(blind=TRUE)``).

    Falls back to log2(normalised + 1) when the dispersion fit fails (e.g. very few genes).
    """
    try:
        from pydeseq2.dds import DeseqDataSet

        from labseq.analysis.compute import LOCK, inference

        meta = pd.DataFrame({"all": ["a"] * counts.shape[1]}, index=counts.columns)
        with LOCK:
            dds = DeseqDataSet(counts=counts.T, metadata=meta, design="~1", quiet=True, inference=inference())
            dds.vst(use_design=False)
        return pd.DataFrame(np.asarray(dds.layers["vst_counts"]).T, index=counts.index, columns=counts.columns)
    except Exception:  # noqa: BLE001 - fallback is always valid
        return log_normalized(counts)


def library_stats(counts: pd.DataFrame) -> pd.DataFrame:
    sf = size_factors(counts.loc[counts.sum(axis=1) > 0])
    return pd.DataFrame(
        {
            "total_reads": counts.sum(axis=0),
            "genes_detected": (counts > 0).sum(axis=0),
            "size_factor": sf,
        }
    )


@dataclass
class PCAResult:
    scores: pd.DataFrame  # samples x PCs
    variance_ratio: pd.Series  # per PC
    loadings: pd.DataFrame  # genes x PCs


def pca(values: pd.DataFrame, n_top: int = 500, n_components: int = 5) -> PCAResult:
    """PCA on the ``n_top`` most variable genes (DESeq2's plotPCA default is 500)."""
    from sklearn.decomposition import PCA

    var = values.var(axis=1)
    top = var.sort_values(ascending=False).index[: min(n_top, len(var))]
    x = values.loc[top].T
    x = x - x.mean(axis=0)
    k = int(min(n_components, x.shape[0], x.shape[1]))
    model = PCA(n_components=k).fit(x)
    names = [f"PC{i + 1}" for i in range(k)]
    scores = pd.DataFrame(model.transform(x), index=values.columns, columns=names)
    loadings = pd.DataFrame(model.components_.T, index=top, columns=names)
    return PCAResult(scores, pd.Series(model.explained_variance_ratio_, index=names), loadings)


def sample_correlation(values: pd.DataFrame, n_top: int = 1000, method: str = "pearson") -> pd.DataFrame:
    var = values.var(axis=1)
    top = var.sort_values(ascending=False).index[: min(n_top, len(var))]
    return values.loc[top].corr(method=method)
