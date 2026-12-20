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


def pca(values: pd.DataFrame, n_top: int = 500, n_components: int = 10) -> PCAResult:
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


# --------------------------------------------------------------------------- more QC

RRNA = {"RN18S", "RN28S1", "RN45S", "RN5S", "RN4.5S", "RN5-8S", "RNA18S", "RNA28S", "RNA45S", "RNA5S",
        "RNA5-8S", "RNA18SN5", "RNA28SN5", "RNA45SN5", "RNA5-8SN5", "MT-RNR1", "MT-RNR2", "RN7SK", "RN7SL1"}


def gene_class(gene_names: pd.Series) -> pd.DataFrame:
    """Flags per gene: mitochondrial, rRNA, ribosomal protein (by symbol, human or mouse)."""
    up = gene_names.astype(str).str.upper()
    return pd.DataFrame({
        "mito": up.str.startswith("MT-"),
        "rrna": up.isin(RRNA) | up.str.match(r"^RNA?\d+S\d*$") | up.str.startswith(("RN45S", "RNA45S")),
        "ribo": up.str.match(r"^RP[SL]\d+[A-Z]?\d*$"),
    }, index=gene_names.index)


def qc_metrics(counts: pd.DataFrame, gene_names: pd.Series | None = None) -> pd.DataFrame:
    """Per sample: reads, detected genes, % mitochondrial, % rRNA and % ribosomal-protein reads."""
    out = library_stats(counts)
    total = counts.sum(axis=0).replace(0, np.nan)
    if gene_names is not None:
        cls = gene_class(gene_names.reindex(counts.index).fillna(pd.Series(counts.index, index=counts.index)))
        for c, label in (("mito", "pct_mito"), ("rrna", "pct_rrna"), ("ribo", "pct_ribo_protein")):
            out[label] = counts.loc[cls[c]].sum(axis=0) / total * 100
    return out


QC_METRICS = {"total_reads": "Assigned reads (millions)", "genes_detected": "Genes detected",
              "pct_mito": "% mitochondrial reads", "pct_rrna": "% rRNA reads",
              "pct_ribo_protein": "% ribosomal-protein reads", "size_factor": "Size factor"}

SEX_GENES = {"female": ["XIST", "TSIX"], "male": ["DDX3Y", "KDM5D", "UTY", "EIF2S3Y", "RPS4Y1", "EIF1AY", "ZFY",
                                                 "USP9Y"]}


def sex_check(normalized: pd.DataFrame, gene_names: pd.Series, samples: pd.DataFrame | None = None
              ) -> pd.DataFrame:
    """Predicted sex per sample from Xist and Y-chromosome genes; compared with a sex column if present."""
    up = gene_names.reindex(normalized.index).astype(str).str.upper()
    lg = np.log2(normalized + 1)
    fem = [g for g in normalized.index if up.get(g) in SEX_GENES["female"]]
    mal = [g for g in normalized.index if up.get(g) in SEX_GENES["male"]]
    out = pd.DataFrame(index=normalized.columns)
    out["xist"] = lg.loc[fem].mean(axis=0) if fem else np.nan
    out["y_genes"] = lg.loc[mal].mean(axis=0) if mal else np.nan
    if not fem and not mal:
        out["predicted"] = "unknown"
    else:
        x = out["xist"].fillna(0)
        y = out["y_genes"].fillna(0)
        out["predicted"] = np.where((x - y) > 1, "female", np.where((y - x) > 1, "male", "unclear"))
    out["genes_used"] = ", ".join(str(gene_names.get(g, g)) for g in fem + mal)
    if samples is not None:
        col = next((c for c in samples.columns if c.lower() in ("sex", "gender")), None)
        if col:
            given = samples[col].astype(str).str.lower().reindex(out.index)
            given = given.replace({"f": "female", "m": "male", "w": "female"})
            out["sample_sheet"] = given
            out["mismatch"] = (given.isin(["female", "male"]) & out["predicted"].isin(["female", "male"])
                               & (given != out["predicted"]))
    return out


def pca_outliers(scores: pd.DataFrame, n_pcs: int = 3, z: float = 3.0) -> pd.DataFrame:
    """Distance of each sample from the centre of the PCA (first ``n_pcs`` PCs), as a robust z-score."""
    x = scores.iloc[:, :min(n_pcs, scores.shape[1])]
    d = np.sqrt(((x - x.median(axis=0)) ** 2).sum(axis=1))
    mad = float(np.median(np.abs(d - np.median(d)))) * 1.4826 or float(d.std()) or 1.0
    rz = (d - np.median(d)) / mad
    return pd.DataFrame({"pca_distance": d, "robust_z": rz, "outlier": rz > z}, index=scores.index)


def remove_batch_effect(values: pd.DataFrame, samples: pd.DataFrame, batch: str,
                        keep: list[str] | None = None) -> pd.DataFrame:
    """limma's removeBatchEffect: fit genes ~ keep + batch and subtract the batch part.

    For plots only (PCA, heatmaps); the statistics should model batch as a covariate instead.
    """
    s = samples.reindex(values.columns)
    b = s[batch].astype(str)
    levels = sorted(b.unique())
    if len(levels) < 2:
        return values
    # sum-to-zero coding for batch so the overall level is kept
    xb = np.zeros((len(b), len(levels) - 1))
    for j, lvl in enumerate(levels[:-1]):
        xb[:, j] = (b == lvl).astype(float) - (b == levels[-1]).astype(float)
    cols = [np.ones(len(b))]
    for k in keep or []:
        if k == batch or k not in s.columns:
            continue
        v = s[k].astype(str)
        for lvl in sorted(v.unique())[1:]:
            cols.append((v == lvl).astype(float).values)
    x = np.column_stack([*cols, xb])
    beta, *_ = np.linalg.lstsq(x, values.values.T, rcond=None)
    bb = beta[-xb.shape[1]:]
    return values - (xb @ bb).T


def mean_sd(values: pd.DataFrame, bins: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standard deviation vs rank of the mean (like vsn's meanSdPlot): points and a running median."""
    m = values.mean(axis=1)
    sd = values.std(axis=1)
    d = pd.DataFrame({"mean": m, "sd": sd, "rank": m.rank()})
    d = d.dropna()
    d["bin"] = pd.qcut(d["rank"], min(bins, max(len(d) // 5, 1)), labels=False, duplicates="drop")
    trend = d.groupby("bin").agg(rank=("rank", "median"), sd=("sd", "median"))
    return d, trend


def top_loadings(res: PCAResult, pc: str, n: int = 15, gene_names: pd.Series | None = None) -> pd.DataFrame:
    """Genes that push samples most along a PC, both ends."""
    load = res.loadings[pc]
    top = pd.concat([load.sort_values().head(n), load.sort_values().tail(n)])
    out = pd.DataFrame({"loading": top})
    out["gene_name"] = [str(gene_names.get(g, g)) if gene_names is not None else g for g in out.index]
    out["side"] = np.where(out["loading"] > 0, "positive", "negative")
    return out.sort_values("loading")
