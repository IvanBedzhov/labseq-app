"""Preparing single-cell data that has not been analysed yet, and the calculations of the general single-cell pages.

Quality control, doublets, clusters and UMAP (saved as *views*), the cluster stability check, help with naming cell types,
pseudotime and cell-cell signalling. Scanpy is used where it is needed (an add-on, :mod:`labseq.addons`); everything else
is numpy and scipy.

Nothing of the file is ever changed or replaced: a view adds new maps (``X_umap_<view>``, ``X_pca_<view>``) and new
columns (``<view> clusters r1.0``) next to the file's own, with the cells outside the view left empty.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from labseq.analysis.singlecell import bh, moderated_t
from labseq.core.singlecell import SCALE, SCData

MITO = ("mt-", "MT-", "Mt-")
# mitochondrial genes in annotations that drop the prefix (RefSeq, some Cell Ranger references)
MITO_BARE = {"ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6", "COX1", "COX2", "COX3", "ATP6", "ATP8", "CYTB", "COI", "COII", "COIII", "MTCO1",
             "MTCO2", "MTCO3", "MTND1", "MTND2", "MTND3", "MTND4", "MTND4L", "MTND5", "MTND6", "MTATP6", "MTATP8", "MTCYB"}
RIBO = ("Rps", "Rpl", "RPS", "RPL")


def _tell(progress, frac: float, text: str) -> None:
    if progress is not None:
        progress(frac, text)


# ------------------------------------------------------------------------- matrices


def matrix(sd: SCData, key: str | None = None, genes: np.ndarray | None = None) -> sp.csc_matrix:
    """Cells x genes of one matrix of the file (the raw counts if there are any), straight from the gene-wise copy."""
    k = key or sd.counts_key or sd.values
    data, indices, indptr = sd._arrays(k)
    n = len(sd.slots[k].genes)
    if genes is None:
        return sp.csc_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices), np.asarray(indptr)), shape=(sd.n_cells, n))
    parts, ptr = [], [0]
    vals = []
    for g in genes:
        x, cells, _ = sd.block(k, int(g), int(g) + 1)
        vals.append(x.astype(np.float32))
        parts.append(cells)
        ptr.append(ptr[-1] + len(cells))
    return sp.csc_matrix((np.concatenate(vals) if vals else np.zeros(0, np.float32), np.concatenate(parts) if parts else
                          np.zeros(0, np.int64), np.array(ptr)), shape=(sd.n_cells, len(genes)))


def shown_matrix(sd: SCData, genes: np.ndarray) -> sp.csc_matrix:
    """Cells x the given genes (positions in ``sd.gene_names``), as the plots show them (log, normalised)."""
    parts, cols, ptr = [], [], [0]
    for g in genes:
        x, cells, _ = sd.block(sd.values, int(g), int(g) + 1)
        parts.append(sd.shown(x, cells).astype(np.float32))
        cols.append(cells)
        ptr.append(ptr[-1] + len(cells))
    return sp.csc_matrix((np.concatenate(parts) if parts else np.zeros(0, np.float32), np.concatenate(cols) if cols else
                          np.zeros(0, np.int64), np.array(ptr)), shape=(sd.n_cells, len(genes)))


def has_counts(sd: SCData) -> bool:
    return sd.counts_key is not None or sd.slots[sd.values].kind == "counts"


# ------------------------------------------------------------------------- quality control


def qc_table(sd: SCData, progress=None) -> pd.DataFrame:
    """Per cell: reads (UMIs), genes detected, % of reads from mitochondrial genes and from ribosomal protein genes."""
    k = sd.__dict__.get("counts_before_ambient") or sd.counts_key or sd.values  # quality is judged on the counts as read
    names = sd.slots[k].genes.astype(str).to_numpy()
    mito = np.array([n.startswith(MITO) for n in names])
    if not mito.any():
        mito = np.array([n.upper() in MITO_BARE for n in names])
    ribo = np.array([n.startswith(RIBO) for n in names])
    n = sd.n_cells
    total, genes, mt, rb = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    blocks = list(sd.blocks(k))
    for i, (a, b) in enumerate(blocks):
        x, cells, per = sd.block(k, a, b)
        total += np.bincount(cells, weights=x, minlength=n)
        genes += np.bincount(cells[x > 0], minlength=n)
        gi = np.repeat(np.arange(a, b), per)
        for flag, out in ((mito, mt), (ribo, rb)):
            sel = flag[gi]
            if sel.any():
                out += np.bincount(cells[sel], weights=x[sel], minlength=n)
        _tell(progress, (i + 1) / len(blocks), "counting reads and genes per cell")
    t = np.maximum(total, 1e-9)
    out = pd.DataFrame({"counts": total, "genes": genes, "pct_mito": 100 * mt / t, "pct_ribo": 100 * rb / t}, index=sd.obs.index)
    out.attrs["mito_genes"] = int(mito.sum())
    out.attrs["counts"] = has_counts(sd)
    out.attrs["mito_names"] = list(names[mito][:20])
    return out


def _mad(v: np.ndarray) -> tuple[float, float]:
    med = float(np.median(v))
    return med, float(1.4826 * np.median(np.abs(v - med)))


def suggest_limits(qc: pd.DataFrame, batch: pd.Series | None = None, n_mads: float = 5.0, mito_mads: float = 3.0,
                   mito_max: float = 8.0) -> pd.DataFrame:
    """Limits per sample from the data itself (Heumos et al. 2023, Nat Rev Genet, "single-cell best practices"):
    a cell is an outlier when its reads or genes (log scale) lie more than 5 MADs from the sample's median, or its % mito
    more than 3 MADs above the median and above 8 %."""
    groups = batch if batch is not None else pd.Series("All cells", index=qc.index)
    rows = {}
    for s in pd.unique(groups):
        if s == "":
            continue
        q = qc[groups.to_numpy() == s]
        if len(q) < 20:
            continue
        lc, mc = _mad(np.log1p(q["counts"].to_numpy()))
        lg, mg = _mad(np.log1p(q["genes"].to_numpy()))
        mm, sm = _mad(q["pct_mito"].to_numpy())
        rows[s] = {"min_counts": float(max(np.expm1(lc - n_mads * mc), 0.0)), "max_counts": float(np.expm1(lc + n_mads * mc)),
                   "min_genes": float(max(np.expm1(lg - n_mads * mg), 0.0)), "max_genes": float(np.expm1(lg + n_mads * mg)),
                   "max_mito": float(max(mm + mito_mads * sm, mito_max)), "cells": len(q)}
    return pd.DataFrame(rows).T


def keep_cells(qc: pd.DataFrame, limits: pd.DataFrame, batch: pd.Series | None = None) -> pd.DataFrame:
    """Which cells pass, and why the others do not (one column per reason)."""
    groups = (batch if batch is not None else pd.Series("All cells", index=qc.index)).to_numpy()
    why = pd.DataFrame(False, index=qc.index, columns=["few reads", "many reads", "few genes", "many genes", "high mito"])
    for s, lim in limits.iterrows():
        m = groups == s
        q = qc[m]
        why.loc[m, "few reads"] = (q["counts"] < lim["min_counts"]).to_numpy()
        why.loc[m, "many reads"] = (q["counts"] > lim["max_counts"]).to_numpy()
        why.loc[m, "few genes"] = (q["genes"] < lim["min_genes"]).to_numpy()
        why.loc[m, "many genes"] = (q["genes"] > lim["max_genes"]).to_numpy()
        why.loc[m, "high mito"] = (q["pct_mito"] > lim["max_mito"]).to_numpy()
    why["keep"] = ~why.any(axis=1) & pd.Series(groups, index=qc.index).isin(limits.index).to_numpy()
    return why


# ------------------------------------------------------------------------- ambient RNA

AMBIENT_LAYER = "layers/ambient_corrected"
AMBIENT_CITE = "Young & Behjati 2020, GigaScience 9:giaa151"


@dataclass
class Soup:
    """Counts per gene in the empty droplets of each sample (what floats in the liquid)."""

    profile: pd.DataFrame  # genes (IDs, in the file's order) x samples: share of the soup's counts
    empty: dict[str, int]  # sample -> number of empty droplets used


def soup(sd: SCData) -> Soup | None:
    """The soup of a file that was read from 10x counts with its empty droplets, else None."""
    from labseq.core.sc_readers import soup_path

    p = soup_path(sd.path)
    if not p.exists():
        return None
    z = np.load(p)
    genes = sd.slots[sd.__dict__.get("counts_before_ambient") or sd.counts_key or sd.values].genes.index.astype(str)
    c = pd.DataFrame(z["counts"].T, index=pd.Index(z["genes"].astype(str)), columns=[str(x) for x in z["samples"]])
    c = c[~c.index.duplicated()].reindex(genes).fillna(0)
    return Soup(c / c.sum().replace(0, np.nan), {str(k): int(v) for k, v in zip(z["samples"], z["empty"], strict=True)})


def _batch_of(sd: SCData) -> np.ndarray:
    smp = sd.column("sample")
    return np.full(sd.n_cells, "All cells", dtype=object) if smp is None else np.where(smp.to_numpy() == "", "(no sample)", smp.to_numpy())


def quick_clusters(X: sp.csr_matrix, seed: int = 0) -> np.ndarray:
    """Rough clusters (normalise, 2,000 variable genes, 30 PCs, Leiden 1.0) only to tell where a gene is off; not saved."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(X.astype(np.float32))
    sc.pp.normalize_total(a, target_sum=SCALE)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=min(2000, a.n_vars - 1), flavor="seurat")
    sc.pp.pca(a, n_comps=int(min(30, a.n_obs - 1)), mask_var="highly_variable", random_state=seed)
    sc.pp.neighbors(a, n_neighbors=15, random_state=seed)
    sc.tl.leiden(a, resolution=1.0, flavor="igraph", n_iterations=2, random_state=seed)
    return a.obs["leiden"].astype(int).to_numpy()


@dataclass
class Ambient:
    rho: pd.Series  # sample -> estimated share of each cell's counts that is ambient
    used: pd.Series  # sample -> number of (gene, cluster) pairs the estimate rests on
    top: pd.DataFrame  # most abundant soup genes: symbol, share of the soup (%), per sample
    pairs: pd.DataFrame  # every estimate: sample, gene, cluster, ratio
    note: str = ""


def _mode(v: np.ndarray) -> float:
    """Most common value of positive estimates, on a log scale (the peak of a smoothed histogram)."""
    lv = np.log10(v)
    if len(lv) < 3 or np.ptp(lv) == 0:
        return float(np.median(v))
    kde = stats.gaussian_kde(lv)
    grid = np.linspace(lv.min(), lv.max(), 400)
    return float(10 ** grid[np.argmax(kde(grid))])


def _soup_for(sp_: Soup, sample: str) -> np.ndarray:
    """The soup of a sample; a file read as one sample has one soup whatever its cells are called."""
    if sample in sp_.profile:
        return sp_.profile[sample].fillna(0).to_numpy()
    return sp_.profile.mean(axis=1).fillna(0).to_numpy()


def estimate_ambient(sd: SCData, mask: np.ndarray, sp_: Soup, progress=None, n_genes: int = 100) -> Ambient:
    """Share of each sample's counts that comes from the soup, the idea of SoupX (Young & Behjati 2020) in our own code.

    Genes that are abundant in the soup and clearly on in some cell clusters but off in others are used: where such a gene
    is off, every count of it must come from the soup, so (counts seen) / (counts expected if all of the cell were soup)
    estimates the contamination. The most common value over all these (gene, cluster) pairs is taken per sample."""
    k = sd.__dict__.get("counts_before_ambient") or sd.counts_key
    if not k:
        raise ValueError("Ambient RNA is estimated from raw counts, and this file has none.")
    ix = np.flatnonzero(mask)
    _tell(progress, 0.05, "reading the counts")
    X = matrix(sd, k)[ix].tocsr()
    _tell(progress, 0.2, "rough clusters, to see where each gene is off")
    cl = quick_clusters(X)
    _tell(progress, 0.7, "estimating the contamination in each sample")
    return ambient_from(X, cl, _batch_of(sd)[ix], sp_, sd.slots[k].genes.astype(str), n_genes)


def ambient_from(X: sp.csr_matrix, cl: np.ndarray, batch: np.ndarray, sp_: Soup, symbols: pd.Series, n_genes: int = 100) -> Ambient:
    """:func:`estimate_ambient` for counts (cells x genes, in the soup's gene order) whose clusters are known."""
    ix = np.arange(X.shape[0])
    n_cl = cl.max() + 1
    N = np.asarray(X.sum(1)).ravel()
    # candidates: genes abundant in the soup (pooled over samples)
    pooled = sp_.profile.mean(axis=1).fillna(0)
    pv = pooled.to_numpy()
    cand = np.flatnonzero(pv >= np.quantile(pv[pv > 0], 0.9))  # the top tenth of the soup, as SoupX
    cand = cand[np.argsort(-pv[cand])]
    G = sp.csr_matrix((np.ones(len(ix)), (cl, np.arange(len(ix)))), shape=(n_cl, len(ix)))
    size = np.asarray(G.sum(1)).ravel()
    big = size >= 20
    if big.sum() < 2:
        raise ValueError("The cells fall into fewer than two clusters of 20 or more cells, so no gene can be seen to be off somewhere.")
    Xn = sp.diags(1.0 / np.maximum(N, 1)) @ X[:, cand]
    mean = (G @ Xn).toarray()[big] / size[big][:, None]  # clusters x candidates: normalised mean
    # genes at least 10 times higher in some cluster than in the typical (median) cluster: where they are low, they may be pure soup
    marker = mean.max(0) >= 10 * np.median(mean, axis=0) + 1e-12
    cand = cand[marker][:n_genes]
    off = np.zeros((n_cl, len(cand)), dtype=bool)
    off[big] = mean[:, marker][:, :n_genes] < 0.1 * mean[:, marker][:, :n_genes].max(0)[None, :]
    rows = []
    Xc = X[:, cand].tocsr()
    names = symbols.iloc[cand].to_numpy()
    for s in pd.unique(batch):
        p = _soup_for(sp_, s)[cand]
        m = batch == s
        # a cell expresses the gene when it has more of it than even a droplet of pure soup would (SoupX's test, p < 0.05)
        C_ = Xc[np.flatnonzero(m)].tocoo()
        exp_all = N[np.flatnonzero(m)][C_.row] * p[C_.col]
        expressing = stats.poisson.sf(C_.data - 1, np.maximum(exp_all, 1e-12)) < 0.05
        hit = sp.csr_matrix((expressing.astype(float), (C_.row, C_.col)), shape=(int(m.sum()), len(cand)))
        clm = cl[m]
        for c in range(n_cl):
            cells = clm == c
            if cells.sum() < 20:
                continue
            obs = np.asarray(Xc[np.flatnonzero(m)[cells]].sum(0)).ravel()
            exp = p * N[np.flatnonzero(m)[cells]].sum()
            share_expr = np.asarray(hit[np.flatnonzero(cells)].sum(0)).ravel() / cells.sum()
            for j in np.flatnonzero(off[c] & (exp >= 5) & (share_expr <= 0.01)):
                rows.append((s, names[j], int(c), float(obs[j] / exp[j])))
    pairs = pd.DataFrame(rows, columns=["sample", "gene", "cluster", "ratio"])
    rho, used = {}, {}
    for s, d in pairs.groupby("sample"):
        v = d["ratio"].to_numpy()
        v = v[(v > 0) & (v < 1)]
        used[s] = len(v)
        rho[s] = min(_mode(v), 0.5) if len(v) >= 10 else np.nan
    t = (100 * sp_.profile).assign(gene=symbols.to_numpy())
    t = t.loc[pooled.sort_values(ascending=False).index[:30]].set_index("gene")
    note = ""
    if any(np.isnan(list(rho.values()))):
        note = ("For some samples too few genes were off in a cluster to estimate the contamination (fewer than 10 measurements). "
                "Set it by hand; 5 to 10 % is common for droplet data.")
    return Ambient(pd.Series(rho, dtype=float), pd.Series(used, dtype=int), t, pairs, note)


def subtract_ambient(X: sp.csr_matrix, rho: np.ndarray, profile: np.ndarray, seed: int = 0, rounds: int = 10) -> sp.csr_matrix:
    """Remove rho x (the cell's counts) from each cell, gene by gene in the proportions of the soup, never below zero
    (the 'subtraction' of SoupX); what a gene cannot give is taken from the cell's other genes. Whole numbers again by
    random rounding, so that count tests still work and the expected total is kept."""
    X = X.tocsr().astype(np.float64)
    X.sort_indices()
    N = np.asarray(X.sum(1)).ravel()
    target = rho * N
    row = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    p = profile[X.indices]
    left = X.data.copy()
    need = target.copy()
    for _ in range(rounds):
        live = left > 0
        w = np.where(live, p, 0.0)
        wsum = np.bincount(row, weights=w, minlength=X.shape[0])
        share = np.where(wsum[row] > 0, w / np.where(wsum[row] > 0, wsum[row], 1), 0.0)
        take = np.minimum(left, need[row] * share)
        left -= take
        need = np.maximum(need - np.bincount(row, weights=take, minlength=X.shape[0]), 0)
        if need.max() < 0.5:
            break
    rng = np.random.default_rng(seed)
    fl = np.floor(left)
    out = fl + (rng.random(len(left)) < (left - fl))
    Y = sp.csr_matrix((out.astype(np.float32), X.indices, X.indptr), shape=X.shape)
    Y.eliminate_zeros()
    return Y


def correct_ambient(sd: SCData, rho: dict[str, float], sp_: Soup, progress=None) -> str:
    """Write the corrected counts as a new matrix in the app's own copy of the file and use them from now on.
    The counts as read stay in the file and can be chosen again."""
    import h5py
    from anndata.io import write_elem

    from labseq.core import singlecell as C
    from labseq.core.sc_readers import cache_root

    path = Path(sd.path)
    if cache_root().resolve() not in path.resolve().parents:
        raise ValueError("Only files the app converted itself (10x, BD) can get corrected counts: your own .h5ad is never written to.")
    k = sd.__dict__.get("counts_before_ambient") or sd.counts_key
    if not k:
        raise ValueError("This file has no raw counts to correct.")
    _tell(progress, 0.05, "reading the counts")
    X = matrix(sd, k).tocsr()
    batch = _batch_of(sd)
    r = np.array([rho.get(b, 0.0) for b in batch], dtype=float)
    Y = sp.csr_matrix(X.shape, dtype=np.float32)
    parts = []
    for s in pd.unique(batch):
        m = np.flatnonzero(batch == s)
        _tell(progress, 0.1 + 0.6 * len(parts) / max(len(set(batch)), 1), f"removing the soup from {s}")
        prof = _soup_for(sp_, s)
        parts.append((m, subtract_ambient(X[m], r[m], prof)))
    order = np.concatenate([m for m, _ in parts])
    Y = sp.vstack([y for _, y in parts]).tocsr()[np.argsort(order)]
    _tell(progress, 0.75, "saving the corrected counts in the app's copy of the file")
    with h5py.File(path, "a") as f:
        lay = f.require_group("layers")
        if "ambient_corrected" in lay:
            del lay["ambient_corrected"]
        write_elem(lay, "ambient_corrected", Y)
    genes = sd.slots[k].genes
    sd.slots[AMBIENT_LAYER] = C.Slot(AMBIENT_LAYER, Y.shape, "counts", genes, float(Y.max()) if Y.nnz else 0.0)
    C._build(path, sd.slots, [AMBIENT_LAYER], None)
    sd.__dict__["counts_before_ambient"] = k
    sd.__dict__["ambient_rho"] = dict(rho)
    use_ambient(sd, True)
    _tell(progress, 1.0, "done")
    return AMBIENT_LAYER


def use_ambient(sd: SCData, on: bool) -> None:
    """Plots, views and tests use the corrected counts (on) or the counts as read (off)."""
    from labseq.core import singlecell as C

    if AMBIENT_LAYER not in sd.slots:
        return
    before = sd.__dict__.get("counts_before_ambient")
    if not before and sd.counts_key and sd.counts_key != AMBIENT_LAYER:  # corrected in an earlier session: the file keeps the layer
        before = sd.__dict__["counts_before_ambient"] = sd.counts_key
    if not before:
        return
    if not C.ready(sd.slots[AMBIENT_LAYER]):
        C._build(Path(sd.path), sd.slots, [AMBIENT_LAYER])
    new, old = (AMBIENT_LAYER, before) if on else (before, AMBIENT_LAYER)
    if sd.counts_key == new:
        return
    if sd.values == old:
        sd.values = new
    sd.counts_key = new
    lib = np.zeros(sd.n_cells)
    for a, b in sd.blocks(new):
        x, cells, _ = sd.block(new, a, b)
        lib += np.bincount(cells, weights=x, minlength=sd.n_cells)
    sd.lib = lib
    sd.__dict__.pop("_open", None)
    sd.version += 1


def doublet_scores(sd: SCData, mask: np.ndarray, batch: pd.Series | None = None, seed: int = 0, progress=None) -> pd.DataFrame:
    """Scrublet (Wolock et al. 2019, Cell Systems) on the raw counts, run within each sample: cells that look like a mix of two
    cell types. Returns score and call per cell (NaN / False outside ``mask``)."""
    import anndata as ad
    import scanpy as sc

    _tell(progress, 0.05, "reading the counts")
    ix = np.flatnonzero(mask)
    X = matrix(sd)[ix].tocsr()
    grp = batch.to_numpy()[ix] if batch is not None else np.full(len(ix), "all", dtype=object)
    score = np.full(len(ix), np.nan)
    call = np.zeros(len(ix), dtype=bool)
    todo = [g for g in pd.unique(grp) if g != ""]
    for i, g in enumerate(todo):
        m = np.flatnonzero(grp == g)
        if len(m) < 100:
            continue
        _tell(progress, 0.1 + 0.85 * i / len(todo), f"simulating doublets and scoring each cell (Scrublet), sample {i + 1} of {len(todo)}")
        a = ad.AnnData(X[m])
        sc.pp.scrublet(a, threshold=1.0, random_state=seed)
        sim = a.uns["scrublet"]["doublet_scores_sim"]
        cut = otsu(sim)
        score[m] = a.obs["doublet_score"].to_numpy()
        call[m] = score[m] > cut
    out = pd.DataFrame({"doublet_score": np.nan, "doublet": False}, index=sd.obs.index)
    out.iloc[ix, 0] = score
    out.iloc[ix, 1] = call
    _tell(progress, 1.0, "done")
    return out


def otsu(v: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold (the cut that best separates two groups in a histogram), as Scrublet uses on the simulated doublets."""
    h, e = np.histogram(v[np.isfinite(v)], bins=bins)
    mid = (e[:-1] + e[1:]) / 2
    w1 = np.cumsum(h)
    w2 = np.cumsum(h[::-1])[::-1]
    m1 = np.cumsum(h * mid) / np.maximum(w1, 1)
    m2 = (np.cumsum((h * mid)[::-1]) / np.maximum(w2[::-1], 1))[::-1]
    between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(mid[:-1][np.argmax(between)])


# ------------------------------------------------------------------------- Harmony


def harmony(Z: np.ndarray, batch: np.ndarray, theta: float = 2.0, sigma: float = 0.1, lamb: float = 1.0, n_clusters: int | None = None,
            max_iter: int = 10, max_iter_kmeans: int = 20, block_size: float = 0.05, eps_cluster: float = 1e-5, eps_harmony: float = 1e-4,
            seed: int = 0, progress=None) -> np.ndarray:
    """Harmony batch correction of principal components (Korsunsky et al. 2019, Nat Methods 16:1289), written here from the
    paper: soft k-means clustering with a penalty for clusters made of one batch, then a linear correction per cluster.
    ``Z``: cells x PCs, ``batch``: one label per cell. Returns the corrected PCs."""
    from scipy.cluster.vq import kmeans2

    rng = np.random.default_rng(seed)
    Z = np.asarray(Z, dtype=np.float64)
    N, d = Z.shape
    levels, b = np.unique(batch, return_inverse=True)
    B = len(levels)
    if B < 2:
        return Z.copy()
    Phi = sp.csr_matrix((np.ones(N), (b, np.arange(N))), shape=(B, N))
    Pr = np.bincount(b, minlength=B) / N
    K = n_clusters or int(min(100, max(2, round(N / 30))))
    theta_v = np.full(B, theta)

    def cos(m):
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

    Zc = cos(Z)
    Y, _ = kmeans2(Zc, K, minit="++", seed=int(rng.integers(1 << 31)), iter=10)
    Y = cos(Y)
    dist = 2 * (1 - Y @ Zc.T)
    R = np.exp(-dist / sigma)
    R /= R.sum(axis=0, keepdims=True)
    E = np.outer(R.sum(axis=1), Pr)
    Obs = (Phi @ R.T).T

    def objective() -> float:
        kmeans = float((R * dist).sum())
        ent = float(sigma * (R * np.log(np.maximum(R, 1e-300))).sum())
        div = float(sigma * (R * (theta_v[None, :] * np.log((Obs + 1) / (E + 1)))[:, b]).sum())
        return kmeans + ent + div

    Zcorr = Z.copy()
    last = np.inf
    Phi_moe = sp.vstack([sp.csr_matrix(np.ones((1, N))), Phi]).tocsr()
    lam = np.diag(np.r_[0.0, np.full(B, lamb)])
    for it in range(max_iter):
        # clustering
        prev = np.inf
        for _ in range(max_iter_kmeans):
            Y = cos(R @ Zc)
            dist = 2 * (1 - Y @ Zc.T)
            order = rng.permutation(N)
            nb = max(1, int(np.ceil(1 / block_size)))
            for cells in np.array_split(order, nb):
                Phi_b = Phi[:, cells]
                E -= np.outer(R[:, cells].sum(axis=1), Pr)
                Obs -= (Phi_b @ R[:, cells].T).T
                Rb = np.exp(-dist[:, cells] / sigma)
                pen = np.power((E + 1) / (Obs + 1), theta_v[None, :])  # K x B
                Rb *= pen[:, b[cells]]
                Rb /= Rb.sum(axis=0, keepdims=True)
                R[:, cells] = Rb
                E += np.outer(Rb.sum(axis=1), Pr)
                Obs += (Phi_b @ Rb.T).T
            obj = objective()
            if np.isfinite(prev) and abs(prev - obj) / max(abs(prev), 1e-12) < eps_cluster:
                break
            prev = obj
        # correction (a ridge regression on batch per cluster)
        Zcorr = Z.copy()
        for k in range(K):
            Phi_Rk = Phi_moe.multiply(R[k][None, :]).tocsr()
            A = (Phi_Rk @ Phi_moe.T).toarray() + lam
            W = np.linalg.solve(A, Phi_Rk @ Z)
            W[0] = 0
            Zcorr -= (Phi_Rk.T @ W)
        Zc = cos(Zcorr)
        dist = 2 * (1 - Y @ Zc.T)
        obj = objective()
        _tell(progress, (it + 1) / max_iter, f"Harmony round {it + 1}")
        if np.isfinite(last) and abs(last - obj) / max(abs(last), 1e-12) < eps_harmony:
            break
        last = obj
    return Zcorr


# ------------------------------------------------------------------------- views: clusters and UMAP


@dataclass
class PrepSettings:
    n_hvg: int = 2000
    n_pcs: int = 30
    n_neighbors: int = 15
    resolutions: tuple[float, ...] = (0.5, 1.0, 1.5)
    batch: str | None = "sample"  # column whose levels are corrected for (None = no correction)
    correct: str = "harmony"  # harmony | none
    seed: int = 0


@dataclass
class View:
    """A version of the cells with its own map and clusters. The file's own map and labels are never one of these."""

    name: str
    cells: np.ndarray  # bool per cell of the file
    settings: dict
    umap: str  # key in sd.embeddings
    pcs: str  # the corrected (or plain) PCs used for neighbours
    clusters: dict[float, str]  # resolution -> obs column
    hvg: list[str] = field(default_factory=list)
    variance: np.ndarray | None = None
    made: str = ""
    seconds: float = 0.0
    stability: dict = field(default_factory=dict)  # resolution -> StabilityResult
    note: str = ""


def views(sd: SCData) -> list[View]:
    return sd.__dict__.setdefault("views", [])


def view(sd: SCData, name: str) -> View | None:
    return next((v for v in views(sd) if v.name == name), None)


def _key(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-." else "_" for c in name.strip()).strip("_") or "view"


def free_name(sd: SCData, want: str) -> str:
    have = {v.name for v in views(sd)} | set(sd.obs.columns) | {k.removeprefix("X_umap_") for k in sd.embeddings}
    if want not in have:
        return want
    i = 2
    while f"{want} {i}" in have:
        i += 1
    return f"{want} {i}"


def prepare(sd: SCData, mask: np.ndarray, settings: PrepSettings, name: str, progress=None) -> View:
    """Normalise, pick variable genes, PCA, (Harmony), neighbours, UMAP and Leiden clusters for the cells in ``mask``;
    saved as a new view of ``sd``."""
    import anndata as ad
    import scanpy as sc

    t0 = time.time()
    s = settings
    ix = np.flatnonzero(mask)
    if len(ix) < 50:
        raise ValueError("A view needs at least 50 cells.")
    _tell(progress, 0.02, "reading the counts")
    counts = has_counts(sd)
    X = matrix(sd, sd.counts_key if sd.counts_key else sd.values)[ix].tocsr().astype(np.float32)
    genes = sd.slots[sd.counts_key or sd.values].genes
    a = ad.AnnData(X, var=pd.DataFrame(index=pd.Index(genes.index.astype(str), name=None)))
    a.var_names_make_unique()
    batch = None
    if s.batch:
        col = sd.column(s.batch)
        if col is not None:
            bv = col.to_numpy()[ix]
            if len(set(bv) - {""}) >= 2:
                batch = np.where(bv == "", "(none)", bv)
                a.obs["batch"] = pd.Categorical(batch)
    if counts:
        _tell(progress, 0.08, "normalising (reads per 10,000, log)")
        sc.pp.normalize_total(a, target_sum=SCALE)
        sc.pp.log1p(a)
    _tell(progress, 0.15, "finding the variable genes")
    hv_kw = {"batch_key": "batch"} if batch is not None else {}
    n_hvg = int(min(s.n_hvg, a.n_vars - 1))
    sc.pp.highly_variable_genes(a, n_top_genes=n_hvg, flavor="seurat", **hv_kw)
    hvg = list(genes.iloc[np.flatnonzero(a.var["highly_variable"].to_numpy())].astype(str)) if len(genes) == a.n_vars else []
    _tell(progress, 0.25, "principal components")
    n_pcs = int(min(s.n_pcs, len(ix) - 1, n_hvg - 1))
    sc.pp.pca(a, n_comps=n_pcs, mask_var="highly_variable", random_state=s.seed)
    pcs = a.obsm["X_pca"]
    var = a.uns["pca"]["variance_ratio"]
    rep = pcs
    if batch is not None and s.correct == "harmony":
        _tell(progress, 0.35, "correcting for " + s.batch + " (Harmony)")

        def hp(f, t):
            _tell(progress, 0.35 + 0.15 * f, t)
        rep = harmony(pcs, batch, seed=s.seed, progress=hp)
    a.obsm["X_rep"] = rep
    mixing = {}
    if batch is not None:
        _tell(progress, 0.5, "checking how well the samples mix")
        lab = sd.column("celltype").to_numpy()[ix] if sd.roles.get("celltype") not in (None, "all_cells") else None
        mixing = {"before": neighbour_share(pcs, batch), "after": neighbour_share(rep, batch),
                  "expected": float(1 - ((pd.Series(batch).value_counts(normalize=True)) ** 2).sum())}
        if lab is not None:
            mixing["types_before"] = 1 - neighbour_share(pcs, lab)
            mixing["types_after"] = 1 - neighbour_share(rep, lab)
    _tell(progress, 0.52, "nearest neighbours")
    sc.pp.neighbors(a, n_neighbors=s.n_neighbors, use_rep="X_rep", random_state=s.seed)
    _tell(progress, 0.6, "UMAP")
    sc.tl.umap(a, random_state=s.seed)
    name = free_name(sd, name)
    k = _key(name)
    n = sd.n_cells

    def full(m: np.ndarray) -> np.ndarray:
        out = np.full((n, m.shape[1]), np.nan, dtype=np.float32)
        out[ix] = m
        return out
    umap_key, pc_key = f"X_umap_{k}", f"X_pca_{k}"
    clusters = {}
    for i, r in enumerate(s.resolutions):
        _tell(progress, 0.8 + 0.18 * i / max(len(s.resolutions), 1), f"clusters (Leiden, resolution {r:g})")
        sc.tl.leiden(a, resolution=r, flavor="igraph", n_iterations=2, random_state=s.seed, key_added="c")
        lab = _renumber(a.obs["c"].astype(str).to_numpy())
        col = f"{name} clusters r{r:g}"
        v = pd.Series(pd.NA, index=sd.obs.index, dtype=object)
        v.iloc[ix] = lab
        sd.obs[col] = pd.Categorical(v, categories=sorted(set(lab), key=int))
        clusters[float(r)] = col
    sd.embeddings[umap_key] = full(a.obsm["X_umap"])
    sd.embeddings[pc_key] = full(rep)
    vw = View(name, mask.copy(), {**s.__dict__, "resolutions": list(s.resolutions), "counts": counts,
                                   "batch_used": s.batch if batch is not None else None, "mixing": mixing}, umap_key, pc_key, clusters, hvg, var,
              time.strftime("%Y-%m-%d %H:%M"), time.time() - t0)
    views(sd).append(vw)
    sd.__dict__.setdefault("graphs", {})[name] = a.obsp["connectivities"].tocsr()
    _tell(progress, 1.0, "done")
    return vw


def neighbour_share(rep: np.ndarray, labels: np.ndarray, k: int = 15, most: int = 5000, seed: int = 0) -> float:
    """Share of each cell's ``k`` nearest neighbours that carry another label (for samples: how well they mix; for cell types: how
    much they blur), over up to ``most`` random cells."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    q = rng.choice(len(rep), min(most, len(rep)), replace=False)
    _, nn = cKDTree(rep).query(rep[q], k + 1)
    labels = np.asarray(labels)
    return float((labels[nn[:, 1:]] != labels[q][:, None]).mean())


def _renumber(lab: np.ndarray) -> np.ndarray:
    """Clusters numbered by size, 1 = biggest (as people count), not from 0."""
    vals, n = np.unique(lab, return_counts=True)
    order = vals[np.argsort(-n, kind="stable")]
    m = {v: str(i + 1) for i, v in enumerate(order)}
    return np.array([m[x] for x in lab], dtype=object)


def drop_view(sd: SCData, name: str) -> None:
    v = view(sd, name)
    if v is None:
        return
    for c in v.clusters.values():
        sd.obs.pop(c) if c in sd.obs else None
    for c in list(sd.obs.columns):
        if c.startswith(f"{name} ") and c.endswith(("(named)", "pseudotime")):
            sd.obs.pop(c)
    for k in (v.umap, v.pcs):
        sd.embeddings.pop(k, None)
    sd.__dict__.get("graphs", {}).pop(name, None)
    views(sd).remove(v)


# ------------------------------------------------------------------------- stability


@dataclass
class StabilityResult:
    table: pd.DataFrame  # cluster -> cells, median Jaccard, low/high, stable
    moves: pd.DataFrame  # cluster x cluster: share of the cluster's cells that land with the other cluster's best match
    runs: int
    share: float
    cutoff: float


def stability(sd: SCData, vw: View, resolution: float, runs: int = 20, share: float = 0.8, cutoff: float = 0.7, progress=None) -> StabilityResult:
    """Cluster again on random subsets of the cells (``share`` of them, ``runs`` times) and check whether each cluster comes
    back: for each cluster, the best Jaccard index (cells in common / cells in either) with any of the new clusters, as in
    Hennig 2007 (Comput Stat Data Anal 52:258) and the bootstrap check of Tang et al. 2021 (scclusteval)."""
    import anndata as ad
    import scanpy as sc

    ix = np.flatnonzero(vw.cells)
    rep = sd.embeddings[vw.pcs][ix]
    lab = sd.column(vw.clusters[resolution]).to_numpy()[ix]
    levels = sorted(set(lab) - {""}, key=lambda x: int(x) if x.isdigit() else x)
    rng = np.random.default_rng(vw.settings.get("seed", 0) + 1)
    jac = {c: [] for c in levels}
    moves = pd.DataFrame(0.0, index=levels, columns=levels)
    nn = vw.settings.get("n_neighbors", 15)
    for r in range(runs):
        _tell(progress, r / runs, f"clustering a random {share:.0%} of the cells, run {r + 1} of {runs}")
        pick = np.sort(rng.choice(len(ix), int(round(share * len(ix))), replace=False))
        a = ad.AnnData(np.zeros((len(pick), 1), dtype=np.float32))
        a.obsm["X_rep"] = rep[pick]
        sc.pp.neighbors(a, n_neighbors=nn, use_rep="X_rep", random_state=int(rng.integers(1 << 30)))
        sc.tl.leiden(a, resolution=resolution, flavor="igraph", n_iterations=2, random_state=int(rng.integers(1 << 30)), key_added="c")
        new = a.obs["c"].to_numpy()
        old = lab[pick]
        ct = pd.crosstab(old, new)
        size_old = ct.sum(axis=1)
        size_new = ct.sum(axis=0)
        best_of_new = {}
        for c in levels:
            if c not in ct.index:
                jac[c].append(0.0)
                continue
            inter = ct.loc[c]
            j = inter / (size_old[c] + size_new - inter)
            jac[c].append(float(j.max()))
        for n_ in ct.columns:  # each new cluster stands for the old cluster it overlaps most
            best_of_new[n_] = ct[n_].idxmax()
        for c in ct.index:
            row = ct.loc[c]
            for n_, v in row.items():
                if v:
                    moves.loc[c, best_of_new[n_]] += v / size_old[c]
    moves /= runs
    _tell(progress, 1.0, "done")
    cells = pd.Series(lab).value_counts()
    t = pd.DataFrame({"cells": [int(cells.get(c, 0)) for c in levels], "jaccard": [float(np.median(jac[c])) for c in levels],
                      "low": [float(np.quantile(jac[c], 0.1)) for c in levels], "high": [float(np.quantile(jac[c], 0.9)) for c in levels]},
                     index=pd.Index(levels, name="cluster"))
    t["stable"] = t["jaccard"] >= cutoff
    res = StabilityResult(t, moves, runs, share, cutoff)
    vw.stability[float(resolution)] = res
    return res


# ------------------------------------------------------------------------- naming cell types


def cluster_means(sd: SCData, column: str, mask: np.ndarray | None = None, genes: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genes x groups: mean (as plotted) and share of cells with the gene, over all cells of each group."""
    lab = sd.column(column).to_numpy()
    ok = lab != ""
    if mask is not None:
        ok &= mask
    levels = [v for v in sd.levels(column) if (lab[ok] == v).any()]
    code = pd.Categorical(lab, categories=levels).codes
    code = np.where(ok, code, -1)
    gi = np.arange(len(sd.gene_names)) if genes is None else np.asarray(genes)
    keep = code >= 0
    G = sp.csr_matrix((np.ones(keep.sum()), (code[keep], np.flatnonzero(keep))), shape=(len(levels), sd.n_cells))
    n = np.asarray(G.sum(axis=1)).ravel()
    mean = np.zeros((len(gi), len(levels)))
    frac = np.zeros((len(gi), len(levels)))
    step = 2000
    for a in range(0, len(gi), step):
        X = shown_matrix(sd, gi[a:a + step])
        mean[a:a + step] = (G @ X).toarray().T / n
        B = X.copy()
        B.data = (B.data > 0).astype(np.float32)
        frac[a:a + step] = (G @ B).toarray().T / n
    idx = sd.gene_names.index[gi]
    return pd.DataFrame(mean, index=idx, columns=levels), pd.DataFrame(frac, index=idx, columns=levels)


def parse_lists(text: str) -> dict[str, list[str]]:
    """'T cells: Cd3e Cd3d Cd2' one per line (also with commas or tabs) -> {name: genes}."""
    out: dict[str, list[str]] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        name, genes = line.split(":", 1)
        g = [x for x in genes.replace(",", " ").replace(";", " ").replace("\t", " ").split() if x]
        if name.strip() and g:
            out[name.strip()] = g
    return out


def name_by_lists(sd: SCData, column: str, lists: dict[str, list[str]], mask: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Score each cluster for each gene list: the mean, over the list's genes, of the gene's z-score across clusters
    (how much higher the gene is in this cluster than in the others, in standard deviations).

    Returns (scores clusters x lists, best per cluster with the margin to the second best, genes found / not found)."""
    sym = sd.gene_names.astype(str)
    low = pd.Series(np.arange(len(sym)), index=sym.str.lower())
    low = low[~low.index.duplicated()]
    found, missing = {}, {}
    pos: dict[str, list[int]] = {}
    for name, genes in lists.items():
        hit = [g for g in genes if g.lower() in low.index]
        found[name], missing[name] = hit, [g for g in genes if g.lower() not in low.index]
        pos[name] = [int(low[g.lower()]) for g in hit]
    allg = np.array(sorted({p for v in pos.values() for p in v}), dtype=int)
    if len(allg) == 0:
        raise ValueError("None of the genes in the lists are in the file. Check the spelling (mouse genes are written Cd3e, human CD3E).")
    mean, _ = cluster_means(sd, column, mask, allg)
    z = mean.sub(mean.mean(axis=1), axis=0).div(mean.std(axis=1).replace(0, np.nan), axis=0).fillna(0)
    where = {sd.gene_names.index[p]: i for i, p in enumerate(allg)}
    scores = pd.DataFrame({name: z.iloc[[where[sd.gene_names.index[p]] for p in pos[name]]].mean() if pos[name] else np.nan
                           for name in lists}, index=mean.columns)
    return scores, _best(scores), {"found": found, "missing": missing}


def _best(scores: pd.DataFrame) -> pd.DataFrame:
    s = scores.dropna(axis=1, how="all")
    if s.shape[1] == 0:
        return pd.DataFrame(columns=["best", "score", "second", "margin"])
    order = np.argsort(-s.to_numpy(), axis=1)
    best = s.columns[order[:, 0]]
    top = s.to_numpy()[np.arange(len(s)), order[:, 0]]
    if s.shape[1] > 1:
        sec = s.columns[order[:, 1]]
        top2 = s.to_numpy()[np.arange(len(s)), order[:, 1]]
    else:
        sec, top2 = [""] * len(s), np.full(len(s), np.nan)
    return pd.DataFrame({"best": best, "score": top, "second": sec, "margin": top - top2}, index=s.index)


def reference_profiles(ref: SCData, column: str, n_genes: int = 2000) -> pd.DataFrame:
    """Mean profile per labelled type of a reference dataset, on the genes that differ most between its types
    (gene symbols, upper case, so mouse and human names meet)."""
    mean, _ = cluster_means(ref, column)
    mean.index = ref.gene_names.loc[mean.index].astype(str).str.upper().to_numpy()
    mean = mean[~mean.index.duplicated()]
    v = mean.var(axis=1)
    return mean.loc[v.sort_values(ascending=False).index[:n_genes]]


def name_by_reference(sd: SCData, column: str, profiles: pd.DataFrame, mask: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Spearman correlation of each cluster's mean profile with each reference type, on the reference's most variable genes
    that the file also has (the idea of SingleR, Aran et al. 2019, Nat Immunol 20:163, without its fine-tuning step).

    Returns (correlations clusters x reference types, best with margin, genes used)."""
    sym = sd.gene_names.astype(str).str.upper()
    pos = pd.Series(np.arange(len(sym)), index=sym.to_numpy())
    pos = pos[~pos.index.duplicated()]
    common = [g for g in profiles.index if g in pos.index]
    if len(common) < 50:
        raise ValueError(f"The reference and this file share only {len(common)} of the reference's informative genes. Are they the "
                         "same species, with gene names (not IDs) in both?")
    mean, _ = cluster_means(sd, column, mask, pos[common].to_numpy())
    q = stats.rankdata(mean.to_numpy(), axis=0)
    r = stats.rankdata(profiles.loc[common].to_numpy(), axis=0)
    q = (q - q.mean(0)) / q.std(0)
    r = (r - r.mean(0)) / r.std(0)
    cor = pd.DataFrame(q.T @ r / len(common), index=mean.columns, columns=profiles.columns)
    return cor, _best(cor), len(common)


def apply_names(sd: SCData, column: str, names: dict[str, str], new: str) -> str:
    """A new column with the names given to each cluster (clusters left out keep their number)."""
    new = free_name(sd, new)
    lab = sd.column(column)
    v = lab.map(lambda x: names.get(x) or (f"cluster {x}" if x else "")).replace("", pd.NA)
    cats = list(dict.fromkeys([names.get(c) or f"cluster {c}" for c in sd.levels(column)]))
    sd.obs[new] = pd.Categorical(v, categories=cats)
    return new


# ------------------------------------------------------------------------- pseudotime


@dataclass
class Pseudotime:
    values: np.ndarray  # per cell of the file; NaN outside the path
    column: str
    start: str
    groups: list[str]
    note: str = ""
    links: pd.DataFrame | None = None  # groups x groups: how strongly their cells touch (1 = as much as if mixed), see group_links
    by: str = ""  # the column of the groups
    name: str = ""

    @property
    def title(self) -> str:
        n = getattr(self, "name", "") or re.sub(r" pseudotime( \(\d+\))?$", "", self.column)
        return "Pseudotime along the path" if n in ("", "Path") else f"Pseudotime: {n}"


LINKED = 0.03  # groups with fewer border cells than this (share of the smaller group) are not connected


def group_links(graph: sp.spmatrix, labels: np.ndarray, groups: list[str]) -> pd.DataFrame:
    """How strongly each two groups touch: the number of their cells on the border (at least 20 % of the nearest neighbours in the one and at least
    20 % in the other group), as a share of the smaller group. 0 = separate. On the ovary example, types that merge on the map reach 4 % and more,
    separate types (T cells and phagocytes) stay below 3 %, where single doublets make the link."""
    code = pd.Categorical(labels, categories=groups).codes
    g = sp.csr_matrix(graph)
    k = len(groups)
    one = sp.csr_matrix((np.ones(g.nnz), g.indices, g.indptr), shape=g.shape)
    share = np.column_stack([np.asarray(one[:, np.flatnonzero(code == i)].sum(axis=1)).ravel() for i in range(k)])
    share = share / np.maximum(share.sum(axis=1, keepdims=True), 1)
    size = np.maximum(np.bincount(code, minlength=k), 1)
    w = np.zeros((k, k))
    for i in range(k):
        for j in range(i):
            n = ((share[:, i] >= 0.2) & (share[:, j] >= 0.2) & np.isin(code, [i, j])).sum()
            w[i, j] = w[j, i] = min(n / min(size[i], size[j]), 1.0)
    return pd.DataFrame(w, index=groups, columns=groups)


def start_cell(dc: np.ndarray, labels: np.ndarray, start: str, graph: sp.spmatrix) -> int:
    """The cell the path starts from: the outermost cell of the start group when the group lies at an end of the path, its middle cell when other
    groups lie on both sides. Cells sitting among other groups (fewer than half of the neighbours from the start group) are not used."""
    st = labels == start
    g = sp.csr_matrix(graph)
    own = np.asarray(sp.csr_matrix((np.ones(g.nnz), g.indices, g.indptr), shape=g.shape)[:, np.flatnonzero(st)].sum(axis=1)).ravel()
    pure = np.flatnonzero(st & (own >= 0.5 * np.maximum(np.diff(g.indptr), 1)))
    cand = pure if len(pure) >= 5 else np.flatnonzero(st)
    here = np.median(dc[cand])
    others = np.array([np.median(dc[labels == x]) for x in pd.unique(labels[~st])])
    if len(others) and (others < here).any() and (others > here).any():
        return int(cand[np.argmin(np.abs(dc[cand] - here))])
    up = here >= (np.median(others) if len(others) else np.mean(dc))
    lim = np.quantile(dc[cand], 0.99 if up else 0.01)  # not a single stray cell
    return int(cand[np.argmin(np.abs(dc[cand] - lim))])


def islands(links: pd.DataFrame, cut: float = LINKED) -> list[list[str]]:
    """Sets of groups that are connected with each other, directly or through others."""
    from scipy.sparse.csgraph import connected_components

    _, c = connected_components(links.to_numpy() >= cut, directed=False)
    return [list(links.index[c == i]) for i in dict.fromkeys(c)]


def main_path(pt: Pseudotime, labels: np.ndarray, cut: float = LINKED) -> list[tuple[str, str]]:
    """Arrows between groups: each group is reached from the earlier group (smaller median pseudotime) its cells touch most. Only groups connected
    to the start get one; the direction comes from the chosen start, not from the data."""
    links = getattr(pt, "links", None)
    if links is None:
        return []
    ok = np.isfinite(pt.values)
    med = pd.Series(pt.values[ok]).groupby(labels[ok]).median().reindex(links.index)
    med[pt.start] = -1.0
    todo = [g for g in med.sort_values().index if np.isfinite(med[g]) and g != pt.start]
    reached, out = [pt.start], []
    for g in todo:
        w = links.loc[g, reached]
        if len(w) and w.max() >= cut:
            out.append((str(w.idxmax()), g))
            reached.append(g)
    return out


def pseudotime(sd: SCData, rep_key: str, column: str, groups: list[str], start: str, name: str, n_neighbors: int = 15,
               mask: np.ndarray | None = None, seed: int = 0, progress=None) -> Pseudotime:
    """Diffusion pseudotime (Haghverdi et al. 2016, Nat Methods 13:845) over the chosen groups, starting in ``start``: cells
    ordered by how many small steps through similar cells they are from the start."""
    import anndata as ad
    import scanpy as sc

    lab = sd.column(column).to_numpy()
    ok = np.isin(lab, groups) & np.isfinite(sd.embeddings[rep_key]).all(axis=1)
    if mask is not None:
        ok &= mask
    ix = np.flatnonzero(ok)
    if (lab[ix] == start).sum() < 5:
        raise ValueError(f"Fewer than 5 cells of {start} are in the chosen cells.")
    _tell(progress, 0.1, "nearest neighbours")
    a = ad.AnnData(np.zeros((len(ix), 1), dtype=np.float32))
    a.obsm["X_rep"] = sd.embeddings[rep_key][ix]
    sc.pp.neighbors(a, n_neighbors=n_neighbors, use_rep="X_rep", random_state=seed)
    links = group_links(a.obsp["distances"], lab[ix], list(groups))
    _tell(progress, 0.4, "diffusion map")
    sc.tl.diffmap(a, n_comps=15)
    dc = a.obsm["X_diffmap"][:, 1]
    a.uns["iroot"] = start_cell(dc, lab[ix], start, a.obsp["distances"])
    _tell(progress, 0.7, "pseudotime")
    sc.tl.dpt(a, n_dcs=10)
    pt = a.obs["dpt_pseudotime"].to_numpy(dtype=float)
    pt[~np.isfinite(pt)] = np.nan
    note = ""
    if np.isnan(pt).any():
        note = f"{int(np.isnan(pt).sum()):,} cells are not connected to the start through similar cells and have no pseudotime."
    if np.nanmax(pt) > 0:
        pt = pt / np.nanmax(pt)
    out = np.full(sd.n_cells, np.nan)
    out[ix] = pt
    col = free_name(sd, f"{name} pseudotime")
    sd.obs[col] = out
    _tell(progress, 1.0, "done")
    return Pseudotime(out, col, start, list(groups), note, links, column, name)


def largest_gap(pt: np.ndarray) -> float:
    """The longest stretch of pseudotime without a single cell (a path that jumps), as a share of the path."""
    v = pt[np.isfinite(pt)]
    if len(v) < 20:
        return 0.0
    h, _ = np.histogram(v, bins=100, range=(0, 1))
    low = h == 0
    best = run = 0
    for x in low:
        run = run + 1 if x else 0
        best = max(best, run)
    return best / 100


def trends(sd: SCData, pt: np.ndarray, genes: list[str], by: pd.Series | None = None, bins: int = 20, min_cells: int = 10) -> pd.DataFrame:
    """Mean expression of each gene in equal steps of pseudotime (one line per group of ``by``, e.g. per condition)."""
    ok = np.isfinite(pt)
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(pt, edges[1:-1]), 0, bins - 1)
    grp = by.to_numpy() if by is not None else np.full(sd.n_cells, "All cells", dtype=object)
    rows = []
    for g in genes:
        e = sd.expr(g)
        for lv in [x for x in pd.unique(grp[ok]) if x != ""]:
            m = ok & (grp == lv)
            for k in range(bins):
                c = m & (b == k)
                n = int(c.sum())
                if n >= min_cells:
                    v = e[c]
                    rows.append({"gene": g, "group": lv, "pseudotime": (edges[k] + edges[k + 1]) / 2, "mean": float(v.mean()),
                                 "sem": float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan, "cells": n})
    return pd.DataFrame(rows)


def compare_pseudotime(sd: SCData, pt: np.ndarray, group_col: str, a: str, b: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per animal (replicate): median pseudotime and share of its cells in the later half; the two groups compared across
    animals (limma-style moderated t). Returns (per animal, test)."""
    smp = sd.column("sample")
    grp = sd.column(group_col)
    if smp is None or grp is None:
        raise ValueError("Comparing groups needs to know which animal each cell comes from.")
    ok = np.isfinite(pt)
    d = pd.DataFrame({"sample": smp.to_numpy()[ok], "group": grp.to_numpy()[ok], "pt": pt[ok]})
    d = d[(d["sample"] != "") & d["group"].isin([a, b])]
    per = d.groupby(["sample", "group"], observed=True)["pt"].agg(median="median", late=lambda v: float((v > 0.5).mean()), cells="size").reset_index()
    per = per[per["cells"] >= 10]
    x = (per["group"] == a).to_numpy()
    rows = {}
    for what in ("median", "late"):
        y = per[what].to_numpy()[None, :]
        if what == "late":
            y = np.arcsin(np.sqrt(np.clip(y, 0, 1)))
        _, p = moderated_t(y, x) if x.sum() >= 2 and (~x).sum() >= 2 else (None, [np.nan])
        rows[what] = {a: float(per.loc[x, what].mean()) if x.any() else np.nan, b: float(per.loc[~x, what].mean()) if (~x).any() else np.nan,
                      "animals " + a: int(x.sum()), "animals " + b: int((~x).sum()), "pvalue": float(p[0])}
    return per, pd.DataFrame(rows).T


# ------------------------------------------------------------------------- cell-cell signalling

LR_FILE = Path(__file__).resolve().parents[1] / "data" / "signalling" / "ligand_receptor.csv"
LR_CITE = ("Ligand-receptor pairs: LIANA+ consensus resource (Dimitrov et al. 2022, Nat Commun 13:3224), built from OmniPath "
           "(Türei et al. 2021, Mol Syst Biol 17:e9923).")


def pairs(organism: str = "mouse") -> pd.DataFrame:
    t = pd.read_csv(LR_FILE)
    t = t[t["organism"] == ("human" if organism == "human" else "mouse")].drop(columns="organism").drop_duplicates()
    return t.reset_index(drop=True)


@dataclass
class Signals:
    table: pd.DataFrame  # sender, receiver, ligand, receptor, strength, ligand_pct, receptor_pct, pvalue, padj, kind
    column: str
    groups: list[str]
    settings: dict
    missing_pairs: int = 0
    means: pd.DataFrame | None = None  # genes of the resource x groups: mean expression (log, normalised)
    pct: pd.DataFrame | None = None  # the same: % of cells with the gene
    cells: dict[str, int] | None = None  # cells per group


def _lr_index(sd: SCData, lr: pd.DataFrame) -> tuple[list[list[int]], list[list[int]], np.ndarray, pd.DataFrame]:
    sym = sd.gene_names.astype(str)
    low = pd.Series(np.arange(len(sym)), index=sym.str.upper().to_numpy())
    low = low[~low.index.duplicated()]

    def parts(s: str) -> list[int] | None:
        p = [low.get(x.upper()) for x in s.split("_")]
        return None if any(v is None for v in p) else [int(v) for v in p]
    L, R, keep = [], [], []
    for i, (lg, rc) in enumerate(zip(lr["ligand"], lr["receptor"], strict=True)):
        a, b = parts(lg), parts(rc)
        if a is not None and b is not None:
            L.append(a)
            R.append(b)
            keep.append(i)
    genes = np.array(sorted({g for x in L + R for g in x}), dtype=int)
    return L, R, genes, lr.iloc[keep].reset_index(drop=True)


def _complex(M: np.ndarray, idx: list[list[int]], pos: dict[int, int]) -> np.ndarray:
    """Pairs x groups: a complex counts with its lowest subunit."""
    out = np.empty((len(idx), M.shape[1]))
    for i, parts_ in enumerate(idx):
        out[i] = M[[pos[p] for p in parts_]].min(axis=0)
    return out


def _group_means(X: sp.csc_matrix, code: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    keep = code >= 0
    G = sp.csr_matrix((np.ones(keep.sum()), (code[keep], np.flatnonzero(keep))), shape=(k, X.shape[0]))
    n = np.maximum(np.asarray(G.sum(axis=1)).ravel(), 1)
    mean = (G @ X).toarray().T / n
    B = X.copy()
    B.data = (B.data > 0).astype(np.float32)
    frac = (G @ B).toarray().T / n
    return mean, frac


def signalling(sd: SCData, column: str, mask: np.ndarray | None = None, min_pct: float = 10.0, perms: int = 500, which: str = "all",
               min_cells: int = 10, seed: int = 0, progress=None) -> Signals:
    """Ligand-receptor signals between the groups of ``column`` (sender -> receiver), autocrine included.

    Strength = (mean ligand in the senders + mean receptor in the receivers) / 2 (log-normalised values, as CellPhoneDB,
    Efremova et al. 2020, Nat Protoc 15:1484); a complex counts with its lowest subunit. A pair is kept when both sides are
    seen in at least ``min_pct`` % of the cells. Specificity: how often the strength is as high when the group labels are
    shuffled among the cells (``perms`` times). ``which``: all | between (sender differs from receiver) | within (the same)."""
    lr0 = pairs(sd.organism)
    L, R, genes, lr = _lr_index(sd, lr0)
    _tell(progress, 0.05, "reading the ligand and receptor genes")
    lab = sd.column(column).to_numpy()
    ok = lab != ""
    if mask is not None:
        ok &= mask
    counts = pd.Series(lab[ok]).value_counts()
    levels = [v for v in sd.levels(column) if counts.get(v, 0) >= min_cells]
    code = np.where(ok, pd.Categorical(lab, categories=levels).codes, -1)
    X = shown_matrix(sd, genes).tocsr()
    pos = {g: i for i, g in enumerate(genes)}
    k = len(levels)
    mean, frac = _group_means(X, code, k)
    Lm, Rm = _complex(mean, L, pos), _complex(mean, R, pos)
    Lf, Rf = _complex(frac, L, pos), _complex(frac, R, pos)
    strength = (Lm[:, :, None] + Rm[:, None, :]) / 2  # pairs x sender x receiver
    valid = (Lf[:, :, None] * 100 >= min_pct) & (Rf[:, None, :] * 100 >= min_pct) & (Lm[:, :, None] > 0) & (Rm[:, None, :] > 0)
    if which == "between":
        valid &= ~np.eye(k, dtype=bool)[None]
    elif which == "within":
        valid &= np.eye(k, dtype=bool)[None]
    rng = np.random.default_rng(seed)
    hits = np.zeros_like(strength, dtype=np.int32)
    cells = np.flatnonzero(code >= 0)
    for p in range(perms):
        c2 = code.copy()
        c2[cells] = rng.permutation(code[cells])
        m2, _ = _group_means(X, c2, k)
        s2 = (_complex(m2, L, pos)[:, :, None] + _complex(m2, R, pos)[:, None, :]) / 2
        hits += s2 >= strength
        if p % 10 == 0:
            _tell(progress, 0.1 + 0.85 * p / max(perms, 1), f"shuffling the cell labels, {p + 1} of {perms}")
    pv = (hits + 1) / (perms + 1)
    i, s, r = np.nonzero(valid)
    t = pd.DataFrame({"sender": np.array(levels)[s], "receiver": np.array(levels)[r], "ligand": lr["ligand"].to_numpy()[i],
                      "receptor": lr["receptor"].to_numpy()[i], "strength": strength[i, s, r], "ligand_pct": 100 * Lf[i, s],
                      "receptor_pct": 100 * Rf[i, r], "pvalue": pv[i, s, r] if perms else np.nan})
    t["padj"] = bh(t["pvalue"].to_numpy()) if perms and len(t) else np.nan
    t["kind"] = np.where(t["sender"] == t["receiver"], "within one cell type (autocrine)", "between cell types")
    t = t.sort_values(["padj", "strength"], ascending=[True, False]).reset_index(drop=True)
    _tell(progress, 1.0, "done")
    names = sd.gene_names.astype(str).to_numpy()[genes]
    return Signals(t, column, levels, {"min_pct": min_pct, "perms": perms, "which": which, "min_cells": min_cells}, len(lr0) - len(lr),
                   pd.DataFrame(mean, index=names, columns=levels), pd.DataFrame(100 * frac, index=names, columns=levels), {v: int(counts[v]) for v in levels})


def summary(sig: Signals, q: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sender x receiver: number of specific pairs (padj < q) and their summed strength."""
    t = sig.table[sig.table["padj"] < q] if sig.settings["perms"] else sig.table
    n = pd.crosstab(t["sender"], t["receiver"]).reindex(index=sig.groups, columns=sig.groups).fillna(0).astype(int)
    w = t.pivot_table(index="sender", columns="receiver", values="strength", aggfunc="sum").reindex(index=sig.groups, columns=sig.groups).fillna(0)
    return n, w


def compare_signalling(sd: SCData, sig: Signals, group_col: str, a: str, b: str, mask: np.ndarray | None = None, min_cells: int = 10,
                       progress=None) -> pd.DataFrame:
    """For every signal found, its strength in each animal (replicate), and group ``a`` against ``b`` across animals
    (moderated t; animals are the replicates, not cells)."""
    smp = sd.column("sample")
    grp = sd.column(group_col)
    if smp is None or grp is None:
        raise ValueError("Comparing groups needs to know which animal each cell comes from.")
    lr0 = pairs(sd.organism)
    L, R, genes, lr = _lr_index(sd, lr0)
    key = {(x, y): i for i, (x, y) in enumerate(zip(lr["ligand"], lr["receptor"], strict=True))}
    t = sig.table.copy()
    X = shown_matrix(sd, genes).tocsr()
    pos = {g: i for i, g in enumerate(genes)}
    lab = sd.column(sig.column).to_numpy()
    ok = (lab != "") & np.isin(grp.to_numpy(), [a, b]) & (smp.to_numpy() != "")
    if mask is not None:
        ok &= mask
    animals = [s for s in pd.unique(smp.to_numpy()[ok])]
    g_of = {s: grp.to_numpy()[ok][smp.to_numpy()[ok] == s][0] for s in animals}
    per = np.full((len(t), len(animals)), np.nan)
    li = t[["ligand", "receptor"]].apply(lambda r: key[(r["ligand"], r["receptor"])], axis=1).to_numpy() if len(t) else np.zeros(0, int)
    si = np.array([sig.groups.index(x) for x in t["sender"]], dtype=int)
    ri = np.array([sig.groups.index(x) for x in t["receiver"]], dtype=int)
    for j, s in enumerate(animals):
        m = ok & (smp.to_numpy() == s)
        code = np.where(m, pd.Categorical(lab, categories=sig.groups).codes, -1)
        n = np.bincount(code[code >= 0], minlength=len(sig.groups))
        mean, _ = _group_means(X, code, len(sig.groups))
        Lm = _complex(mean, [L[i] for i in range(len(L))], pos)
        Rm = _complex(mean, [R[i] for i in range(len(R))], pos)
        v = (Lm[li, si] + Rm[li, ri]) / 2
        v[(n[si] < min_cells) | (n[ri] < min_cells)] = np.nan
        per[:, j] = v
        _tell(progress, (j + 1) / len(animals), f"animal {j + 1} of {len(animals)}")
    x = np.array([g_of[s] == a for s in animals])
    import warnings

    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
    out = t[["sender", "receiver", "ligand", "receptor", "kind"]].copy()
    out[f"strength {a}"] = np.nanmean(per[:, x], axis=1) if x.any() else np.nan
    out[f"strength {b}"] = np.nanmean(per[:, ~x], axis=1) if (~x).any() else np.nan
    out["difference"] = out[f"strength {a}"] - out[f"strength {b}"]
    out[f"animals {a}"] = np.isfinite(per[:, x]).sum(axis=1)
    out[f"animals {b}"] = np.isfinite(per[:, ~x]).sum(axis=1)
    pv = np.full(len(out), np.nan)
    full = np.isfinite(per).all(axis=1)
    if x.sum() >= 2 and (~x).sum() >= 2 and full.any():
        pv[full] = moderated_t(per[full], x.astype(int))[1]
    out["pvalue"], out["padj"] = pv, bh(pv)
    out.attrs["animals"] = {s: g_of[s] for s in animals}
    out.attrs["per_animal"] = pd.DataFrame(per, columns=animals)
    return out.sort_values("pvalue").reset_index(drop=True)
