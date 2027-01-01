"""Packs the real single-cell example (ageing mouse ovary) from the CELLxGENE file into one small download.

    python -I packaging/examples/make_singlecell_example.py ovary.h5ad labseq/data/example_singlecell/ovary_isola2024.xz

Source: Isola et al. 2024, Nature Aging, doi 10.1038/s43587-023-00552-5, as curated by CZ CELLxGENE Discover (CC BY 4.0), dataset
b8342509-75c7-463a-9829-f39eba78f366 of the Census release 2025-11-10:
https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/cell-census/2025-11-10/h5ads/b8342509-75c7-463a-9829-f39eba78f366.h5ad

Kept: every cell of all 8 mice, the raw counts of every gene seen in at least 10 cells, UMAP, the first 10 principal components and the columns
below. Left out: the normalised values (the app calculates its own from the counts), the SoupX-corrected counts, and the other columns."""

import hashlib
import io
import lzma
import sys

import anndata as ad
import numpy as np

COLUMNS = ["donor_id", "age", "development_stage", "cell_type", "cluster.names", "seurat_clusters", "Phase", "percent.mito", "nFeature_RNA", "strain", "sex",
           "tissue", "assay"]


def planes(x: np.ndarray) -> np.ndarray:
    """Low bytes, then high bytes: packs much smaller than the numbers themselves."""
    x = x.astype(np.uint16)
    return np.concatenate([(x & 255).astype(np.uint8), (x >> 8).astype(np.uint8)])


def main(src: str, out: str) -> None:
    a = ad.read_h5ad(src)
    m = a.raw.X.tocsc()
    m.eliminate_zeros()
    m.sort_indices()
    assert (m.data == np.round(m.data)).all() and m.data.max() < 65536 and m.shape[0] < 65536
    m = m[:, np.flatnonzero(np.diff(m.indptr) >= 10)]
    keep = np.flatnonzero(np.diff(a.raw.X.tocsc().indptr) >= 10)
    gap = np.diff(m.indices.astype(np.int64), prepend=0)
    first = m.indptr[:-1]
    gap[first] = m.indices[first]  # every gene starts anew
    var = a.raw.var.iloc[keep]
    d = {"shape": np.array(m.shape), "indptr": m.indptr.astype(np.int64), "gap": planes(gap), "data": planes(m.data),
         "gene_id": var.index.to_numpy().astype("U"), "gene_name": var["feature_name"].astype(str).to_numpy().astype("U"),
         "cells": a.obs_names.to_numpy().astype("U"), "umap": np.asarray(a.obsm["X_umap"], dtype=np.float32),
         "pca": np.asarray(a.obsm["X_pca"], dtype=np.float32)[:, :10]}
    for c in COLUMNS:
        v = a.obs[c]
        d["obs:" + c] = v.to_numpy(dtype=np.float32) if v.dtype.kind in "fi" else v.astype(str).to_numpy().astype("U")
    buf = io.BytesIO()
    np.savez(buf, **d)
    x = lzma.compress(buf.getvalue(), preset=9)
    with open(out, "wb") as f:
        f.write(x)
    print(m.shape, m.nnz, f"{len(x) / 1e6:.1f} MB", hashlib.sha256(x).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:])
