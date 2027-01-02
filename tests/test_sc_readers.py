"""Single-cell files other than .h5ad: each is converted to an .h5ad that labseq.core.singlecell opens as usual."""

from __future__ import annotations

import gzip
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.io import mmwrite

from labseq.core import sc_readers as R
from labseq.core import singlecell as S

DATA = Path(__file__).parent / "data" / "seurat"


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "cache_root", lambda: tmp_path / "cache")


def counts(n_cells=60, n_genes=40, seed=0):
    rng = np.random.default_rng(seed)
    x = sp.random(n_cells, n_genes, density=0.3, random_state=seed, data_rvs=lambda k: rng.integers(1, 9, k)).tocsr()
    return x.astype(np.float32)


def write_mtx(d: Path, x, genes, bars, gz=True, prefix=""):
    d.mkdir(parents=True, exist_ok=True)
    op = (lambda p: gzip.open(p, "wb")) if gz else (lambda p: open(p, "wb"))
    ext = ".gz" if gz else ""
    with op(d / f"{prefix}matrix.mtx{ext}") as fh:
        mmwrite(fh, sp.coo_matrix(x.T))
    feats = pd.DataFrame({"id": [f"ENSG{i:05d}" for i in range(len(genes))], "name": genes, "type": "Gene Expression"})
    with op(d / f"{prefix}features.tsv{ext}") as fh:
        fh.write(feats.to_csv(sep="\t", header=False, index=False).encode())
    with op(d / f"{prefix}barcodes.tsv{ext}") as fh:
        fh.write("\n".join(bars).encode() + b"\n")


def write_10x_h5(p: Path, x, genes, bars, extra=0):
    y = x.T.tocsc()  # genes x cells, stored by cell
    with h5py.File(p, "w") as f:
        g = f.create_group("matrix")
        m = sp.vstack([y, sp.csr_matrix(np.ones((extra, y.shape[1])))]).tocsc() if extra else y
        g["data"], g["indices"], g["indptr"], g["shape"] = m.data.astype(np.int32), m.indices, m.indptr, np.array(m.shape)
        g["barcodes"] = np.array([b.encode() for b in bars])
        ft = g.create_group("features")
        ids = [f"ENSG{i:05d}" for i in range(len(genes))] + [f"AB{i}" for i in range(extra)]
        ft["id"] = np.array([s.encode() for s in ids])
        ft["name"] = np.array([s.encode() for s in list(genes) + [f"CD{i}" for i in range(extra)]])
        ft["feature_type"] = np.array([b"Gene Expression"] * len(genes) + [b"Antibody Capture"] * extra)


def opened(path):
    det = R.detect(path)
    out, notes, raw = R.convert(det)
    return det, S.scan(out), notes, raw


def test_10x_folder_h5_and_several_samples(tmp_path):
    x, genes = counts(), [f"Gene{i}" for i in range(40)]
    bars = [f"AAACCTGAGA{i:06d}-1" for i in range(60)]
    write_mtx(tmp_path / "s1" / "outs" / "filtered_feature_bc_matrix", x, genes, bars)
    write_10x_h5(tmp_path / "s2.h5", x[:30], genes, bars[:30], extra=2)
    det, sc, notes, raw = opened(tmp_path / "s1" / "outs" / "filtered_feature_bc_matrix")
    assert det.kind == "10x_mtx" and raw and len(sc.obs) == 60
    assert sc.slots[sc.values].kind == "counts"
    det, sc, notes, _ = opened(tmp_path / "s2.h5")
    assert det.kind == "10x_h5" and len(sc.obs) == 30 and sc.slots[sc.values].shape[1] == 40
    assert any("Antibody Capture" in n for n in notes)
    # a folder of sample folders
    multi = tmp_path / "run"
    write_mtx(multi / "WT_1" / "outs" / "filtered_feature_bc_matrix", x, genes, bars)
    write_mtx(multi / "KO_1" / "filtered_feature_bc_matrix", x[:20], genes, bars[:20], gz=False)
    det, sc, notes, _ = opened(multi)
    assert det.kind == "10x_multi" and len(sc.obs) == 80
    assert sorted(sc.obs["sample"].unique()) == ["KO_1", "WT_1"]
    # the same counts came across
    with h5py.File(R.convert(det)[0]) as f:
        total = f["X"]["data"][()].sum()
    assert total == pytest.approx(x.sum() + x[:20].sum())


def test_unfiltered_matrix_keeps_cells_only(tmp_path):
    rng = np.random.default_rng(1)
    n = 120_000
    umi = np.where(np.arange(n) < 500, rng.integers(800, 3000, n), rng.integers(0, 4, n))
    rows = np.repeat(np.arange(n), umi.clip(max=40) // 1)
    x = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, rng.integers(0, 30, len(rows)))), shape=(n, 30))
    x = sp.diags((umi / np.maximum(np.asarray(x.sum(1)).ravel(), 1)).astype(np.float32)) @ x
    write_10x_h5(tmp_path / "raw_feature_bc_matrix.h5", sp.csr_matrix(x), [f"G{i}" for i in range(30)],
                 [f"B{i}" for i in range(n)])
    det, sc, notes, _ = opened(tmp_path / "raw_feature_bc_matrix.h5")
    assert 450 <= len(sc.obs) <= 520
    assert any("unfiltered" in n for n in notes)


def test_bd_rhapsody_sample_tags(tmp_path):
    x, genes = counts(80), [f"Gene{i}" for i in range(40)]
    bars = [str(1000 + i) for i in range(80)]
    d = tmp_path / "E65_RSEC_MolsPerCell_MEX"
    write_mtx(d, x, genes, bars, prefix="E65_RSEC_MolsPerCell_")
    tags = ["SampleTag01_mm"] * 30 + ["SampleTag02_mm"] * 30 + ["Multiplet"] * 15 + ["Undetermined"] * 5
    pd.DataFrame({"Cell_Index": bars, "Sample_Tag": tags, "Sample_Name": [t.replace("SampleTag0", "Mouse") for t in tags]}).to_csv(
        tmp_path / "E65_Sample_Tag_Calls.csv", index=False)
    det, sc, notes, raw = opened(d)
    assert det.kind == "bd_mex" and len(sc.obs) == 60
    assert sorted(sc.obs["sample"].unique()) == ["Mouse1_mm", "Mouse2_mm"]
    assert any("15 multiplets" in n and "5 undetermined" in n for n in notes)


def test_h5mu_uses_rna_and_loom(tmp_path):
    import anndata as ad
    from anndata.io import write_elem

    x = counts()
    a = ad.AnnData(X=sp.csr_matrix(np.log1p(x.toarray())), obs=pd.DataFrame({"celltype": ["A", "B"] * 30}, index=[f"c{i}" for i in range(60)]),
                   var=pd.DataFrame(index=[f"Gene{i}" for i in range(40)]), layers={"counts": x})
    a.obsm["X_umap"] = np.random.default_rng(0).normal(size=(60, 2))
    atac = ad.AnnData(X=sp.csr_matrix(np.ones((60, 5))), obs=pd.DataFrame(index=a.obs_names))
    p = tmp_path / "multi.h5mu"
    with h5py.File(p, "w") as f:
        write_elem(f, "mod", {"rna": a, "atac": atac})
        write_elem(f, "obs", pd.DataFrame(index=a.obs_names))
    det, sc, notes, raw = opened(p)
    assert det.kind == "h5mu" and not raw and "X_umap" in sc.embeddings
    assert sc.slots[sc.values].kind == "counts" and "celltype" in sc.obs
    assert any("atac" in n for n in notes)
    lp = tmp_path / "x.loom"
    with h5py.File(lp, "w") as f:
        f["matrix"] = x.toarray().T
        f.create_group("row_attrs")["Gene"] = np.array([f"Gene{i}".encode() for i in range(40)])
        ca = f.create_group("col_attrs")
        ca["CellID"] = np.array([f"c{i}".encode() for i in range(60)])
        ca["ClusterName"] = np.array([b"A", b"B"] * 30)
    det, sc, _, _ = opened(lp)
    assert det.kind == "loom" and len(sc.obs) == 60 and "ClusterName" in sc.obs


@pytest.mark.parametrize("name", ["pbmc_small_v4assay", "pbmc_small_v5split", "pbmc_small_sct_adt", "htodemux"])
def test_seurat_without_r_matches_r(name):
    """Counts per cell and genes per cell are the numbers R gives for the same object."""
    ref = pd.read_csv(DATA / f"{name}.R_cells.csv", index_col=0)
    x, obs, var, obsm, notes = R.read_seurat(DATA / f"{name}.rds")
    got = pd.DataFrame({"csum": np.asarray(x.sum(1)).ravel(), "nnz": np.asarray((x > 0).sum(1)).ravel()}, index=obs.index)
    got = got.loc[ref.index]
    assert np.allclose(got.csum, ref.csum)
    assert (got.nnz.to_numpy() == ref.nnz.to_numpy()).all()
    if name.startswith("pbmc"):
        assert {"X_pca", "X_tsne"} <= set(obsm) and "groups" in obs
    if name == "pbmc_small_sct_adt":
        assert any("'SCT'" in n for n in notes)  # raw RNA counts used, not SCT values
    if name == "pbmc_small_v5split":
        assert any("joined" in n for n in notes)


def test_plain_reasons(tmp_path):
    with pytest.raises(S.SingleCellError, match="nothing"):
        R.detect(tmp_path / "missing.h5ad")
    (tmp_path / "x.csv").write_text("a,b\n")
    with pytest.raises(S.SingleCellError, match="can't be opened"):
        R.detect(tmp_path / "x.csv")
    (tmp_path / "empty").mkdir()
    with pytest.raises(S.SingleCellError, match="no single-cell counts"):
        R.detect(tmp_path / "empty")


def test_seurat_names_set_with_renameidents():
    """RenameIdents() keeps the names only in the active identities: they come across cell by cell and are the cell types."""
    ref = pd.read_csv(DATA / "renamed_idents.R_idents.csv", index_col=0, dtype=str)
    _, sc, notes, _ = opened(DATA / "renamed_idents.rds")
    assert S.guess_roles(sc.obs)["celltype"] == S.IDENTS
    got = pd.Series(S.text(sc.obs[S.IDENTS]).to_numpy(), index=sc.barcodes.to_numpy())
    assert (got.loc[ref.index] == ref["ident"]).all()
    assert (S.text(sc.obs["seurat_clusters"]).to_numpy() == ref["cluster"].loc[got.index].to_numpy()).all()
    assert any(S.IDENTS in n for n in notes)


def test_seurat_names_in_a_column_with_an_unusual_name():
    _, sc, _, _ = opened(DATA / "names_in_odd_column.rds")
    assert S.guess_roles(sc.obs)["celltype"] == "my_groups"
    assert S.IDENTS not in sc.obs  # the active identities are the clusters, which the table has


def test_seurat_with_cluster_numbers_only():
    _, sc, _, _ = opened(DATA / "numbers_only.rds")
    assert S.guess_roles(sc.obs)["celltype"] == "seurat_clusters" and S.IDENTS not in sc.obs
    assert not S.has_names(sc.obs["seurat_clusters"])


def test_names_before_numbers():
    n = 60
    cl = np.tile(["0", "1", "2"], n // 3)
    names = np.tile(["T cell", "B cell", "T cell"], n // 3)
    obs = pd.DataFrame({"cell_type": cl, "seurat_clusters": cl, "sample": np.repeat(["E45", "Imp"], n // 2)})
    assert S.guess_roles(obs)["celltype"] == "cell_type"
    assert S.guess_roles(obs.assign(cluster_name=names))["celltype"] == "cluster_name"
    assert S.guess_roles(obs.assign(mine=names))["celltype"] == "mine"
    assert S.guess_roles(obs.assign(mine=np.repeat(["a", "b"], n // 2)))["celltype"] == "cell_type"  # does not follow the clusters
    assert S.has_names(pd.Series(["0", "1", "Stroma"])) and not S.has_names(pd.Series(["c1", "Cluster 2", "0.1"]))


@pytest.mark.parametrize("name,column,warns", [("renamed_idents", S.IDENTS, False), ("numbers_only", "seurat_clusters", True)])
def test_open_page_picks_the_names(name, column, warns, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from labseq import ui

    monkeypatch.setattr(ui, "path_input", lambda *a, **k: str(DATA / f"{name}.rds"))  # undone after the test
    page = """
import streamlit as st
from labseq.core.workspace import Workspace
from labseq.modules import sc_import as M
ws = st.session_state.setdefault("ws", Workspace())
M.MODULE.render(ws)
"""
    at = AppTest.from_string(page, default_timeout=120).run()
    assert not at.exception
    box = next(s for s in at.selectbox if s.label == "Cell type")
    assert box.value == column
    assert any("cluster numbers, not names" in i.value for i in at.info) == warns
