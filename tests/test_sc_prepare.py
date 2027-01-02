"""The general single-cell calculations: quality control, Harmony, views, stability, naming, pseudotime, signalling.

Made-up cells with known answers. The steps that need the Scanpy add-on are skipped when it is not installed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sc_madeup as EX
import scipy.sparse as sp

from labseq import addons
from labseq.analysis import sc_prepare as P
from labseq.core import singlecell as C


@pytest.fixture(scope="module")
def sd(tmp_path_factory):
    X, obs, genes, xy, _ = EX.simulate(n_cells=3000)
    p = EX.write(tmp_path_factory.mktemp("prep") / "sim.h5ad", X, obs, genes, xy)
    d = C.load(C.scan(p))
    d._X = X  # noqa: SLF001 - the counts as made, for checking
    return d


def scanpy_or_skip():
    """The add-on from the user's folder (the tests give each test its own empty one) or from LABSEQ_TEST_ADDON."""
    import os
    import sys
    from pathlib import Path

    for p in (os.environ.get("LABSEQ_TEST_ADDON"), str(Path.home() / ".labseq" / "addons" / addons.folder("scanpy").name)):
        if p and Path(p).is_dir() and p not in sys.path:
            sys.path.append(p)
    if not addons.available("scanpy"):
        pytest.skip("the Scanpy add-on is not installed here")


def test_qc_numbers_match_a_direct_count(sd):
    qc = P.qc_table(sd)
    X = sd._X.tocsr()
    assert np.allclose(qc["counts"], np.asarray(X.sum(axis=1)).ravel())
    assert np.array_equal(qc["genes"], np.diff(X.indptr))
    names = pd.Index(sd.gene_names.astype(str))
    mt = names.str.startswith("mt-")
    assert mt.sum() == 2 == qc.attrs["mito_genes"]
    want = 100 * np.asarray(X[:, np.flatnonzero(mt)].sum(axis=1)).ravel() / np.asarray(X.sum(axis=1)).ravel()
    assert np.allclose(qc["pct_mito"], want)


def test_limits_catch_planted_bad_cells():
    rng = np.random.default_rng(0)
    n = 2000
    qc = pd.DataFrame({"counts": rng.lognormal(8, 0.3, n), "genes": rng.lognormal(7, 0.25, n), "pct_mito": rng.gamma(4, 0.5, n), "pct_ribo": 10.0})
    qc.loc[:9, "counts"] = 20.0  # empty droplets
    qc.loc[10:19, "pct_mito"] = 40.0  # broken cells
    lim = P.suggest_limits(qc)
    why = P.keep_cells(qc, lim)
    assert why.loc[:9, "few reads"].all() and why.loc[10:19, "high mito"].all()
    assert why["keep"].sum() >= n - 20 - 10  # almost nothing else goes
    assert (lim[["min_counts", "min_genes"]] >= 0).all().all()


def test_otsu_splits_two_groups():
    rng = np.random.default_rng(1)
    v = np.r_[rng.normal(0.1, 0.03, 900), rng.normal(0.6, 0.05, 100)]
    assert 0.2 < P.otsu(v) < 0.5


def test_harmony_mixes_batches_and_keeps_cell_types():
    rng = np.random.default_rng(2)
    types = rng.integers(0, 3, 1500)
    batch = rng.integers(0, 2, 1500)
    centre = rng.normal(0, 4, (3, 10))
    Z = centre[types] + rng.normal(0, 0.5, (1500, 10)) + np.where(batch[:, None] == 1, 3.0, 0.0)  # batch 1 is moved

    def mixing(M):  # share of the 20 nearest cells that are from the other batch
        from scipy.spatial import cKDTree
        _, nn = cKDTree(M).query(M, 21)
        return float((batch[nn[:, 1:]] != batch[:, None]).mean())

    def purity(M):
        from scipy.spatial import cKDTree
        _, nn = cKDTree(M).query(M, 21)
        return float((types[nn[:, 1:]] == types[:, None]).mean())

    H = P.harmony(Z, batch.astype(str), seed=0)
    assert mixing(Z) < 0.05 and mixing(H) > 0.35
    assert purity(H) > 0.97


def test_naming_by_gene_lists_and_by_reference(sd):
    lists = {t: v[2].split()[:6] for t, v in EX.TYPES.items()}
    col = sd.roles["celltype"]
    scores, best, found = P.name_by_lists(sd, col, lists)
    assert (best["best"] == best.index).all()
    assert not any(found["missing"].values())
    ref = P.reference_profiles(sd, col)
    _, best2, n = P.name_by_reference(sd, col, ref)
    assert (best2["best"] == best2.index).all() and n >= 50
    new = P.apply_names(sd, col, {"Epiblast": "Epi"}, "test names")
    assert set(sd.obs[new].dropna().unique()) >= {"Epi", "cluster Primitive streak"}
    sd.obs.pop(new)
    assert P.parse_lists("T cells: Cd3e, Cd3d\nno colon\nB: Cd19") == {"T cells": ["Cd3e", "Cd3d"], "B": ["Cd19"]}


def test_signalling_finds_a_planted_pair_and_autocrine(sd):
    lr = P.pairs("mouse")
    assert len(lr) > 3000 and lr["ligand"].str.contains("_").sum() + lr["receptor"].str.contains("_").sum() > 0
    col = sd.roles["celltype"]
    for which in ("all", "between", "within"):
        sig = P.signalling(sd, col, perms=50, which=which)
        t = sig.table
        if which == "between":
            assert (t["sender"] != t["receiver"]).all()
        elif which == "within":
            assert (t["sender"] == t["receiver"]).all() and len(t)
        else:
            assert set(t["kind"]) == {"between cell types", "within one cell type (autocrine)"}
        assert ((t["ligand_pct"] >= 10) & (t["receptor_pct"] >= 10)).all()
    # strength is (ligand mean in senders + receptor mean in receivers) / 2
    row = sig.table.iloc[0]
    if "_" not in row["ligand"] + row["receptor"]:
        lab = sd.column(col).to_numpy()
        names = sd.gene_names.astype(str)
        li = names.index[names == row["ligand"]][0]
        ri = names.index[names == row["receptor"]][0]
        want = (sd.expr(li)[lab == row["sender"]].mean() + sd.expr(ri)[lab == row["receiver"]].mean()) / 2
        assert row["strength"] == pytest.approx(want, rel=1e-4)


def test_compare_signalling_uses_animals(sd):
    sig = P.signalling(sd, sd.roles["celltype"], perms=0)
    out = P.compare_signalling(sd, sig, "condition", "KO", "WT")
    assert out["animals KO"].max() == 3 and out["animals WT"].max() == 3
    assert out["pvalue"].notna().any()


def test_trends_bin_the_pseudotime(sd):
    pt = np.linspace(0, 1, sd.n_cells)
    g = sd.gene_names.index[0]
    t = P.trends(sd, pt, [g], bins=10)
    assert len(t) == 10 and t["cells"].sum() == sd.n_cells
    e = sd.expr(g)
    assert t.iloc[0]["mean"] == pytest.approx(e[pt < 0.1].mean(), rel=1e-5)


def test_view_adds_and_never_replaces(sd):
    scanpy_or_skip()
    before = {k: v.copy() for k, v in sd.embeddings.items()}
    cols = list(sd.obs.columns)
    mask = sd.column(sd.roles["celltype"]).to_numpy() != "Primordial germ cells"
    v = P.prepare(sd, mask, P.PrepSettings(resolutions=(0.5,), n_hvg=500, n_pcs=15), "Without PGCs")
    for k, x in before.items():
        assert np.array_equal(x, sd.embeddings[k])
    assert list(sd.obs.columns[:len(cols)]) == cols
    assert np.isnan(sd.embeddings[v.umap][~mask]).all() and np.isfinite(sd.embeddings[v.umap][mask]).all()
    c = sd.obs[v.clusters[0.5]]
    assert c[~mask].isna().all() and c[mask].notna().all()
    from sklearn.metrics import adjusted_rand_score
    assert adjusted_rand_score(sd.column(sd.roles["celltype"])[mask], c[mask]) > 0.3
    s = P.stability(sd, v, 0.5, runs=3)
    assert s.table["jaccard"].between(0, 1).all() and s.moves.shape[0] == len(s.table)
    v2 = P.prepare(sd, mask, P.PrepSettings(resolutions=(0.5,), n_hvg=500, n_pcs=15, batch=None), "Without PGCs")
    assert v2.name == "Without PGCs 2"
    P.drop_view(sd, v2.name)
    assert v2.umap not in sd.embeddings and P.view(sd, v2.name) is None


def test_pseudotime_starts_at_the_start(sd):
    scanpy_or_skip()
    col = sd.roles["celltype"]
    v = P.views(sd)[0] if P.views(sd) else P.prepare(sd, np.ones(sd.n_cells, bool), P.PrepSettings(resolutions=(0.5,)), "All")
    pt = P.pseudotime(sd, v.pcs, col, ["Epiblast", "Primitive streak"], "Epiblast", "test")
    lab = sd.column(col).to_numpy()
    assert np.nanmin(pt.values[lab == "Epiblast"]) == 0
    assert np.isnan(pt.values[~np.isin(lab, ["Epiblast", "Primitive streak"])]).all()


# --------------------------------------------------------------------------- the pages

PAGE = '''
from labseq import ui, style
from labseq.app import workspace
from labseq.modules.{m} import MODULE
ws = workspace(); ws.assay = "scrna"; style.use(ws.style)
ui.safe_render(MODULE, ws)
'''
PAGES = ["sc_qc", "sc_clusters", "sc_naming", "sc_pseudotime", "sc_signalling", "sc_wgcna"]


@pytest.fixture
def ws(sd):
    from labseq.app import workspace

    w = workspace()
    for box in (w.chrom, w.results, w.report, w.cache):
        box.clear()
    sd.label = "sim"
    w.place(sd, True)
    before = w.assay
    yield w
    w.assay = before
    for box in (w.chrom, w.results, w.report, w.cache):
        box.clear()


def run(m, at=None):
    from streamlit.testing.v1 import AppTest

    at = at or AppTest.from_string(PAGE.format(m=m), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    return at


def _text(at) -> str:
    return " ".join(str(x.value) for x in [*at.markdown, *at.caption, *at.info, *at.warning])


@pytest.mark.parametrize("m", PAGES)
def test_pages_draw_before_anything_is_made(ws, m):
    run(m)


def test_qc_page_keeps_cells_and_never_deletes(ws, sd):
    n = sd.n_cells
    at = run("sc_qc")
    assert "already filtered" in _text(at)
    at.toggle(key="scqc_extra").set_value(True)
    at = run("sc_qc", at)
    at.button(key="scqc_use").click()
    at = run("sc_qc", at)
    keep = sd.__dict__["prep"]
    assert keep["cells"].sum() > 0.9 * n and sd.n_cells == n
    assert set(sd.obs[keep["column"]].unique()) <= {"passed", "removed"}


def test_naming_and_signalling_pages_with_results(ws, sd):
    at = run("sc_naming")
    at.selectbox(key="scnm_col").set_value("celltype")
    at.text_area(key="scnm_lists").input("\n".join(f"{t}: {' '.join(v[2].split()[:5])}" for t, v in EX.TYPES.items()))
    at = run("sc_naming", at)
    at.button(key="scnm_go").click()
    at = run("sc_naming", at)
    assert at.dataframe or at.get("arrow_data_frame")
    at.button(key="scnm_ok").click()
    at = run("sc_naming", at)
    assert any(c.endswith("named") for c in sd.obs.columns)
    at = run("sc_signalling")
    at.number_input(key="scsg_perm").set_value(20)
    at.button(key="scsg_go").click()
    at = run("sc_signalling", at)
    assert "candidate signals" in _text(at) and "WT, KO" in _text(at)  # each condition on its own
    for v in ("Sender × receiver", "Pathways", "Pairs", "Flow", "Table", "Find a gene", "Compare"):
        at.segmented_control(key="scsg_view").set_value(v)
        at = run("sc_signalling", at)
    at.segmented_control(key="scsg_dmode").set_value("Test on replicates")
    at = run("sc_signalling", at)
    at.button(key="scsg_cgo").click()
    at = run("sc_signalling", at)
    assert "Replicates:" in _text(at)


def test_pages_with_a_view_and_a_path(ws, sd):
    scanpy_or_skip()
    vw = P.views(sd)[0] if P.views(sd) else P.prepare(sd, np.ones(sd.n_cells, bool), P.PrepSettings(resolutions=(0.5, 1.0)), "All")
    P.stability(sd, vw, next(iter(vw.clusters)), runs=3)
    pt = P.pseudotime(sd, vw.pcs, sd.roles["celltype"], ["Epiblast", "Primitive streak"], "Epiblast", "test path")
    sd.__dict__["prep"].setdefault("pseudotime", {})[pt.column] = pt
    for m in PAGES:
        run(m)


# ------------------------------------------------------------------------- ambient RNA


def _soupy(rho: float, seed: int = 1):
    """Cells of 4 types, each with its own 25 marker genes, plus soup (the mixture of all cells) at share ``rho``."""
    rng = np.random.default_rng(seed)
    n_genes, n_types, per = 600, 4, 400
    base = rng.gamma(0.6, 1.0, n_genes)
    prof = np.tile(base, (n_types, 1))
    for t in range(n_types):
        prof[t, 100 + 25 * t: 125 + 25 * t] *= 60  # markers
        prof[t, [j for u in range(n_types) if u != t for j in range(100 + 25 * u, 125 + 25 * u)]] *= 0.0  # off elsewhere
    prof /= prof.sum(1, keepdims=True)
    soup = prof.mean(0)
    cl = np.repeat(np.arange(n_types), per)
    N = rng.integers(2000, 6000, len(cl))
    lam = (1 - rho) * prof[cl] * N[:, None] + rho * soup[None, :] * N[:, None]
    X = sp.csr_matrix(rng.poisson(lam).astype(np.float32))
    return X, cl, soup, prof


@pytest.mark.parametrize("rho", [0.02, 0.1, 0.2])
def test_ambient_estimate_finds_the_planted_contamination(rho):
    X, cl, soup, _ = _soupy(rho)
    sp_ = P.Soup(pd.DataFrame({"s1": soup}), {"s1": 5000})
    a = P.ambient_from(X, cl, np.full(X.shape[0], "s1", dtype=object), sp_, pd.Series([f"g{i}" for i in range(X.shape[1])]))
    assert a.used["s1"] >= 10
    assert abs(a.rho["s1"] - rho) < 0.35 * rho + 0.005, a.rho["s1"]


def test_ambient_subtraction_removes_the_soup_and_keeps_whole_counts():
    rho = 0.15
    X, cl, soup, prof = _soupy(rho)
    Y = P.subtract_ambient(X, np.full(X.shape[0], rho), soup)
    assert (Y.data >= 0).all() and np.allclose(Y.data, np.round(Y.data))
    removed = 1 - Y.sum(1).A1 / X.sum(1).A1
    assert abs(np.median(removed) - rho) < 0.01
    # a marker of type 0 is (almost) gone from the other types, and stays in type 0
    g = list(range(100, 125))
    other = cl != 0
    assert Y[other][:, g].sum() < 0.2 * X[other][:, g].sum()
    assert Y[~other][:, g].sum() > 0.9 * X[~other][:, g].sum()
