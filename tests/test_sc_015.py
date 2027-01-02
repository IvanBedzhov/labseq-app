"""New in 0.15.0: one sample per group, signalling per group and by pathway, pseudotime start and islands, metabolism, co-expression modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sc_madeup as EX
import scipy.sparse as sp

from labseq import sc_signal_plots as Q
from labseq.analysis import sc_modules as M
from labseq.analysis import sc_prepare as P
from labseq.analysis import sc_signals as G
from labseq.analysis import singlecell as A
from labseq.core import singlecell as C


@pytest.fixture(scope="module")
def sd(tmp_path_factory):
    X, obs, genes, xy, _ = EX.simulate(n_cells=3000)
    return C.load(C.scan(EX.write(tmp_path_factory.mktemp("v15") / "sim.h5ad", X, obs, genes, xy)))


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """Two samples, no condition column (like a facility file with only orig.ident)."""
    import anndata as ad

    X, obs, genes, xy, truth = EX.simulate(n_cells=3000)
    p = EX.write(tmp_path_factory.mktemp("bare") / "two.h5ad", X, obs, genes, xy)
    a = ad.read_h5ad(p)
    a = a[a.obs["sample"].isin(["WT1", "KO1"])].copy()
    a.obs = pd.DataFrame({"cell_type": a.obs["cell_type"].astype(str), "orig.ident": a.obs["sample"].astype(str).map({"WT1": "E45", "KO1": "Imp"})}, index=a.obs_names)
    a.write_h5ad(p)
    return C.load(C.scan(p)), truth


# ------------------------------------------------------------------------- one sample per group


def test_one_sample_per_group_gives_changes_without_p_values(bare):
    from labseq.analysis.deseq import DESettings

    sd, truth = bare
    assert sd.levels("sample") == ["E45", "Imp"] and not (sd.reference and sd.target and len(set(sd.groups())) > 2)
    C.samples_as_groups(sd)
    assert list(sd.groups()) == ["E45", "Imp"]
    r = A.compare_groups(sd, A.Comparison("condition", ["Imp"], ["E45"], per_type=True), DESettings("condition", "Imp", "E45"))
    assert r.untested
    t = r.results["Nascent mesoderm"].table
    assert t["padj"].isna().all() and t["pvalue"].isna().all()
    true = pd.Series(truth["changed"]["Nascent mesoderm"])
    assert np.corrcoef(t["log2FoldChange"].reindex(true.index).fillna(0), true)[0, 1] > 0.6


# ------------------------------------------------------------------------- signalling


def test_pairs_are_sorted_into_pathways():
    assert G.pathway("Wnt3a", "Fzd1_Lrp6") == "Wnt" and G.pathway("DLL1", "NOTCH1") == "Notch" and "BMP" in G.pathway("Bmp4", "Bmpr1a_Bmpr2")
    assert "FGF" in G.pathway("Fgf8", "Fgfr1") and G.pathway("Abc1", "Xyz2") == G.OTHER


def test_each_group_is_paired_only_with_itself(sd):
    both = G.run(sd, "celltype", "condition", perms=0)
    assert list(both.sets) == sd.levels("condition") and both.by == "condition"
    wt = (sd.column("condition") == "WT").to_numpy()
    alone = P.signalling(sd, "celltype", wt, perms=0)
    pd.testing.assert_frame_equal(both.sets["WT"].table.reset_index(drop=True), alone.table.reset_index(drop=True))
    t = G.with_pathway(alone.table)
    n, w = G.matrices(t, alone.groups)
    assert n.to_numpy().sum() == len(t) and w.to_numpy().sum() == pytest.approx(t["strength"].sum())
    sends, receives = G.by_pathway(t, alone.groups)
    assert sends.to_numpy().sum() == receives.to_numpy().sum() == len(t)


def test_difference_of_a_run_with_itself_is_zero_and_uses_real_means(sd):
    r = G.run(sd, "celltype", "condition", perms=0)
    a, b = r.sets["WT"], r.sets["KO"]
    d, _ = G.difference(a, a, a.table, a.table)
    assert (d.to_numpy() == 0).all()
    x = G.pair_difference(a.table, b.table, a, b)
    k = x[x["only_in"] == "a"].head(20)  # below the limit in KO, but not zero there
    assert len(k) and (k["strength_b"] > 0).any()


def test_network_names_stay_inside_and_moved_types_stay_moved(sd):
    r = G.run(sd, "celltype", perms=0)
    s = r.sets[G.ALL_CELLS]
    n, _ = G.matrices(s.table, s.groups)
    sc = Q.network_scene({"": n}, {}, at={s.groups[0]: (0.5, 0.5)}, dots={"": pd.Series(s.cells)})
    xs = [t["x"] for t in sc.texts]
    assert min(xs) >= 0 and max(xs) <= sc.width
    few = Q.network_scene({"": n}, {}, focus=s.groups[1], direction="send", lowest=1)
    assert len(few.lines) + len(few.areas) < len(Q.network_scene({"": n}, {}, lowest=1).lines) + len(Q.network_scene({"": n}, {}, lowest=1).areas)


# ------------------------------------------------------------------------- pseudotime


def _line():
    """Three groups in a row that touch, and one far away. Returns (graph, labels, position)."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 30, 900))
    x = np.r_[x, rng.uniform(100, 110, 300)]
    lab = np.array(["a"] * 300 + ["b"] * 300 + ["c"] * 300 + ["far"] * 300)
    xy = np.column_stack([x, rng.normal(0, 0.2, len(x))])
    _, nn = cKDTree(xy).query(xy, 16)
    k = 15
    return sp.csr_matrix((np.ones(k * len(x)), nn[:, 1:].ravel(), np.arange(0, k * len(x) + 1, k)), shape=(len(x),) * 2), lab, x


def test_islands_and_main_path():
    g, lab, x = _line()
    links = P.group_links(g, lab, ["a", "b", "c", "far"])
    assert links.loc["a", "b"] > P.LINKED / 2 and links.loc["a", "c"] == 0 and links.loc["a", "far"] == 0
    assert P.islands(links, 0.01) == [["a", "b", "c"], ["far"]]
    pt = P.Pseudotime(x / x.max(), "t", "a", ["a", "b", "c", "far"], "", links, "", "t")
    assert P.main_path(pt, lab, 0.01) == [("a", "b"), ("b", "c")]


def test_start_cell_is_at_the_end_or_in_the_middle_never_a_stray():
    g, lab, x = _line()
    lab = lab.copy()
    lab[880] = "a"  # a stray cell of the start group at the other end
    use = lab != "far"
    h = g[use][:, use]
    first = P.start_cell(x[use], lab[use], "a", h)
    assert x[use][first] < 1.5 and first != 880
    mid = P.start_cell(x[use], lab[use], "b", h)
    assert 13 < x[use][mid] < 17


# ------------------------------------------------------------------------- metabolism


def test_metabolic_pathways_have_names_genes_and_their_own_correction(sd):
    sets = A.metabolic_sets()
    assert len(sets) >= 20 and sets[0]["id"] == "h_glycolysis" and all(s["up"]["mouse"] and s["up"]["human"] and s["ref"] and s["what"] for s in sets)
    m = A.type_means(sd)
    a = pd.Series(m.mean.to_numpy() @ (m.n / m.n.sum()).to_numpy(), index=m.mean.index)
    names = {s["name"] for s in sets if s["id"].startswith("m_")}
    assert not names & set(A.all_scores(sd, m, a))
    t, used = A.metabolic_activity(sd, m, a)
    assert set(t.index) <= set(used["pathway"]) and len(used) == len(sets)


# ------------------------------------------------------------------------- co-expression modules


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """2,400 cells of one type and 1,200 of another, 4 samples: two programmes of 60 genes vary from cell to cell in type A, the first is higher in KO;
    a third group of genes only differs between the samples."""
    import anndata as ad

    rng = np.random.default_rng(5)
    n, genes = 3600, 900
    typ = np.array(["A"] * 2400 + ["B"] * 1200)
    smp = np.array([f"{c}{i}" for c in ("WT", "KO") for i in (1, 2)])[np.arange(n) % 4]
    base = rng.normal(0.3, 0.8, genes)
    e = np.tile(base, (n, 1))
    p1, p2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    isa = typ == "A"
    e[np.ix_(isa, range(60))] += 0.9 * p1[isa, None] + 0.8 * np.char.startswith(smp[isa], "KO")[:, None]
    e[np.ix_(isa, range(60, 120))] += 0.9 * p2[isa, None]
    e[np.ix_(np.isin(smp, ["WT1", "KO1"]), range(120, 180))] += 1.0
    e[np.ix_(~isa, range(300, 340))] += 2.0
    mu = np.exp(e)
    mu = mu / mu.sum(axis=1, keepdims=True) * rng.lognormal(np.log(4000), 0.3, n)[:, None]
    X = sp.csr_matrix(rng.poisson(mu).astype(np.float32))
    obs = pd.DataFrame({"cell_type": typ, "sample": smp, "condition": [s[:2] for s in smp]}, index=[f"c{i}" for i in range(n)])
    a = ad.AnnData(X, obs=obs, var=pd.DataFrame(index=[f"Gene{i}" for i in range(genes)]))
    p = tmp_path_factory.mktemp("wg") / "planted.h5ad"
    a.write_h5ad(p)
    d = C.load(C.scan(p))
    return d, M.run(d, "celltype", "A", size=25, n_genes=600, min_size=20)


def test_groups_of_cells_share_no_cell_and_no_sample(planted):
    d, r = planted
    mc = M.metacells(d, (d.column("celltype") == "A").to_numpy())
    assert mc.cells == len(mc.sample) * 25 <= 2400 and set(mc.sample) == {"WT1", "WT2", "KO1", "KO2"}
    c = mc.centred()
    by = c.T.groupby(mc.sample).mean().T
    assert np.allclose(by.sub(by.mean(axis=1), axis=0), 0, atol=1e-9)
    with pytest.raises(ValueError, match="groups of 200"):
        M.metacells(d, (d.column("celltype") == "B").to_numpy(), size=200)


def test_planted_programmes_are_found_and_sample_differences_are_not(planted):
    _, r = planted
    g = r.res.genes.set_index("gene_id")["module"]
    found = []
    for a, b in ((0, 60), (60, 120)):
        m = g.reindex([f"Gene{i}" for i in range(a, b)]).dropna()
        m = m[m > 0]
        top = m.mode()[0]
        assert (m == top).mean() > 0.9 and len(m) > 45, (a, m.value_counts())
        found.append(top)
        assert sum(int(x[4:]) in range(a, b) for x in r.hubs(top)) >= 23
    assert found[0] != found[1]
    # genes that only differ between the samples are no module of their own: they sit with the genes that do nothing
    ids = [f"Gene{i}" for i in range(120, 180)]
    with_them = g[g == g.reindex(ids).dropna().mode()[0]].index
    assert sum(x in ids for x in with_them) < 0.3 * len(with_them)


def test_modules_compared_on_replicates(planted):
    d, r = planted
    means = A.type_means(d)
    reps, t = M.compare(r, d, means, means.per_type()["A"])
    g = r.res.genes.set_index("gene_id")["module"]
    up, flat = r.res.label(g["Gene0"]), r.res.label(g["Gene70"])
    sign = 1 if d.target == "KO" else -1
    assert sign * t.loc[up, "difference"] > 0.3 and t.loc[up, "padj"] < 0.05 and abs(t.loc[flat, "difference"]) < 0.1
    assert (reps.groupby("group").size() == 4).all()


def test_real_modules_are_found_again_and_noise_is_not_preserved(planted):
    d, r = planted
    chk = M.stability(r, d.groups())
    g = r.res.genes.set_index("gene_id")["module"]
    real = [r.res.label(g["Gene0"]), r.res.label(g["Gene70"])]
    assert chk.attrs["by_sample"] and chk.loc[real, "found again"].all() and (chk.loc[real, "overlap"] > 2 * chk.loc[real, "chance"]).all()
    names = d.gene_names
    again = M.preserved(r, r.values, names, perms=50)
    assert (again.loc[real, "z"] > 10).all()
    b = M.metacells(d, (d.column("celltype") == "B").to_numpy())
    other = M.preserved(r, b.centred(), b.names, perms=50)
    assert (other.loc[real, "z"].abs() < 4).all()


def test_module_page_every_view_and_project(planted, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from labseq import scprep_ui as PU
    from labseq import ui
    from labseq.app import workspace

    d, r = planted
    ws = workspace()
    old = dict(ws.chrom), ws.assay
    ws.chrom.clear()
    d.label = "planted"
    ws.place(d, True)
    PU.kept(d)["modules"] = {"A (Cell type)": r}
    monkeypatch.setattr(ui, "gene_set_picker", lambda *a, **k: ("Test sets", {"Programme one": [f"Gene{i}" for i in range(40)], "Nothing": [f"Gene{i}" for i in range(500, 540)]}))
    page = """
from labseq import style, ui
from labseq.app import workspace
from labseq.modules.sc_wgcna import MODULE
ws = workspace(); ws.assay = "scrna"; style.use(ws.style)
ui.safe_render(MODULE, ws)
"""
    try:
        at = AppTest.from_string(page, default_timeout=300).run()
        for v in ("Hub genes", "Where", "Between groups", "Pathways", "Can I trust them?"):
            at.segmented_control(key="scwg_view").set_value(v).run()
            assert not at.exception, (v, at.exception)
            if v == "Pathways":
                at.button(key="scwg_go_run").click().run()
                assert not at.exception and at.get("plotly_chart")
                lab = r.res.label(r.res.genes.set_index("gene_id")["module"]["Gene0"])
                assert r.go["Test sets"][lab].iloc[0]["term"] == "Programme one" and r.go["Test sets"][lab].iloc[0]["padj"] < 1e-6
        at.button(key="scwg_ogo").click().run()
        assert not at.exception and r.other
        from labseq import project
        from labseq.core.workspace import Workspace

        new = Workspace()
        (tmp_path / "p.iblab").write_bytes(project.dump(ws))
        project.load(new, tmp_path / "p.iblab")
        back = PU.kept(next(iter(new.chrom.values())))["modules"]["A (Cell type)"]
        assert back.modules == r.modules and list(back.other) == list(r.other)
    finally:
        ws.chrom.clear()
        ws.chrom.update(old[0])
        ws.assay = old[1]
