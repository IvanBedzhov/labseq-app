"""Single-cell pages: known answers on made-up embryos, no answers where nothing was put in, and files of every shape."""

import copy
import re

import numpy as np
import pandas as pd
import pytest
import sc_madeup as EX
import scipy.sparse as sp

from labseq import references as RF
from labseq import scui as SU
from labseq.analysis import singlecell as A
from labseq.analysis.deseq import DESettings
from labseq.core import singlecell as C

SET = DESettings("condition", "WT", "KO", alpha=0.05, lfc_threshold=0.5, shrink=False)
KO_WT = A.Comparison("condition", ["KO"], ["WT"], per_type=True)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    X, obs, genes, xy, truth = EX.simulate()
    p = EX.write(tmp_path_factory.mktemp("sc") / "sim.h5ad", X, obs, genes, xy)
    return p, X, obs, genes, truth


@pytest.fixture
def sd(sim):
    d = C.load(C.scan(sim[0]))
    d.ko_gene = "Eomes"
    return d


@pytest.fixture
def m(sd):
    return A.type_means(sd)


@pytest.fixture
def null(tmp_path):
    """WT and 'KO' that do not differ, three times."""
    out = []
    for seed in (1, 2, 3):
        X, obs, genes, xy, _ = EX.simulate(6000, effect=False, seed=seed)
        out.append(C.load(C.scan(EX.write(tmp_path / f"n{seed}.h5ad", X, obs, genes, xy))))
    return out


def avg(sd, m):
    return pd.Series(m.mean.to_numpy() @ (m.n / m.n.sum()).to_numpy(), index=m.mean.index)


# --------------------------------------------------------------------------- the file is used as it is


def test_values_and_labels_are_those_of_the_file(sim, sd):
    import anndata as ad

    before = sim[0].stat().st_mtime_ns
    a = ad.read_h5ad(sim[0])
    assert sd.roles == {"celltype": "cell_type", "condition": "condition", "sample": "sample"}
    assert (sd.reference, sd.target) == ("WT", "KO") and sd.organism == "mouse"
    assert sd.levels("celltype") == list(a.obs["cell_type"].cat.categories)  # the file's order
    for g in ("Eomes", "Sox2", "Actb"):
        np.testing.assert_allclose(sd.expr(g), a[:, g].X.toarray().ravel(), rtol=1e-6)
        np.testing.assert_array_equal(sd.expr(g, "layers/counts"), a[:, g].layers["counts"].toarray().ravel())
    np.testing.assert_array_equal(sd.embeddings["X_umap"], a.obsm["X_umap"])
    assert sim[0].stat().st_mtime_ns == before


def test_means_pseudobulk_and_shares_match_a_direct_calculation(sim, sd, m):
    _, X, obs, genes, _ = sim
    at = ((obs["cell_type"] == "Epiblast") & (obs["sample"] == "KO2")).to_numpy()
    j = genes.index("Sox2")
    assert m.mean.loc["Sox2", ("Epiblast", "KO2")] == pytest.approx(sd.expr("Sox2")[at].mean(), rel=1e-5)
    assert m.frac.loc["Sox2", ("Epiblast", "KO2")] == pytest.approx((X[at][:, [j]].toarray() > 0).mean())
    pb = A.pseudobulk(sd)
    np.testing.assert_array_equal(pb.counts["Epiblast"]["KO2"].to_numpy(), np.asarray(X[at].sum(axis=0)).ravel())
    share = A.composition(pb.cells)
    assert share.loc["KO2", "Epiblast"] == pytest.approx(at.sum() / (obs["sample"] == "KO2").sum())


# --------------------------------------------------------------------------- known answers


def test_finds_the_genes_that_were_changed(sim, sd):
    truth = sim[4]["changed"]
    r = A.compare_groups(sd, KO_WT, SET)
    res, skipped = r.results, r.skipped
    assert "Primordial germ cells" in skipped and "20 cells" in skipped["Primordial germ cells"]
    hit = {t: set(r.table.index[(r.table["padj"] < 0.05) & (r.table["log2FoldChange"].abs() >= 0.5)]) for t, r in res.items()}
    assert len(hit["Nascent mesoderm"] & set(truth["Nascent mesoderm"])) > 0.9 * len(truth["Nascent mesoderm"])
    assert len(hit["Nascent mesoderm"] - set(truth["Nascent mesoderm"]) - {"Eomes"}) < 10
    lfc = res["Nascent mesoderm"].table["log2FoldChange"]
    t = pd.Series(truth["Nascent mesoderm"])
    assert np.corrcoef(lfc[t.index], t)[0, 1] > 0.95 and abs((lfc[t.index] - t).median()) < 0.15
    for quiet in ("Visceral endoderm", "Extraembryonic ectoderm"):
        assert len(hit[quiet] - {"Eomes"}) <= 3


def test_nothing_is_found_where_nothing_was_changed(null):
    genes = types = shares = cycle = 0
    for sd in null:
        m = A.type_means(sd)
        pb = A.pseudobulk(sd)
        res = A.compare_groups(sd, KO_WT, SET).results
        genes += sum(int(((r.table["padj"] < 0.05) & (r.table["log2FoldChange"].abs() >= 0.5)).sum()) for r in res.values())
        types += len(res)
        shares += int((A.share_test(A.composition(pb.cells), sd.groups(), "WT", "KO")["padj"] < 0.05).sum())
        a = avg(sd, m)
        cyc = A.cycling_test(sd, A.phase_shares(sd, A.cell_cycle(sd, a)["phase"].to_numpy()))
        cycle += int((cyc["padj"] < 0.05).sum())
        hits = [(k, t) for k, r in A.all_scores(sd, m, a).items() for t in r.table.index[(r.table["padj"] < 0.05) & (r.table["random"] < 0.05)]]
        assert len(hits) <= 2, hits
    assert genes <= 3 * types / 6 + 5 and shares <= 1 and cycle <= 1, (genes, shares, cycle)


def test_ko_check_shares_and_cell_cycle(sim, sd, m):
    pb = A.pseudobulk(sd)
    _, t = A.ko_check(sd, pb, m, "Eomes")
    assert "lost" in " ".join(t.set_index("Cell type").loc["Primitive streak"].astype(str))
    s = A.share_test(A.composition(pb.cells), sd.groups(), "WT", "KO")
    assert s.loc["Nascent mesoderm", "padj"] < 0.05 and s.loc["Visceral endoderm", "padj"] > 0.05
    cc = A.cell_cycle(sd, avg(sd, m))
    assert (cc["phase"].to_numpy() == sim[2]["true_phase"].to_numpy()).mean() > 0.95
    cyc = A.cycling_test(sd, A.phase_shares(sd, cc["phase"].to_numpy()))
    assert cyc["padj"].idxmin() == "Primitive streak" and cyc.loc["Primitive streak", "padj"] < 0.05


def test_scores_wnt_only_in_the_streak_and_liver_control_silent(sd, m):
    a = avg(sd, m)
    wnt, _ = A.score_test(sd, m, A.ready_score(sd, "p_wnt"), a)[::-1]
    assert wnt.loc["Primitive streak", "padj"] < 0.05 and wnt.loc["Primitive streak", "random"] < 0.05
    liver, _ = A.score_test(sd, m, A.ready_score(sd, "control_liver"), a)[::-1]
    assert not ((liver["padj"] < 0.05) & (liver["random"] < 0.05)).any()


def test_score_of_a_cell_and_of_a_replicate_are_the_same_number(sd, m):
    a, s = avg(sd, m), A.ready_score(sd, "p_wnt")
    x = pd.Series(A.score_cells(sd, s, a)).groupby([sd.column("celltype"), sd.column("sample")]).mean()
    y = A.score_means(m, s, a)
    np.testing.assert_allclose(x.loc[y.index.to_list()].to_numpy(), y.to_numpy(), atol=1e-5)


def test_bulk_result_scores_high_in_the_right_cells(sim, sd, m):
    t = pd.Series(sim[4]["changed"]["Nascent mesoderm"])
    s = A.ScoreSet("bulk", list(t.index[t > 0]), list(t.index[t < 0]), asked=len(t))
    r, _ = A.score_test(sd, m, s, avg(sd, m))[::-1]
    assert r["times_random"].idxmax() == "Nascent mesoderm" and r.loc["Nascent mesoderm", "padj"] < 0.01


# --------------------------------------------------------------------------- the ready-made scores


def test_every_ready_score_names_its_paper():
    for s in A.ready_sets():
        r = RF.REFS.get(s["ref"])
        assert r is not None and re.match(r"10\.\d{4,9}/\S+$", r.doi), s["id"]
        assert s["name"] and s["what"] and s["version"] and s["origin"] in ("mouse", "human"), s["id"]
        for org in ("mouse", "human"):
            assert len(s["up"][org]) >= 5 or s["down"], s["id"]
    ids = {s["id"] for s in A.ready_sets()}
    assert {"tirosh_s", "tirosh_g2m", "senmayo", "p_wnt", "control_liver"} <= ids


# --------------------------------------------------------------------------- files of every shape


def _small(tmp_path, change=None, n=600, **kw):
    import anndata as ad

    X, obs, genes, xy, _ = EX.simulate(n, extra_genes=0, seed=5)
    a = ad.read_h5ad(EX.write(tmp_path / "base.h5ad", X, obs, genes, xy))
    if change:
        a = change(a) or a  # a changed copy, or changed in place
    p = tmp_path / "f.h5ad"
    a.write_h5ad(p)
    return p, a


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_same_numbers_from_sparse_and_dense_files(tmp_path, fmt):
    def change(a):
        f = {"csr": sp.csr_matrix, "csc": sp.csc_matrix, "dense": lambda x: x.toarray()}[fmt]
        a.X, a.layers["counts"] = f(a.X), f(a.layers["counts"])

    p, a = _small(tmp_path, change)
    sd = C.load(C.scan(p))
    x = a.X if fmt == "dense" else a.X.toarray()
    for i in (0, 100, a.n_vars - 1):
        np.testing.assert_allclose(sd.expr(a.var_names[i]), x[:, i], rtol=1e-6)
    assert sd.counts_key == "layers/counts"


def test_counts_in_raw_and_scaled_main_matrix(tmp_path):
    import anndata as ad

    def change(a):
        log = a.X.copy()
        a.raw = ad.AnnData(log, obs=a.obs, var=a.var)
        z = a.X.toarray()
        a = a[:, :500].copy()
        a.X = ((z - z.mean(0)) / (z.std(0) + 1e-6))[:, :500].astype(np.float32)
        return a

    p, a = _small(tmp_path, change)
    sc = C.scan(p)
    assert sc.slots["X"].kind == "scaled" and sc.values == "raw/X"  # never plots scaled values
    sd = C.load(sc)
    np.testing.assert_allclose(sd.expr("Sox2"), a.raw[:, "Sox2"].X.toarray().ravel(), rtol=1e-6)


def test_only_counts_are_normalised_for_the_plots(tmp_path):
    def change(a):
        a.X = a.layers.pop("counts")

    p, a = _small(tmp_path, change)
    sd = C.load(C.scan(p))
    assert sd.values == sd.counts_key == "X"
    x = a.X.toarray()
    np.testing.assert_allclose(sd.expr("Actb"), np.log1p(x[:, a.var_names.get_loc("Actb")] / x.sum(1) * 1e4), rtol=1e-4)


def test_no_counts_scaled_only_and_corrected_counts(tmp_path):
    p, _ = _small(tmp_path, lambda a: a.layers.pop("counts") is None)
    sd = C.load(C.scan(p))
    assert sd.counts_key is None
    with pytest.raises(ValueError, match="raw counts"):
        A.pseudobulk(sd)

    def scaled(a):
        del a.layers["counts"]
        a.X = a.X.toarray() - 1
    p, _ = _small(tmp_path, scaled)
    with pytest.raises(C.SingleCellError, match="scaled"):
        C.scan(p)

    def soup(a):
        a.layers["soupx_counts"] = a.layers.pop("counts") * 0.93
        a.layers["other"] = a.layers["soupx_counts"] * 1.1
    p, _ = _small(tmp_path, soup)
    sc = C.scan(p)
    assert sc.counts_key == "layers/soupx_counts" and "decimals" in C.decimals(sc.slots, sc.counts_key)


def test_repeated_gene_and_cell_names_missing_labels_and_no_map(tmp_path):
    def change(a):
        a.obs_names = ["AAAA"] * a.n_obs
        v = list(a.var_names)
        v[1] = v[0]
        a.var_names = v
        ct = a.obs["cell_type"].astype(object)
        ct.iloc[:5] = np.nan
        a.obs["cell_type"] = pd.Categorical(ct)
        del a.obsm["X_umap"]

    p, a = _small(tmp_path, change)
    sd = C.load(C.scan(p))
    assert sd.gene_names.index.is_unique and not sd.embeddings
    assert (sd.column("celltype") == "").sum() == 5 and "" not in sd.levels("celltype")
    assert A.type_means(sd).n.sum() == a.n_obs - 5


def test_replicates_from_cell_names_or_none(tmp_path):
    def change(a):
        num = {s: i + 1 for i, s in enumerate(sorted(a.obs["sample"].unique()))}
        a.obs_names = [n[:-1] + str(num[s]) for n, s in zip(a.obs_names, a.obs["sample"], strict=True)]
        del a.obs["sample"], a.obs["litter"]

    p, _ = _small(tmp_path, change)
    sc = C.scan(p)
    assert C.guess_roles(sc.obs)["sample"] is None
    assert C.barcode_ending(sc.barcodes).nunique() == 6
    assert any(c.level == "poor" for c in A.check_design(C.load(sc)))


def test_wrong_files_are_explained(tmp_path):
    (tmp_path / "x.h5ad").write_bytes(b"no")
    for name, msg in (("x.h5ad", "could not be opened"), ("gone.h5ad", "no file"), ):
        with pytest.raises(C.SingleCellError, match=msg):
            C.scan(tmp_path / name)
    (tmp_path / "x.rds").write_bytes(b"no")
    with pytest.raises(C.SingleCellError, match="h5ad"):
        C.scan(tmp_path / "x.rds")


# --------------------------------------------------------------------------- the design


def _levels(sd):
    return {c.level for c in A.check_design(sd)}, " ".join(c.text for c in A.check_design(sd))


def test_design_check(sd):
    lv, t = _levels(sd)
    assert "poor" not in lv and "stage is not" not in t  # the stage is in the file, the same for all
    s = sd.samples.copy()
    s["litter"] = ["a" if g == "WT" else "b" for g in s["group"]]
    C.set_samples(sd, s)
    lv, t = _levels(sd)
    assert "poor" in lv and "litter" in t
    C.set_samples(sd, s.drop(index=[s.index[0], s.index[1]]).assign(litter="a"))
    assert "poor" in _levels(sd)[0] or "care" in _levels(sd)[0]


def test_few_replicates_never_count_as_strong():
    st, _ = A.rate(2, 3, 500, True, 0.0001)
    assert st == "weak"
    assert A.rate(3, 3, 500, True, 0.0001)[0] == "strong"
    assert A.rate(3, 3, 500, False, 0.01)[0] == "weak"


# --------------------------------------------------------------------------- the pages

PAGE = '''
from labseq import ui, style
from labseq.app import workspace
from labseq.modules.{m} import MODULE
ws = workspace(); ws.assay = "scrna"; style.use(ws.style)
ui.safe_render(MODULE, ws)
'''


@pytest.fixture
def ws(sim):
    from labseq.app import workspace

    w = workspace()
    w.chrom.clear()
    w.results.clear()
    w.report.clear()
    w.cache.clear()
    d = C.load(C.scan(sim[0]))
    d.label, d.ko_gene = "sim", "Eomes"
    w.place(d, True)
    before = w.assay
    yield w
    w.assay = before  # the pages switch the shared workspace to single cell
    w.chrom.clear()
    w.results.clear()
    w.report.clear()
    w.cache.clear()


def run(m):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(PAGE.format(m=m), default_timeout=300).run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("m", ["sc_import", "sc_umap", "sc_celltypes", "sc_genes", "sc_composition", "sc_de", "sc_scores", "sc_results", "overview",
                               "report_export", "history"])
def test_pages_draw(ws, m):
    run(m)


def test_compare_button_results_page_report_and_project(ws, tmp_path):
    from labseq import project, report

    at = run("sc_de")
    at.button(key="scd_run").click().run()
    assert not at.exception, at.exception
    res = next(iter(ws.results[ws.chrom_kind("scde", ws.dataset_id("scrna"))].values()))
    assert res.per_type().loc["Nascent mesoderm", "up"] > 30
    # the views as on the bulk page: highlighted genes, heatmap, genes per replicate and one gene in every cell type
    for view, extra in (("Volcano", {"scd_dim": True}), ("MA plot", {}), ("Heatmap", {}), ("Genes", {}), ("Genes", {"scd_g_every": True})):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_string(PAGE.format(m="sc_de"), default_timeout=300)
        at.session_state["scd_view"] = view
        for k, v in extra.items():
            at.session_state[k] = v
        at.run()
        assert not at.exception, (view, at.exception)
    at = run("sc_results")
    shown = " ".join(str(x.value) for x in [*at.markdown, *at.dataframe])
    assert "Eomes" in shown and "Nascent mesoderm" in shown
    t = report.methods_text(ws)
    assert "never on single cells" in t and "PyDESeq2" in t and "propeller" in t
    # save, forget, empty the cache, open again: same results, and the cells are read from the file again
    from labseq.core.workspace import Workspace

    f = tmp_path / "p.iblabseq"
    f.write_bytes(project.dump(ws))
    new = Workspace()
    project.load(new, f)
    d = new.chrom["scrna"]
    kept = next(iter(new.results[new.chrom_kind("scde", "scrna")].values()))
    pd.testing.assert_frame_equal(kept.per_type(), res.per_type())
    import shutil

    shutil.rmtree(C.cache_root())
    C.restore(d)
    np.testing.assert_array_equal(d.expr("Sox2"), C.load(C.scan(d.path)).expr("Sox2"))


def test_no_counts_and_no_replicates_give_notes_not_errors(ws, tmp_path):
    def change(a):
        del a.layers["counts"], a.obs["sample"], a.obs["litter"], a.obsm["X_umap"]

    p, _ = _small(tmp_path, change)
    ws.chrom.clear()
    ws.place(C.load(C.scan(p)), True)
    for m in ("sc_import", "sc_umap", "sc_celltypes", "sc_genes", "sc_composition", "sc_de", "sc_scores", "sc_results"):
        run(m)


def test_gene_stays_selected_between_pages(ws):
    from streamlit.testing.v1 import AppTest

    both = PAGE.format(m="sc_genes").replace("ui.safe_render", '''
from labseq.modules.sc_de import MODULE as DE
import streamlit as st
st.checkbox("de", key="_de")
ui.remember_widgets(True)
ui.safe_render''').replace("ui.safe_render(MODULE, ws)", 'ui.safe_render(DE if st.session_state["_de"] else MODULE, ws)\nui.remember_widgets(False)')
    at = AppTest.from_string(both, default_timeout=300).run()
    box = lambda: next(t for t in at.text_input if (t.key or "").startswith("scgene_"))  # noqa: E731
    assert box().value == "Eomes"
    box().set_value("Mesp1").run()
    at.checkbox(key="_de").check().run()
    assert not at.exception and box().value == "Mesp1"
    box().set_value("Sox17").run()
    at.checkbox(key="_de").uncheck().run()
    assert box().value == "Sox17"
    box().set_value("").run()
    assert not at.exception and any("Type the name" in i.value for i in at.info)


def test_markers_shown_are_specific(sd, m):
    mk = A.markers(sd, m)
    top = A.top_markers(mk, "Nascent mesoderm", 4)
    assert (mk[mk["celltype"] == "Nascent mesoderm"].loc[top, "pct_rest"] < 50).all() and len(top) == 4


def test_marker_table_has_the_order_of_the_plot(ws, sd):
    at = run("sc_celltypes")
    t = next(b for b in at.selectbox if b.label == "Markers of").value
    top = A.top_markers(A.markers(sd, A.type_means(sd)), t, 4)
    tables = [d.value for d in at.dataframe if "gene_name" in d.value]
    assert list(tables[0]["gene_name"][:4]) == [sd.gene_names[i] for i in top]


@pytest.mark.parametrize("name,gene", [("Eomes_KO", "Eomes"), ("eomes-/-", "Eomes"), ("KO Eomes", "Eomes"), ("Eomes cKO", "Eomes"), ("KO", ""),
                                       ("Nosuchgene_KO", ""), ("Eomes", ""), ("Control", "")])
def test_knocked_out_gene_from_the_condition_name(name, gene):
    assert C.guess_ko(["WT", name], ["Eomes", "T"]) == gene


def test_names_of_the_conditions_are_used(ws):
    d = ws.chrom["scrna"]
    assert "KO vs WT" in ws.dataset_label("scrna")
    old = d.samples, d.reference, d.target
    try:
        d.samples = d.samples.drop(columns=["litter"], errors="ignore").assign(group=lambda t: t["group"].map({"WT": "Control", "KO": "Eomes_KO"}))
        d.reference, d.target = "Control", "Eomes_KO"
        assert "Eomes_KO vs Control" in ws.dataset_label("scrna")
        text = " ".join(c.text for c in A.check_design(d))
        assert "3 Control and 3 Eomes_KO" in text and "WT" not in text
    finally:
        d.samples, d.reference, d.target = old


def test_opened_file_comes_first(ws):
    at = run("sc_import")
    assert [t.label.split(": ")[-1] for t in at.tabs][:3] == ["Open now", "Another file", "Example data"]


def _cellxgene(**extra) -> pd.DataFrame:
    """The cell table of a file from CELLxGENE: codes next to words, flags, and scores named after the cell types."""
    n = 80
    mouse = np.repeat(["m1", "m2", "m3", "m4"], n // 4)
    return pd.DataFrame({"cell_type_whole_Mast cell": np.random.default_rng(0).choice([0.0, 0.1, 0.2], n), "cell_type_ontology_term_id": np.tile(["CL:1", "CL:2"], n // 2),
                         "merged_cell_type_name": np.tile(["FB", "KRT"], n // 2), "donor_id": mouse, "is_primary_data": True,
                         "cell_type": np.tile(["fibroblast", "keratinocyte"], n // 2)} | {k: np.repeat(v, n // 4) for k, v in extra.items()})


def test_columns_of_a_cellxgene_file():
    obs = _cellxgene(disease=["normal", "normal", "epidermolysis bullosa", "epidermolysis bullosa"], disease_ontology_term_id=["P", "P", "M", "M"],
                     tissue=["autopod skin"] * 4)
    r = C.guess_roles(obs)
    assert r == {"celltype": "cell_type", "condition": "disease", "sample": "donor_id"}
    obs = _cellxgene(age=["OLD", "OLD", "YOUNG", "YOUNG"], tissue=["ovary"] * 4)
    assert C.guess_roles(obs)["condition"] == "age"


@pytest.mark.parametrize("levels,control", [(["OLD", "YOUNG"], "YOUNG"), (["epidermolysis bullosa", "normal"], "normal"), (["KO", "WT"], "WT"),
                                            (["9-month-old stage", "3-month-old stage"], "3-month-old stage"), (["WT", "young"], "WT"), (["A", "B"], "A")])
def test_control_group(levels, control):
    assert levels[C.control_first(levels)] == control


def test_conditions_from_sample_names():
    assert C.conditions_from_names(["KO1", "KO2", "WT1", "WT2"]) == ["KO", "KO", "WT", "WT"]
    assert C.conditions_from_names(["Eomes_KO_rep1", "Eomes_KO_rep2", "Ctrl_rep1"]) == ["Eomes_KO", "Eomes_KO", "Ctrl"]
    for names in (["1", "2", "3"], ["mouse_1", "mouse_2"], ["A", "B"]):
        assert C.conditions_from_names(names) == []


def test_a_second_name_for_the_condition_is_no_warning(sd):
    d = copy.copy(sd)
    old = d.samples["group"].eq("KO")
    d.roles = {**sd.roles, "condition": "age"}
    d.samples = d.samples[["group", "cells"]].assign(development_stage=np.where(old, "9 months", "3 months"))
    assert not any("development_stage" in c.text for c in A.check_design(d))
    d.samples = d.samples.assign(seq_run=np.where(old, "b", "a"), treatment=np.where(old, "drug", "none"))
    text = " ".join(c.text for c in A.check_design(d))
    assert "'seq_run' differs completely" in text and "'treatment' differs completely" in text


def test_captions_do_not_start_as_a_list():
    import re as _re
    from pathlib import Path

    for f in Path(SU.__file__).parent.glob("modules/sc_*.py"):
        assert not _re.search(r"""caption=f?["'][*-] """, f.read_text()), f.name  # Markdown would show a bullet, not a star


def test_long_names_do_not_squeeze_the_bars():
    from labseq import sc_plots as SP

    d = pd.DataFrame({"G1": [0.6, 0.7], "S": [0.4, 0.3]}, index=["professional antigen presenting cell epidermolysis bullosa", "b"])
    assert SP.stacked(d, {}).layout.height > 650 and SP.stacked(d.set_axis(["a", "b"]), {}).layout.height == 480


def test_start_gene_is_expressed(sd):
    d = copy.copy(sd)
    d.ko_gene = ""
    g = SU.first_gene(d)
    assert (d.expr(next(i for i, v in sd.gene_names.items() if v == g)) > 0).mean() > 0.01


# --------------------------------------------------------------------------- any two groups, cell filters, new plots


def test_cells_are_filtered_by_columns_numbers_and_genes(sd):
    sox2, t = sd.expr("Sox2"), sd.expr("T")
    n = pd.to_numeric(sd.obs["n_genes"])
    mask, text = C.filter_cells(sd, {"columns": {"celltype": ["Epiblast"], "litter": ["L1", "L2"]}, "numbers": {"n_genes": (1000, None)},
                                     "genes": {"Sox2": (0.0, None), "T": (None, 0.0)}})
    want = (sd.obs["cell_type"].eq("Epiblast") & sd.obs["litter"].isin(["L1", "L2"]) & n.ge(1000)).to_numpy() & (sox2 > 0) & (t <= 0)
    assert 10 < want.sum() < sd.n_cells
    np.testing.assert_array_equal(mask, want)
    assert all(x in text for x in ("Epiblast", "litter: L1, L2", "n_genes", "Sox2", "T"))
    assert C.filter_cells(sd, {})[0].all() and C.filter_cells(sd, None)[1] == ""


def test_types_left_out_by_the_filter_are_not_called_untested(sd):
    r = A.compare_groups(sd, A.Comparison("condition", ["KO"], ["WT"], per_type=True, cells={"columns": {"celltype": ["Visceral endoderm"]}}), SET)
    assert list(r.results) == ["Visceral endoderm"] and not r.skipped


def test_cell_types_are_compared_within_each_animal(sd, m):
    from labseq import trust

    cmp = A.Comparison("celltype", ["Epiblast"], ["Primitive streak"])
    assert cmp.within(sd) and not KO_WT.within(sd)
    r = A.compare_groups(sd, cmp, SET)
    res = next(iter(r.results.values()))
    assert res.diagnostics["paired"] and res.samples["replicate"].nunique() == 6 and len(res.samples) == 12
    lfc = res.table["log2FoldChange"]
    assert lfc["Mixl1"] < -2 and res.table.loc["Mixl1", "padj"] < 1e-5 and (r.settings.target, r.settings.reference) == ("Epiblast", "Primitive streak")
    counts = sd.expr("Sox2", sd.counts_key)[((sd.obs["cell_type"] == "Epiblast") & (sd.obs["sample"] == "KO2")).to_numpy()].sum()
    u = A.add_up(sd, cmp)
    at = u.units.index[(u.units["sample"] == "KO2") & (u.units["side"] == 1)][0]
    assert next(iter(u.counts.values())).loc["Sox2", at] == counts
    assert trust.assess(res).level != "good"  # groups defined by the genes themselves
    rest = A.compare_groups(sd, A.Comparison("celltype", ["Epiblast"]), SET)
    assert rest.settings.reference == A.OTHERS and next(iter(rest.results.values())).table.loc["Otx2", "log2FoldChange"] > 1


def test_comparisons_are_saved_with_titles_and_run_again(ws):
    from labseq.modules import sc_de as DE

    sd = ws.chrom["scrna"]
    at = run("sc_de")
    at.selectbox(key="scd_by").set_value("celltype").run()
    at.multiselect(key="scd_g1_celltype").set_value(["Epiblast"]).run()
    at.text_input(key="scd_title").set_value("Epiblast markers").run()
    at.button(key="scd_run").click().run()
    assert not at.exception
    kind = ws.chrom_kind("scde", "scrna")
    saved = ws.store(kind)["Epiblast markers"]
    assert saved.comparison.column == "celltype" and saved.comparison.group1 == ["Epiblast"]
    p = next(h for h in reversed(ws.history) if h["name"] == "Epiblast markers")["params"]
    assert DE.from_params(p, sd)[1] == saved.comparison
    for page in ("sc_import", "sc_results"):  # the other pages know the list
        assert not run(page).exception
    at.button(key="scd_delete").click().run()
    assert "Epiblast markers" not in ws.store(kind)


def test_history_of_0_12_0_still_means_the_same(sd):
    from labseq.modules import sc_de as DE

    s, cmp = DE.from_params({"factor": "condition", "reference": "WT", "target": "KO", "alpha": 0.1, "celltypes": ["Epiblast"], "min_cells": 15}, sd)
    assert cmp == A.Comparison("condition", ["KO"], ["WT"], per_type=True, celltypes=["Epiblast"], min_cells=15) and s.alpha == 0.1


def test_results_of_0_12_0_still_open(ws):
    sd = ws.chrom["scrna"]
    r = A.compare_groups(sd, A.Comparison("condition", ["KO"], ["WT"], per_type=True, celltypes=["Epiblast", "Primitive streak"]), SET)
    for k in ("comparison", "cells_text", "label"):
        r.__dict__.pop(k, None)
    sd.__dict__["project"] = "embryo"
    kind = ws.chrom_kind("scde", "scrna")
    old = dict(ws.store(kind))
    ws.store(kind).clear()
    ws.store(kind)["KO vs WT"] = r
    try:
        for page in ("sc_de", "sc_results", "sc_import"):
            assert not run(page).exception, page
    finally:
        ws.store(kind).clear()
        ws.store(kind).update(old)
        sd.__dict__.pop("project")


def test_markers_of_any_column_and_cut_offs(sd):
    mc = A.type_means(sd, by="condition")
    mk = A.markers(sd, mc, by="condition")
    assert set(mk["celltype"]) == {"WT", "KO"}
    assert "Eomes" in A.top_markers(mk, "WT", 20)
    all_types = A.markers(sd, A.type_means(sd))
    strict = all_types.loc[all_types["celltype"] == "Epiblast"].loc[A.top_markers(all_types, "Epiblast", None, 2.0, 60.0)]
    assert len(strict) and (strict["log2fc"] >= 2).all() and (strict["pct"] >= 60).all()


def _maps(n: int = 600):
    rng = np.random.default_rng(0)
    return rng.normal(size=(n, 2)) * [3, 2], np.abs(rng.normal(size=n)), np.repeat([f"m{i}" for i in range(6)], n // 6)


@pytest.mark.parametrize("panels", [2, 6])
def test_each_colour_bar_stands_beside_its_own_map(panels):
    from labseq import sc_plots as SP

    xy, v, p = _maps()
    p = np.array([f"m{int(x[1]) % panels}" for x in p])
    fig = SP.umap_values(xy, v, panel=p, panel_order=sorted(set(p)), same_scale=False)
    bars = [t.marker.colorbar for t in fig.data]
    assert len(bars) == panels and all(t.marker.showscale for t in fig.data)
    for i, b in enumerate(bars):
        ref = "" if i == 0 else str(i + 1)
        x, y = fig.layout[f"xaxis{ref}"].domain, fig.layout[f"yaxis{ref}"].domain
        after = [fig.layout[f"xaxis{'' if j == 0 else j + 1}"].domain[0] for j in range(panels)]
        nxt = min([a for a in after if a > x[1]], default=1.2)
        assert x[1] < b.x < nxt and b.len <= (y[1] - y[0]) * fig.layout.height
    one = SP.umap_values(xy, v, panel=p, panel_order=sorted(set(p)))
    assert sum(bool(t.marker.showscale) for t in one.data) == 1 and len({(t.marker.cmin, t.marker.cmax) for t in one.data}) == 1
    fixed = SP.umap_values(xy, v, panel=p, panel_order=sorted(set(p)), limits=(0, 3), same_scale=False)
    assert {(t.marker.cmin, t.marker.cmax) for t in fixed.data} == {(0, 3)}


def test_heatmap_of_cells_means_and_percent(ws):
    sd = ws.chrom["scrna"]
    at = run("sc_genes")
    next(b for b in at.text_area if str(b.key).startswith("scg_heat")).set_value("Eomes, Mixl1, Otx2, Sox17").run()
    for v in ("mean", "pct", "cells"):
        at.selectbox(key="scg_hm_show").set_value(v).run()
        assert not at.exception, v
    at.toggle(key=next(t.key for t in at.toggle if t.label == "Split violins")).set_value(True).run()
    assert not at.exception and sd.n_cells


def test_several_genes_and_scores_show_only_the_groups_picked(ws, monkeypatch):
    """Ivan 2027-01-01: Several genes had no choice of groups (the Heatmap had)."""
    from labseq import scui

    shown = []
    real = scui.figure
    monkeypatch.setattr(scui, "figure", lambda ws_, k, fig, *a, **kw: (shown.append((k, fig)), real(ws_, k, fig, *a, **kw))[1])
    sd = ws.chrom["scrna"]
    two = sd.levels("celltype")[:2]
    at = run("sc_genes")
    next(b for b in at.text_area if str(b.key).startswith("scg_many")).set_value("Eomes, Mixl1, Otx2").run()
    key = next(m.key for m in at.multiselect if str(m.key).startswith("scg_many_g_"))
    shown.clear()
    at.multiselect(key=key).set_value(two).run()
    assert not at.exception
    dot = next(f for k, f in shown if k == "genes_dot")
    labels = {str(v) for ax in ("xaxis", "yaxis") for v in (dot.layout[ax].ticktext or [])}
    assert set(two) <= labels and not (set(sd.levels("celltype")) - set(two)) & labels
    at.radio(key="scg_many_kind").set_value("violins").run()
    assert not at.exception and any(k == "genes_stack" for k, _ in shown)
    at.radio(key="scg_many_kind").set_value("between").run()
    assert not at.exception, at.exception
    fig = next(f for k, f in reversed(shown) if k == "genes_between")
    assert len(fig.data) > 0
    assert any("q = " in str(a.text) for a in fig.layout.annotations) or any("No test" in str(c.value) for c in at.caption)
    at = run("sc_scores")
    at.multiselect(key="scs_show").set_value(two[:1]).run()
    assert not at.exception


def test_the_dropped_file_may_be_as_big_as_memory_and_disk_allow(monkeypatch):
    import types

    import psutil

    from labseq import ui

    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=50e9))
    monkeypatch.setattr("shutil.disk_usage", lambda p: types.SimpleNamespace(free=200e9))
    assert ui.drop_limit("t_big") == 30000
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=1e9))
    assert ui.drop_limit("t_small") == 600


def test_packed_ovary_example():
    import hashlib

    from labseq.analysis import sc_ovary as OV

    data = OV.packed()
    assert hashlib.sha256(data).hexdigest() == OV.SHA256
    X, obs, var, umap, pca = OV.unpack(data)
    assert X.shape == (14349, 19959) == (len(obs), len(var)) and umap.shape == (14349, 2) and pca.shape == (14349, 10)
    assert float(X.data.min()) >= 1 and (X.data == np.round(X.data)).all()
    assert pd.Series(obs["age"]).value_counts().index.isin(["YOUNG", "OLD"]).all()
    zp3 = np.asarray(X[:, int(np.flatnonzero(var["gene_name"] == "Zp3")[0])].todense()).ravel()
    col = next(c for c in obs if (obs[c].astype(str) == "oocyte").any())
    assert pd.Series(zp3).groupby(obs[col].to_numpy()).mean().idxmax() == "oocyte"  # genes and cells still belong together


def test_bulk_pages_are_not_in_the_single_cell_menu():
    from labseq.app import modules

    there = {m.id for m in modules() if "scrna" in m.assays}
    assert not there & {"transposons", "integrate", "overview"} and {"sc_import", "sc_de"} <= there


def test_a_session_with_the_old_example_says_so(ws, tmp_path):
    from labseq import project

    sd = ws.chrom["scrna"]
    kept, sd.path = sd.path, str(tmp_path / "made_up_embryo_v1.h5ad")
    try:
        data = project.dump(ws)
    finally:
        sd.path = kept
    try:
        project.load(ws, data)
        assert not ws.datasets("scrna")
        for page in ("sc_import", "sc_umap", "sc_de"):
            at = run(page)
            assert not at.exception and any("no longer part of IBlabSeq" in i.value for i in at.info), page
        assert not any("made" in str(b.label).lower() for b in at.button)
    finally:
        ws.ui.pop("old_example", None)
    other = project.dump(ws)
    project.load(ws, other)
    assert not ws.ui["old_example"]
    ws.ui.pop("old_example")


def test_the_example_is_the_published_ovary(ws):
    from labseq.modules import sc_import

    ws.chrom.clear()
    sd = ws.chrom[sc_import.load_example(ws)]
    assert (sd.reference, sd.target) == ("YOUNG", "OLD") and sd.n_cells == 14349 and len(sd.levels("celltype")) == 10 and not sd.ko_gene
    at = run("sc_import")
    assert not at.exception and any("4 YOUNG and 4 OLD" in x.value for x in [*at.success, *at.info, *at.warning])


# --------------------------------------------------------------------------- all cell types at once, pathways


def test_strength_of_change_does_not_depend_on_the_number_of_cells(sd):
    d, n = A.typical_change(A.compare_groups(sd, KO_WT, SET))
    assert n > 1000 and list(d["change"].sort_values(ascending=False).index[:2]) == ["Primitive streak", "Nascent mesoderm"]
    quiet = d["change"].drop(["Primitive streak", "Nascent mesoderm"])
    assert quiet.max() < 0.3 * d["change"].max() and (d["low"] <= d["high"]).all()
    sd.obs["few"] = pd.Categorical(np.where(np.random.default_rng(0).random(sd.n_cells) < 0.4, "y", "n"))
    few = A.compare_groups(sd, A.Comparison("condition", ["KO"], ["WT"], per_type=True, cells={"columns": {"few": ["y"]}}), SET)
    e, _ = A.typical_change(few)
    assert abs(e.loc["Primitive streak", "change"] / d.loc["Primitive streak", "change"] - 1) < 0.15
    two = A.compare_groups(sd, A.Comparison("condition", ["KO"], ["WT"], per_type=True, cells={"columns": {"litter": ["L1", "L2"]}}), SET)
    assert two.results and A.typical_change(two)[0].empty  # two replicates: no ranking instead of a wrong one


def test_strength_is_zero_without_a_change(null):
    for sd in null:
        d, _ = A.typical_change(A.compare_groups(sd, KO_WT, SET))
        assert d["change"].max() < 0.1


def test_table_of_all_cell_types(ws, sd):
    from labseq import static_plots as S

    r = A.compare_groups(sd, KO_WT, SET)
    t = A.changed_genes(r)
    assert t["gene_name"].iloc[0] == "Eomes" and t.loc["Eomes", "down"] >= 3 and t.loc["Eomes", "up"] == 0
    assert (t["up"] + t["down"]).is_monotonic_decreasing and set(t.index) == {g for x in r.results.values() for g in x.significant().index}
    n = r.per_type()[["up", "down"]]
    ax = S.de_summary(n, untested=list(r.skipped)).axes[0]
    assert "not tested" in [x.get_text() for x in ax.texts] and len(ax.get_yticklabels()) == len(n) + len(r.skipped)


def test_pathways_of_one_cell_type(ws, sim, monkeypatch):
    from labseq import report
    from labseq.analysis import enrichment as E

    sd = ws.chrom["scrna"]
    at = run("sc_pathways")
    assert not at.exception and any("Run a comparison first" in i.value for i in at.info)
    r = A.compare_groups(sd, KO_WT, SET)
    ws.put(ws.chrom_kind("scde", "scrna"), "KO vs WT", r)
    res = r.results["Primitive streak"]
    down = res.significant().query("log2FoldChange < 0").index
    other = [g for g in res.table.index if g not in set(down)]
    sets = {"TRUE SET": [g.upper() for g in down[:30]], "OTHER SET": [g.upper() for g in other[:40]]}
    monkeypatch.setattr(E, "available_libraries", lambda *a: ["TEST"])
    monkeypatch.setattr(E, "is_cached", lambda *a: True)
    monkeypatch.setattr(E, "load_library", lambda *a: sets)
    at = run("sc_pathways")
    assert not at.exception and at.selectbox(key="scp_type").value == "Primitive streak"
    assert at.selectbox(key="chrom_scrna_ora_org").value == "Mouse"
    at.button(key="chrom_scrna_ora_run").click().run()
    assert not at.exception
    found = ws.results["ora@scrna"]["KO vs WT, Primitive streak · Down in KO · TEST"]
    assert found.table.set_index("term").loc["TRUE SET", "padj"] < 1e-10 and found.n_background == int(res.table["padj"].notna().sum())
    assert not ws.store("ora")  # the bulk pages keep their own results
    at.segmented_control(key="scp_view").set_value("GSEA").run()
    at.button(key="chrom_scrna_gsea_run").click().run()
    assert not at.exception
    g = ws.results["gsea@scrna"]["KO vs WT, Primitive streak · TEST"].table.set_index("term")
    assert g.loc["TRUE SET", "NES"] < -1.5
    names = [n for n, _, _ in report.tables(ws)]
    assert any("KO vs WT, Primitive streak" in n and n.startswith("GSEA") for n in names)


def test_every_plot_says_how_to_read_it():
    """One explanation under every single-cell plot, and always the same one in the report."""
    import ast
    from pathlib import Path

    import labseq

    n = 0
    for p in sorted((Path(labseq.__file__).parent / "modules").glob("sc_*.py")):
        for c in ast.walk(ast.parse(p.read_text())):
            if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "figure" and getattr(c.func.value, "id", "") in ("SU", "ui"):
                kw = {k.arg for k in c.keywords}
                assert "how" in kw and "caption" not in kw, f"{p.name}:{c.lineno}"
                n += 1
    assert n > 20


def test_gene_suggestions_are_complete_and_in_reading_order(sd):
    from labseq import suggest

    names = pd.Series(["Sox10", "Sox2", "T", "Sox2", "", "Eomes"], index=["E1", "E2", "E3", "E4", "E5", "E6"])
    text, ids = suggest._sorted(names)
    assert text.split("\n") == ["Eomes", "Sox2", "Sox10", "T"] and ids.split("\n") == ["E6", "E2", "E1", "E3"]
    assert suggest._sorted(pd.Series(["A", "B"], index=["A", "B"])) == ("A\nB", "")
    suggest.genes("nowhere", None)  # never stops a page


def test_notes_and_size_legends_are_in_the_download():
    import matplotlib.pyplot as plt

    from labseq import sc_plots as SP
    from labseq import static_plots as S

    d = pd.DataFrame({"change": [0.3], "low": [0.2], "high": [0.4]}, index=["T cell"])
    assert "dot = one" in SP.note(SP.type_change(d, {}), "dot = one cell type").layout.title.subtitle.text
    fig = SP.s_note(SP.s_type_change(d, {}), "dot = one cell type")
    assert any("dot = one" in t.get_text() for t in fig.texts)
    t = pd.DataFrame({"term": ["a", "b"], "padj": [0.01, 0.2], "gene_ratio": [0.1, 0.2], "n_overlap": [5, 50], "overlap": ["5/50", "50/99"], "genes": ["A;B", "C"]})
    assert "Genes in term" in [lg.get_title().get_text() for lg in S.ora_dotplot(t).legends]
    plt.close("all")
