"""Single-cell pages: known answers on made-up embryos, no answers where nothing was put in, and files of every shape."""

import copy
import re

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from labseq import references as RF
from labseq import scui as SU
from labseq.analysis import sc_example as EX
from labseq.analysis import singlecell as A
from labseq.analysis.deseq import DESettings
from labseq.core import singlecell as C

SET = DESettings("condition", "WT", "KO", alpha=0.05, lfc_threshold=0.5, shrink=False)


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
    res, skipped = A.run_pseudobulk(sd, A.pseudobulk(sd), SET, sd.levels("celltype"))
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
        res, _ = A.run_pseudobulk(sd, pb, SET, sd.levels("celltype"))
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
    t = at.selectbox(key="scm_type").value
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
        assert "all Control come" in text and " WT " not in text
    finally:
        d.samples, d.reference, d.target = old


def test_opened_file_comes_first(ws):
    at = run("sc_import")
    assert [t.label.split(": ")[-1] for t in at.tabs][:3] == ["Open now", "Another .h5ad", "Example data"]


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
    assert C.guess_project(obs, "disease") == "other"
    obs = _cellxgene(age=["OLD", "OLD", "YOUNG", "YOUNG"], tissue=["ovary"] * 4)
    assert C.guess_roles(obs)["condition"] == "age" and C.guess_project(obs, "age") == "ageing"
    assert C.guess_project(_cellxgene(development_stage=["Theiler stage 20"] * 4, tissue=["heart"] * 4), None) == "embryo"
    assert C.guess_project(_cellxgene(tissue=["uterus"] * 4), None) == "uterus"
    assert C.guess_project(pd.DataFrame({"cell_type": ["a", "b"]}), None) == "embryo"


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
    d.ko_gene, d.project = "", "other"
    g = SU.first_gene(d)
    assert (d.expr(next(i for i, v in sd.gene_names.items() if v == g)) > 0).mean() > 0.01
