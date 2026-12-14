"""Drive the real Streamlit pages headlessly with the bundled public example dataset."""

import json
import os
from pathlib import Path

import pytest  # noqa: F401
from streamlit.testing.v1 import AppTest

import labseq

APP = str(Path(labseq.__file__).parent / "gui" / "streamlit_app.py")
TIMEOUT = 300


def page(module_name: str) -> AppTest:
    script = f"""
from labseq.app import workspace
from labseq.modules.{module_name} import MODULE
MODULE.render(workspace())
"""
    return AppTest.from_string(script, default_timeout=TIMEOUT)


def no_errors(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.fixture
def offline_library():
    """A cached 'Enrichr' library so enrichment runs without internet."""
    home = Path(os.environ["LABSEQ_HOME"])  # per-test folder set in conftest
    from labseq.core.io import example_dataset

    cd, _ = example_dataset()
    symbols = [s for s in cd.gene_names.unique() if not s.startswith("ENSMUSG")][:6000]
    sets = {f"SET_{i}": symbols[i * 40:(i + 1) * 40] for i in range(100)}
    cache = home / "cache" / "genesets"
    cache.mkdir(parents=True)
    (cache / "_names_Human.json").write_text(json.dumps(["TEST_LIBRARY"]))
    (cache / "Human_TEST_LIBRARY.json").write_text(json.dumps(sets))


def test_full_app_starts():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    no_errors(at)
    assert any("Add processed data" in t.value for t in at.title)


def test_workflow_on_example_data(offline_library):
    from labseq.app import workspace

    ws = workspace()
    ws.set_data(None, None)

    # Import
    at = page("data_import").run()
    no_errors(at)
    next(b for b in at.button if b.label == "Load example data").click().run()
    no_errors(at)
    assert ws.counts is not None and ws.counts.counts.shape == (52636, 24)
    assert "genotype" in ws.factor_columns()

    # QC
    at = page("rnaseq_qc").run()
    no_errors(at)
    assert len(at.get("plotly_chart")) == 3

    # DE: KO vs WT, accounting for treatment
    at = page("rnaseq_de").run()
    at.selectbox(key="de_factor").select("genotype").run()
    assert at.selectbox(key="de_ref_genotype").value == "WT"  # control guessed as reference
    at.selectbox(key="de_tgt_genotype").select("KO").run()
    at.multiselect(key="de_covs").select("treatment").run()
    at.button(key="de_run").click().run()
    no_errors(at)
    (name, res), = ws.store("de").items()
    assert name == "KO vs WT (+treatment)"
    summ = res.summary()
    assert summ["tested"] > 10000 and summ["up"] + summ["down"] > 50
    # Add the volcano to the report
    at.button(key="rep_de_volcano_ko_vs_wt_treatment").click().run()
    no_errors(at)
    assert any(k.startswith("de_volcano") for k in ws.report)

    # ORA with the offline library
    at = page("enrich_ora").run()
    at.button(key="ora_load").click().run()
    no_errors(at)
    at.button(key="ora_run").click().run()
    no_errors(at)
    assert len(ws.store("ora")) == 2

    # GSEA
    at = page("enrich_gsea").run()
    at.button(key="gsea_load").click().run()
    at.select_slider(key="gsea_perm").set_value(100).run()
    at.button(key="gsea_run").click().run()
    no_errors(at)
    (g,) = ws.store("gsea").values()
    assert not g.table.empty

    # Report and zip export
    at = page("report_export").run()
    no_errors(at)
    from labseq import report

    html = report.build_html(ws)
    assert "KO vs WT" in html and "PyDESeq2" in html and "plotly" in html.lower()
    import io
    import zipfile

    z = zipfile.ZipFile(io.BytesIO(report.build_zip(ws)))
    names = z.namelist()
    assert "report.html" in names and any(n.endswith(".svg") for n in names)
    assert any(n.startswith("tables/DE_") and n.endswith(".xlsx") for n in names)


def test_visualisation_pages(offline_library):
    """Every new plot page and option, on two real comparisons of the example data."""
    from labseq.analysis.deseq import DESettings, run_de
    from labseq.app import workspace
    from labseq.core.io import example_dataset

    ws = workspace()
    cd, samples = example_dataset()
    ws.set_data(cd, samples)
    for treat in ("Control", "Treated"):
        sub = samples[samples["treatment"] == treat]
        res = run_de(cd.counts[sub.index], sub, DESettings("genotype", "WT", "KO", shrink=False), cd.gene_names)
        res.label = f"KO vs WT ({treat})"
        ws.put("de", res.label, res)
    res = ws.store("de")["KO vs WT (Treated)"]
    top = list(res.significant().sort_values("pvalue")["gene_name"].head(6))
    key = "ko_vs_wt_treated"

    # Volcano: extra labels, pasted highlight list, faded others, shrunk/raw switch
    at = page("rnaseq_de").run()
    no_errors(at)
    at.text_input(key=f"de_volcano_{key}_labels").input(", ".join(top[:2])).run()
    at.text_area(key=f"de_volcano_{key}_hl_paste").input("\n".join(top[2:5]) + "\nNotAGene").run()
    at.toggle(key=f"de_volcano_{key}_dim").set_value(True).run()
    no_errors(at)
    assert any("3 of 4 pasted genes found" in c.value for c in at.caption)
    at.button(key=f"de_volcano_{key}_hl_paste_save").click().run()
    no_errors(at)
    assert "My genes" in ws.store("genelists")
    # MA plot highlights the saved list
    at.multiselect(key=f"de_ma_{key}_hl_saved").select("My genes").run()
    no_errors(at)

    # Heatmap: pasted genes, normalised counts, Ward clustering, cluster cut, all samples, save clusters
    at.radio(key=f"de_hm_{key}_src").set_value("My gene list / pathway").run()
    at.text_area(key=f"de_hm_{key}_gl_paste").input("\n".join(top)).run()
    at.selectbox(key=f"de_hm_{key}_scale").set_value("normalized").run()
    at.selectbox(key=f"de_hm_{key}_samples").set_value("All samples").run()
    at.multiselect(key=f"de_hm_{key}_ann").select("treatment").run()
    no_errors(at)
    at.radio(key=f"de_hm_{key}_src").set_value("Top DE genes").run()
    at.selectbox(key=f"de_hm_{key}_scale").set_value("zscore").run()
    at.selectbox(key=f"de_hm_{key}_method").set_value("ward").run()
    at.number_input(key=f"de_hm_{key}_k").set_value(3).run()
    at.toggle(key=f"de_hm_{key}_ccol").set_value(True).run()
    no_errors(at)
    at.button(key=f"de_hm_{key}_clsave").click().run()
    no_errors(at)
    clusters = [n for n in ws.store("genelists") if "cluster" in n]
    assert len(clusters) == 3

    # Gene card and multi-gene panel with every plot kind
    at.selectbox(key=f"de_gkind_{key}").set_value("Violin + points").run()
    no_errors(at)
    assert any("NCBI Gene" in m.value for m in at.markdown)
    at.radio(key=f"de_gmode_{key}").set_value("Several genes (panel)").run()
    at.text_area(key=f"de_gpanel_{key}_paste").input(" ".join(top[:4])).run()
    for kind in ("Bar (mean ± SE) + points", "Mean ± SE + points"):
        at.selectbox(key=f"de_gkind_{key}").set_value(kind).run()
        no_errors(at)
    at.button(key=f"de_savelists_{key}").click().run()
    no_errors(at)

    # Compare comparisons: UpSet, Venn, intersection list, fold change vs fold change
    at = page("compare_de").run()
    no_errors(at)
    at.toggle(key="cmp_split").set_value(True).run()
    no_errors(at)
    at.toggle(key="cmp_split").set_value(False).run()
    at.button(key="cmp_inter_save").click().run()
    no_errors(at)
    assert len(at.get("plotly_chart")) == 3  # UpSet, Venn, FC scatter

    # Gene lists page: combine
    at = page("gene_lists").run()
    no_errors(at)
    at.multiselect(key="gl_comb_lists").select(clusters[0]).select(clusters[1]).run()
    at.button(key="gl_combine").click().run()
    no_errors(at)
    assert "Combined" in ws.store("genelists")

    # GO on saved lists (heatmap clusters), every plot type
    at = page("enrich_ora").run()
    at.radio(key="ora_source").set_value("Saved gene lists").run()
    at.multiselect(key="ora_lists").set_value(clusters).run()
    at.button(key="ora_load").click().run()
    at.button(key="ora_run").click().run()
    no_errors(at)
    ora_keys = [k for k in ws.store("ora") if "list:" in k]
    assert len(ora_keys) == 3
    k = "ora_" + ui_slug(ora_keys[0])
    for plot in ("Bar plot", "Enrichment map (network)", "Genes in terms (heatmap)"):
        at.selectbox(key=f"{k}_plot").set_value(plot).run()
        no_errors(at)
    at.toggle(key=f"{k}_simp").set_value(True).run()
    no_errors(at)

    # GSEA, every plot type
    at = page("enrich_gsea").run()
    at.button(key="gsea_load").click().run()
    at.select_slider(key="gsea_perm").set_value(100).run()
    at.button(key="gsea_run").click().run()
    no_errors(at)
    gk = ui_slug(next(iter(ws.store("gsea"))))
    from labseq.modules.enrich_gsea import GSEA_PLOTS

    for plot in GSEA_PLOTS:
        at.selectbox(key=f"gsea_plot_{gk}").set_value(plot).run()
        no_errors(at)
    at.toggle(key=f"gsea_simp_{gk}").set_value(True).run()
    no_errors(at)

    # Figure style applies everywhere; builder makes a multi-panel figure from report items
    at = page("figure_style").run()
    no_errors(at)
    at.selectbox(key="sty_palette").set_value("Okabe-Ito (colour-blind safe)").run()
    at.selectbox(key="sty_journal").set_value("Cell: 2 columns (174 mm)").run()
    no_errors(at)
    assert ws.style.palette.startswith("Okabe") and ws.style.width_mm == 174
    at = page("rnaseq_de").run()
    at.button(key=f"rep_de_volcano_{key}").click().run()
    at.button(key=f"rep_de_ma_{key}").click().run()
    no_errors(at)
    at = page("figure_builder").run()
    no_errors(at)
    assert at.get("imgs") or at.get("image")


def ui_slug(text: str) -> str:
    from labseq.ui import slug

    return slug(text)
