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
