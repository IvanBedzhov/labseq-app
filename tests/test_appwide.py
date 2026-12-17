"""App-wide features: batch correction, sample sheet checker, orthologs, history, reports, updates, undo/reset."""

import io

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from labseq.analysis import batch as BA
from labseq.analysis import qc as Q
from labseq.analysis import sheetcheck as SC

TIMEOUT = 300


@pytest.fixture(scope="module")
def batchy():
    rng = np.random.default_rng(0)
    G, n = 2000, 12
    smp = pd.DataFrame({"group": ["a"] * 6 + ["b"] * 6, "batch": (["x"] * 3 + ["y"] * 3) * 2},
                       index=[f"s{i}" for i in range(n)])
    base = rng.gamma(2, 100, G)
    mu = np.outer(base, np.ones(n))
    mu[:, (smp.batch == "y").to_numpy()] *= np.exp(rng.normal(0, 0.8, G))[:, None]
    mu[:200, (smp.group == "b").to_numpy()] *= 4
    y = rng.negative_binomial(10, 10 / (10 + mu))
    return pd.DataFrame(y, index=[f"g{i}" for i in range(G)], columns=smp.index), smp


def test_combat_seq_removes_batch_keeps_groups(batchy):
    c, smp = batchy
    r = BA.combat_seq(c, smp, "batch", "group")
    assert r.counts.shape == c.shape and (r.counts >= 0).all().all()
    assert BA.batch_strength(Q.vst(c), smp, "batch") > 0.4
    assert BA.batch_strength(r.corrected_log, smp, "batch") < 0.05
    lf = lambda m: np.log2((m.loc[:, smp.group == "b"].mean(axis=1) + 1) / (m.loc[:, smp.group == "a"].mean(axis=1) + 1))  # noqa: E731,E501
    assert abs(lf(r.counts)[:200].mean() - lf(c)[:200].mean()) < 0.2


def test_ruvg_factor_tracks_batch_and_works_as_covariate(batchy):
    from labseq.analysis.deseq import DESettings, run_de

    c, smp = batchy
    r = BA.ruvg(c, smp, k=1, group="group")
    assert abs(np.corrcoef(r.factors.iloc[:, 0], smp.batch == "y")[0, 1]) > 0.9
    sm = smp.join(r.factors)
    for engine in ("deseq2", "limma"):
        res = run_de(c, sm, DESettings("group", "a", "b", ["RUV_W1"], engine=engine))
        assert res.summary()["up"] >= 150


def test_batch_design_checks():
    smp = pd.DataFrame({"group": ["a", "a", "b", "b"], "batch": ["x", "x", "y", "y"]})
    assert any("confounded" in p for p in BA.check_design(smp, "batch", "group"))
    smp2 = pd.DataFrame({"group": ["a", "b", "a"], "batch": ["x", "x", "y"]})
    assert any("single sample" in p for p in BA.check_design(smp2, "batch", "group"))


def test_sheet_checker():
    df = pd.DataFrame({"condition": ["WT", "WT", "wt", "KO", "KO", "Knockout"],
                       "batch": ["b1", "b1", "b1", "b2", "b2", "b2"]}, index=list("abcdef"))
    issues = SC.check(df, data_samples=list("abcdeg"))
    text = " ".join(i.text for i in issues)
    assert "'WT' (2) and 'wt' (1)" in text
    assert "not in the data: f" in text and "not in the sheet" in text
    assert any(i.level == "error" and "replicates" in i.text for i in issues)
    assert not SC.similar_names(["KO1", "KO2", "rep1", "rep2"])
    assert SC.ok(SC.check(pd.DataFrame({"g": ["a", "a", "b", "b"]}, index=list("wxyz"))))


def test_orthologs_offline(monkeypatch):
    from labseq.analysis import activity as AC
    from labseq.analysis import orthologs as OR

    def boom(*a, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr(AC, "orthologs", boom)
    t = OR.convert(["Trp53", "Sox9"], "mouse", "human")
    assert list(t["ortholog"]) == ["TRP53", "SOX9"] and (t["kind"] == "by spelling (offline)").all()
    monkeypatch.setattr(AC, "orthologs", lambda *a, **k: pd.DataFrame(
        {"human_symbol": ["TP53", "SOX9", "CD8A"], "other": ["Trp53", "Sox9", "Cd8a"]}))
    t = OR.convert(["TP53", "XYZ"], "human", "mouse")
    assert list(t["ortholog"]) == ["Trp53", ""] and list(t["kind"]) == ["one-to-one", "not found"]
    assert OR.guess_organism(["Trp53", "Sox9", "Alb"]) == "mouse"


def test_updates_version_compare():
    from labseq import updates

    assert updates.newer("v0.2.0", "0.1.0") and not updates.newer("v0.1.0", "0.1.0")
    assert not updates.newer("", "0.1.0") and updates.newer("1.0", "0.9.9")


@pytest.fixture(scope="module")
def ws_with_de():
    from labseq.analysis.deseq import DESettings, run_de
    from labseq.core.io import example_dataset
    from labseq.core.workspace import Workspace
    from labseq.modules.rnaseq_de import guess_reference  # noqa: F401  (module import works)

    ws = Workspace()
    cd, samples = example_dataset()
    ws.set_data(cd, samples)
    f = ws.factor_columns()[0]
    lv = sorted(samples[f].astype(str).unique())
    res = run_de(cd.counts, samples, DESettings(f, lv[0], lv[1]), cd.gene_names)
    ws.put("de", res.name, res)
    return ws


def test_history_and_rerun(ws_with_de, monkeypatch):
    from labseq import history, ui

    ws = ws_with_de
    e = history.entries(ws)[-1]
    assert e["kind"] == "de" and e["params"]["factor"] and history.can_rerun(e)
    monkeypatch.setattr(ui, "long_task", lambda label, fn, *a, **k: fn(*a, **{x: y for x, y in k.items()
                                                                              if x not in ("estimate", "memory_gb")}))
    n = len(history.entries(ws))
    name = history.rerun(ws, e)
    assert name in ws.store("de") and len(history.entries(ws)) == n + 1
    assert len(history.table(ws)) == n + 1


def test_excel_and_pdf_reports(ws_with_de):
    from labseq import report

    ws = ws_with_de
    x = report.build_xlsx(ws)
    book = pd.read_excel(io.BytesIO(x), sheet_name=None)
    assert "Contents" in book and "Methods" in book and any(k.startswith("DE ") for k in book)
    pdf = report.build_pdf(ws)
    assert pdf[:4] == b"%PDF" and len(pdf) > 5000
    assert "### Software" in report.methods_text(ws)


def test_chromatin_methods_text():
    from labseq import report
    from labseq.core import chromatin as C
    from labseq.core.workspace import Workspace

    ws = Workspace()
    ws.set_chrom("atac", C.example_chromatin("atac"))
    t = report.methods_text(ws)
    assert "consensus regions" in t and "Mouse mm10" in t


def _script(body: str) -> AppTest:
    return AppTest.from_string(body, default_timeout=TIMEOUT)


def test_undo_reset_panel():
    at = _script("""
import streamlit as st
from labseq import ui
ui.undo_reset("p_")
st.number_input("n", 0, 100, 10, key="p_n")
""").run()
    assert at.number_input(key="p_n").value == 10
    at.number_input(key="p_n").set_value(20).run()
    at.number_input(key="p_n").set_value(30).run()
    next(b for b in at.button if b.label == "Undo").click().run()
    assert at.number_input(key="p_n").value == 20
    next(b for b in at.button if b.label == "Reset").click().run()
    assert at.number_input(key="p_n").value == 10
    next(b for b in at.button if b.label == "Undo").click().run()
    assert at.number_input(key="p_n").value == 20


def test_qc_batch_tab_and_history_page(batchy):
    from labseq.app import workspace
    from labseq.core.io import CountData

    c, smp = batchy
    ws = workspace()
    ws.set_data(CountData(c), smp)
    ws.raw_counts = None
    at = _script("""
from labseq.app import workspace
from labseq.modules.rnaseq_qc import MODULE
MODULE.render(workspace())
""").run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.key == "qc_bc_run").click().run()
    assert not at.exception, at.exception
    assert any("qc_bc_after" in k.key for k in at.get("plotly_chart"))
    next(b for b in at.button if b.key == "qc_bc_apply").click().run()
    assert not at.exception, at.exception
    assert ws.raw_counts is not None and "ComBat-seq" in ws.counts.source
    at = _script("""
from labseq.app import workspace
from labseq.modules.history import MODULE
MODULE.render(workspace())
""").run()
    assert not at.exception, at.exception
    assert any("Result" in d.value and d.value["Result"].astype(str).str.contains("ComBat-seq").any()
               for d in at.dataframe)
    ws.set_data(None, None)  # leave the shared app workspace empty for other tests
    ws.raw_counts = None
