"""2026-12-20 list: signal heatmap options, external tracks, report snapshots, history details."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from labseq import chrom_plots as CP  # noqa: E402
from labseq.analysis import external as EX  # noqa: E402
from labseq.analysis import signal as SG  # noqa: E402
from labseq.core import chromatin as C  # noqa: E402


def _sm(n=40, bins=8, seed=0):
    rng = np.random.default_rng(seed)
    vals = {s: rng.gamma(2, 1 + i, (n, bins)) for i, s in enumerate(["a1", "a2", "b1", "b2"])}
    reg = pd.DataFrame({"chrom": "chr1", "start": np.arange(n) * 1000, "end": np.arange(n) * 1000 + 200})
    return SG.SignalMatrix(vals, reg, 200, 200, 50)


def test_group_matrix_means_per_group():
    sm = _sm()
    gm, names = CP.group_matrix(sm, ["a1", "a2", "b1", "b2"], {"a1": "A", "a2": "A", "b1": "B", "b2": "B"})
    assert names == ["A", "B"]
    assert np.allclose(gm.values["A"], (sm.values["a1"] + sm.values["a2"]) / 2)
    same, names = CP.group_matrix(sm, ["a1"], None)
    assert same is sm and names == ["a1"]


def test_heat_order_and_vmax():
    sm = _sm()
    o, _ = CP._heat_order(sm, ["a1", "b1"], None, "none")
    assert list(o) == list(range(40))
    o, _ = CP._heat_order(sm, ["a1", "b1"], None, "b1")
    sc = sm.values["b1"].mean(axis=1)[o]
    assert np.all(np.diff(sc) <= 0)
    o, _ = CP._heat_order(sm, ["a1", "b1"], None, "mean")
    assert CP._vmax(sm, ["a1"], o, None, 100) == sm.values["a1"].max()
    assert CP._vmax(sm, ["a1"], o, None, 90) < CP._vmax(sm, ["a1"], o, None, 99)
    assert CP._vmax(sm, ["a1"], o, 7, 90) == 7


def test_heatmap_figures_and_shared_profile_scale():
    sm = _sm()
    fig = CP.signal_heatmap(sm, ["a1", "b2"], sort_by="a1", pct=95)
    zmax = {t.zmax for t in fig.data if t.type == "heatmap"}
    assert len(zmax) == 1  # one colour scale for all samples
    f = CP.s_signal_heatmap(sm, ["a1", "b2"], sort_by="none", pct=99)
    tops = [ax for ax in f.axes if ax.get_title() in ("a1", "b2")]
    assert len(tops) == 2 and tops[0].get_ylim() == tops[1].get_ylim()  # same y scale as on screen


def test_external_track_over_regions():
    """'Show over my regions': a bigWig from outside the experiment lines up with the user's matrix."""
    cd = C.prepare(C.example_chromatin("atac"))
    s0 = cd.sample_names[0]
    reg = cd.consensus.head(60)
    sm = SG.compute_matrix({s0: cd.bigwigs[s0]}, reg, 1000, 1000, 50)
    track = {"name": "ext", "path": cd.bigwigs[cd.sample_names[-1]], "format": "bigwig"}
    m = EX.matrix(track, sm, {})
    assert m.shape == sm.values[s0].shape and m.sum() > 0
    # the same file read as an external equals reading it as a sample
    same = EX.matrix({"name": "self", "path": cd.bigwigs[s0]}, sm, {})
    assert np.corrcoef(same.ravel(), sm.values[s0].ravel())[0, 1] > 0.99
    sm.values["ext [external]"] = m
    fig = CP.signal_heatmap(sm, [s0], external={"ext [external]": "ext (ATAC, external)"})
    assert sum(t.type == "heatmap" for t in fig.data) == 2
    CP.s_signal_heatmap(sm, [s0], external={"ext [external]": "ext (ATAC, external)"})


def test_signal_page_group_sort_and_external():
    from labseq.app import workspace
    from tests.test_chromatin import no_errors, page

    ws = workspace()
    ws.chrom.clear()
    ws.assay = "atac"
    at = page("chrom_import", "atac").run()
    next(b for b in at.button if b.label == "Load example data").click().run()
    cd = ws.chrom["atac"]
    cd.extra_tracks.append({"name": "public", "path": cd.bigwigs[cd.sample_names[0]], "format": "bigwig",
                            "type": "wig", "meta": {"signal_type": "ATAC-seq", "cell": "liver"}})
    at = page("chrom_signal", "atac").run()
    no_errors(at)
    tg = next(t for t in at.toggle if t.key and t.key.endswith("_bygroup"))
    k = tg.key[: -len("_bygroup")]
    tg.set_value(True).run()
    no_errors(at)
    at.selectbox(key=f"{k}_sort").set_value(cd.sample_names[0]).run()
    at.select_slider(key=f"{k}_pct").set_value(99.5).run()
    no_errors(at)
    at.multiselect(key=f"{k}_ext_pick").set_value(["public"]).run()
    no_errors(at)
    heat = [c for c in at.get("plotly_chart") if "heat" in (c.key or "")]
    assert heat
    assert any("One panel per group" in m.value for m in at.caption)


def test_profile_with_external_and_clusters():
    sm = _sm()
    sm.values["e [external]"] = sm.values["a1"] * 3
    cl = np.arange(40) % 2
    ext = {"e [external]": "e (external)"}
    for by_group in (False, True):
        CP.profile_plot(sm, ["a1", "b1"], cl, {"a1": "A", "b1": "B"}, by_group, "t", external=ext)
        CP.s_profile_plot(sm, ["a1", "b1"], cl, {"a1": "A", "b1": "B"}, by_group, "t", external=ext)
        gm, names = CP.group_matrix(sm, ["a1", "b1"], {"a1": "A", "b1": "B"})
        CP.s_signal_heatmap(gm, names, cl, external=ext)


def test_update_in_report_replaces_snapshot():
    from streamlit.testing.v1 import AppTest

    script = """
import streamlit as st
import plotly.graph_objects as go
from labseq import ui
from labseq.app import workspace
ws = workspace()
n = st.number_input("n", 1, 10, 2, key="n")
ui.figure(ws, "demo", go.Figure(go.Scatter(y=list(range(int(n))))), lambda: None, title="Demo")
"""
    at = AppTest.from_string(script, default_timeout=60).run()
    next(b for b in at.button if b.label == "Add to report").click().run()
    from labseq.app import workspace

    ws = workspace()
    assert len(ws.report["demo"].figure.data[0].y) == 2
    at.number_input(key="n").set_value(5).run()
    assert len(ws.report["demo"].figure.data[0].y) == 2  # a snapshot: unchanged until updated
    next(b for b in at.button if b.label == "Update in report").click().run()
    assert len(ws.report["demo"].figure.data[0].y) == 5
    ws.report.pop("demo", None)


def test_history_details_for_gsea():
    from streamlit.testing.v1 import AppTest

    from labseq import history as H
    from labseq.analysis.deseq import DESettings, run_de
    from labseq.analysis.enrichment import gsea_prerank
    from labseq.app import workspace
    from labseq.core.io import example_dataset

    ws = workspace()
    cd, samples = example_dataset()
    ws.set_data(cd, samples)
    f = ws.factor_columns()[0]
    lv = sorted(samples[f].astype(str).unique())
    de = run_de(cd.counts, samples, DESettings(f, lv[0], lv[1]), cd.gene_names)
    ranking = de.ranking(by="gene_name").dropna()
    genes = list(ranking.index)
    sets = {f"set{i}": genes[i * 40:(i + 1) * 40] for i in range(6)}
    r = gsea_prerank(ranking, sets, "toy", "toy", 100, 15, 500)
    ws.put("gsea", "toy", r, settings={"gene set library": "toy", "permutations": 100, "smallest set": 15})
    e = H.entries(ws)[-1]
    assert e["params"]["permutations"] == 100 and "significant" in e["summary"] and e["top"] and e["log"]
    assert H.readable({"a_b": [1, 2], "c": None, "d": 0.5}) == {"a b": "1, 2", "d": "0.5"}
    at = AppTest.from_string("""
from labseq.app import workspace
from labseq.modules.history import MODULE
MODULE.render(workspace())
""", default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("Outcome" in m.value for m in at.markdown)
    tbl = [d.value for d in at.dataframe if "Setting" in d.value.columns]
    assert tbl and "permutations" in set(tbl[0]["Setting"])
    ws.set_data(None, None)


def test_match_bams(tmp_path):
    from labseq.modules.chrom_motifs import match_bams

    for n in ["WT_1.mLb.clN.sorted.bam", "WT_10.mLb.clN.sorted.bam", "KO_1.bam", "other.bam", "WT_1.bam.bai"]:
        (tmp_path / n).write_bytes(b"")
    got = match_bams(str(tmp_path), ["WT_1", "WT_10", "KO_1", "KO_2"])
    assert set(got) == {"WT_1", "WT_10", "KO_1"}
    assert got["WT_1"].endswith("WT_1.mLb.clN.sorted.bam") and got["WT_10"].endswith("WT_10.mLb.clN.sorted.bam")
    assert match_bams(str(tmp_path / "nope"), ["WT_1"]) == {}


def test_footprint_tab_with_bam_paths():
    from labseq.app import workspace
    from tests.test_chromatin import no_errors, page

    ws = workspace()
    ws.chrom.clear()
    ws.assay = "atac"
    at = page("chrom_import", "atac").run()
    next(b for b in at.button if b.label == "Load example data").click().run()
    at = page("chrom_motifs", "atac").run()
    at.selectbox(key="chrom_atac_mo_set").set_value("All consensus peaks").run()
    at.number_input(key="chrom_atac_mo_max").set_value(150).run()
    next(b for b in at.button if b.label == "Find motifs").click().run()
    no_errors(at)
    seg = next(w for w in at.get("button_group") if w.key and w.key.endswith("_view"))
    seg.set_value("Footprints").run()
    no_errors(at)
    labels = [t.label for t in at.text_input]
    assert "Folder with the BAM files" in labels and len(labels) >= 5  # the folder + one box per sample
    assert sum(b.label == "Browse…" for b in at.button) >= 5
