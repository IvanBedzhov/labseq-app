"""Tests for the 2026-12-17 to-do list."""

from __future__ import annotations

import matplotlib.colors as mc
import numpy as np
import pandas as pd
import pytest


def _volcano_table(n=200, seed=1):
    rng = np.random.default_rng(seed)
    lfc = rng.normal(0, 1.5, n)
    p = 10 ** -np.abs(rng.normal(0, 3, n))
    return pd.DataFrame({"gene_name": [f"G{i}" for i in range(n)], "log2FoldChange": lfc, "pvalue": p,
                         "padj": np.minimum(p * 10, 1), "baseMean": rng.lognormal(5, 1, n)},
                        index=[f"g{i}" for i in range(n)])


def test_dark_background_does_not_stick():
    """Figure studio bug: after a dark figure, later figures stayed dark although the setting was back off."""
    from labseq import static_plots as S
    from labseq import style as ST

    t = _volcano_table()
    old = ST.get()
    try:
        s = ST.FigureStyle()
        s.background = "dark"
        s.reverse_sequential = True
        ST.use(s)
        fig = S.volcano(t, title="dark")
        assert mc.to_hex(fig.get_facecolor()) != "#ffffff"
        s2 = ST.FigureStyle()
        s2.reverse_sequential = True  # reversing the colour scale must not change the background
        ST.use(s2)
        fig = S.volcano(t, title="white")
        assert mc.to_hex(fig.get_facecolor()) == "#ffffff"
        assert mc.to_hex(fig.axes[0].get_facecolor()) == "#ffffff"
        assert mc.to_hex(fig.axes[0].title.get_color()) == "#000000"
        s2.reverse_sequential = False
        fig = S.volcano(t, title="white again")
        assert mc.to_hex(fig.get_facecolor()) == "#ffffff"
    finally:
        ST.use(old)


def test_ensembl_links_go_to_the_gene():
    """mm10 links went to the retired GRCm38 archive (a help page); now they open the gene in current Ensembl."""
    import pathlib
    import re

    from labseq.core import chromatin as C
    from labseq.modules import chrom_browser as B

    src = "\n".join(p.read_text() for p in pathlib.Path("labseq").rglob("*.py"))
    assert not re.search(r"archive\.ensembl", src)
    cd = C.example_chromatin("atac")
    g = cd.genes.genes
    row = g[g["chrom"] == "chr11"].iloc[10]
    name = B.centre_gene(cd, "chr11", int(row["start"]), int(row["end"]))
    assert name == row["gene_name"] or name in set(g["gene_name"])
    url = B.ensembl_gene_url(name, "Mus_musculus")
    assert url.startswith("https://www.ensembl.org/Mus_musculus/Search/Results?q=")
    assert B.ensembl_gene_url("ENSMUSG00000000567.5", "Mus_musculus") == "https://www.ensembl.org/id/ENSMUSG00000000567"
    assert B.centre_gene(cd, "chrUn_nothing", 0, 10) is None


@pytest.mark.parametrize("pal", ["darkyellow", "gruvbox", "green"])
def test_new_themes(pal, tmp_path, monkeypatch):
    """New themes give Streamlit options; plots follow the theme or stay on white when asked."""
    from labseq import app
    from labseq import style as ST

    opts = app.ui_options(pal)
    assert opts["theme.primaryColor"] == app.PALETTE_ACCENT[pal]
    assert opts["theme.backgroundColor"]
    assert opts["theme.base"] == ("light" if pal == "green" else "dark")
    # switching back to Light resets every option the theme set (sidebar colours included)
    light = app.ui_options("light")
    assert all(light[k] is None for k in app.PALETTE_UI[pal])
    old = ST.theme()
    try:
        ST.set_theme(pal)
        assert ST.dark_plots() is (pal != "green")
        if pal != "green":
            assert ST.paper() == ST._PLOT_BG[pal][0]
            ST.set_theme(f"{pal}_white_plots")
            assert not ST.dark_plots() and ST.paper() == "#ffffff"
    finally:
        ST.set_theme(old)


def test_wordmark_follows_accent(tmp_path, monkeypatch):
    from labseq import app

    monkeypatch.setenv("LABSEQ_HOME", str(tmp_path))
    svg = open(app.themed_logo("#fabd2f"), encoding="utf-8").read()
    assert 'fill="#fabd2f">IB' in svg and '#8a929c' in svg and "#D19A1F" not in svg
    assert "#D19A1F" in open(app.themed_logo("not a colour"), encoding="utf-8").read()


def test_link_colours_readable_and_custom():
    """Enhancer-gene arcs: no near-white colours; colour mode, width and opacity apply."""
    import matplotlib.colors as mc

    from labseq import integrate_plots as IP

    for v in (-3, -0.2, 0.0, 0.05, 0.3, 2.5):
        r, g, b = mc.to_rgb(IP._lfc_color(v, 2.0))
        assert 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.75  # never pale enough to vanish on white
    links = pd.DataFrame({"peak": ["p1", "p2", "p3"], "abc": [0.6, 0.3, 0.1], "abc_raw": [3.0, 1.5, 0.5],
                          "distance": [-20000, 500, 35000], "kind": ["distal", "promoter", "distal"],
                          "mid": [80000, 100500, 135000], "peak_lfc": [1.2, 0.0, -0.8]})
    fig = IP.link_arcs(links, "Sox9", 100000, "chr11", look={"mode": "one", "color": "#123456", "width": 2.0,
                                                             "opacity": 0.5})
    arcs = [t for t in fig.data if t.mode == "lines" and t.line.color == "#123456"]
    assert len(arcs) == 3 and all(t.opacity == 0.5 for t in arcs)
    fig = IP.link_arcs(links, "Sox9", 100000, "chr11", look={"mode": "kind"})
    assert {t.line.color for t in fig.data if t.mode == "lines"} >= {"#2a9d8f", "#7b52ab"}
    IP.s_link_arcs(links, "Sox9", 100000, "chr11", look={"mode": "lfc", "width": 0.5, "opacity": 0.4})


@pytest.mark.parametrize("cluster", ["none", "rows", "cols", "both"])
def test_summary_heatmap_clustering(cluster):
    from labseq import integrate_plots as IP

    rng = np.random.default_rng(3)
    m = pd.DataFrame(rng.normal(0, 2, (25, 3)), index=[f"G{i}" for i in range(25)], columns=["RNA", "ATAC", "K27ac"])
    m.iloc[0, 1] = np.nan
    mm, zr, zc = IP.cluster_matrix(m, cluster)
    assert (zr is not None) == (cluster in ("rows", "both")) and (zc is not None) == (cluster in ("cols", "both"))
    assert sorted(mm.index) == sorted(m.index)
    for metric in ("euclidean", "correlation"):
        fig = IP.change_heatmap(m, cluster=cluster, metric=metric)
        assert any(t.type == "heatmap" for t in fig.data)
        IP.s_change_heatmap(m, cluster=cluster, metric=metric, method="complete")
    # two datasets: columns can still be ordered
    IP.change_heatmap(m.iloc[:, :2], cluster="both")


def _motif_table(n=40, seed=2):
    rng = np.random.default_rng(seed)
    names = ["FOS::JUN (MA0099.3)", "SOX9 (MA0077.1)", "ETS1 (MA0098.3)", "CTCF (MA0139.1)", "Hnf4a (MA0114.4)"] + \
        [f"TF{i} (MA9{i:03d}.1)" for i in range(n - 5)]
    p = np.sort(10 ** -rng.uniform(0, 12, n))
    t = pd.DataFrame({"motif": [x.rsplit(" (", 1)[0] for x in names], "family": rng.choice(["AP-1", "ETS", "HMG"], n),
                      "consensus": "ACGT", "pct_target": rng.uniform(5, 60, n), "pct_background": rng.uniform(2, 30, n),
                      "fold": rng.uniform(0.6, 4, n), "pvalue": p, "padj": np.minimum(p * 5, 1)}, index=names)
    t["log2_fold"] = np.log2(t["fold"])
    return t.sort_values("pvalue")


def test_summary_motif_plots():
    from labseq import integrate_plots as IP

    assert IP.motif_tf_names("FOS::JUN (MA0099.3)") == ["FOS", "JUN"]
    assert IP.motif_tf_names("Pou5f1::Sox2(var.2) (MA0142.1)") == ["POU5F1", "SOX2"]
    t = _motif_table()
    rna = pd.DataFrame({"log2FoldChange": [2.0, -0.5, 1.0], "padj": [0.001, 0.2, 0.01]},
                       index=["JUN", "SOX9", "FOS"])
    tf = IP.tf_rna_change(t.index, rna)
    assert tf.loc["FOS::JUN (MA0099.3)", "tf_gene"] == "JUN" and tf.loc["FOS::JUN (MA0099.3)", "tf_lfc"] == 2.0
    assert np.isnan(tf.loc["CTCF (MA0139.1)", "tf_lfc"])
    for t_ in (None, tf):
        IP.motif_bubbles(t, 500, 25, t_)
        IP.s_motif_bubbles(t, 500, 25, t_)
        IP.motif_pbars(t, 15, t_)
        IP.s_motif_pbars(t, 15, t_)


def _edges():
    import pandas as pd

    rows = []
    for tf, genes in {"Hnf4a": "ABCDEF", "Foxa2": "ABCDG", "Cebpa": "HIJ", "Ctcf": "K"}.items():
        for g in genes:
            lfc = (ord(g) - 70) / 2
            rows.append((tf, f"G{g}", 1 + (ord(g) % 3), lfc, "up" if lfc > 0 else "down"))
    return pd.DataFrame(rows, columns=["tf", "gene", "n_peaks", "rna_lfc", "direction"])


def test_tf_network_filters_modules_and_export():
    import networkx as nx

    from labseq.analysis import integrate as IG

    e = _edges()
    assert set(IG.filter_edges(e, targets="up")["direction"]) == {"up"}
    assert (IG.filter_edges(e, min_peaks=2)["n_peaks"] >= 2).all()
    assert set(IG.filter_edges(e, top_tfs=2)["tf"]) == {"Hnf4a", "Foxa2"}
    assert set(IG.filter_edges(e, focus_tf="Cebpa")["gene"]) == {"GH", "GI", "GJ"}
    assert set(IG.filter_edges(e, focus_gene="ga")["tf"]) == {"Hnf4a", "Foxa2"}
    two = pd_concat(e)
    col = IG.collapse_edges(two)
    assert len(col) == len(e) and (col["n_peaks"] == 2 * e["n_peaks"]).all()
    mods, sim = IG.tf_modules(e, 0.3)
    m = dict(zip(mods["tf"], mods["module"], strict=True))
    assert m["Hnf4a"] == m["Foxa2"] != "-" and m["Ctcf"] == "-"
    assert sim.loc["Hnf4a", "Foxa2"] > 0.5
    nodes, ed = IG.network_tables(e)
    assert set(nodes["type"]) == {"TF", "gene"} and {"source", "target", "n_peaks"} <= set(ed.columns)
    import io

    g = nx.read_graphml(io.BytesIO(IG.to_graphml(e)))
    assert g.number_of_edges() == len(e) and g.nodes["Hnf4a"]["type"] == "TF"
    assert IG.to_sif(e).count("\n") == len(e)


def pd_concat(e):
    import pandas as pd

    return pd.concat([e.assign(dataset="ATAC"), e.assign(dataset="H3K27ac")], ignore_index=True)


@pytest.mark.parametrize("layout", ["spring", "hub", "ring"])
def test_tf_network_views(layout):
    import matplotlib.pyplot as plt

    from labseq import integrate_plots as IP
    from labseq.analysis import integrate as IG

    e = _edges()
    mods = dict(zip(*IG.tf_modules(e)[0][["tf", "module"]].T.values, strict=True))
    fig = IP.tf_network(e, {"Hnf4a": 1.0}, "", layout, mods, 3)
    tf_trace = fig.data[-1]
    assert tf_trace.marker.symbol == "diamond" and len(tf_trace.x) == 4
    assert all(str(c[-1]).startswith("TF:") for c in tf_trace.customdata)  # click -> focus
    genes = fig.data[-2]
    assert {c[-1] for c in genes.customdata} == set(e["gene"])  # click -> gene card
    widths = {t.line.width for t in fig.data[:-2]}
    assert len(widths) > 1  # edge width follows the number of peaks
    for f in (IP.s_tf_network(e, None, "", layout, mods, 3), IP.s_tf_target_heatmap(e), IP.s_tf_chord(e, 10, mods)):
        plt.close(f)
    m = IP.tf_target_matrix(e)
    assert m.shape == (4, e["gene"].nunique()) and m.notna().sum().sum() == len(e)
    strip, links = IP.tf_target_heatmap(e).data  # the genes' RNA change on top, the peaks per link below
    assert len(strip.z) == 1 and np.nanmax(links.z) == e["n_peaks"].max()
    ch = IP.tf_chord(e)
    assert any("shared targets" in (t.hovertemplate or "") for t in ch.data)
    html = IP.network_html(e, layout, mods)
    assert html.startswith("<!DOCTYPE html>") and "Hnf4a" in html and "<script src" not in html  # works offline


def test_tf_network_tab_in_app(monkeypatch):
    """The TF network tab on the integration example: every view, focus by click, gene card, exports."""
    from streamlit.testing.v1 import AppTest

    from labseq.app import workspace
    from labseq.modules import integrate as I
    from labseq.modules.integrate import load_example

    monkeypatch.setenv("LABSEQ_STRICT", "1")
    ws = workspace()
    ws.chrom.clear()
    ws.results.clear()
    ws.cache.clear()
    load_example(ws)
    from labseq.analysis import integrate as IG

    calls = {}

    def fake_edges(self, ws_, comb, p, rn, n_tf, direction):  # no genome FASTA in tests: fixed motif hits
        r = IG.rna_by_symbol(comb.rna.res.table)
        de = r[(r["padj"] < comb.rna.alpha) & (r["log2FoldChange"].abs() >= comb.rna.lfc)].head(40)
        rows = [(tf, de["gene_name"].iloc[i], 1 + i % 3, float(de["log2FoldChange"].iloc[i]),
                 "up" if de["log2FoldChange"].iloc[i] > 0 else "down")
                for k, tf in enumerate(["Hnf4a", "Foxa2", "Cebpa", "Neurod1"]) for i in range(k * 7, k * 7 + 15)
                if i < len(de)]
        calls[p.key] = rn
        rank = pd.DataFrame({"genes": 15, "changed": 60.0, "others": 40.0, "odds": 2.0, "pvalue": [0.001, 0.2, 0.3, 0.4],
                             "padj": [0.004, 0.4, 0.4, 0.4]}, index=["Foxa2", "Hnf4a", "Cebpa", "Neurod1"])
        return pd.DataFrame(rows, columns=["tf", "gene", "n_peaks", "rna_lfc", "direction"]), rank

    monkeypatch.setattr(I.Integrate, "_net_edges", fake_edges)
    for k in ws.chrom:
        ws.chrom[k].genome_fasta = ws.chrom[k].genome_fasta or "test.fa"
        ws.results[f"motifs@{k}"] = {"scan": _motif_result()}
    at = AppTest.from_string("""
from labseq.app import workspace
from labseq.modules.integrate import MODULE
MODULE.render(workspace())
""", default_timeout=600).run()
    next(b for b in at.button if b.label == "Combine").click().run()
    assert not at.exception, at.exception
    assert any(k.startswith("plot_ig_net") for k in (c.key for c in at.get("plotly_chart")))
    at.multiselect(key="ig_net_srcs").set_value([x for x in at.multiselect(key="ig_net_srcs").options]).run()
    assert not at.exception, at.exception
    assert len(calls) == 3  # ATAC, H3K27ac and methylation (motifs in DMRs)
    for v in I.Integrate.NET_VIEWS:
        at.selectbox(key="ig_net_view").set_value(v).run()
        assert not at.exception, (v, at.exception)
    at.selectbox(key="ig_net_view").set_value("Network").run()
    for lay in ("hub", "ring"):
        at.selectbox(key="ig_net_layout").set_value(lay).run()
        assert not at.exception, at.exception
    # the TF whose targets change most comes first in the table and is named; ungrouped and unexpressed TFs work too
    assert any("Foxa2" in c.value and "change more often" in c.value for c in at.caption)
    assert next(d.value for d in at.dataframe if "% changed with motif" in d.value.columns)["tf"].iloc[0] == "Foxa2"
    for k in ("ig_net_group", "ig_net_expr"):
        at.toggle(key=k).set_value(False).run()
        assert not at.exception, at.exception
    at.selectbox(key="ig_net_focus").set_value("TF: Foxa2").run()
    assert not at.exception, at.exception
    at.selectbox(key="ig_net_tgt").set_value("up").run()
    assert not at.exception, at.exception
    # a gene clicked in the network: its card appears, and the Gene cards tab switches to it
    gene = str(at.session_state["ig_gene"]) if "ig_gene" in at.session_state else ""
    at.session_state["ig_net_gene"] = gene
    at.run()
    assert not at.exception, at.exception
    assert any(k.startswith("plot_ig_net_card") for k in (c.key for c in at.get("plotly_chart")))


def _motif_result():
    from labseq.analysis import motifs as MO

    mot = MO.motifs_for(None)[:6]
    rng = np.random.default_rng(0)
    fg = rng.random((300, len(mot))) < np.linspace(0.6, 0.2, len(mot))
    bg = rng.random((600, len(mot))) < 0.15
    return MO.MotifResult("scan", MO.enrichment(fg, bg, mot), 300, 600, {})


def _beta_case():
    rng = np.random.default_rng(0)
    n = 400
    genes = pd.DataFrame({"gene_name": [f"G{i}" for i in range(n)], "chrom": "1",
                          "start": np.arange(n) * 200_000 + 50_000, "end": np.arange(n) * 200_000 + 60_000,
                          "strand": "+"}, index=[f"g{i}" for i in range(n)])
    bound = rng.choice(n, 80, replace=False)
    peaks = pd.DataFrame({"chrom": "1", "start": [int(genes.iloc[i]["start"]) - 3000 for i in bound],
                          "end": [int(genes.iloc[i]["start"]) - 2500 for i in bound]},
                         index=[f"p{i}" for i in range(len(bound))])
    lfc = rng.normal(0, 0.2, n)
    lfc[bound[:60]] = 2.0
    rna = pd.DataFrame({"gene_name": genes["gene_name"].to_numpy(), "log2FoldChange": lfc,
                        "padj": np.where(np.abs(lfc) > 1, 1e-5, 0.8)}, index=genes.index)
    return genes, peaks, rna, bound


def test_beta_upgrade():
    from labseq import integrate_plots as IP
    from labseq.analysis import integrate as IG

    genes, peaks, rna, bound = _beta_case()
    links = IG.rp_links(peaks, genes, 100_000)
    rp = links.groupby("sym")["rp"].sum()
    res = IG.beta(rp, rna)
    v, sentence = IG.beta_verdict(res, "Hnf4a")
    assert v == "Activator" and "go up" in sentence
    # direct targets: the bound genes that went up, only up for an activator
    tg = IG.beta_direct_targets(links, rna, function="activator")
    assert len(tg) >= 30 and set(tg["direction"]) == {"up"}
    assert set(tg["gene"]) <= {f"G{i}" for i in bound[:60]}
    assert tg["rank product"].is_monotonic_increasing and (tg["closest (kb)"] < 5).all()
    # permutation: real data beat shuffles for up, not for down
    perm = IG.beta_permutation(rp, rna, n=100).set_index("direction")
    assert perm.loc["up", "empirical p"] < 0.05 and perm.loc["up", "KS D"] > perm.loc["up", "shuffled D (95th pct)"]
    # unclear when nothing is near the changed genes
    far = IG.beta(pd.Series(dtype=float), rna)
    assert IG.beta_verdict(far, "x")[0] == "Unclear"
    sc = pd.DataFrame({"what": ["A · all", "A · all"], "direction": ["up", "down"], "p": [1e-8, 0.5],
                       "n": [60, 3], "verdict": ["Activator"] * 2})
    fig = IP.beta_dots(sc)
    assert fig.data[0].marker.color[0] != fig.data[0].marker.color[1]
    sub = links[links["gene_name"] == f"G{bound[0]}"].assign(peak_lfc=1.5)
    assert len(IP.beta_gene_peaks(sub, "G", 100_000).data) == 2
    import matplotlib.pyplot as plt

    plt.close(IP.s_beta_dots(sc))
    plt.close(IP.s_beta_gene_peaks(sub, "G", 100_000))


def test_beta_tab_in_app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from labseq.app import workspace
    from labseq.modules import integrate as I
    from labseq.modules.integrate import load_example

    monkeypatch.setenv("LABSEQ_STRICT", "1")
    ws = workspace()
    ws.chrom.clear()
    ws.results.clear()
    ws.cache.clear()
    load_example(ws)
    at = AppTest.from_string("""
from labseq.app import workspace
from labseq.modules.integrate import MODULE
MODULE.render(workspace())
""", default_timeout=600).run()
    next(b for b in at.button if b.label == "Combine").click().run()
    assert not at.exception, at.exception
    at.slider(key="ig_beta_kb").set_value(50).run()
    assert not at.exception, at.exception
    for v in I.Integrate.BETA_VIEWS:
        at.segmented_control(key="ig_beta_view").set_value(v).run()
        assert not at.exception, (v, at.exception)
    next(b for b in at.button if b.label == "Run the permutation test").click().run()
    assert not at.exception, at.exception
    keys = {c.key for c in at.get("plotly_chart")}
    assert any(k.startswith("plot_ig_beta") for k in keys)
    at.segmented_control(key="ig_beta_view").set_value("All factors and marks").run()
    assert any(k.startswith("plot_ig_beta_dots") for k in (c.key for c in at.get("plotly_chart")))
    at.session_state["ig_beta_gene"] = str(at.selectbox(key="ig_gene").value)
    at.run()
    assert not at.exception, at.exception
    assert any(k.startswith("plot_ig_beta_card") for k in (c.key for c in at.get("plotly_chart")))


def test_busy_indicator_and_stop():
    import threading
    import time

    from labseq import ui

    h = ui.busy_html("Running DESeq2", "fitting dispersions", 75, 0.4, 2, 5, color="#F5C518")
    assert "Step 2 of 5 · 40%" in h and "1:15" in h and "fitting dispersions" in h and "#F5C518" in h
    assert "40.0%" in h  # bar width
    assert "working" in ui.busy_html("x", "", 3, None)
    hx = ui.helix_html("#F5C518")
    assert hx.count('class="lsq-hx"') == ui.HELIX_DOTS and "@keyframes" in hx

    # Progress raises once stopped
    p = ui.Progress()
    p.step(3, 4, "testing")
    assert p.i == 3 and p.n == 4 and abs(p.frac - 0.5) < 1e-9 and p.text == "testing"
    p.cancelled = True
    with pytest.raises(ui.Stopped):
        p(0.6)

    # Stop interrupts a pure-Python worker
    box = {}

    def spin():
        try:
            while True:
                sum(range(1000))
        except ui.Stopped:
            box["stopped"] = True

    t = threading.Thread(target=spin, daemon=True)
    t.start()
    time.sleep(0.05)
    assert ui._raise_in_thread(t)
    t.join(2)
    assert not t.is_alive() and box.get("stopped")


def test_long_task_shows_indicator():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string("""
import time
import streamlit as st
from labseq import ui

def job(progress):
    for i in range(1, 4):
        progress.step(i, 3, f"part {i}")
        time.sleep(0.3)
    return 42

st.session_state["r"] = ui.long_task("Demo job", job, estimate=1)
""", default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.session_state["r"] == 42
    # the busy panel (helix, bar, Stop) is gone once the task is done, not left frozen on the page
    assert not [b for b in at.button if b.label == "Stop"]


def test_two_long_tasks_in_one_run():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string("""
import streamlit as st
from labseq import ui
ui.stopped_note()
st.session_state["a"] = ui.long_task("one", lambda: 1, estimate=1)
st.session_state["b"] = ui.long_task("two", lambda: 2, estimate=1)
""", default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.session_state["a"] == 1 and at.session_state["b"] == 2
    assert not at.info  # nothing was stopped
    assert not [b for b in at.button if b.label == "Stop"]


def test_loading_page():
    import json
    import urllib.request

    from labseq import __version__, loading

    s = loading.Startup()
    srv, url = loading.serve(s)
    try:
        page = urllib.request.urlopen(url + "/").read().decode()
        assert "IBlabSeq is starting" in page and f"version {__version__}" in page and loading.YELLOW in page
        assert ">IB<" in page and ">lab<" in page and ">Seq<" in page
        st0 = json.loads(urllib.request.urlopen(url + "/status").read())
        assert st0["frac"] == 0 and st0["steps"][0]["state"] == "now" and st0["url"] == ""
        s.finish("Starting IBlabSeq")
        s.finish("Loading the web framework")
        s.within(0.5, "scipy")
        st1 = json.loads(urllib.request.urlopen(url + "/status").read())
        assert [x["state"] for x in st1["steps"]] == ["done", "done", "now", "todo", "todo"]
        assert 0.25 < st1["frac"] < 0.6 and st1["detail"] == "scipy"
        s.ready("http://localhost:8501")
        st2 = json.loads(urllib.request.urlopen(url + "/status").read())
        assert st2["frac"] == 1 and st2["url"] == "http://localhost:8501"
        assert all(x["state"] == "done" for x in st2["steps"])
    finally:
        srv.shutdown()


def test_examples_fetched_when_missing(tmp_path, monkeypatch):
    import io
    import tarfile

    from labseq import examples

    # a source archive as GitHub serves it
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, body in {"labseq-app-v9/labseq/data/example/samples.csv": b"a,b\n",
                           "labseq-app-v9/labseq/data/example_integration/rna/x.tsv": b"x\n",
                           "labseq-app-v9/README.md": b"r", "labseq-app-v9/tests/data/example/no.csv": b"n"}.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(body)
            tf.addfile(ti, io.BytesIO(body))
    assert examples.extract(buf.getvalue(), tmp_path / "ex") == ["example", "example_integration"]
    assert (tmp_path / "ex" / "example" / "samples.csv").read_bytes() == b"a,b\n"
    assert not (tmp_path / "ex" / "README.md").exists() and not (tmp_path / "ex" / "example" / "no.csv").exists()

    monkeypatch.setattr(examples, "data_dir", lambda: tmp_path / "nodata")
    monkeypatch.setattr(examples, "local_dir", lambda: tmp_path / "home" / "examples" / "9")
    assert examples.path("example") is None

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    seen = []

    def fake_urlopen(url, timeout=30):
        seen.append(url)
        if "releases/download" in url:
            raise OSError("404")
        return R(buf.getvalue())

    from labseq import net

    monkeypatch.setattr(net, "urlopen", fake_urlopen)
    monkeypatch.setenv("LABSEQ_SOURCE_REF", "v9.0.0")
    p = examples.ensure("example_integration")
    assert (p / "rna" / "x.tsv").exists() and "codeload" in seen[-1] and "releases/download" in seen[0]
    assert examples.ensure("example") == tmp_path / "home" / "examples" / "9" / "example"  # no second download
    assert len(seen) == 2


def test_wheel_leaves_examples_out():
    import tomllib

    cfg = tomllib.loads(open("pyproject.toml").read())
    ex = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["exclude"]
    assert "labseq/data/example" in ex and "labseq/data/example_integration" in ex


def test_launcher_downloads(tmp_path):
    """The release's downloadable launchers: Mac app, Windows .cmd and Linux script, pointing at the given ref."""
    import shutil
    import subprocess
    import tarfile
    import zipfile
    from pathlib import Path

    if not shutil.which("zip"):
        pytest.skip("zip not installed")
    root = Path(__file__).resolve().parents[1]
    subprocess.run(["sh", str(root / "packaging/launcher/make_downloads.sh"), "v9.9.9", "out"], check=True, cwd=tmp_path)
    tmp_path = tmp_path / "out"
    mac = zipfile.ZipFile(tmp_path / "IBlabSeq-Launcher-macos.zip")
    exe = "IBlabSeq Launcher.app/Contents/MacOS/IBlabSeq Launcher"
    assert (mac.getinfo(exe).external_attr >> 16) & 0o111
    body = mac.read(exe).decode()
    assert "LABSEQ_NO_APP=1" in body and "/v9.9.9/packaging/launcher/install.sh" in body
    assert "LABSEQ_REF=v9.9.9" in mac.read("README.txt").decode()
    cmd = zipfile.ZipFile(tmp_path / "IBlabSeq-Launcher-windows.zip").read("IBlabSeq Launcher.cmd").decode()
    assert "\r\n" in cmd and "set LABSEQ_REF=v9.9.9" in cmd and "install.ps1" in cmd
    with tarfile.open(tmp_path / "IBlabSeq-Launcher-linux.tar.gz") as t:
        member = t.getmember("IBlabSeq-Launcher/iblabseq-launcher.sh")
        assert member.mode & 0o111
        assert "LABSEQ_REF=v9.9.9 sh" in t.extractfile(member).read().decode()


def test_great_dot_sizes_bounded():
    """GREAT overlaps are thousands of regions: dots stay 5-20 px (times the Dot size slider)."""
    from labseq import plots as P

    s = P.dot_sizes([3, 500, 2500, 6000])
    assert s.max() <= 20.01 * P.ST.get().point_size and s.min() >= 5 * P.ST.get().point_size
    assert np.all(np.diff(s) > 0)
    assert np.allclose(P.dot_sizes([10, 6000], 0.5), P.dot_sizes([10, 6000]) * 0.5)
    t = pd.DataFrame({"term": [f"T{i}" for i in range(9)], "padj": np.logspace(-70, -50, 9),
                      "n_overlap": np.linspace(800, 3000, 9).astype(int), "overlap": "x/y", "genes": "",
                      "odds_ratio": np.linspace(3, 6.5, 9), "gene_ratio": 0.1})
    fig = P.ora_dotplot(t, 9, "GREAT", x="odds_ratio", dot_scale=1.0)
    assert max(fig.data[0].marker.size) <= 20.01 * P.ST.get().point_size


def test_lifecycle_restart_and_quit_helpers(monkeypatch):
    """Sidebar Restart / Quit: command line to start again, waiting for the old copy, process checks."""
    import os
    import subprocess
    import sys

    from labseq import lifecycle as L

    L.remember_argv(["--port", "8765"])
    assert L.restart_command() == [sys.executable, "-m", "labseq", "--port", "8765"]
    assert L.pid_alive(os.getpid()) and not L.pid_alive(0)
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
    monkeypatch.setenv(L.WAIT_ENV, str(p.pid))
    import threading

    threading.Thread(target=p.wait, daemon=True).start()  # reap it so the pid disappears
    L.wait_for_previous(timeout=10)
    assert p.poll() is not None and L.WAIT_ENV not in os.environ


def test_dark_panel_themes():
    """Light page with the Dark Yellow side panel: yellow accent (black text) or colour-blind blue (white text)."""
    from labseq import app
    from labseq import ui as U

    for pal, accent, text in (("panelyellow", "#f5c518", "#111111"), ("panelblue", "#0072b2", "#ffffff")):
        o = app.ui_options(pal)
        assert o["theme.base"] == "light" and o["theme.backgroundColor"] == "#ffffff"
        assert o["theme.sidebar.backgroundColor"] == "#2a2a2c" and o["theme.primaryColor"] == accent
        assert U.text_on(accent) == text
    assert {"panelyellow", "panelblue"} <= app.PANEL_THEMES
