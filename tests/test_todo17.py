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
        fig = IP.clustered_lfc_heatmap(m, cluster=cluster, metric=metric)
        assert any(t.type == "heatmap" for t in fig.data)
        IP.s_clustered_lfc_heatmap(m, cluster=cluster, metric=metric, method="complete")
    # two datasets: columns can still be ordered
    IP.clustered_lfc_heatmap(m.iloc[:, :2], cluster="both")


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
