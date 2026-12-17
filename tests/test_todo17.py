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
