"""0.9.0: one Code button, file icons, top bar, plot clean-up, UpSet, gene-body heatmap, scatter toolkit, code for
every plot, glossary, module lists."""

from __future__ import annotations

import importlib.util
import io
import re
import subprocess
import sys
import tokenize
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from labseq import codegen
from labseq import glossary as G
from labseq import meth_plots as MP
from labseq import plots as P
from labseq.analysis import methylation as MA
from labseq.core.registry import ALL_ASSAYS

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- module lists (item 14)


def test_every_assay_listed_everywhere():
    from labseq import chromui
    from labseq.modules import overview

    assert set(chromui.BULK_ASSAYS) | set(chromui.SC_ASSAYS) == set(ALL_ASSAYS)
    assert set(overview.ASSAY_INTRO) == set(ALL_ASSAYS)
    spec = importlib.util.spec_from_file_location("launcher", ROOT / "packaging" / "launcher" / "iblabseq_launcher.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ids = {m[0] for m in mod.MODULES}
    covers = {"rna": {"rna"}, "chromatin": {"chip", "cutrun", "atac"}, "methylation": {"meth"}, "singlecell": {"scrna"}}
    assert set().union(*(covers.get(i, set()) for i in ids)) == set(ALL_ASSAYS)
    assert "transposable" in overview.SHARED_INTRO.lower()


# --------------------------------------------------------------------------- glossary (item 13)


def test_glossary_sorted_and_searchable():
    keys = list(G.GLOSSARY)
    assert keys == [k for k, _ in G.entries()], "keep labseq/glossary.py in A-Z order"
    for term in ("DMR", "5hmC", "EM-seq", "CpG o/e", "HCP", "UMR", "PMD", "entropy", "M-bias", "ICR", "ASM",
                 "RepeatMasker", "divergence", "TEtranscripts", "multimapping", "UpSet", "starburst", "Show code"):
        assert term in G.GLOSSARY, term
    assert all(len(v) > 20 for v in G.GLOSSARY.values())


def test_page_abbreviations_have_glossary_entries():
    """Upper-case abbreviations in the text of the pages (captions, help, labels) need an entry or a KNOWN mark."""
    known = {k.upper() for k in G.GLOSSARY} | {k.split()[0].split("-")[0].upper() for k in G.GLOSSARY} | G.KNOWN
    missing = {}
    for f in (ROOT / "labseq" / "modules").glob("*.py"):
        with open(f, "rb") as fh:
            strings = [t.string for t in tokenize.tokenize(fh.readline) if t.type == tokenize.STRING]
        for s in strings:
            s = re.sub(r"\{[^}]*\}", " ", s)  # f-string fields are code
            if s.count(" ") < 2:
                continue
            for w in re.findall(r"\b([A-Z][A-Z0-9]{1,6})s?\b(?![.(])", s):
                if w not in known and w.rstrip("S") not in known:
                    missing.setdefault(w, f.name)
    assert not missing, f"add these to labseq/glossary.py (or KNOWN): {missing}"


# --------------------------------------------------------------------------- plots


def test_upset_order_and_units():
    inter = pd.DataFrame({"A": [True, True, False, True], "B": [False, True, True, True],
                          "C": [False, False, False, True], "degree": [1, 2, 1, 3], "size": [50, 20, 3, 1],
                          "genes": [[], [], [], []], "label": ["A", "A & B", "B", "A & B & C"]})
    top = P.upset_order(inter, min_size=5, top=10)
    assert list(top["size"]) == [50, 20]
    deg = P.upset_order(inter, sort="degree")
    assert list(deg["degree"]) == [1, 1, 2, 3]
    fig = P.upset(top, {"A": 70, "B": 23, "C": 1}, "Changed regions", "regions")
    assert fig.layout.yaxis2.title.text == "Regions in intersection"
    sizes = {t.textfont.size for t in fig.data if isinstance(t, go.Bar)}
    assert len(sizes) == 1  # one font size for every bar label


def test_heat_legend_sits_below_colourbar_in_pixels():
    fig = go.Figure(go.Heatmap(z=[[1, 2], [3, 4]]))
    fig.add_trace(go.Scatter(x=[None], y=[None], name="liver", legendgroup="Group", legendgrouptitle_text="Group"))
    fig.update_layout(height=400, margin=dict(t=70, b=50))
    P.heat_side(fig)
    cb, leg, m = fig.data[0].colorbar, fig.layout.legend, fig.layout.margin
    assert leg.yref == cb.yref == "paper" and leg.x == cb.x  # one column beside the plot
    plot_px = fig.layout.height - m.t - m.b
    assert (1 - leg.y) * plot_px >= cb.len  # legend starts under the colour bar
    P.heat_side(fig, names_px=80)  # row names on the right: the column hangs on the right edge of the figure
    leg = fig.layout.legend
    assert leg.yref == leg.xref == fig.data[0].colorbar.xref == "container"
    assert (1 - leg.y) * fig.layout.height >= fig.layout.margin.t + fig.data[0].colorbar.len


def test_log_ticks_are_plain_numbers():
    fig = go.Figure(go.Scatter(x=[3, 50, 4000], y=[1, 2, 3]))
    fig.update_xaxes(type="log")
    P.tidy_axes(fig)
    assert list(fig.layout.xaxis.ticktext) == ["10", "100", "1k"]
    fig = go.Figure(go.Scatter(x=[3, 50, 400], y=[1, 2, 3]))
    fig.update_xaxes(type="log")
    P.tidy_axes(fig)
    assert "20" in fig.layout.xaxis.ticktext and "200" in fig.layout.xaxis.ticktext


def test_pct_never_says_zero():
    assert P._pct(0.004) != "0%"


def test_rich_scatter_toolkit():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.uniform(0.1, 1, 200), "y": rng.uniform(0, 100, 200),
                      "cls": rng.choice(["HCP", "ICP", "LCP"], 200), "gene": [f"G{i}" for i in range(200)],
                      "delta": rng.normal(0, 10, 200)})
    fig = MP.rich_scatter(d, "x", "y", "cls", "t", name="gene", labels=["G1", "G2"],
                          cutoffs=[("x", 0.48, "LCP | ICP")], margins=True, contours=True)
    names = [t.name for t in fig.data if t.name]
    assert any(n.startswith("HCP (") for n in names)
    assert any(a.text == "LCP | ICP" for a in fig.layout.annotations)
    assert {"G1", "G2"} <= {a.text for a in fig.layout.annotations}
    assert any(isinstance(t, go.Box) for t in fig.data)
    fig = MP.rich_scatter(d, "x", "y", "delta", "t", name="gene", numeric_color=True, diverging=True)
    assert fig.data[0].marker.colorscale is not None
    MP.s_rich_scatter(d, "x", "y", "cls", "t", name="gene", labels=["G1"])


def test_profile_heatmap_drops_empty_and_splits():
    rng = np.random.default_rng(1)
    cols = np.linspace(-1, 2, 12)
    a = pd.DataFrame(rng.uniform(0, 100, (30, 12)), columns=cols)
    a.iloc[:5] = np.nan  # regions without data
    b = a + rng.normal(0, 5, a.shape)
    mats, dropped = MA.drop_empty({"liver": a, "forebrain": b})
    assert dropped == 5 and len(mats["liver"]) == 25
    cl = MA.cluster_rows(mats, 3)
    assert set(cl) == {"cluster 1", "cluster 2", "cluster 3"}
    order, split = MA.order_split(mats, cl)
    assert list(split.index) == order and split.is_monotonic_increasing
    mats["Δ"] = MA.delta_matrix(mats, "liver", "forebrain")
    mats = {k: v.loc[order] for k, v in mats.items()}
    fig = MP.profile_heatmap(mats, True, "t", "TSS", "TES", split, ("Δ",))
    assert sum(isinstance(t, go.Heatmap) for t in fig.data) == 3
    assert any("cluster 1" in (a.text or "") for a in fig.layout.annotations)
    MP.s_profile_heatmap(mats, True, "t", "TSS", "TES", split, ("Δ",))


# --------------------------------------------------------------------------- code for every plot (item 8)


@pytest.mark.parametrize("make", [
    lambda: go.Figure(go.Scatter(x=[1, 2, 3], y=[3, 1, 2], mode="markers", text=["a", "b", "c"])),
    lambda: go.Figure(go.Heatmap(z=np.arange(6).reshape(2, 3), x=["a", "b", "c"], y=["r1", "r2"])),
    lambda: go.Figure([go.Box(y=[1, 2, 3], name="g1"), go.Box(y=[2, 3, 4], name="g2")]),
    lambda: go.Figure(go.Bar(x=[3, 4], y=["u", "v"], orientation="h")),
])
def test_plot_code_redraws(tmp_path, make):
    fig = make()
    fig.update_layout(title="My plot", xaxis_title="X", yaxis_title="Y")
    s = codegen.from_figure(fig, "My plot")
    assert "plot_data.tsv" in s.inputs and "ggplot" in s.r
    with zipfile.ZipFile(io.BytesIO(codegen.bundle(s, True))) as z:
        z.extractall(tmp_path)
    py = next(tmp_path.glob("*.py"))
    r = subprocess.run([sys.executable, "-c", f"import matplotlib; matplotlib.use('Agg'); exec(open({str(py)!r}).read())"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    assert list(tmp_path.glob("*.pdf"))
