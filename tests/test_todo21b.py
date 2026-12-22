"""Evening list 2026-12-21 (0.8.0): methylation volcano / heatmap tabs, 'Show code', dataset names, sidebar order,
compact export icons."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from labseq import codegen

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[0] / "labseq" / "data" / "example_integration"
TIMEOUT = 900


def _fresh_ws(assay="meth"):
    from labseq.app import workspace

    ws = workspace()
    ws.set_data(None, None)
    ws.chrom.clear()
    ws.results.clear()
    ws.cache.clear()
    ws.te.clear()
    ws.assay = assay
    return ws


def _page(module: str, assay: str = "meth") -> AppTest:
    return AppTest.from_string(f"""
from labseq import ui
from labseq.app import workspace
from labseq.modules.{module} import MODULE
ws = workspace()
ws.assay = "{assay}"
ui.safe_render(MODULE, ws)
""", default_timeout=TIMEOUT)


def _run_script(script, tmp_path: Path, comments: bool) -> Path:
    d = tmp_path / f"run_{int(comments)}"
    d.mkdir()
    zipfile.ZipFile(io.BytesIO(codegen.bundle(script, comments))).extractall(d)
    py = next(d.glob("*.py"))
    r = subprocess.run([sys.executable, py.name], cwd=d, capture_output=True, text=True, timeout=TIMEOUT)
    assert r.returncode == 0, r.stderr[-3000:]
    return d


# --------------------------------------------------------------------------- sidebar


def test_sidebar_figures_and_report_last():
    from labseq.app import modules, sidebar_groups

    for assay in ("rna", "chip", "atac", "cutrun", "meth"):
        groups = [(g, [m.id for m in ms]) for g, ms in sidebar_groups(modules(), assay).items() if ms]
        assert groups[-1][0] == "Figures & report", (assay, groups)
        assert groups[-2][0] == "Integration", (assay, groups)
        ids = groups[-2][1]
        assert ids.index("transposons") < ids.index("integrate")


# --------------------------------------------------------------------------- dataset names


def test_dataset_names_duplicates_rename():
    from labseq.modules import meth_import as MI

    ws = _fresh_ws()
    MI.load_example_into(ws, EXAMPLE / "methylation")
    assert len(ws.chrom) == 1
    dsid = next(iter(ws.chrom))
    label = ws.dataset_label(dsid)
    assert "forebrain vs liver" in label and "example" in label and "(2)" not in label
    # loading the same example again replaces it instead of adding "Methylation (2)"
    MI.load_example_into(ws, EXAMPLE / "methylation", add=True)
    assert list(ws.chrom) == [dsid]
    ws.rename_dataset(dsid, "My EM-seq")
    assert ws.dataset_label(dsid).endswith("My EM-seq")
    ws.drop_chrom(dsid)
    assert not ws.chrom


# --------------------------------------------------------------------------- export icons, code buttons


def test_figure_buttons_and_code_dialog():
    from labseq.modules import meth_import as MI

    ws = _fresh_ws()
    MI.load_example_into(ws, EXAMPLE / "methylation")
    at = _page("meth_diff").run()
    assert not at.exception, at.exception
    keys = {b.key for b in at.get("download_button")}
    volc = [k for k in keys if k.startswith("dl_png_") and k.endswith("_volc")]
    assert volc, keys
    assert not any(k.startswith("dl_tiff_") for k in keys)  # TIFF only in the Figure studio
    assert any(k.startswith("dl_svg_") for k in keys) and any(k.startswith("dl_pdf_") for k in keys)
    code = [b.key for b in at.button if b.key and b.key.startswith("code_")]
    assert any(k.startswith("code_mdiff_") for k in code), code  # analysis header
    assert any(k.startswith("code_fig_") for k in code)  # under the plots
    assert not any(k.startswith(("code_0_", "code_1_")) for k in code)  # one Code button, no "Code + comments"
    # the GO tab is another analysis: no methylation code under its plots
    assert not any("_great" in k or "_go" in k for k in code if k.startswith("code_fig_"))
    k = next(k for k in code if k.startswith("code_mdiff_"))
    at.button(key=k).click().run()
    assert not at.exception, at.exception
    src = code_src(at)
    assert "def diff_test" in src and "library(methylKit)" in src
    assert "References" not in src
    at.toggle(key=f"cd_com_{k[5:]}").set_value(True).run()  # comments switched on in the window
    assert "References" in code_src(at)


def test_meth_heatmap_options():
    from labseq.modules import meth_import as MI

    ws = _fresh_ws()
    MI.load_example_into(ws, EXAMPLE / "methylation")
    at = _page("meth_diff").run()
    hk = next(s.key for s in at.selectbox if s.key and s.key.endswith("_hrows"))
    base = hk[: -len("_hrows")]
    at.selectbox(key=hk).set_value("hyper").run()
    at.radio(key=f"{base}_hscale").set_value("z").run()
    at.toggle(key=f"{base}_hmeans").set_value(True).run()
    at.toggle(key=f"{base}_hsplit").set_value(False).run()
    assert not at.exception, at.exception
    assert f"plot_{base}_heat" in {c.key for c in at.get("plotly_chart")}
    # own genes: always in sight, and they win over the menu
    at.text_area(key=f"{base}_hlist_paste").set_value("gfap, Slc4a1, Krt20, notagene").run()
    assert not at.exception, at.exception
    assert any("3 of 4 genes found. Not found: notagene" in c.value for c in at.caption)
    assert at.selectbox(key=hk).disabled and f"plot_{base}_heat" in {c.key for c in at.get("plotly_chart")}


def test_label_box_of_methylation_scatter_and_split_by_typed_genes():
    from labseq.modules import meth_import as MI

    ws = _fresh_ws()
    MI.load_example_into(ws, EXAMPLE / "methylation")
    at = _page("meth_regions").run()
    assert not at.exception, at.exception
    at.selectbox(key="mreg_hm_split").set_value("list").run()
    at.text_area(key="mreg_hm_paste").set_value("Gfap, Slc4a1, Krt20").run()
    assert not at.exception, at.exception
    assert any("genes found" in c.value for c in at.caption)
    at = _page("meth_tools").run()
    for b in [b for b in at.button if (b.label or "").startswith(("Run", "Compute", "Calculate"))][:1]:
        b.click().run()
    assert not at.exception, at.exception


# --------------------------------------------------------------------------- generated scripts reproduce the app


def test_text_modes_and_notebook():
    src = "# %% Step\n#> why we do this\nx = 1  #> one\nprint(x)\n"
    plain, com = codegen.text(src, False), codegen.text(src, True)
    assert "why" not in plain and "#>" not in plain and plain.splitlines()[1] == "x = 1"
    assert "# why we do this" in com and "x = 1  # one" in com
    nb = json.loads(codegen.notebook(com))
    assert nb["cells"][0]["cell_type"] == "markdown" and nb["cells"][1]["cell_type"] == "code"


def test_deseq_script_reproduces(simulated, tmp_path):
    from labseq.analysis.deseq import DESettings, run_de

    counts, samples = simulated
    samples = samples.rename(columns={"condition": "my condition"})  # names that need a formula-safe form
    res = run_de(counts, samples, DESettings("my condition", "A", "B", covariates=["batch"]))
    sc = codegen.deseq(res, counts)
    assert {"counts.tsv.gz", "samples.tsv"} <= set(sc.inputs)
    assert "DESeqDataSetFromMatrix" in sc.r and "lfcShrink" in sc.r
    d = _run_script(sc, tmp_path, comments=False)
    out = pd.read_csv(d / "results.tsv", sep="\t", index_col=0).reindex(res.table.index)
    assert np.allclose(out["padj"], res.table["padj"], equal_nan=True)
    assert np.allclose(out["log2FoldChange_shrunk"], res.table["log2FoldChange_shrunk"], equal_nan=True)


def test_methylation_script_reproduces(tmp_path):
    from labseq.analysis import methylation as MA
    from labseq.core import methylation as ME
    from labseq.modules import meth_import as MI

    ws = _fresh_ws()
    MI.load_example_into(ws, EXAMPLE / "methylation")
    md = next(iter(ws.chrom.values()))
    res = MA.region_test(md, ME.promoters(md.genes.genes), "total", "group", "forebrain", "liver",
                         level="promoters")
    d = _run_script(codegen.methylation(res, md), tmp_path, comments=True)
    out = pd.read_csv(d / "results.tsv", sep="\t", index_col=0).reindex(res.table.index)
    assert np.allclose(out["padj"], res.table["padj"], equal_nan=True)


def test_enrichment_scripts_run(tmp_path):
    from labseq.analysis.enrichment import gsea_prerank, ora

    rng = np.random.default_rng(3)
    universe = [f"G{i}" for i in range(400)]
    sets = {f"set{j}": list(rng.choice(universe, 30, replace=False)) for j in range(12)}
    sets["hit"] = universe[:30]
    genes = universe[:20] + universe[200:205]
    r = ora(genes, sets, universe, "test", "t", 5, 1000)
    sc = codegen.ora("t", r.genes, universe, sets, {"smallest set": 5, "largest set": 1000})
    d = _run_script(sc, tmp_path, comments=True)
    out = pd.read_csv(d / "enrichment.tsv", sep="\t")
    assert out.iloc[0]["Term"] == r.table.iloc[0]["term"] == "hit"
    rank = pd.Series(np.linspace(3, -3, len(universe)), index=universe)
    g = gsea_prerank(rank, sets, "test", "t", permutations=100, min_size=5, max_size=500)
    sc = codegen.gsea("t", rank, sets, {"permutations": 100, "smallest set": 5, "largest set": 500, "seed": 42})
    d2 = tmp_path / "g"
    d2.mkdir()
    d = _run_script(sc, d2, comments=False)
    out = pd.read_csv(d / "gsea.tsv", sep="\t").set_index("Term")
    assert np.isclose(float(out.loc["hit", "NES"]), float(g.table.set_index("term").loc["hit", "NES"]))


def _open_code(at, prefix: str) -> str:
    k = next(b.key for b in at.button if b.key and b.key.startswith(prefix))
    at.button(key=k).click().run()
    assert not at.exception, at.exception
    return code_src(at)


def code_src(at) -> str:
    """The code shown in the code window (coloured HTML) as plain text."""
    import html
    import re

    bodies = [e.proto.body for e in at.get("html") if "-src" in e.proto.body]
    return "\n".join(html.unescape(m) for b in bodies for m in re.findall(r'-src"[^>]*>(.*?)</textarea>', b, re.S))


def test_code_on_rna_peaks_and_te_pages():
    from labseq.modules import integrate as INT
    from labseq.modules import transposons as TP

    ws = _fresh_ws("rna")
    INT.load_example(ws)
    at = _page("rnaseq_de", "rna").run()
    assert not at.exception, at.exception
    src = _open_code(at, "code_de_")
    assert "DeseqDataSet" in src and "DESeqDataSetFromMatrix" in src and "References" not in src
    ws.assay = "chip"
    at = _page("chrom_diff", "chip").run()
    assert not at.exception, at.exception
    assert "DeseqStats" in _open_code(at, "code_chrom_")
    TP.load_example(ws)
    ws.assay = "rna"
    at = _page("transposons", "rna").run()
    at.button(key="te_de_go").click().run()
    assert not at.exception, at.exception
    src = _open_code(at, "code_te_")
    assert "size_factors.tsv" in src and "TE group" in src


def test_exported_methylation_heatmap_names_beside_the_strip():
    """Gene names of the exported heatmap stand left of the hyper / hypo strip, not under it."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from labseq import meth_plots as MP

    cols = ["a1", "a2", "b1", "b2"]
    b = pd.DataFrame(np.linspace(5, 95, 40).reshape(10, 4), index=[f"Gene{i}" for i in range(10)], columns=cols)
    split = pd.Series(["hyper"] * 5 + ["hypo"] * 5, index=b.index)
    fig = MP.s_meth_heatmap(b, pd.Series(["a", "a", "b", "b"], index=cols), row_split=split)
    fig.canvas.draw()
    ax = fig.axes[0]
    strip = ax.transData.transform((-1.1, 0))[0]
    names = [t for t in ax.get_yticklabels() if t.get_text()]
    assert len(names) == 10 and max(t.get_window_extent().x1 for t in names) <= strip
    plt.close(fig)
