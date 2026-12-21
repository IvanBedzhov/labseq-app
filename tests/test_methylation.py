"""DNA methylation module: readers, statistics, 5mC / 5hmC, pages, Integrate, plus the 0.6.0 usability fixes."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from labseq.analysis import methylation as MA
from labseq.core import methylation as ME

EXAMPLE = Path(__file__).resolve().parents[1] / "labseq" / "data" / "example_integration" / "methylation"
TIMEOUT = 600


# --------------------------------------------------------------------------- readers


def _write(path: Path, text: str) -> str:
    with gzip.open(path, "wt") as f:
        f.write(text)
    return str(path)


def test_formats_and_strand_merge(tmp_path):
    # one CpG at 0-based 100 (C on + at 100, on - at 101), one at 200; lambda spike-in
    cov = "chr1\t101\t101\t50\t5\t5\nchr1\t102\t102\t100\t4\t0\nchr1\t201\t201\t0\t0\t3\nlambda\t5\t5\t1\t1\t99\n"
    c = ME.read_calls(_write(tmp_path / "a.bismark.cov.gz", cov))
    assert c.fmt == "bismark_cov" and list(c.pos) == [100, 200]
    assert list(c.meth) == [9, 0] and list(c.cov) == [14, 3]
    assert c.spikes["lambda"] == (1, 100)
    rep = ("chr1\t101\t+\t5\t5\tCG\tCGA\nchr1\t102\t-\t4\t0\tCG\tCGT\nchr1\t300\t+\t1\t99\tCHH\tCAT\n")
    c = ME.read_calls(_write(tmp_path / "a.CX_report.txt.gz", rep))
    assert c.fmt == "cpg_report" and list(c.pos) == [100] and list(c.cov) == [14] and c.chh == (1, 100)
    md_ = "track type=bedGraph description=\"CpG methylation\"\nchr1\t100\t101\t50\t5\t5\nchr1\t101\t102\t100\t4\t0\n"
    c = ME.read_calls(_write(tmp_path / "a_CpG.bedGraph.gz", md_))
    assert c.fmt == "methyldackel" and list(c.pos) == [100] and list(c.meth) == [9]
    enc = "chr1\t100\t101\t.\t10\t+\t100\t101\t0,0,0\t10\t50\nchr1\t101\t102\t.\t4\t-\t101\t102\t0,0,0\t4\t100\n"
    c = ME.read_calls(_write(tmp_path / "e.bed.gz", enc))
    assert c.fmt == "bedmethyl_encode" and list(c.cov) == [14] and list(c.meth) == [9]
    bis = "chr1\t100\t101\t0.5\t10\n"
    assert ME.read_calls(_write(tmp_path / "b.bed.gz", bis)).fmt == "biscuit"
    with pytest.raises(ME.InputError):
        ME.read_calls(_write(tmp_path / "x.txt.gz", "hello world\nfoo bar\n"))


def test_default_samples_and_pairs():
    s = ME.default_samples(["WT_1_EMseq", "WT_1_5hmC", "KO_2_EMseq", "KO_2_5hmC"])
    assert list(s["mark"]) == ["total", "5hmC", "total", "5hmC"]
    assert list(s["group"]) == ["WT", "WT", "KO", "KO"]
    md = ME.MethData(assay="meth", samples=s)
    assert len(ME.pairs(md)) == 2


# --------------------------------------------------------------------------- statistics


def _simulated(n=3000, reps=3, hmc=True, seed=0):
    """CpGs on chr1 every 50 bp; KO gains 30 points of methylation at CpGs 0-299 and, with 5hmC samples, loses
    5hmC (turned into 5mC) at CpGs 300-599."""
    rng = np.random.default_rng(seed)
    pos = np.arange(n) * 50 + 1000
    base = rng.uniform(0.1, 0.6, n)
    h_base = np.full(n, 0.2)
    rows, M, N = {}, [], []
    for g in ("WT", "KO"):
        for r in range(reps):
            b = base.copy()
            h = h_base.copy()
            if g == "KO":
                b[:300] += 0.3
                h[300:600] = 0.0  # 5hmC lost, kept as 5mC: total unchanged
                b[300:600] += 0.2
            cov = rng.poisson(20, n) + 1
            M.append(rng.binomial(cov, np.clip(b + h, 0, 1)))
            N.append(cov)
            rows[f"{g}_{r + 1}_EM"] = {"group": g, "replicate": str(r + 1), "mark": "total", "pair": f"{g}{r}"}
            if hmc:
                cov = rng.poisson(20, n) + 1
                M.append(rng.binomial(cov, h))
                N.append(cov)
                rows[f"{g}_{r + 1}_hmC"] = {"group": g, "replicate": str(r + 1), "mark": "5hmC", "pair": f"{g}{r}"}
    samples = pd.DataFrame(rows).T
    md = ME.MethData(assay="meth", samples=samples, cpg=pd.DataFrame({"chrom": pd.Categorical(["chr1"] * n),
                                                                      "pos": pos}),
                     meth=np.column_stack(M).astype(np.int32), cov=np.column_stack(N).astype(np.int32))
    return md


def test_dmc_dmr_finds_the_gained_block():
    md = _simulated(hmc=False)
    dmc, res = MA.dmc_dmr(md, "total", "group", "WT", "KO", min_cov=5, alpha=0.05, delta=10, gap=300, min_cpg=3)
    t = res.table
    assert len(t) >= 1
    hits = t[(t["padj"] < 0.05) & (t["delta"] > 20)]
    assert hits["start"].min() < 1000 + 300 * 50 and hits["end"].max() <= 1000 + 320 * 50
    # nothing called far from the block
    assert (t["start"] > 1000 + 400 * 50).sum() == 0
    assert res.summary()["up"] >= 1 and res.summary()["down"] == 0


def test_region_test_and_overdispersion():
    md = _simulated(hmc=False)
    tiles = ME.tiles(md, 1000, 3)
    res = MA.region_test(md, tiles, "total", "group", "WT", "KO", 5, 3, 0.05, 10)
    sig = res.significant()
    assert len(sig) and (sig["start"] < 1000 + 300 * 50).mean() > 0.95
    # replicates that disagree give a dispersion > 1 and a larger p-value than pooled binomial
    M = np.array([[50, 90, 10, 50]])
    N = np.array([[100, 100, 100, 100]])
    a = MA.diff_test(M, N, np.array([True, True, False, False]))
    assert a["dispersion"].iloc[0] > 1
    M2 = np.array([[70, 70, 30, 30]])
    b = MA.diff_test(M2, N, np.array([True, True, False, False]))
    assert b["pvalue"].iloc[0] < a["pvalue"].iloc[0]


def test_derived_5mc_and_states():
    md = _simulated()
    M, N, names = ME.mark_counts(md, "5mC", md.meth, md.cov)
    assert len(names) == 6 and M.shape == N.shape
    assert "5mC" in md.marks()
    tiles = ME.tiles(md, 1000, 3)
    lev = MA.joint_levels(md, tiles, "group", 5, 3)
    assert {"WT total", "WT 5hmC", "WT 5mC", "KO 5mC"} <= set(lev.columns)
    wt = MA.classify(lev["WT total"], lev["WT 5hmC"], 20, 10)
    ko = MA.classify(lev["KO total"], lev["KO 5hmC"], 20, 10)
    tr = MA.transitions(wt, ko)
    assert tr.loc["5mC + 5hmC", "5mC"] > 0  # 5hmC lost in KO, 5mC kept
    r5 = MA.region_test(md, tiles, "5mC", "group", "WT", "KO", 5, 3, 0.05, 10)
    rh = MA.region_test(md, tiles, "5hmC", "group", "WT", "KO", 5, 3, 0.05, 10)
    lost = rh.significant()
    assert len(lost) and (lost["delta"] < 0).all()
    q = MA.quadrants(r5.table["delta"], rh.table["delta"], 10)
    assert (q == "5mC↑ 5hmC↓").sum() > 0


def test_example_loads_and_regions():
    from labseq.core import chromatin as C

    files, _ = ME.scan_folder(EXAMPLE)
    assert set(files) == {"liver_1", "liver_2", "forebrain_1", "forebrain_2"}
    md = ME.load(files, pd.read_csv(EXAMPLE / "samplesheet.csv", index_col=0))
    C.use_builtin_genome(md, "mm10")
    assert len(md.cpg) > 150_000
    for k in ME.REGION_KINDS:
        assert len(ME.build_regions(md, k))
    res = MA.region_test(md, ME.build_regions(md, "promoters"), "total", "group", "liver", "forebrain")
    hox = res.table[res.table["gene_name"].str.startswith("Hoxb")]
    assert len(hox) and res.summary()["tested"] > 100
    mp = MA.metaplot(md, ME.build_regions(md, "cgi"), "total", scaled=True)
    assert mp["pct"].notna().sum() > 10
    # CpG islands are less methylated than their shores
    cgi = MA.region_levels(md, ME.build_regions(md, "cgi"), "total").mean().mean()
    shore = MA.region_levels(md, ME.build_regions(md, "shores"), "total").mean().mean()
    assert cgi < shore


# --------------------------------------------------------------------------- pages


def _page(module: str) -> AppTest:
    script = f"""
from labseq.app import workspace
from labseq.modules.{module} import MODULE
ws = workspace()
ws.assay = "meth"
MODULE.render(ws)
"""
    return AppTest.from_string(script, default_timeout=TIMEOUT)


def _fresh_ws():
    from labseq.app import workspace

    ws = workspace()
    ws.set_data(None, None)
    ws.chrom.clear()
    ws.results.clear()
    ws.cache.clear()
    ws.assay = "meth"
    return ws


def test_meth_pages_with_example(monkeypatch):
    monkeypatch.setenv("LABSEQ_STRICT", "1")
    from labseq.modules import meth_import as MI

    ws = _fresh_ws()
    at = _page("meth_import").run()
    assert not at.exception
    dsid, res = MI.load_example_into(ws, EXAMPLE)
    assert dsid == "meth" and res.summary()["tested"] > 100
    md = ws.chrom["meth"]
    assert md.bigwigs and md.peaks and md.consensus is not None
    for mod in ("meth_import", "meth_qc", "meth_diff", "meth_regions", "meth_joint", "meth_expression"):
        at = _page(mod).run()
        assert not at.exception, (mod, at.exception)
    # the 5mC + 5hmC page explains that this example has no 5hmC
    at = _page("meth_joint").run()
    assert any("5hmC samples are both needed" in str(w.value) for w in at.warning)
    # QC similarity tab and a region test from the page
    at = _page("meth_qc").run()
    assert any(c.key.startswith("plot_mqc_corr") for c in at.get("plotly_chart"))
    at = _page("meth_diff").run()
    at.selectbox(key="mdiff_level").set_value("promoters")
    at.button(key="mdiff_go").click().run()
    assert not at.exception, at.exception
    assert any("promoters" in n.lower() for n in MI.results(ws))
    keys = {c.key for c in at.get("plotly_chart")}
    assert any(k.startswith("plot_mdiff_") and k.endswith("_volc") for k in keys)
    # browser shows the methylation tracks
    at = AppTest.from_string("""
from labseq.app import workspace
from labseq.modules.chrom_browser import MODULE
ws = workspace()
ws.assay = "meth"
MODULE.render(ws)
""", default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    at = _page("chrom_motifs").run()
    assert not at.exception, at.exception
    from labseq import report

    t = report.methods_text(ws)
    assert "DNA methylation" in t and "quasi-binomial" in t and "methylKit" in t


def test_joint_page_with_5hmc(monkeypatch):
    monkeypatch.setenv("LABSEQ_STRICT", "1")
    from labseq.modules import meth_import as MI

    ws = _fresh_ws()
    md = MI.finish(_simulated())
    ws.set_chrom("meth", md)
    at = _page("meth_joint").run()
    assert not at.exception, at.exception
    at.selectbox(key="mj_level").set_value("tiles").run()
    assert not at.exception, at.exception
    keys = {c.key for c in at.get("plotly_chart")}
    for k in ("mj_bars", "mj_trans", "mj_scatter"):
        assert any(x.startswith(f"plot_{k}") for x in keys), (k, keys)
    at = _page("meth_qc").run()
    assert not at.exception, at.exception
    at = _page("meth_regions").run()
    assert not at.exception, at.exception


def test_integrate_with_methylation(monkeypatch):
    monkeypatch.setenv("LABSEQ_STRICT", "1")
    from labseq.modules import integrate as INT

    ws = _fresh_ws()
    ws.assay = "rna"
    picks = INT.load_example(ws)
    assert "meth" in picks and len(picks) == 4
    at = AppTest.from_string("""
from labseq.app import workspace
from labseq.modules.integrate import MODULE
ws = workspace()
ws.assay = "rna"
MODULE.render(ws)
""", default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Combine").click().run()
    assert not at.exception, at.exception
    keys = {c.key for c in at.get("plotly_chart")}
    for k in ("ig_fc", "ig_card_arrows", "ig_sum_heat", "ig_st_sankey"):
        assert any(x.startswith(f"plot_{k}") for x in keys), (k, keys)
    states = ws.cache.get("ig_states")
    assert states is not None
    labels = set(states.filter(like="state ").stack())
    assert any(lab.endswith(", methylated") for lab in labels) and any(lab.endswith(", unmethylated")
                                                                       for lab in labels)


# --------------------------------------------------------------------------- 0.6.0 usability fixes


def test_html_report_has_pictures():
    from labseq import plots as P
    from labseq import report
    from labseq import static_plots as S
    from labseq.core.workspace import ReportItem, Workspace

    ws = Workspace()
    m = pd.DataFrame({"total_reads": [1e6, 2e6, 3e6]}, index=["a", "b", "c"])
    ws.add_to_report("k", ReportItem("QC", "Assigned reads", P.qc_metric(m, "total_reads", None, "Reads"),
                                     lambda: S.qc_metric(m, "total_reads", None, "Reads")))
    ws.add_to_report("c", ReportItem("Figures", "Combined", None, lambda: S.qc_metric(m, "total_reads", None, "R")))
    h = report.build_html(ws)
    assert h.count("class='fig-static'") == 2  # both figures as pictures (also the one without Plotly)
    assert "fig-live" in h and "classList.add('js')" in h


def test_figure_studio_combined_to_report(monkeypatch):
    monkeypatch.setenv("LABSEQ_STRICT", "1")
    from labseq import plots as P
    from labseq import static_plots as S
    from labseq.app import workspace
    from labseq.core.workspace import ReportItem

    ws = workspace()
    ws.report.clear()
    m = pd.DataFrame({"total_reads": [1e6, 2e6, 3e6]}, index=["a", "b", "c"])
    ws.add_to_report("k1", ReportItem("QC", "Reads", P.qc_metric(m, "total_reads", None, "Reads"),
                                      lambda: S.qc_metric(m, "total_reads", None, "Reads")))
    at = AppTest.from_string("""
from labseq.app import workspace
from labseq.modules.figure_studio import MODULE
MODULE.render(workspace())
""", default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    at.button(key="fb_report").click().run()
    assert not at.exception, at.exception
    assert any(k.startswith("fb_combined_") for k in ws.report)


def test_native_window_only_on_mac(monkeypatch):
    from labseq import window

    monkeypatch.setattr(window.sys, "platform", "linux")
    assert window.native_available() is False
    assert window.open_native("http://127.0.0.1:1") is False
    monkeypatch.setattr(window.sys, "platform", "darwin")
    monkeypatch.setenv("LABSEQ_BROWSER_WINDOW", "1")
    assert window.native_available() is False
