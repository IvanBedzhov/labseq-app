"""0.7.0: methylation views, methylation tools, locus view (BAM reads), integration and transposable elements."""

from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from labseq.analysis import methreads as R
from labseq.analysis import methtools as T
from labseq.analysis import te as TE
from labseq.core import methylation as ME
from labseq.core import repeats as RP

HERE = Path(__file__).resolve().parent
BAMS = HERE / "data" / "bam"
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
from labseq.app import workspace
from labseq.modules.{module} import MODULE
ws = workspace()
ws.assay = "{assay}"
MODULE.render(ws)
""", default_timeout=TIMEOUT)


def _keys(at) -> set[str]:
    return {c.key for c in at.get("plotly_chart")}


@pytest.fixture(scope="module")
def example_md():
    from labseq.app import workspace
    from labseq.modules import meth_import as MI

    ws = workspace()
    ws.chrom.clear()
    ws.results.clear()
    ws.cache.clear()
    MI.load_example_into(ws, EXAMPLE / "methylation")
    return ws.chrom["meth"]


# --------------------------------------------------------------------------- analysis


def test_segments_entropy_classes(example_md):
    md = example_md
    smp = T.group_samples(md, "total", "liver")
    seg = T.segments(md, "total", smp, T.SegmentSettings())
    n = seg["type"].value_counts()
    assert n.get("LMR", 0) > 100 and n.get("UMR", 0) > 50
    assert seg.loc[seg["type"] == "UMR", "n_cpg"].min() > seg.loc[seg["type"] == "LMR", "n_cpg"].max() - 1
    h = T.entropy_hist(md, "total")
    assert np.allclose(h.sum(), 100, atol=1)
    tab, how = T.promoter_classes(md, _seqs(md), "total")
    assert how == "sequence" and set(tab["cls"]) == {"HCP", "ICP", "LCP"}
    lcp, hcp = (tab.loc[tab["cls"] == c].filter(like="% ").mean().mean() for c in ("LCP", "HCP"))
    assert lcp > hcp + 20  # CpG-poor promoters are methylated, CpG island promoters are not


def _seqs(md):
    from labseq.modules.meth_diff import sequences

    return sequences(md)


def test_clock_on_its_own_cpgs():
    tab, inter = T.clock_table()
    assert len(tab) == 582 and inter == pytest.approx(30.3172)
    rng = np.random.default_rng(0)
    cpg = pd.DataFrame({"chrom": pd.Categorical(tab["chrom"].astype(str)), "pos": tab["pos"].to_numpy() - 1})
    cpg = cpg.sort_values(["chrom", "pos"]).reset_index(drop=True)
    cpg["chrom"] = pd.Categorical(cpg["chrom"].astype(str), sorted(cpg["chrom"].astype(str).unique()))
    cov = np.full((len(cpg), 2), 30, np.int32)
    meth = np.column_stack([rng.binomial(30, 0.5, len(cpg)), rng.binomial(30, 0.5, len(cpg))]).astype(np.int32)
    md = ME.MethData(assay="meth", samples=pd.DataFrame({"group": ["a", "b"], "mark": ["total"] * 2,
                                                         "pair": ["a", "b"]}, index=["a1", "b1"]),
                     cpg=cpg, meth=meth, cov=cov)
    age, info = T.clock(md)
    assert info["covered_any"] == 582
    assert np.isfinite(age["age (months)"]).all()


def test_imprinting_regions_and_hmc_ratio(example_md):
    reg, _missing = T.icr_regions(example_md.genes.genes)
    assert {"H19", "Snrpn", "Peg3"} <= set(reg["gene_name"])
    import sys

    sys.path.insert(0, str(HERE))
    from test_methylation import _simulated

    md = _simulated()
    tiles = ME.tiles(md, 1000, 3)
    h = T.hmc_ratio(md, tiles, 5, 3)
    assert {"total", "5hmC", "5mC", "ratio", "group"} <= set(h.columns)
    wt, ko = (h[h["group"] == g]["5hmC"].mean() for g in ("WT", "KO"))
    assert wt > ko  # KO lost 5hmC in the simulation
    assert len(T.tet_like(h, "WT", 10, 0.2)) > 0


# --------------------------------------------------------------------------- reads from BAM


def test_bismark_reads_discordance_asm():
    ref = (BAMS / "ref.fa").read_text().split()[1]
    c = R.calls(str(BAMS / "liver_1.bam"), "chr11", 0, 5000)
    assert len(c) > 500 and all(ref[p:p + 2] == "CG" for p in c["pos"].unique())
    assert 0.7 < c["methylated"].mean() < 0.9
    f = R.calls(str(BAMS / "forebrain_1.bam"), "chr11", 0, 5000)
    assert f["methylated"].mean() < 0.4
    d = R.discordance(c)
    assert d["reads"] > 100 and 0 <= d["pdr"] <= 100
    m = R.read_matrix(c, 50)
    assert m.shape[0] == 50 and set(np.unique(m.values[~np.isnan(m.values)])) <= {0.0, 1.0}
    asm = R.asm_scan(str(BAMS / "liver_1.bam"), "chr11", 1900, 2100)
    assert len(asm) == 1 and asm.loc[0, "pos"] == 2000 and abs(asm.loc[0, "delta"]) > 80
    assert asm.loc[0, "padj"] < 1e-5


def test_modbam_reads():
    ref = (BAMS / "ref.fa").read_text().split()[1]
    c = R.calls(str(BAMS / "nanopore.bam"), "chr11", 0, 5000)
    assert len(c) > 500 and all(ref[p:p + 2] == "CG" for p in c["pos"].unique())
    assert 0.4 < c["methylated"].mean() < 0.6  # every other call is methylated


# --------------------------------------------------------------------------- repeats and TEs


OUT = """   SW  perc perc perc  query      position in query           matching       repeat              position in  repeat
score  div. del. ins.  sequence    begin     end    (left)    repeat         class/family         begin  end (left)   ID

  1320   15.6  6.2  1.5  chr1        3000002 3000097 (192375721) C L1_Mus3        LINE/L1             (3434) 3292 3200    1
 12345    1.2  0.1  0.0  chr1        3100000 3106000 (192375721) +  L1Md_T        LINE/L1                 1 6000  (500)    2
   300   20.0  1.0  1.0  chr1        3200000 3200100 (192375721) +  (CA)n         Simple_repeat           1  100    (0)    3
"""


def test_repeat_readers(tmp_path):
    p = tmp_path / "x.out"
    p.write_text(OUT)
    t = RP.tidy(RP.read(p))
    assert list(t["name"]) == ["L1_Mus3", "L1Md_T"]  # simple repeats dropped
    assert t.loc[t["name"] == "L1Md_T", "cons_frac"].iloc[0] > 0.9
    assert t.loc[t["name"] == "L1Md_T", "div"].iloc[0] == pytest.approx(1.2)
    bed = tmp_path / "x.bed"
    bed.write_text("chr1\t100\t200\tB1_Mm\t0\t+\nchr1\t500\t900\tIAPEz-int\t0\t-\n")
    with pytest.raises(RP.RepeatError):  # no family / class: a plain note, not a guess
        RP.from_file(bed)
    bed.write_text("chr1\t100\t200\tB1_Mm:Alu:SINE\t0\t+\nchr1\t500\t900\tIAPEz-int:ERVK:LTR\t0\t-\n")
    rb = RP.from_file(bed)
    assert len(rb) == 2 and set(rb.table["name"]) == {"B1_Mm", "IAPEz-int"}
    assert list(rb.overlaps("chr1", 150, 160)) == [0]
    rep = RP.example()
    assert rep is not None and len(rep) > 100_000
    assert {"L1", "ERVK", "B2"} <= set(rep.table["family"].astype(str))


def test_te_counts_and_de():
    te, genes = TE.read_counts(str(EXAMPLE / "rna" / "te_counts.tsv.gz"))
    assert te.shape[1] == 4 and te.index.str.count(":").min() == 2
    fam = TE.collapse(te, "family")
    assert "L1:L1:LINE" in fam.index and fam.values.sum() == te.values.sum()
    text = "gene/TE\ta\tb\nENSG1\t10\t20\nL1Md_T:L1:LINE\t5\t9\n"
    te2, g2 = TE.read_counts(io.BytesIO(gzip.compress(text.encode())))
    assert list(te2.index) == ["L1Md_T:L1:LINE"] and list(g2.index) == ["ENSG1"]


def test_te_peaks_and_methylation(example_md):
    rep = RP.example()
    rng = np.random.default_rng(0)
    t = rep.table[rep.table["family"].astype(str) == "L1"].sample(200, random_state=0)
    peaks = pd.DataFrame({"chrom": t["chrom"].astype(str), "start": t["start"], "end": t["start"] + 50})
    other = pd.DataFrame({"chrom": "chr11", "start": rng.integers(3_000_000, 120_000_000, 200)})
    other["end"] = other["start"] + 50
    e = TE.peak_enrichment(rep, pd.concat([peaks, other], ignore_index=True), "family", 5, {"chr11": 122_082_543})
    assert e.set_index("group").loc["L1", "log2 obs/exp"] > 0.5
    m = TE.meth_by_group(example_md, rep, "total", "family")
    assert m["pct"].between(0, 100).all() and "L1" in set(m["group"])
    d = TE.meth_diff_by_group(example_md, rep, "total", "forebrain", "liver", "family")
    assert d["delta"].notna().all()
    a = TE.age_table(example_md, rep, ["L1Md_T", "B1_Mm"], "total")
    assert len(a) and a["pct"].between(0, 100).all()


# --------------------------------------------------------------------------- pages


def test_new_meth_pages_with_example():
    from labseq.modules import meth_import as MI

    ws = _fresh_ws()
    MI.load_example_into(ws, EXAMPLE / "methylation")
    at = _page("meth_tools").run()
    assert not at.exception, at.exception
    assert {"plot_mtool_seg_n_total", "plot_mtool_ent_hist_total"} <= _keys(at)
    assert any("Too few clock CpGs" in str(w.value) for w in at.warning)
    at = _page("meth_locus").run()
    assert not at.exception, at.exception
    assert any(k.startswith("plot_mloc_lolli") for k in _keys(at))
    # link the synthetic BAMs (named after the samples) and look at reads + allele-specific methylation
    at.text_input(key="mloc_text").set_value("chr11:0-5000").run()
    at.text_input(key="mloc_bamdir").set_value(str(BAMS)).run()
    at.button(key="mloc_bamlink").click().run()
    assert not at.exception, at.exception
    assert ws.chrom["meth"].bams.get("liver_1", "").endswith("liver_1.bam")
    at.run()
    assert "plot_mloc_reads" in _keys(at)
    at.button(key="mloc_asm").click().run()
    assert not at.exception, at.exception
    at = _page("meth_diff").run()
    assert not at.exception, at.exception
    keys = _keys(at)
    for k in ("_volc", "_ma", "_manh", "_karyo", "_len", "_feat", "_fenr"):
        assert any(x.endswith(k) for x in keys), (k, keys)
    at = _page("meth_regions").run()
    assert not at.exception, at.exception
    assert any(k.startswith("plot_mreg_pcls") for k in _keys(at))


def test_expression_tabs_and_transposons():
    from labseq.modules import integrate as INT
    from labseq.modules import transposons as TP

    ws = _fresh_ws("rna")
    INT.load_example(ws)
    at = _page("meth_expression").run()
    assert not at.exception, at.exception
    assert {"plot_mx_scatter", "plot_mx_overlap", "plot_mx_strata_total", "plot_mx_mo_box_total"} <= _keys(at)
    at.radio(key="mx_kind").set_value(at.radio(key="mx_kind").options[1]).run()
    assert not at.exception and "plot_mx_starburst" in _keys(at)
    # transposable elements: no annotation yet -> a note; then the example
    at = _page("transposons", "rna").run()
    assert not at.exception, at.exception
    assert not _keys(at)
    TP.load_example(ws)
    at = _page("transposons", "rna").run()
    assert not at.exception, at.exception
    at.button(key="te_de_go").click().run()
    assert not at.exception, at.exception
    keys = _keys(at)
    for k in ("te_an_bars", "te_volc", "te_cls", "te_pk_enr", "te_me_bars_total", "te_me_age_total", "te_x_heat"):
        assert f"plot_{k}" in keys, (k, keys)
    for key, v in (("te_x_level", "name"), ("te_x_order", "cluster"), ("te_x_show", "values")):
        at.selectbox(key=key).set_value(v).run()
        assert not at.exception, (key, at.exception)
        assert "plot_te_x_heat" in _keys(at)
    at.segmented_control(key="te_x_rel").set_value("relative").run()
    assert not at.exception, at.exception
    res = next(iter(ws.te["results"].values()))
    assert res.table["padj"].notna().sum() > 50
    from labseq import project, report

    assert "Transposable elements" in report.methods_text(ws)
    blob = project.dump(ws)
    ws2 = _fresh_ws("rna")
    project.load(ws2, blob)
    assert len(ws2.te["rep"]) == len(ws.te["rep"])


def test_joint_share_tab():
    import sys

    sys.path.insert(0, str(HERE))
    from test_methylation import _simulated

    from labseq.modules import meth_import as MI

    ws = _fresh_ws()
    ws.set_chrom("meth", MI.finish(_simulated()))
    at = _page("meth_joint").run()
    at.selectbox(key="mj_level").set_value("tiles").run()
    assert not at.exception, at.exception
    assert "plot_mj_share" in _keys(at)


# --------------------------------------------------------------------------- static (matplotlib) twins


def test_static_twins():
    import matplotlib

    matplotlib.use("Agg")
    from labseq import meth_plots as MP

    lev = pd.DataFrame({"a": [0, 50, 100.0], "b": [10, np.nan, 90.0]}, index=[100, 150, 220])
    groups = pd.Series({"a": "x", "b": "y"})
    m = pd.DataFrame([[1, 0, np.nan], [np.nan, 1, 1]], columns=[100, 150, 220], index=["r1", "r2"])
    d = pd.DataFrame({"x": ["L1", "B2", "L1", "B2"], "y": [80, 60, 70, 50], "g": ["a", "a", "b", "b"]})
    line = pd.DataFrame({"x": [1, 2, 1, 2], "y": [3, 4, 5, 6], "s": ["p", "p", "q", "q"]})
    for fig in (MP.s_lollipop(lev, groups), MP.s_read_plot(m), MP.s_grouped_bars(d, "x", "y", "g", band=(35, 65)),
                MP.s_line_groups(line, "x", "y", "s"), MP.s_xy_scatter(line, "x", "y", "s")):
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        assert buf.tell() > 1000


def test_builtin_repeatmasker_download(monkeypatch, tmp_path):
    """The download is read as gzip from its content (it was parsed as plain text in 0.7.0), and a proxy / error
    page gives a plain RepeatError instead of a parser crash."""
    from labseq import net

    rows = [[585, 100, 1, 1, 1, "chr1", 3000000, 3000500, -1, "+", "L1Md_T", "LINE", "L1", 1, 500, -100, 1],
            [585, 100, 1, 1, 1, "chr1", 3001000, 3001200, -1, "-", "B1_Mm", "SINE", "Alu", -5, 140, 1, 2]]
    good = gzip.compress("\n".join("\t".join(map(str, r)) for r in rows).encode() + b"\n")

    class Resp(io.BytesIO):
        headers: dict = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(net, "urlopen", lambda url, timeout=30: Resp(good))
    rep = RP.builtin("mm10")
    assert len(rep) == 2 and set(rep.table["family"].astype(str)) == {"L1", "Alu"}
    assert RP.have("mm10") and len(RP.builtin("mm10")) == 2  # from the cache
    RP.cached("mm10").unlink()
    monkeypatch.setattr(net, "urlopen", lambda url, timeout=30: Resp(b"<html>blocked</html>\n" * 50))
    with pytest.raises(RP.RepeatError):
        RP.builtin("mm10")
    assert not RP.have("mm10")
