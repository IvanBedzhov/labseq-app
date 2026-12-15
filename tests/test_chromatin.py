"""Chromatin (ChIP-seq, CUT&RUN, ATAC-seq): readers, analyses and every page on the bundled examples."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from labseq.analysis import great as GR
from labseq.analysis import motifs as MO
from labseq.analysis import peaks as PK
from labseq.analysis import signal as SG
from labseq.core import chromatin as C

TIMEOUT = 300


# --------------------------------------------------------------------------- readers and analyses


def test_read_peak_formats():
    narrow = b"chr1\t100\t300\tp1\t50\t.\t5.2\t10\t8\t90\nchr1\t500\t700\tp2\t20\t.\t2.1\t4\t3\t-1\n"
    df, fmt = C.read_peaks(narrow, "x_peaks.narrowPeak")
    assert fmt == "narrowPeak" and list(df["summit"].fillna(-1)) == [90, -1] and df["signal"].iloc[0] == 5.2
    seacr = b"chr2\t10\t500\t123.4\t8\tchr2:200-210\n"
    df, fmt = C.read_peaks(seacr, "s.seacr.peaks.stringent.bed")
    assert fmt == "SEACR" and df["signal"].iloc[0] == 123.4
    bed3, fmt = C.read_peaks(b"track name=x\nchr3\t1\t50\n", "a.bed")
    assert fmt == "bed" and len(bed3) == 1 and bed3["name"].iloc[0] == "peak_1"


def test_count_table_and_sample_names():
    fc = (b"# featureCounts\nGeneid\tChr\tStart\tEnd\tStrand\tLength\t/x/KO_REP1.mLb.clN.sorted.bam\tWT_REP1\n"
          b"Interval_1\tchr1\t101\t300\t+\t200\t5\t7\n")
    counts, coords = C.read_count_table(fc, "consensus_peaks.mLb.clN.featureCounts.txt")
    assert list(counts.columns) == ["KO_REP1", "WT_REP1"] and coords.loc["Interval_1", "start"] == 100
    tbl = b"peak,A_1,A_2\nchr1:10-50,3,4\n"
    counts, coords = C.read_count_table(tbl, "x.csv")
    assert coords.iloc[0]["end"] == 50 and counts.iloc[0].tolist() == [3, 4]
    sheet = C.guess_samples(["KO_rep1", "KO_rep2", "WT_R1"])
    assert sheet["group"].tolist() == ["KO", "KO", "WT"]


def test_intervals_and_consensus():
    a = pd.DataFrame({"chrom": ["c", "c", "c"], "start": [0, 50, 500], "end": [100, 150, 600]})
    m = PK.merge_regions(a)
    assert m[["start", "end"]].values.tolist() == [[0, 150], [500, 600]]
    b = pd.DataFrame({"chrom": ["c"], "start": [140], "end": [160]})
    assert PK.overlaps(a, b).tolist() == [False, True, False]
    peaks = {"s1": a, "s2": b}
    cons = PK.consensus_peaks(peaks, min_samples=2)
    assert len(cons) == 1 and cons["n_samples"].iloc[0] == 2


def test_gtf_annotation_and_great():
    gtf = (b'c\tx\tgene\t1001\t8000\t.\t+\t.\tgene_id "G1"; gene_name "A";\n'
           b'c\tx\texon\t1001\t1200\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
           b'c\tx\texon\t7801\t8000\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
           b'c\tx\tgene\t50001\t60000\t.\t-\t.\tgene_id "G2"; gene_name "B";\n')
    genes = C.read_gtf(gtf, "g.gtf")
    assert genes.genes.loc["G2", "tss"] == 59999
    reg = pd.DataFrame({"chrom": ["c", "c", "c"], "start": [900, 5000, 30000], "end": [1100, 5050, 30100]},
                       index=["p1", "p2", "p3"])
    ann = PK.annotate(reg, genes)
    assert ann.loc["p1", "feature"].startswith("Promoter") and ann.loc["p2", "feature"] == "Intron"
    assert ann.loc["p3", "feature"] == "Distal intergenic"
    res = GR.great(reg, genes.genes, {"TERM": ["A"], "OTHER": ["B", "A", "X"]}, {"c": 100000}, min_genes=1)
    assert "TERM" in res.table.index and res.table.loc["TERM", "regions_hit"] >= 2


def test_motif_scan_finds_planted_site():
    rng = np.random.default_rng(0)
    motif = MO.Motif("M1", "TEST", "x", "", np.array([[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0],
                                                       [0, 0, 0, 10], [10, 0, 0, 0], [0, 0, 10, 0]]).T)
    bg = ["".join(rng.choice(list("ACGT"), 200)) for _ in range(200)]
    fg = [s[:90] + "ACGTAG" + s[96:] for s in bg[:100]]
    hits = MO.best_hits(fg + bg[100:], [motif], 0.95)
    assert hits[:100, 0].all() and hits[100:, 0].mean() < 0.3
    t = MO.enrichment(hits[:100], hits[100:], [motif])
    assert t["padj"].iloc[0] < 1e-10
    # reverse complement is found too
    rc = [s[:90] + "CTACGT" + s[96:] for s in bg[:10]]
    assert MO.best_hits(rc, [motif], 0.95)[:, 0].all()


@pytest.mark.parametrize("assay", ["atac", "chip", "cutrun"])
def test_example_data(assay):
    cd = C.prepare(C.example_chromatin(assay))
    assert len(cd.samples) == 4 and cd.counts is not None and cd.counts.shape[1] == 4
    assert cd.groups().nunique() == 2 and set(cd.bigwigs) >= set(cd.sample_names)
    assert "nearest_gene" in cd.consensus.columns and cd.genes is not None
    assert cd.frip is not None and len(cd.insert_sizes) >= 4
    s = SG.tss_enrichment(cd.bigwigs[cd.sample_names[0]], cd.genes.tss(True))[0]
    assert s > 1.2  # signal is enriched at TSSs in all three examples
    seqs = MO.Sequences(cd.genome_fasta)
    got, idx = MO.region_sequences(seqs, cd.consensus.head(50), 200)
    assert len(got) == 50 and all(len(x) == 200 for x in got)


def test_chromvar_runs():
    cd = C.prepare(C.example_chromatin("atac"))
    seqs = MO.Sequences(cd.genome_fasta)
    motifs = MO.motifs_for("fungi")[:40]
    s, idx = MO.region_sequences(seqs, cd.consensus, 300)
    hits = MO.best_hits(s, motifs, 0.85)
    res = MO.chromvar(cd.counts.loc[idx], s, hits, motifs, n_bg=10)
    assert res.z.shape[1] == 4 and np.isfinite(res.z.to_numpy()).mean() > 0.9


# --------------------------------------------------------------------------- pages


def page(module_name: str, assay: str) -> AppTest:
    script = f"""
from labseq.app import workspace
from labseq.modules.{module_name} import MODULE
ws = workspace()
ws.assay = "{assay}"
MODULE.render(ws)
"""
    return AppTest.from_string(script, default_timeout=TIMEOUT)


def no_errors(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("assay", ["atac", "cutrun", "chip"])
def test_chromatin_pages(assay):
    from labseq.app import workspace

    ws = workspace()
    ws.chrom.clear()
    ws.assay = assay
    at = page("chrom_import", assay).run()
    no_errors(at)
    next(b for b in at.button if b.label == "Load example data").click().run()
    no_errors(at)
    cd = ws.chrom[assay]
    assert cd.counts is not None

    at = page("chrom_qc", assay).run()
    no_errors(at)
    keys = {c.key for c in at.get("plotly_chart")}
    assert any("fragsizes" in k for k in keys) and any("pca" in k for k in keys) and any("tssprof" in k for k in keys)

    at = page("chrom_diff", assay).run()
    no_errors(at)
    next(b for b in at.button if b.label == "Run").click().run()
    no_errors(at)
    assert ws.results.get(f"cde@{assay}")
    assert any("volcano" in c.key for c in at.get("plotly_chart"))

    at = page("chrom_peaks", assay).run()
    no_errors(at)
    at = page("chrom_annot", assay).run()
    no_errors(at)
    assert any("ann_feat" in c.key for c in at.get("plotly_chart"))
    at = page("chrom_signal", assay).run()
    no_errors(at)
    assert any("sig_prof" in c.key for c in at.get("plotly_chart"))
    at = page("chrom_browser", assay).run()
    no_errors(at)

    at = page("chrom_motifs", assay).run()
    no_errors(at)
    at.selectbox(key=f"chrom_{assay}_mo_set").set_value("All consensus peaks").run()
    at.number_input(key=f"chrom_{assay}_mo_max").set_value(150).run()
    next(b for b in at.button if b.label == "Find motifs").click().run()
    no_errors(at)
    assert ws.results.get(f"motifs@{assay}")
    at = page("chrom_great", assay).run()
    no_errors(at)


def test_rna_chromatin_integration():
    """RNA DE table + chromatin DE on matching gene symbols."""
    cd = C.prepare(C.example_chromatin("atac"))
    genes = cd.consensus["nearest_gene"].dropna().unique()[:300]
    rng = np.random.default_rng(1)
    peak = pd.DataFrame({"log2FoldChange": rng.normal(0, 2, len(cd.consensus)),
                         "padj": rng.uniform(0, 0.1, len(cd.consensus))}, index=cd.consensus.index)
    rna = pd.DataFrame({"gene_name": genes, "log2FoldChange": rng.normal(0, 2, len(genes)),
                        "padj": rng.uniform(0, 0.1, len(genes))}, index=pd.Index(genes, name="gene_id"))
    linked = GR.link_peaks(peak, cd.consensus, 50_000)
    m = GR.integrate(rna, linked)
    assert len(m) > 100 and {"lfc_a", "lfc_b", "category", "quadrant"} <= set(m.columns)


def test_pages_explain_missing_inputs():
    """Ivan's rule: when the data can't support an analysis, pages explain why instead of breaking.
    One sample per group, no bigWigs, no FASTA and no gene annotation."""
    from labseq.app import workspace

    cd = C.example_chromatin("atac")
    keep = list(cd.samples.index[[0, 2]])
    cd.samples = cd.samples.loc[keep]
    cd.peaks = {k: v for k, v in cd.peaks.items() if k in keep}
    cd.bigwigs, cd.genome_fasta, cd.genes, cd.insert_sizes = {}, None, None, None
    cd.frip = cd.frip.loc[[k for k in keep if k in cd.frip.index]] if cd.frip is not None else None
    cd = C.prepare(cd)
    assert list(cd.counts.columns) == keep
    ws = workspace()
    ws.chrom.clear()
    ws.assay = "atac"
    ws.set_chrom("atac", cd)
    for mod in ["chrom_qc", "chrom_diff", "chrom_peaks", "chrom_annot", "chrom_signal", "chrom_browser",
                "chrom_motifs", "chrom_great"]:
        at = page(mod, "atac").run()
        assert not at.exception, (mod, [e.value for e in at.exception])
        buttons = [b for b in at.button if b.label in ("Run", "Find motifs", "Compute profiles")]
        for b in buttons:
            if not b.disabled:
                b.click().run()
                assert not at.exception, (mod, b.label, [e.value for e in at.exception])
