"""2026-12-20 afternoon list (0.5.0): RNA-seq reads in the genome browser, Integrate links, theme and shutdown fixes."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from labseq.core import rnatracks as RT

DATA = Path(__file__).parent / "data"
CHR19 = 61431566  # mm10: the bigWigs are recognised as mm10 from their header
GENE_POS = 3066815  # Gm38527 on chr19


def _bigwig(path: Path, level: float, seed: int = 0) -> None:
    import pybigtools

    rng = np.random.default_rng(seed)
    start = GENE_POS - 20_000
    vals = rng.gamma(2, level, 400)
    entries = [("chr19", start + i * 100, start + (i + 1) * 100, float(v)) for i, v in enumerate(vals)]
    w = pybigtools.open(str(path), "w")
    w.write({"chr19": CHR19}, iter(entries))


def _sj(path: Path, reads: int) -> None:
    rows = [f"chr19\t{GENE_POS + a}\t{GENE_POS + b}\t1\t1\t1\t{reads}\t2\t40\n"
            for a, b in ((500, 2500), (3000, 6000), (500, 6000))]
    path.write_text("".join(rows))


def nfcore_folder(root: Path, samples: list[str]) -> Path:
    """A minimal nf-core/rnaseq results layout: stranded bigWigs, markdup BAMs, STAR junctions."""
    res = root / "results" / "star_salmon"
    (res / "bigwig").mkdir(parents=True)
    (res / "log").mkdir()
    for i, s in enumerate(samples):
        _bigwig(res / "bigwig" / f"{s}.forward.bigWig", 2 + i, i)
        _bigwig(res / "bigwig" / f"{s}.reverse.bigWig", 1, 100 + i)
        _sj(res / "log" / f"{s}.SJ.out.tab", 5 + i)
    s0 = samples[0]
    for name in (f"{s0}.sorted.bam", f"{s0}.markdup.sorted.bam"):
        shutil.copy(DATA / "mini.bam", res / name)
        shutil.copy(DATA / "mini.bam.bai", res / f"{name}.bai")
    (res / "bigwig" / "Unknown_sample.forward.bigWig").write_bytes(b"")
    return root / "results"


def test_match_sample_and_strand():
    samples = ["Sample1", "Sample10", "WT_1", "WT_10"]
    assert RT.match_sample("Sample1.forward.bigWig", samples) == "Sample1"
    assert RT.match_sample("Sample10.reverse.bigWig", samples) == "Sample10"
    assert RT.match_sample("WT_10.markdup.sorted.bam", samples) == "WT_10"
    assert RT.match_sample("WT_1.SJ.out.tab", samples) == "WT_1"
    assert RT.match_sample("other.bigWig", samples) is None
    assert RT.strand_of("Sample1.forward.bigWig") == "+"
    assert RT.strand_of("Sample1.reverse.bw") == "-"
    assert RT.strand_of("Sample1.bigWig") == ""


def test_scan_and_add_nfcore_folder(tmp_path):
    from labseq.core import chromatin as C

    samples = ["Sample1", "Sample2", "Sample10"]
    folder = nfcore_folder(tmp_path, samples)
    found = RT.scan(folder, samples)
    assert set(found["bigwig"]) == set(samples)
    assert set(found["bigwig"]["Sample1"]) == {"+", "-"}
    assert "markdup" in Path(found["bam"]["Sample1"][0]).name  # the deduplicated BAM is preferred
    assert set(found["junctions"]) == set(samples)
    assert any("Unknown_sample" in u for u in found["unmatched"])

    import pandas as pd

    cd = C.ChromData(assay="rna", samples=pd.DataFrame({"group": ["WT", "WT", "KO"]},
                                                       index=pd.Index(samples, name="sample")))
    notes = RT.add(cd, found)
    assert set(cd.bigwigs) == set(samples)
    assert cd.genome_build == "mm10" and cd.genes is not None
    assert any("added up" in n for n in notes)
    # the summed strands: forward + reverse over the gene
    from labseq.analysis import signal as SG

    win = SG.window({"s": cd.bigwigs["Sample1"]}, "chr19", GENE_POS - 10_000, GENE_POS + 10_000, 100)["s"]
    f = SG.window({"s": found["bigwig"]["Sample1"]["+"]}, "chr19", GENE_POS - 10_000, GENE_POS + 10_000, 100)["s"]
    assert np.nanmean(win) > np.nanmean(f) > 0
    names = {t["name"]: t for t in cd.extra_tracks}
    assert names["Sample1 reads"]["show"] is False and names["Sample1 reads"]["index_path"].endswith(".bai")
    assert {"Splice junctions: WT", "Splice junctions: KO"} <= set(names)
    from labseq.analysis import tracks as TR

    wt = TR.read_junctions(names["Splice junctions: WT"]["path"])
    assert wt["reads"].max() == (5 + 2) + (6 + 2)  # unique + multi reads of Sample1 and Sample2 added up
    # regrouping: one junction track per new group
    cd.samples["group"] = ["a", "b", "b"]
    RT.group_junctions(cd)
    assert "Splice junctions: b" in {t["name"] for t in cd.extra_tracks}


def _rna_ws(tmp_path):
    from labseq.app import workspace
    from labseq.core.io import example_dataset

    ws = workspace()
    cd, samples = example_dataset()
    ws.set_data(cd, samples)
    ws.assay = "rna"
    ws.rna_tracks = None
    folder = nfcore_folder(tmp_path, ["Sample1", "Sample2", "Sample13"])
    return ws, folder


def test_rna_browser_page(tmp_path):
    from streamlit.testing.v1 import AppTest

    from tests.test_chromatin import no_errors

    ws, folder = _rna_ws(tmp_path)
    script = """
from labseq.app import workspace
from labseq.modules.rna_browser import MODULE
ws = workspace()
ws.assay = "rna"
MODULE.render(ws)
"""
    at = AppTest.from_string(script, default_timeout=120).run()
    no_errors(at)
    at.text_input(key="rgb_folder").input(str(folder)).run()
    next(b for b in at.button if b.label == "Find and add").click().run()
    no_errors(at)
    cd = ws.rna_tracks
    assert cd is not None and set(cd.bigwigs) == {"Sample1", "Sample2", "Sample13"}
    assert any("Found 3 coverage" in c.value for c in at.caption)
    at.session_state["gb_goto"] = "Gm38527"
    at.run()
    no_errors(at)
    at.selectbox(key="rgb_groupby").set_value("treatment").run()
    no_errors(at)
    assert {"Splice junctions: Control", "Splice junctions: Treated"} & {t["name"] for t in cd.extra_tracks}


def test_rna_coverage_next_to_chromatin(tmp_path):
    """The RNA-seq group means can be shown under the ATAC tracks when the genome builds agree."""
    from labseq.app import workspace
    from labseq.core import chromatin as C
    from tests.test_chromatin import no_errors, page

    ws, folder = _rna_ws(tmp_path)
    cd = RT.ensure(ws)
    RT.add(cd, RT.scan(folder, list(cd.samples.index)), use_bams=False)
    ws = workspace()
    ws.chrom.clear()
    ws.assay = "atac"
    at = page("chrom_import", "atac").run()
    next(b for b in at.button if b.label == "Load example data").click().run()
    assert ws.chrom["atac"].genome_build == cd.genome_build == "mm10"
    at = page("chrom_browser", "atac").run()
    no_errors(at)
    seg = next(w for w in at.get("button_group") if w.key and w.key.endswith("_rna"))
    seg.set_value("Samples").run()
    no_errors(at)
    seg.set_value("Group means").run()
    no_errors(at)
    ws.chrom.clear()
    assert C  # keeps the import for readers: chromatin data come from labseq.core.chromatin


def test_view_more_and_alerts_use_the_panel_colours(monkeypatch):
    from labseq import ui

    out = []
    monkeypatch.setattr(ui.st, "markdown", lambda text, **k: out.append(text))
    monkeypatch.setattr(ui.st, "html", lambda text, **k: out.append(text), raising=False)
    ui.panel_css("#0072B2", "#F0E442")
    css = "".join(out)
    assert "stSidebarNavViewButton" in css and "#F0E442" in css
    assert "stAlertContentSuccess" in css
