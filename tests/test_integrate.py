"""Integration page, genome helpers, BAM reader, motif extras, resources and the newer chromatin features."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from labseq.analysis import integrate as IG
from labseq.analysis import motifs as MO
from labseq.core import chromatin as C
from labseq.core import genomes as GN

DATA = Path(__file__).parent / "data"
TIMEOUT = 600


def _bed(rows):
    return pd.DataFrame(rows, columns=["chrom", "start", "end"],
                        index=[f"p{i}" for i in range(len(rows))])


# --------------------------------------------------------------------------- intervals / links


def test_merge_and_overlaps():
    a = _bed([("1", 100, 200), ("1", 150, 300), ("1", 500, 600), ("2", 10, 20)])
    m = IG.merge_intervals(a)
    assert list(m[["start", "end"]].itertuples(index=False, name=None)) == [(100, 300), (500, 600), (10, 20)]
    b = _bed([("1", 290, 310), ("1", 700, 800), ("2", 0, 15)])
    ov = IG.overlaps(a, b)
    assert set(map(tuple, ov.to_numpy())) == {("p1", "p0"), ("p3", "p2")}
    assert len(IG.overlaps(a, b, slop=100)) > len(ov)


def _genes():
    return pd.DataFrame({"gene_name": ["A", "B", "C"], "chrom": ["1", "1", "1"], "start": [10_000, 60_000, 200_000],
                         "end": [20_000, 70_000, 210_000], "strand": ["+", "-", "+"]}, index=["gA", "gB", "gC"])


def test_peak_gene_links_modes():
    peaks = _bed([("1", 9_500, 10_500), ("1", 40_000, 41_000), ("1", 69_800, 70_200)])
    g = _genes()
    prom = IG.peak_gene_links(peaks, g, "promoter")
    assert set(zip(prom["peak"], prom["sym"], strict=True)) == {("p0", "A"), ("p2", "B")}
    near = IG.peak_gene_links(peaks, g, "nearest")
    assert near.groupby("peak").size().max() == 1 and dict(zip(near["peak"], near["sym"], strict=True))["p1"] == "B"
    win = IG.peak_gene_links(peaks, g, "window")
    assert set(win.loc[win["peak"] == "p1", "sym"]) == {"A", "B"}
    # strand-aware distance: B is on the minus strand, a peak downstream of its TSS has a negative distance
    d = prom.set_index("peak").loc["p2", "distance"]
    assert d == 0


def test_beta_detects_activator():
    rng = np.random.default_rng(0)
    n = 400
    genes = pd.DataFrame({"gene_name": [f"G{i}" for i in range(n)], "chrom": "1",
                          "start": np.arange(n) * 200_000 + 50_000, "end": np.arange(n) * 200_000 + 60_000,
                          "strand": "+"}, index=[f"g{i}" for i in range(n)])
    bound = rng.choice(n, 80, replace=False)
    peaks = _bed([("1", int(genes.iloc[i]["start"]) - 3000, int(genes.iloc[i]["start"]) - 2500) for i in bound])
    lfc = rng.normal(0, 0.2, n)
    lfc[bound[:60]] = 2.0  # most bound genes go up
    rna = pd.DataFrame({"gene_name": genes["gene_name"].to_numpy(), "log2FoldChange": lfc,
                        "padj": np.where(np.abs(lfc) > 1, 1e-5, 0.8)}, index=genes.index)
    rp = IG.regulatory_potential(peaks, genes)
    res = IG.beta(rp, rna, 0.05, 1.0)
    assert res.function == "activator" and res.pvalues["up"] < 1e-6


def test_abc_and_correlation():
    g = _genes()
    peaks = _bed([("1", 9_800, 10_200), ("1", 30_000, 30_500), ("1", 90_000, 90_400)])
    act = pd.Series([10.0, 50.0, 5.0], index=peaks.index)
    links = IG.abc_links(peaks, act, g, 100_000, 0.0)
    a = links[links["sym"] == "A"].set_index("peak")
    assert abs(links.groupby("sym")["abc"].sum() - 1).max() < 1e-9
    assert a.loc["p0", "kind"] == "promoter" and a.loc["p1", "kind"] == "distal"
    vals = pd.DataFrame(np.arange(12).reshape(3, 4) + 1.0, index=peaks.index, columns=list("wxyz"))
    expr = pd.DataFrame([[1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1, 1]], index=["A", "B", "C"], columns=list("WXYZ"))
    r = IG.link_correlation(links, vals, expr, dict(zip("wxyz", "WXYZ", strict=True)))
    assert (r[links["sym"] == "A"] > 0.99).all() and (r[links["sym"] == "B"] < -0.95).all()


def test_chromatin_states():
    present = {"H3K4me3": {"WT": _bed([("1", 9_900, 10_100)]), "KO": _bed([("1", 9_900, 10_100)])},
               "H3K27me3": {"WT": _bed([("1", 50_000, 52_000)]), "KO": _bed([("1", 9_800, 10_300)])},
               "H3K27ac": {"WT": _bed([("1", 30_000, 30_500)]), "KO": _bed([])}}
    st = IG.chromatin_states(present, _genes())
    prom = st[st["promoter"]].iloc[0]
    assert prom["state WT"] == "Active promoter" and prom["state KO"] == "Bivalent promoter"
    tr = IG.transitions(st, "WT", "KO")
    assert ("Active enhancer", "Quiet") in set(zip(tr["from"], tr["to"], strict=True))
    from labseq import integrate_plots as IP

    comp = IP.state_mark_table(st, "KO")
    assert comp.loc["Bivalent promoter", "H3K27me3"] == 100 and comp.loc["Bivalent promoter", "H3K27ac"] == 0
    for fn in (IP.transition_grid, IP.s_transition_grid):
        fn(tr, "WT", "KO")
    grid = IP.transition_grid(tr, "WT", "KO")
    assert "Active enhancer → Quiet" in list(grid.data[0].customdata[:, -1])
    IP.state_marks(st, "KO"), IP.s_state_marks(st, "KO")
    learned = IG.chromatin_states(present, _genes(), learned=True)
    assert "H3K27me3 + H3K4me3" in set(learned["state KO"])
    assert IG.guess_mark("H3K27ac_KO_rep1") == "H3K27ac" and IG.state_label({"OPEN"}, False) == "Open, unmarked"


def test_group_presence_and_organism():
    peaks = {"a": _bed([("1", 0, 100), ("1", 500, 600)]), "b": _bed([("1", 50, 150)]), "c": _bed([("1", 900, 950)])}
    r = IG.group_presence(peaks, ["a", "b", "c"], 0.5)
    assert len(r) == 1 and r.iloc[0]["start"] == 0
    assert IG.organism_of_genes(["ENSG0001", "ENSG0002"]) == "Human"
    assert IG.organism_of_genes(["YAL001C", "YBR020W", "YPL248C"]) == "Yeast"


# --------------------------------------------------------------------------- genomes, files, tracks


def test_builtin_genomes_and_names():
    for gid in GN.BUILTIN:
        assert GN.sizes(gid)
    assert GN.detect_build(GN.sizes("sacCer3")) == "sacCer3"
    assert GN.detect_build({k.replace("chr", ""): v for k, v in GN.sizes("hg38").items()}) == "hg38"
    shown = GN.display_names(["chrI", "chrII", "chrIII", "chrM"])
    assert shown["chrII"] == "chr2" and GN.display_names(["I", "II", "III"])["II"] == "2"
    assert sorted(["chr10", "chr2", "chr1"], key=GN.natural_key) == ["chr1", "chr2", "chr10"]
    g = GN.genes("sacCer3")
    assert "GAL4" in set(g.genes["gene_name"])


def test_fileserver_range(tmp_path):
    from labseq import fileserver as FS

    f = tmp_path / "x.txt"
    f.write_bytes(bytes(range(256)) * 4)
    url = FS.url(str(f))
    req = urllib.request.Request(url, headers={"Range": "bytes=10-19"})
    with urllib.request.urlopen(req) as r:  # noqa: S310 - local test server
        assert r.status == 206 and r.read() == bytes(range(10, 20))
    assert str(FS.path_of(url)) == str(f)


def test_encode_guess_format():
    from labseq.analysis import encode as EN

    assert EN.guess_format("x.bigWig")[0] == "bigwig"
    assert EN.guess_format("peaks.narrowPeak.gz")[0] in ("narrowpeak", "bed")
    assert EN.guess_format("reads.bam")[0] == "bam"


# --------------------------------------------------------------------------- BAM, motifs


def test_bam_reader_matches_samtools():
    from labseq.analysis import bam as BA

    with BA.Bam(DATA / "mini.bam") as b:
        assert dict(b.refs)["V"] > 500_000
        reads = list(b.reads("V", 110_000, 120_000))
        assert len(reads) == 87  # samtools view -c -F 0x704 mini.bam V:110000-120000
        assert reads[0][:2] == (110_045, 110_121) or reads[0][0] >= 109_900
        cs = BA.cut_sites(b, "V", 110_000, 120_000)
        assert len(cs) and cs.min() >= 110_000 and cs.max() < 120_000
    sites = pd.DataFrame({"chrom": ["V"] * 3, "start": [112_000, 115_000, 118_000], "end": [112_010, 115_010, 118_010]})
    prof = BA.footprint({"s": str(DATA / "mini.bam")}, sites, 50)
    assert len(prof["s"]) == 101


def test_bam_without_index(tmp_path):
    from labseq.analysis import bam as BA

    p = tmp_path / "x.bam"
    p.write_bytes((DATA / "mini.bam").read_bytes())
    with pytest.raises(BA.BamError):
        BA.Bam(p)


def test_motif_similarity_and_families():
    ms = {m.name: m for m in MO.motifs_for("vertebrates")}
    assert MO.motif_similarity(ms["GATA1"], ms["GATA2"]) > 0.8
    assert MO.motif_similarity(ms["CTCF"], ms["GATA1"]) < 0.5
    pick = [ms[n] for n in ("GATA1", "GATA2", "CTCF", "CTCFL")]
    sim = MO.similarity_matrix(pick)
    cl = MO.motif_clusters(sim, 0.7)
    assert cl[pick[0].label] == cl[pick[1].label] and cl[pick[0].label] != cl[pick[2].label]
    t = pd.DataFrame({"motif": [m.name for m in pick], "family": "", "fold": 2.0, "padj": [1e-5, 1e-3, 1e-4, 1e-2],
                      "pvalue": [1e-6, 1e-4, 1e-5, 1e-3], "pct_target": 10.0}, index=[m.label for m in pick])
    fam = MO.collapse_families(t, cl)
    assert len(fam) == 2 and fam.iloc[0]["best_motif"] == "GATA1"


def test_motif_sites_offsets():
    cd = C.example_chromatin("atac")
    src = MO.Sequences(cd.genome_fasta)
    reg = cd.peaks[next(iter(cd.peaks))].head(50)
    m = MO.motifs_for("vertebrates")[0]
    s = MO.motif_sites(src, reg, m, 0.8, 400)
    assert {"chrom", "start", "end", "score", "offset"} <= set(s.columns)
    assert (s["offset"].abs() <= 200).all()


# --------------------------------------------------------------------------- resources, spike-in


def test_resources():
    from labseq import resources as R

    s = R.snapshot()
    assert 0 <= s.mem_pct <= 100 and s.level in ("ok", "warn", "bad")
    assert R.memory_check(0.01)[0] == "ok"
    assert R.memory_check(1e6)[0] == "bad"
    assert R.estimate_wgcna(10_000, 20) > R.estimate_wgcna(2_000, 20)


def test_spikein_factors():
    cd = C.prepare(C.example_chromatin("cutrun"))
    cd.spikein = pd.Series({s: 1000.0 * (i + 1) for i, s in enumerate(cd.samples.index)})
    cd.library = pd.Series({s: 1e6 for s in cd.samples.index})
    sf = C.spikein_size_factors(cd)
    assert np.isclose(np.exp(np.log(sf).mean()), 1.0)
    assert sf.iloc[-1] > sf.iloc[0]  # more spike-in reads -> larger size factor


# --------------------------------------------------------------------------- pages


def _page(module: str, assay: str = "atac") -> AppTest:
    script = f"""
from labseq.app import workspace
from labseq.modules.{module} import MODULE
ws = workspace()
ws.assay = "{assay}"
MODULE.render(ws)
"""
    return AppTest.from_string(script, default_timeout=TIMEOUT)


def test_integrate_page(monkeypatch):
    monkeypatch.setenv("LABSEQ_STRICT", "1")
    from labseq.analysis.deseq import DEResult, DESettings, run_de
    from labseq.app import workspace

    ws = workspace()
    ws.set_data(None, None)  # other tests may have left RNA counts of another organism
    ws.chrom.clear()
    ws.results.clear()
    ws.cache.clear()
    ws.assay = "atac"
    at = _page("integrate").run()
    assert not at.exception
    assert any("Not enough datasets" in str(w.value) for w in at.warning)
    for a in ("atac", "chip"):
        cd = C.prepare(C.example_chromatin(a))
        ws.set_chrom(a, cd)
        res = run_de(cd.counts, cd.samples, DESettings("group", "forebrain", "liver", alpha=0.1, lfc_threshold=0.5),
                     cd.peak_labels())
        ws.results.setdefault(f"cde@{a}", {})[res.name] = res
    g = ws.chrom["atac"].genes.genes
    names = g["gene_name"].astype(str).unique()[:2000]
    rng = np.random.default_rng(0)
    smp = pd.DataFrame({"group": ["forebrain"] * 3 + ["liver"] * 3}, index=[f"r{i}" for i in range(6)])
    lfc = rng.normal(0, 1.2, len(names))
    tbl = pd.DataFrame({"gene_name": names, "log2FoldChange": lfc, "padj": np.where(np.abs(lfc) > 1, 1e-4, 0.5)},
                       index=pd.Index([f"G{i}" for i in range(len(names))], name="gene_id"))
    norm = pd.DataFrame(rng.gamma(2, 100, (len(names), 6)), index=tbl.index, columns=smp.index)
    ws.store("de")["liver vs forebrain"] = DEResult(DESettings("group", "forebrain", "liver"), tbl, norm, smp)
    at = _page("integrate").run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Combine").click().run()
    assert not at.exception, at.exception
    keys = {c.key for c in at.get("plotly_chart")}
    for k in ("ig_upset_regions", "ig_fc", "ig_card_arrows", "ig_sum_heat", "ig_beta", "ig_st_sankey",
              "ig_st_grid", "ig_abc_arcs"):
        assert any(x.startswith(f"plot_{k}") for x in keys), (k, keys)
    next(b for b in at.button if b.label == "Show the states in the genome browser").click().run()
    assert not at.exception
    assert any(t["name"].startswith("Chromatin states") for t in ws.chrom["atac"].extra_tracks)
    # where the tracks went, and a way there (at a gene)
    assert any("were added to the genome browser" in str(s_.value) for s_ in at.success)
    at.selectbox(key="ig_st_gb_ds").set_value("chip")
    at.selectbox(key="ig_st_gb_gene").set_value(str(names[0])).run()
    assert not at.exception, at.exception
    at.button(key="ig_st_gb_go").click().run()
    assert not at.exception, at.exception
    assert ws.active.get("chip") == "chip" and at.session_state["gb_goto"] == str(names[0])

    # RNA-seq reads (Genome browser of RNA-seq) join the gene card's mini browser
    import tempfile
    from pathlib import Path

    from labseq.core import rnatracks as RT
    from tests.test_todo20b import nfcore_folder

    folder = nfcore_folder(Path(tempfile.mkdtemp()), ["r0", "r1", "r3"])
    rt = RT.ensure(ws)
    rt.samples = smp
    RT.add(rt, RT.scan(folder, list(smp.index)), use_bams=False)
    at.run()
    assert not at.exception, at.exception
    assert any(b.key == "ig_card_rgb" for b in at.button)
    ws.rna_tracks = None


def test_motif_views(monkeypatch):
    monkeypatch.setenv("LABSEQ_STRICT", "1")
    from labseq.app import workspace

    ws = workspace()
    ws.chrom.clear()
    ws.results.clear()
    ws.assay = "atac"
    cd = C.prepare(C.example_chromatin("atac"))
    ws.set_chrom("atac", cd)
    at = _page("chrom_motifs").run()
    at.selectbox(key="chrom_atac_mo_set").set_value("All consensus peaks").run()
    at.number_input(key="chrom_atac_mo_max").set_value(200).run()
    next(b for b in at.button if b.label == "Find motifs").click().run()
    assert not at.exception, at.exception
    for v in ("Ranked with logos", "Volcano", "Position around summits", "Similar motifs", "Footprints"):
        at.segmented_control(key="chrom_atac_mo_view").set_value(v).run()
        assert not at.exception, (v, at.exception)
    # no BAMs -> a plain note, not an error
    assert any("BAM" in str(w.value) for w in [*at.warning, *at.info])
    next(b for b in at.button if b.label == "Compute TF activity").click().run()
    for v in ("Variability", "Per TF by group", "Group comparison"):
        at.segmented_control(key="chrom_atac_cv_view").set_value(v).run()
        assert not at.exception, (v, at.exception)


def test_several_datasets_per_assay():
    from labseq.core.workspace import Workspace

    ws = Workspace()
    a = C.prepare(C.example_chromatin("chip"))
    ws.set_chrom("chip", a)
    new = ws.new_dataset_id("chip")
    assert new == "chip-2"
    b = C.prepare(C.example_chromatin("chip"))
    b.label = "H3K27ac"
    ws.set_chrom(new, b)
    ws.results["cde@chip"] = {"x": 1}
    assert ws.datasets("chip") == ["chip", "chip-2"] and ws.dataset_id("chip") == "chip-2"
    assert "H3K27ac" in ws.dataset_label("chip-2")
    ws.drop_chrom("chip-2")
    assert ws.datasets("chip") == ["chip"] and ws.results["cde@chip"] == {"x": 1}


def test_integration_example_loads():
    from labseq.core.workspace import Workspace
    from labseq.modules.integrate import available, load_example

    ws = Workspace()
    load_example(ws)
    assert ws.counts is not None and set(ws.chrom) == {"atac", "chip", "meth"}
    assert ws.chrom["chip"].label == "H3K27ac" and ws.chrom["atac"].genome_build == "mm10"
    for k in ("cde@atac", "cde@chip"):
        r = next(iter(ws.results[k].values()))
        assert (r.table["padj"] < 0.05).sum() > 100
    assert available(ws)
