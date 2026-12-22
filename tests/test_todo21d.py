"""0.10.0: method and accuracy fixes (known truth, null data, every option)."""

import numpy as np
import pandas as pd
import pytest

from labseq.analysis import integrate as IG
from labseq.analysis.deseq import DESettings, run_de


def _counts(n=300, seed=0):
    rng = np.random.default_rng(seed)
    cols = ["a1", "a2", "a3", "b1", "b2", "b3"]
    mu = rng.uniform(50, 500, n)[:, None]
    c = pd.DataFrame(rng.negative_binomial(20, 20 / (20 + np.repeat(mu, 6, axis=1))), columns=cols,
                     index=[f"p{i}" for i in range(n)])
    return c, pd.DataFrame({"group": ["a"] * 3 + ["b"] * 3}, index=cols)


def test_external_size_factors_change_the_result():
    """Spike-in: same counts, but twice the spike-in reads in b means b really has half the signal."""
    c, s = _counts()
    st = DESettings("group", "a", "b")
    sf = pd.Series([1.0, 1, 1, 2, 2, 2], index=c.columns)
    plain, spiked = run_de(c, s, st), run_de(c, s, st, size_factors=sf)
    assert abs(plain.table["log2FoldChange"].median()) < 0.1
    assert spiked.table["log2FoldChange"].median() == pytest.approx(-1, abs=0.1)
    ratio = spiked.normalized["b1"] / c["b1"].reindex(spiked.normalized.index)
    assert np.allclose(ratio, ratio.iloc[0])


def test_exported_code_uses_external_size_factors():
    from labseq import codegen

    c, s = _counts(60)
    sf = pd.Series([1.0, 1, 1, 2, 2, 2], index=c.columns)
    src = str(codegen.deseq(run_de(c, s, DESettings("group", "a", "b"), size_factors=sf), c, "peaks", sf))
    assert 'dds.obs["size_factors"] = sf' in src.replace('\\"', '"')


def _null_rna(n=1000):
    """RNA table as the app keeps it: sorted by adjusted p, changed genes first."""
    genes = pd.DataFrame({"gene_name": [f"G{i}" for i in range(n)], "chrom": "1", "start": np.arange(n) * 100_000,
                          "end": np.arange(n) * 100_000 + 5_000, "strand": "+"})
    lfc = np.zeros(n)
    lfc[:100], lfc[100:200] = 2, -2
    rna = pd.DataFrame({"gene_name": genes["gene_name"], "log2FoldChange": lfc,
                        "padj": np.where(lfc != 0, 1e-6, 0.9)})
    return genes, rna


def test_beta_random_regions_are_unclear():
    genes, rna = _null_rna()
    rng = np.random.default_rng(1)
    verdicts = []
    for _ in range(20):
        start = rng.integers(0, 100_000_000, 100)
        rp = IG.regulatory_potential(pd.DataFrame({"chrom": "1", "start": start, "end": start + 500}), genes, 50_000)
        verdicts.append(IG.beta(rp, rna).function)
    assert verdicts.count("unclear") >= 19, verdicts
    assert IG.beta(pd.Series(dtype=float), rna).function == "unclear"
    perm = IG.beta_permutation(pd.Series(dtype=float), rna, n=50)
    assert (perm["empirical p"] > 0.5).all()


def test_mds_runs_and_keeps_distances():
    from labseq.modules.meth_qc import _mds

    rng = np.random.default_rng(0)
    a, b = rng.normal(size=200), rng.normal(size=200)
    m = pd.DataFrame({f"{g}{i}": v + rng.normal(0, 0.1, 200) for g, v in (("a", a), ("b", b)) for i in range(3)})
    xy, _ = _mds(m)
    d = lambda p, q: float(np.hypot(*(xy.loc[p] - xy.loc[q])))  # noqa: E731
    assert list(xy.index) == list(m.columns) and d("a0", "a1") * 5 < d("a0", "b0")


# --------------------------------------------------------------------------- 0.9.0 bug check


@pytest.fixture
def bigwig(tmp_path):
    """Three CpG-like entries: most positions are not in the file at all."""
    import pybigtools

    path = str(tmp_path / "t.bw")
    pybigtools.open(path, "w").write({"chr1": 1000}, [("chr1", 10, 12, 50.0), ("chr1", 30, 31, 100.0),
                                                      ("chr1", 210, 212, 80.0)])
    return path


def test_signal_gaps_are_zero_reads_but_unknown_methylation(bigwig):
    from labseq.analysis import signal as SG

    cov = SG.values(bigwig, "chr1", 0, 400, 4)
    assert np.allclose(cov, [2.0, 0, 1.6, 0])  # 200 units over 100 bp, not the mean of the 3 covered positions
    meth = SG.values(bigwig, "chr1", 0, 400, 4, missing=np.nan)
    assert np.allclose(meth, [200 / 3, np.nan, 80, np.nan], equal_nan=True)
    reg = pd.DataFrame({"chrom": "chr1", "start": [0], "end": [100]})
    assert SG.counts_from_bigwig({"s": bigwig}, reg, fragment=1).iloc[0, 0] == 200


def test_methylation_profile_leaves_out_positions_without_cpg(bigwig):
    from labseq import chrom_plots as CP
    from labseq.analysis import signal as SG

    reg = pd.DataFrame({"chrom": "chr1", "start": [0, 200], "end": [40, 240]})
    sm = SG.compute_matrix({"s": bigwig}, reg, 20, 20, 10, missing=np.nan)
    prof = sm.profile("s")
    assert np.nanmin(prof) >= 50 and np.isnan(prof).any()
    assert CP.profile_plot(sm, ["s"]).data and CP.s_profile_plot(sm, ["s"])


def test_states_without_methylation_data_are_not_unmethylated():
    def bed(*r):
        return pd.DataFrame(r, columns=["chrom", "start", "end"])

    k27 = bed(("1", 0, 500), ("1", 5000, 5500), ("1", 9000, 9500))
    present = {"H3K27ac": {"a": k27, "b": k27}, "DNA methylation": {"a": bed(("1", 0, 1000)), "b": bed()}}
    covered = {"DNA methylation": {c: bed(("1", 0, 1000), ("1", 5000, 6000)) for c in "ab"}}
    st = IG.chromatin_states(present, covered=covered)
    assert list(st["state a"]) == ["Active enhancer, methylated", "Active enhancer, unmethylated",
                                   "Active enhancer, no methylation data"]
    assert st["state b"].iloc[0] == "Active enhancer, unmethylated"


def test_peak_with_several_summits_counts_once():
    from labseq.analysis import peaks as PK

    p = pd.DataFrame({"chrom": "1", "start": [10, 10, 90], "end": [50, 50, 95], "signal": [2.0, 9.0, 1.0],
                      "summit": [5, 30, 1]})
    assert PK.peak_stats({"s": p}).loc["s", "peaks"] == 2
    assert PK.unique_peaks(p)["summit"].tolist() == [30, 1]


def test_motif_sites_with_repeated_region_names(tmp_path):
    from labseq.analysis import motifs as MO

    fa = tmp_path / "g.fa"
    fa.write_text(">1\n" + "A" * 100 + "TGACGTCA" + "A" * 100 + "\n")
    m = MO.Motif("M", "TEST", "vertebrates", "", np.eye(4)[:, [3, 2, 0, 1, 2, 3, 1, 0]] * 100)
    reg = pd.DataFrame({"chrom": "1", "start": [54, 54], "end": [154, 154]}, index=["p", "p"])
    s = MO.motif_sites(MO.Sequences(str(fa)), reg, m, 0.95, 100)
    assert len(s) >= 2 and set(s["region"]) == {"p"}


def test_labels_stay_apart():
    from labseq import plots as P
    from labseq import static_plots as S

    long = "a very long name of a comparison between two tissues"
    lab = P.unique_labels([f"{long} up", f"{long} down", "Hgs", "Hgs"], 30)
    assert len(set(lab)) == 4 and lab[2:] == ["Hgs", "Hgs (2)"] and all(len(x) <= 30 for x in lab)
    m = pd.DataFrame(np.arange(8.0).reshape(4, 2), index=[f"{long} up", f"{long} down", "Hgs", "Hgs"], columns=list("ab"))
    fig = P.matrix_heatmap(m, text=m.astype(str), label_len=30)
    assert len(set(fig.data[-1].y)) == 4
    assert np.allclose(np.array(fig.data[-1].text, float), np.array(fig.data[-1].z, float))
    S.matrix_heatmap(m, text=m.astype(str), label_len=30)


def test_same_comparison_on_both_axes():
    from labseq.analysis import compare as C

    t = pd.DataFrame({"gene_name": list("abc"), "log2FoldChange": [2.0, -2, 0], "padj": [0.01, 0.01, 0.9]})
    m = C.fc_table(t, t)
    assert list(m["category"]) == ["Both", "Both", "Neither"] and m.columns.is_unique


def _undo_panel():
    import streamlit as st

    from labseq import ui

    ui.undo_reset("pan_")
    st.button("Clear", key="pan_tbl_clear")
    st.slider("n", 0, 10, 3, key="pan_n")


def test_undo_with_a_button_in_the_panel():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_undo_panel, default_timeout=60).run()
    at.slider(key="pan_n").set_value(7).run()
    at.slider(key="pan_n").set_value(9).run()
    at.button(key="pan_undo").click().run()
    assert not at.exception, at.exception
    assert at.slider(key="pan_n").value == 7


def test_group_colours_are_the_same_in_every_plot():
    from labseq import chrom_plots as CP
    from labseq import plots as P

    P.ST.get().assign_levels(["liver", "forebrain"])
    want = P.group_colors(["forebrain", "liver"])
    assert CP._colors(["forebrain", "liver"]) == want


def test_app_errors_are_not_blamed_on_the_data():
    from labseq import plots as P

    assert "problem in the app" in P.friendly(TypeError("unexpected keyword argument 'dissimilarity'"))
    assert "problem in the app" not in P.friendly(ZeroDivisionError("division by zero"))


def test_export_labels_do_not_cover_each_other():
    import matplotlib.pyplot as plt
    import numpy as np

    from labseq import static_plots as S

    for log in (False, True):
        fig, ax = plt.subplots(figsize=(4, 4))
        x, y = np.array([10.0, 10.2, 10.1, 60.0]), np.array([200.0, 201.0, 199.0, 50.0])
        ax.scatter(np.r_[x, 100.0, 1.0], np.r_[y, 0.0, 10.0])
        if log:
            ax.set_xscale("log")
        S.label_points(fig, ax, x, y, ["Zfp36l2", "Gm20511", "Mir7235", "Alb"], np.r_[x, 100.0, 1.0], np.r_[y, 0, 10])
        fig.canvas.draw()
        # matplotlib's annotation extent includes the line to the point, so compare the text boxes
        import matplotlib.text as mt

        boxes = [mt.Text.get_window_extent(t) for t in ax.texts]
        assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
        plt.close(fig)


def test_similar_tfs_are_grouped_under_the_expressed_one():
    import pandas as pd

    from labseq.analysis import integrate as IG

    rna = pd.DataFrame({"gene_name": ["Erg", "Elk3", "Zfp395", "Neurod1", "Hnf4a"],
                        "log2FoldChange": [0.5, 2.0, 1.0, -3.0, 4.0], "padj": 0.01,
                        "baseMean": [50.0, 900.0, 30.0, 2.0, 700.0]}, index=list("abcde"))
    info = IG.tf_info(["ERG", "ELK3", "FEV", "ZNF395", "Neurod1", "Hnf4a"], rna, ["Erg", "Fev"])
    assert info["symbol"].to_dict() == {"ERG": "Erg", "ELK3": "Elk3", "FEV": "Fev", "ZNF395": "Zfp395",
                                        "Neurod1": "Neurod1", "Hnf4a": "Hnf4a"}
    assert info["status"].to_dict() == {"ERG": "expressed", "ELK3": "expressed", "FEV": "low", "ZNF395": "expressed",
                                        "Neurod1": "low", "Hnf4a": "expressed"}
    rows = [(tf, g, n) for tf, n in (("ERG", 1), ("ELK3", 2), ("FEV", 3)) for g in ("A", "B", "C")]
    rows += [("Hnf4a", g, 1) for g in ("A", "B", "C")] + [("ZNF395", "D", 1)]
    e = pd.DataFrame(rows, columns=["tf", "gene", "n_peaks"]).assign(rna_lfc=1.0, direction="up")
    out, nodes = IG.group_similar_tfs(e, info, {"ERG": "Ets", "ELK3": "Ets", "FEV": "Ets", "Hnf4a": "NR"})
    assert set(out["tf"]) == {"Elk3 +2", "Hnf4a", "Zfp395"}  # another family with the same targets stays apart
    assert (out.loc[out["tf"] == "Elk3 +2", "n_peaks"] == 3).all() and len(out) == 7
    assert nodes.set_index("tf").loc["Elk3 +2", "similar"] == "Erg, Fev"


def test_gene_changes_peak_choice():
    import pandas as pd

    from labseq.analysis import integrate as IG

    table = pd.DataFrame({"log2FoldChange": [1.0, -4.0, 2.0], "padj": [0.01, 0.2, 0.04]}, index=["p1", "p2", "p3"])
    links = pd.DataFrame({"peak": ["p1", "p2", "p3"], "sym": "ALB", "gene_name": "Alb",
                          "distance": [500, -30_000, 1_800]})
    got = {h: IG.gene_changes(table, links, how=h).loc["ALB", "lfc"] for h in IG.PEAK_CHOICES}
    assert got["strongest"] == -4 and got["nearest"] == 1 and got["promoter"] == 2
    assert abs(got["mean"] - (-1 / 3)) < 1e-9
    assert abs(IG.gene_changes(table, links, how="mean").loc["ALB", "padj"] - 0.03) < 1e-9  # Simes: 3 x 0.01 / 1
    far = links[links["peak"] == "p2"]
    assert IG.gene_changes(table, far, how="promoter").empty


def test_change_heatmap_scales_groups_and_missing():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from labseq import integrate_plots as IP
    from labseq.analysis import integrate as IG

    m = pd.DataFrame({"RNA": [1.0, -2.0, 9.6, 0.2], "ATAC": [2.0, 1.5, np.nan, 0.1], "WGBS": [-40.0, 30.0, -20.0, 1.0]},
                     index=list("abcd"))
    p = pd.DataFrame({"RNA": [1e-5, 0.004, 0.03, 0.9], "ATAC": [1e-4] * 4, "WGBS": [0.2] * 4}, index=list("abcd"))
    units = {"WGBS": "% methylation"}
    caps = IP.column_caps(m, units)
    assert caps["RNA"] == 5 and caps["WGBS"] > 25  # an extreme fold change does not set the range
    calls = pd.DataFrame({"RNA": ["up", "down", "up", ""], "ATAC": ["up", "up", "", ""],
                          "WGBS": ["down", "", "down", ""]}, index=list("abcd"))
    g = IG.change_groups(calls, ["WGBS"])
    assert g.to_dict() == {"a": "Datasets agree", "c": "Datasets agree", "b": "Datasets disagree",
                           "d": "No significant change"}
    assert IG.change_groups(calls, ["WGBS"], "pattern")["a"] == "RNA↑ ATAC↑ WGBS↓"
    fig = IP.change_heatmap(m, units, p, groups=g)
    names = [t.name for t in fig.data if t.name]
    assert "no data" in names and "Datasets agree (2)" in names
    text = [x for t in fig.data if t.type == "scatter" and t.mode == "text" for x in t.text]
    assert sorted(set(text)) == ["*", "**", "***"] and len(text) == 6  # none on the missing cell
    for kw in ({}, {"show": "values", "groups": g}, {"own": False, "cluster": "none"}):
        IP.change_heatmap(m, units, p, **kw)
        plt.close(IP.s_change_heatmap(m, units, p, **kw))


def test_change_heatmap_in_app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from labseq.app import workspace
    from labseq.modules.integrate import load_example

    monkeypatch.setenv("LABSEQ_STRICT", "1")
    ws = workspace()
    ws.chrom.clear()
    ws.results.clear()
    ws.cache.clear()
    load_example(ws)
    at = AppTest.from_string("""
import streamlit as st
from labseq.app import workspace
from labseq.modules import integrate as I
from types import SimpleNamespace
ws = workspace()
if "comb_" not in st.session_state:
    src = I.sources(ws)
    st.session_state["comb_"] = I.combine(ws, dict(picks=list(src), comparisons={k: list(s.results)[-1] for k, s in
                                          src.items()}, cuts={}, conds=("liver", "forebrain"), link="nearest"))
I.MODULE._change_heat(ws, st.session_state["comb_"])
""", default_timeout=300).run()

    def drawn():
        assert not at.exception, at.exception
        return any(c.key.startswith("plot_ig_sum_heat") for c in at.get("plotly_chart"))

    assert drawn()
    for how in ("nearest", "promoter", "mean"):
        at.selectbox(key="ig_sum_peak").set_value(how).run()
        assert drawn(), how
    at.selectbox(key="ig_sum_group").set_value("pattern").run()
    assert drawn()
    at.selectbox(key="ig_sum_show").set_value("values").run()
    at.selectbox(key="ig_sum_mode").set_value("pattern").run()
    assert not drawn()
    at.selectbox(key="ig_sum_pat_rna").set_value("up").run()
    assert drawn()
    # the box for own genes is always there and wins over the drop-down, with symbols or gene IDs
    de = next(iter(ws.store("de").values())).table
    gid = de.index[de["gene_name"] == "Igf2bp1"][0]
    at.text_area(key="ig_sum_paste").set_value(f"snap47, {gid}, notagene").run()
    assert drawn() and any("2 of 3 genes found. Not found: notagene" in c.value for c in at.caption)
    assert at.selectbox(key="ig_sum_mode").disabled
    at.button(key="ig_sum_save").click().run()
    saved = next(v for n, v in ws.store("genelists").items() if "my genes" in n)
    assert len(saved.genes) == 2 and gid in saved.genes
    at.text_area(key="ig_sum_paste").set_value("").run()
    at.selectbox(key="ig_sum_mode").set_value("list").run()
    assert drawn()


def test_gene_card_names_the_peak_and_missing_data():
    """Snap47-like case: the strong peak is far away and has no reads in one group; methylation has no data."""
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    from labseq import integrate_plots as IP
    from labseq.analysis import integrate as IG
    from labseq.modules import integrate as I

    assert IG.fold_words(9.6, 0.0, 156.0, "forebrain", "liver") == "only detected in liver"
    assert IG.fold_words(-7.0, 40.0, 0.5, "forebrain", "liver") == "only detected in forebrain"
    assert IG.fold_words(2.0, 1.0, 4.0, "a", "b") == "up, but on very few reads"
    assert IG.fold_words(-2.0, 400.0, 100.0, "a", "b") == "down 4.0×"

    def pick(key, kind, table, norm, cd=None):
        smp = pd.DataFrame({"group": ["fb", "fb", "li", "li"]}, index=norm.columns)
        return I.Pick(key, kind, key.upper(), "li vs fb", SimpleNamespace(table=table, normalized=norm, samples=smp,
                      settings=SimpleNamespace(factor="group")), cd, 0.05, 1.0, "", "li", "fb")

    cols = ["f1", "f2", "l1", "l2"]
    rna = pick("rna", "rna", pd.DataFrame({"gene_name": ["Snap47"], "log2FoldChange": [-2.0], "padj": [1e-9]}, ["g1"]),
               pd.DataFrame([[400.0, 420, 100, 110]], ["g1"], cols))
    atac = pick("atac", "peaks", pd.DataFrame({"log2FoldChange": [9.6], "padj": [1e-6]}, ["p1"]),
                pd.DataFrame([[0.0, 0, 150, 160]], ["p1"], cols))
    meth = pick("wgbs", "meth", pd.DataFrame({"log2FoldChange": [], "padj": []}), pd.DataFrame(columns=cols),
                SimpleNamespace(cpg=pd.DataFrame({"chrom": "chr11", "pos": [90_000_000, 106_000_000]})))
    genes = pd.DataFrame({"gene_name": ["Snap47"], "chrom": "chr11", "start": [59_400_000], "end": [59_450_000],
                          "strand": "+"})
    links = pd.DataFrame({"peak": ["p1"], "sym": "SNAP47", "gene_name": "Snap47", "distance": [27_000]})
    t = pd.DataFrame({"gene_name": ["Snap47"], "RNA log2FC": [-2.0], "RNA padj": [1e-9], "RNA call": ["down"],
                      "ATAC log2FC": [9.6], "ATAC padj": [1e-6], "ATAC call": ["up"]}, index=["SNAP47"])
    comb = I.Combined([rna, atac, meth], genes, None, {"atac": links},
                      {"atac": IG.gene_changes(atac.res.table, links)}, t, ("li", "fb"))
    info = I.MODULE._card_info(comb, "SNAP47")
    line = I.MODULE._summary_line(comb, "SNAP47", "Snap47", info)
    assert "only detected in li (27 kb downstream of the TSS)" in line and "weak evidence" in line
    assert "WGBS: no data (data cover only chr11:90-106 Mb)" in line and "×" in line and "800" not in line
    fig = IP.gene_arrows(pd.DataFrame(info), "Snap47")
    shown = " ".join(a.text for a in fig.layout.annotations)
    assert "no data" in shown and "+9.60***" in shown and max(np.abs(fig.data[0].x)) == IP.LFC_END


def test_log_axes_name_thousands():
    """A log axis once read '2, 5, 10k' for 2k, 5k, 10k."""
    import pandas as pd

    from labseq import plots as P
    from labseq import static_plots as S

    smp = pd.DataFrame({"group": ["fb", "fb", "li", "li"]}, index=list("abcd"))
    n = pd.DataFrame([[10800, 10100, 2100, 2000]], ["g"], list("abcd"))
    fig = P.tidy_axes(P.gene_expression(n, "g", "Snap47", smp, "group"))
    assert {"2k", "5k", "10k"} <= set(fig.layout.yaxis.ticktext) and "2" not in fig.layout.yaxis.ticktext
    st = S.gene_expression(n, "g", "Snap47", smp, "group")
    assert {"2k", "5k", "10k"} <= {t.get_text() for t in st.axes[0].get_yticklabels()}


def test_notes_point_to_the_right_page(monkeypatch):
    from types import SimpleNamespace

    from labseq import ui

    ws = SimpleNamespace(assay="chip", counts=None, chrom={})
    assert ui.pointers("Add the GTF on the Import page.", ws) == ["chrom_import"]
    assert ui.pointers("Choose the genome on the Import page.", SimpleNamespace(assay="meth", counts=None)) == ["meth_import"]
    msg = "Load RNA-seq counts and run a comparison (Differential expression) first."
    assert ui.pointers(msg, ws) == ["import"]
    ws.counts = 1
    assert ui.pointers(msg, ws) == ["rnaseq_de"]
    assert ui.pointers("Lower the cut-off.", ws) == []


def test_example_replicates_differ_and_have_fragment_lengths():
    """0.9.0 gave both replicates of a tissue the same peak file, and no fragment lengths."""
    from labseq.core import chromatin as C

    cd = C.example_chromatin("atac")
    assert set(cd.insert_sizes) == set(cd.sample_names)
    for g in ("liver", "forebrain"):
        a, b = (cd.peaks[f"{g}_rep{i}"] for i in (1, 2))
        assert len(a) != len(b)
    sizes = cd.insert_sizes["liver_rep1"]
    # ATAC: a nucleosome-free peak below 100 bp and a mononucleosome bump near 200 bp
    assert sizes.loc[:100].idxmax() < 100 and sizes.loc[180:220].mean() > sizes.loc[125:145].mean() * 0.5


def _meth_counts(k: int, rho: float, n: int = 4000, changed: float = 0.2, seed: int = 0):
    """Simulated regions: beta-binomial replicates, a share of regions 20 points higher or lower in the test group."""
    r = np.random.default_rng(seed)
    mu = np.clip(r.beta(1.2, 1, n), 0.03, 0.97)
    a = 1 / rho - 1
    ch = r.random(n) < changed
    mu2 = np.where(ch, np.where(mu > 0.5, mu - 0.2, mu + 0.2), mu)
    N = r.negative_binomial(3, 3 / 153, (n, 2 * k)) + 5
    P = np.column_stack([r.beta(m * a, (1 - m) * a) for m in [mu] * k + [mu2] * k])
    return r.binomial(N, P), N, np.arange(2 * k) >= k, ch


def test_region_methylation_keeps_its_fdr_with_few_replicates():
    from labseq.analysis import methylation as MA

    for k in (2, 3):
        M, N, t, ch = _meth_counts(k, 0.02)
        new, old = (MA.diff_test(M, N, t, share=s)["padj"].to_numpy() < 0.05 for s in (True, False))
        assert (old & ~ch).sum() / old.sum() > 0.2  # each region on its own: a fifth and more of the hits are wrong
        assert (new & ~ch).sum() / max(new.sum(), 1) < 0.1
    assert (new & ch).sum() / ch.sum() > 0.25  # and real changes are still found (3 replicates)
    # nothing changes: no more than 5 % of the p-values below 0.05 (some slack), hardly any after adjustment
    M, N, t, _ = _meth_counts(3, 0.02, changed=0)
    o = MA.diff_test(M, N, t)
    assert (o["pvalue"] < 0.05).mean() < 0.08 and (o["padj"] < 0.05).sum() < 20


def test_dmrs_at_moderate_coverage():
    """12 reads per CpG and 3 replicates: neighbours support each other (0.9.0 found next to none of these)."""
    import pandas as pd

    from labseq.analysis import methylation as MA
    from labseq.core import methylation as ME

    r = np.random.default_rng(1)
    pos = np.concatenate([10_000 * b + np.arange(12) * 40 for b in range(600)])
    block = np.repeat(np.arange(600), 12)
    base = np.repeat(r.uniform(0.35, 0.9, 600), 12)
    N = r.poisson(12, (len(pos), 6))
    M = np.column_stack([r.binomial(N[:, j], base - (0.3 * (block < 60) if j >= 3 else 0)) for j in range(6)])
    smp = pd.DataFrame({"group": ["WT"] * 3 + ["KO"] * 3, "mark": "total"}, index=list("abcdef"))
    md = ME.MethData(assay="meth", samples=smp, cpg=pd.DataFrame({"chrom": pd.Categorical(["chr1"] * len(pos)),
                                                                  "pos": pos}),
                     meth=M.astype(np.int32), cov=N.astype(np.int32))
    found = {}
    for span in (0, 500):
        _, res = MA.dmc_dmr(md, "total", "group", "WT", "KO", span=span)
        b = (res.table["start"] // 10_000).to_numpy()
        found[span] = len(set(b[b < 60])), int((b >= 60).sum())
    assert found[0][0] < 15 and found[500][0] > 50 and found[500][1] <= 4, found


def _chrom(n=800, shift=1.0, seed=0):
    """Peaks x 4 samples with equal library sizes; every peak ``shift`` times stronger in the treated group."""
    from labseq.core import chromatin as C

    rng = np.random.default_rng(seed)
    mu = rng.uniform(80, 400, n)
    f = np.array([1, 1, shift, shift])
    c = pd.DataFrame(rng.poisson(mu[:, None] * f), columns=["c1", "c2", "t1", "t2"],
                     index=[f"p{i}" for i in range(n)])
    s = pd.DataFrame({"group": ["ctrl", "ctrl", "drug", "drug"]}, index=c.columns)
    return C.ChromData("chip", s, counts=c, library=pd.Series(2e7, index=c.columns))


def test_library_size_keeps_a_global_change():
    from labseq.core import chromatin as C

    cd = _chrom(shift=3.0)
    assert C.norm_choices(cd) == ["peaks", "library"]
    assert C.global_shift(cd, ["c1", "c2"], ["t1", "t2"]) == pytest.approx(np.log2(3), abs=0.1)
    assert C.global_shift(_chrom(), ["c1", "c2"], ["t1", "t2"]) is None or \
        abs(C.global_shift(_chrom(), ["c1", "c2"], ["t1", "t2"])) < 0.05
    med = {}
    for n in ("peaks", "library"):
        s = DESettings("group", "ctrl", "drug", norm=n, shrink=False)
        r = run_de(cd.counts, cd.samples, s, size_factors=C.size_factors(cd, n))
        med[n] = r.table["log2FoldChange"].median()
    assert abs(med["peaks"]) < 0.1 and med["library"] == pytest.approx(np.log2(3), abs=0.1)
    cd.library = cd.library.drop("t2")
    assert C.norm_choices(cd) == ["peaks"]


def test_library_size_from_the_featurecounts_summary(tmp_path):
    from labseq.core import chromatin as C

    p = tmp_path / "consensus_peaks.featureCounts.txt.summary"
    p.write_text("Status\tA.mLb.clN.sorted.bam\tB.mLb.clN.sorted.bam\nAssigned\t100\t200\nUnassigned_NoFeatures\t900\t800\n"
                 "Unassigned_Unmapped\t50\t60\n")
    names = [C.sample_from_file(x) for x in ("A.mLb.clN.sorted.bam", "B.mLb.clN.sorted.bam")]
    assert C.read_count_summary(str(p), names).tolist() == [1000, 1000]
    assert C.read_count_summary(str(tmp_path / "none"), names) is None


def test_motif_background_has_the_same_gc():
    from labseq.analysis import motifs as MO

    rng = np.random.default_rng(0)

    def seqs(n, gc):
        return ["".join(rng.choice(list("ACGT"), 200, p=[(1 - g) / 2, g / 2, g / 2, (1 - g) / 2]))
                for g in np.clip(rng.normal(gc, 0.06, n), 0.1, 0.9)]

    fg, pool = seqs(300, 0.62), seqs(1500, 0.42) + seqs(500, 0.62)
    bg = MO.match_gc(fg, pool)
    assert len(bg) > 250 and len(set(bg)) == len(bg)
    assert abs(MO.gc_content(bg).mean() - MO.gc_content(fg).mean()) < 0.02
    assert abs(MO.gc_content(pool).mean() - MO.gc_content(fg).mean()) > 0.1


def test_mouse_atac_limits():
    from labseq import chromui as CU

    assert "low" in CU.badge(8, "tss", "atac", True) and "good" in CU.badge(8, "tss", "atac")
    assert "acceptable" in CU.badge(0.25, "frip", "atac")


def test_ranking_after_a_threshold_test_has_no_block_of_ties():
    counts, samples = _counts()
    fac = samples.columns[0]
    lv = list(dict.fromkeys(samples[fac]))
    res = run_de(counts, samples, DESettings(fac, lv[0], lv[1], lfc_test=True, lfc_threshold=1.0, shrink=False))
    assert (res.table["pvalue"] > 0.999).mean() > 0.3  # what the threshold test does to unchanged genes
    r = res.ranking(by="gene_id")
    assert r.nunique() > 0.95 * len(r)
    assert res.rank_stat().nunique() > 0.95 * len(res.table)


def test_corrected_counts_are_not_tested():
    from labseq.core.io import CountData
    from labseq.core.workspace import Workspace

    counts, samples = _counts()
    ws = Workspace()
    names = pd.Series(counts.index, index=counts.index)
    ws.raw_counts, ws.counts = CountData(counts, names, "raw"), CountData(counts + 1000, names, "corrected")
    assert ws.test_counts().equals(counts) and not ws.active_counts().equals(counts)
    ws.raw_counts = None
    assert ws.test_counts().equals(ws.active_counts())


def test_cpg_needs_two_covered_samples_per_group():
    from labseq.analysis import methylation as MA

    M, N = np.array([[5, 5, 1, 1], [5, 0, 1, 1]]), np.array([[10, 10, 10, 10], [10, 0, 10, 10]])
    p = MA.diff_test(M, N, np.array([False, False, True, True]))["pvalue"]
    assert np.isfinite(p[0]) and np.isnan(p[1])
    p = MA.diff_test(M[:, 1:], N[:, 1:], np.array([False, True, True]))["pvalue"]
    assert np.isfinite(p[0])  # a group of one sample still gets its (cautioned) result


def test_autosave_and_recent_projects(monkeypatch):
    from labseq import autosave, project, settings
    from labseq.core.io import CountData
    from labseq.core.workspace import Workspace

    monkeypatch.setattr(autosave, "_loop", lambda: None)  # saved by flush() here, not by the timer
    counts, samples = _counts()
    ws = Workspace()
    assert not autosave.watch(ws)  # nothing to save yet
    ws.set_data(CountData(counts, pd.Series(counts.index, index=counts.index), "mine"), samples)
    ws.project_name = "Heart *KO*"
    assert autosave.watch(ws, {"de_alpha": 0.01}) and not autosave.watch(ws)
    ws.store("de")["late"] = 1  # after the snapshot: not in this save
    assert autosave.flush() and not autosave.flush()
    e, = autosave.entries()
    assert e.auto and e.name == "Heart *KO*" and "6 samples" in e.about
    ws2 = Workspace()
    assert project.load(ws2, e.path) == {"de_alpha": 0.01}
    assert ws2.counts.counts.equals(counts) and not ws2.store("de")
    assert autosave.watch(ws)  # the new result: planned again
    path = project.save_to(ws, e.path.parents[1] / "mine", "heart")
    autosave.remember(path, ws)
    assert not autosave.flush() and not autosave.watch(ws)  # all of it is in the project file
    assert [(x.auto, x.path.name) for x in autosave.entries()] == [(False, "heart.iblabseq")]
    ws.note("more work")
    assert autosave.watch(ws) and autosave.flush()
    assert {x.auto for x in autosave.entries()} == {True, False}
    path.unlink()
    assert all(x.auto for x in autosave.entries())
    settings.save(autosave=False)
    ws.note("again")
    assert not autosave.watch(ws)


def test_incomplete_project_file_is_refused(tmp_path):
    from labseq import project
    from labseq.core.workspace import Workspace

    ws = Workspace()
    ws.log = [f"line {i} {i * 7919}" for i in range(5000)]
    data = project.dump(ws)
    assert project.load(Workspace(), data) == {}
    p = tmp_path / "x.iblabseq"
    p.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="could not be read"):
        project.load(Workspace(), p)


def test_trust_labels():
    from labseq import trust

    c, s = _counts(1500)
    st = DESettings("group", "a", "b", shrink=False)
    good = trust.assess(run_de(c, s, st))
    assert good.level == "good", [x.text for x in good.checks]
    two = trust.assess(run_de(c[["a1", "a2", "b1", "b2"]], s.loc[["a1", "a2", "b1", "b2"]], st))
    assert two.level == "care" and "Two samples" in two.checks[0].text
    # a swapped sample: real differences between the groups, then two labels exchanged
    x = c.copy()
    x.loc[x.index[:400], ["b1", "b2", "b3"]] *= 6
    t = trust.assess(run_de(x[["a1", "a2", "b3", "b1", "b2", "a3"]].set_axis(list(c.columns), axis=1), s, st))
    assert t.level == "poor" and any("a3 looks more like b" in k.text and "b3 looks more like a" in k.text for k in t.checks)
    b = s.assign(batch=["1", "1", "1", "2", "2", "2"])
    t = trust.assess(run_de(c, b, st))
    assert t.level == "poor" and any("batch" in k.text for k in t.checks)
    b["batch"] = ["1", "2", "1", "2", "1", "2"]
    assert trust.assess(run_de(c, b, st)).level == "good"
    low = trust.assess(run_de((c // 20), s, DESettings("group", "a", "b", min_count=1, shrink=False)))
    assert low.level == "poor" and any("few reads" in k.text for k in low.checks)


def test_row_notes_name_unreliable_genes():
    from labseq import trust

    c, s = _counts(300)
    c.iloc[0] = [0, 0, 0, 300, 280, 310]
    c.iloc[1] = [3, 4, 2, 5, 12, 11]
    c.iloc[2] = [10, 12, 11, 12, 9, 2500]
    n = trust.row_notes(run_de(c, s, DESettings("group", "a", "b", min_count=1, shrink=False)))
    assert n["p0"] == "only detected in b" and n["p1"].startswith("few reads") and n["p2"] == "one b sample stands out"
    assert (n.drop(["p0", "p1", "p2"]) == "").all()
    deep = trust.row_notes(run_de(c.iloc[3:] + 200, s, DESettings("group", "a", "b", min_count=1, shrink=False)))
    assert (deep == "").all()  # no gene with few reads: an empty column, not a crash


def test_methylation_files_read_in_blocks(tmp_path):
    """Both strands merged in runs, spike-ins and other contexts apart, chromosomes in natural order, uploads."""
    import gzip
    import io

    from labseq.core import methylation as ME

    cov = "chr10\t11\t11\t50\t1\t1\nchr10\t12\t12\t100\t2\t0\nchr10\t13\t13\t0\t0\t3\nchr2\t5\t5\t100\t4\t0\nlambda\t7\t7\t0\t0\t9\n"
    p = tmp_path / "a.cov.gz"
    p.write_bytes(gzip.compress(cov.encode()))
    for src in (str(p), io.BytesIO(p.read_bytes()), io.BytesIO(cov.encode())):
        c = ME.read_calls(src)
        assert list(c.chrom) == ["chr2", "chr10", "chr10"] and list(c.pos) == [4, 10, 12]
        assert list(c.meth) == [4, 3, 0] and list(c.cov) == [4, 4, 3] and c.spikes == {"lambda": (0, 9)}
    spaced = tmp_path / "b.cov"
    spaced.write_text(cov.replace("\t", " "))
    assert list(ME.read_calls(spaced).pos) == [4, 10, 12]
    # the same CpGs in two samples with other chromosome sets
    d = ME.read_calls(io.BytesIO(b"chr1\t3\t3\t100\t5\t0\nchr10\t13\t13\t100\t7\t0\n"))
    cpg, M, N = ME.combine({"a": c, "d": d})
    assert list(cpg["chrom"].astype(str)) == ["chr1", "chr2", "chr10", "chr10"]
    assert N.tolist() == [[0, 5], [4, 0], [4, 0], [3, 7]] and M[3].tolist() == [0, 7]


def test_modkit_total_adds_5mc_and_5hmc(tmp_path):
    from labseq.core import methylation as ME

    def row(pos, code, strand, n, k):
        return "\t".join(map(str, ["chr1", pos, pos + 1, code, n, strand, pos, pos + 1, "255,0,0", n, 100 * k / n, k,
                                   n - k, 0, 0, 0, 0, 0]))

    p = tmp_path / "s.bed"
    p.write_text("\n".join([row(10, "m", "+", 10, 6), row(10, "h", "+", 10, 2), row(11, "m", "-", 8, 4),
                            row(11, "h", "-", 8, 0)]) + "\n")
    for mark, k in (("total", 12), ("5mC", 10), ("5hmC", 2)):
        c = ME.read_calls(p, mark=mark)
        assert (list(c.pos), list(c.meth), list(c.cov)) == ([10], [k], [18]), mark


def test_crowded_plots_draw_a_part():
    from labseq import plots as P

    d = pd.DataFrame({"pvalue": np.random.default_rng(0).random(5000)}, index=[f"r{i}" for i in range(5000)])
    t = P.thin(d, 400)
    assert len(t) == 400 and set(d["pvalue"].nsmallest(100).index) <= set(t.index)
    assert P.thin(d) is d
