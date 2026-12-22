"""0.10.2: the method changes of the Integrate page (known truth, null data)."""

import numpy as np
import pandas as pd
import pytest

from labseq.analysis import integrate as IG
from labseq.analysis.deseq import DESettings, run_de


class _Peaks:
    """The parts of a chromatin dataset that the gene test uses."""

    assay = "atac"

    def __init__(self, counts, samples):
        self.counts, self.samples = counts, samples


def _peak_data(n_genes=300, per_gene=5, seed=0):
    """Genes with five weak peaks each. Genes 0-49: every peak goes up 1.6x. Genes 50-99: one tiny peak goes up a lot,
    the large ones stay. The rest: no change."""
    rng = np.random.default_rng(seed)
    n = n_genes * per_gene
    gene = np.repeat(np.arange(n_genes), per_gene)
    first = np.tile(np.arange(per_gene), n_genes) == 0
    mu = np.repeat(rng.uniform(40, 200, n)[:, None], 6, axis=1)
    b = np.array([0, 0, 0, 1, 1, 1], bool)
    mu[np.ix_(gene < 50, b)] *= 1.6
    tiny = (gene >= 50) & (gene < 100) & first
    mu[np.ix_(tiny, ~b)] = 3
    mu[np.ix_(tiny, b)] = 30
    depth = np.array([1, 1.5, 0.7, 1.2, 0.8, 2.0])
    mu = mu * depth
    cols = ["a1", "a2", "a3", "b1", "b2", "b3"]
    counts = pd.DataFrame(rng.negative_binomial(20, 20 / (20 + mu)), columns=cols, index=[f"p{i}" for i in range(n)])
    samples = pd.DataFrame({"group": ["a"] * 3 + ["b"] * 3}, index=cols)
    links = pd.DataFrame({"peak": counts.index, "sym": [f"G{g}" for g in gene], "gene_name": [f"g{g}" for g in gene],
                          "distance": 1000})
    return _Peaks(counts, samples), links


def test_all_peaks_of_a_gene_count_together():
    cd, links = _peak_data()
    res = run_de(cd.counts, cd.samples, DESettings("group", "a", "b"))
    r = IG.gene_test(res, cd, links)
    t = r.table
    many, tiny, none = ([f"G{i}" for i in x] for x in (range(50), range(50, 100), range(100, 300)))
    assert t.loc[many, "log2FoldChange"].median() == pytest.approx(np.log2(1.6), abs=0.15)
    assert (t.loc[many, "padj"] < 0.05).mean() > 0.9
    # more power than any single peak
    assert (t.loc[many, "padj"] < 0.05).mean() > (IG.gene_changes(res.table, links, how="nearest").loc[many, "padj"]
                                                < 0.05).mean()
    # a tiny peak no longer speaks for the gene, as it does for the largest change
    assert t.loc[tiny, "log2FoldChange"].abs().median() < 0.6
    assert IG.gene_changes(res.table, links, how="strongest").loc[tiny, "lfc"].median() > 2
    assert (t.loc[none, "padj"] < 0.05).mean() < 0.05
    assert t["gene_name"]["G7"] == "g7"


def test_gene_test_uses_the_size_factors_of_the_comparison():
    cd, links = _peak_data()
    sf = pd.Series([1.0, 1, 1, 2, 2, 2], index=cd.counts.columns)
    res = run_de(cd.counts, cd.samples, DESettings("group", "a", "b"), size_factors=sf)
    got = IG.gene_test(res, cd, links).normalized
    raw = cd.counts.groupby(links.set_index("peak")["sym"]).sum()
    assert np.allclose((raw.loc["G5"] / got.loc["G5"]) / sf, (raw.loc["G5"] / got.loc["G5"]).iloc[0])


def test_gene_test_without_counts_falls_back():
    cd, links = _peak_data(40)
    res = run_de(cd.counts, cd.samples, DESettings("group", "a", "b"))
    assert IG.gene_test(res, _Peaks(None, cd.samples), links) is None


def test_flipped_comparison_is_the_other_way_round():
    cd, _ = _peak_data(100)
    ab = run_de(cd.counts, cd.samples, DESettings("group", "a", "b"))
    ba = run_de(cd.counts, cd.samples, DESettings("group", "b", "a"))
    assert IG.is_opposite(ab, ba) and not IG.is_opposite(ab, ab)
    f = IG.flipped(ba)
    assert f.name == ab.name and not IG.is_opposite(ab, f)
    both = f.table["log2FoldChange"].reindex(ab.table.index)
    assert np.allclose(both, ab.table["log2FoldChange"], atol=0.02)
    assert np.allclose(f.table["stat"].reindex(ab.table.index), ab.table["stat"], atol=0.05)
    assert ba.table["log2FoldChange"].iloc[0] == -f.table["log2FoldChange"].iloc[0]  # the original stays


def test_overlap_against_chance():
    rng = np.random.default_rng(0)
    a, b = (np.where(rng.random(20_000) < p, "up", "") for p in (0.2, 0.3))
    ind, n = IG.chance_overlap(pd.DataFrame({"x": a, "y": b}))
    row = ind.set_index("combination").loc["x up + y up"]
    assert n == 20_000 and row["ratio"] == pytest.approx(1, abs=0.06)
    same, _ = IG.chance_overlap(pd.DataFrame({"x": a, "y": a}))
    assert same.set_index("combination").loc["x up + y up", "ratio"] == pytest.approx(5, rel=0.05)
    # genes that one dataset has no value for do not count
    c = pd.DataFrame({"x": ["up", "up", "", ""], "y": ["up", np.nan, "", "down"]})
    tab, n = IG.chance_overlap(c)
    assert n == 3 and tab["observed"].sum() == 3 and tab["expected"].sum() <= 3 + 1e-9


def test_region_calls_know_what_was_measured():
    def reg(*s):
        return pd.DataFrame({"chrom": "1", "start": s, "end": np.add(s, 100)}, index=[f"r{x}" for x in s])

    x, y = reg(0, 1000, 2000), reg(50, 5000)
    got = IG.region_calls({"x": (x, pd.Series(["up", "", "down"], index=x.index)),
                           "y": (y, pd.Series(["up", "down"], index=y.index))})
    assert len(got) == 4
    assert got.dropna().to_numpy().tolist() == [["up", "up"]]


def _tf_data(seed, effect):
    """Genes with 1-6 changed peaks; genes with more peaks change more often. 'common' is in 60 % of the peaks and does
    nothing, 'driver' is in 10 % and raises the chance of a change by ``effect``."""
    rng = np.random.default_rng(seed)
    n = 800
    k = rng.integers(1, 7, n)
    sym = np.repeat([f"G{i}" for i in range(n)], k)
    pk = [f"p{i}" for i in range(len(sym))]
    hits = pd.DataFrame({"common": rng.random(len(pk)) < 0.6, "driver": rng.random(len(pk)) < 0.1}, index=pk)
    links = pd.DataFrame({"peak": pk, "sym": sym})
    has = hits["driver"].groupby(sym).any().reindex([f"G{i}" for i in range(n)]).to_numpy()
    de = rng.random(n) < 0.1 + 0.08 * k + effect * has
    rna = pd.DataFrame({"gene_name": [f"G{i}" for i in range(n)], "log2FoldChange": np.where(de, 2.0, 0.0),
                        "padj": np.where(de, 1e-4, 0.8)})
    return hits, links, rna


def test_tf_ranking_puts_the_driver_before_the_common_motif():
    hits, links, rna = _tf_data(0, 0.25)
    r = IG.tf_ranking(hits, links, rna)
    assert r.index[0] == "driver" and r.loc["driver", "padj"] < 0.01 and r.loc["common", "padj"] > 0.05
    edges = IG.tf_edges(hits, links, rna)
    assert IG.hub_table(edges)["tf"].iloc[0] == "common"  # by the number of targets the common one wins
    assert set(IG.filter_edges(edges, 1, order=list(r.index))["tf"]) == {"driver"}


def test_tf_ranking_on_null_data():
    p = np.concatenate([IG.tf_ranking(*_tf_data(s, 0.0))["pvalue"].to_numpy() for s in range(60)])
    assert (p < 0.05).mean() < 0.1


def test_state_changes_need_a_significant_mark():
    def bed(*r):
        return pd.DataFrame(r, columns=["chrom", "start", "end"])

    a, b = bed(("1", 0, 500), ("1", 5000, 5500), ("1", 9000, 9500)), bed(("1", 9000, 9500))
    present = {"H3K27ac": {"a": a, "b": b}, "H3K4me1": {"a": a, "b": a}}
    plain = IG.chromatin_states(present)
    assert (plain["state a"] != plain["state b"]).tolist() == [True, True, False]
    st = IG.chromatin_states(present, changed={"H3K27ac": bed(("1", 0, 500)), "H3K4me1": bed()})
    assert (st["state a"] != st["state b"]).tolist() == [True, False, False]
    assert st["state b"].iloc[1] == st["state a"].iloc[1] == plain["state a"].iloc[1]
    assert st["unsure"].tolist() == [False, True, False]


def test_state_change_with_methylation_only_where_measured():
    def bed(*r):
        return pd.DataFrame(r, columns=["chrom", "start", "end"])

    k27 = bed(("1", 0, 500), ("1", 5000, 5500))
    present = {"H3K27ac": {"a": k27, "b": k27}, "DNA methylation": {"a": k27, "b": bed()}}
    covered = {"DNA methylation": {"a": k27, "b": bed(("1", 0, 500))}}
    st = IG.chromatin_states(present, covered=covered, changed={"H3K27ac": bed(), "DNA methylation": bed()})
    assert st["state a"].iloc[0] == st["state b"].iloc[0]
    assert st["state b"].iloc[1].endswith("no methylation data")


def test_tfs_with_the_same_targets_do_not_lie_on_each_other():
    from labseq import integrate_plots as IP

    e = pd.DataFrame([(tf, f"g{i}", 1, 2.0, "up") for tf in ("A", "B", "C") for i in range(20)],
                     columns=["tf", "gene", "n_peaks", "rna_lfc", "direction"])
    _, pos = IP._layout_network(e)
    size = np.ptp(np.array(list(pos.values())), axis=0).max()
    p = [pos["tf", x] for x in "ABC"]
    assert min(np.hypot(*(p[i] - p[j])) for i in range(3) for j in range(i)) > 0.1 * size


def test_every_peak_choice_and_an_opposite_comparison_in_the_app(tmp_path, monkeypatch):
    """The setup of the Integrate page on the example: each choice of peaks combines, and an H3K27ac comparison made
    the other way round gives the same table with a note."""
    from streamlit.testing.v1 import AppTest

    from labseq.app import workspace
    from labseq.modules import integrate as INT

    monkeypatch.setenv("LABSEQ_HOME", str(tmp_path))
    monkeypatch.setenv("LABSEQ_STRICT", "1")
    ws = workspace()
    for x in (ws.chrom, ws.results, ws.cache):
        x.clear()
    INT.load_example(ws)
    setup = {**ws.store("integration")["setup"], "cuts": {}, "conds": ("liver", "forebrain")}
    plain = INT.combine(ws, setup).table
    k = next(k for k, cd in ws.chrom.items() if cd.assay == "chip")
    store = ws.results[f"cde@{k}"]
    name, res = next(iter(store.items()))
    cd = ws.chrom[k]
    back = run_de(cd.counts, cd.samples, DESettings("group", "liver", "forebrain"))
    store.clear()
    store[back.name] = back
    pick = next(x for x, v in setup["comparisons"].items() if v == name and k in x)
    turned = INT.combine(ws, {**setup, "comparisons": {**setup["comparisons"], pick: back.name}})
    assert turned.turned == ["H3K27ac"]
    a, b = (t["H3K27ac log2FC"].astype(float) for t in (plain, turned.table.reindex(plain.index)))
    assert np.corrcoef(a.dropna(), b.reindex(a.dropna().index).fillna(0))[0, 1] > 0.99
    saved = ws.store("integration")["setup"]
    saved["comparisons"] = {**saved["comparisons"], pick: back.name}
    at = AppTest.from_string("""
from labseq.app import workspace
from labseq.modules.integrate import MODULE
MODULE.render(workspace())
""", default_timeout=600).run()
    assert not at.exception, at.exception
    assert any("turned round here" in m.value for m in at.markdown)
    at.text_area(key="ig_fc_names").set_value("Snap47").run()
    assert not at.exception, at.exception
    for how in ("promoter", "mean"):
        if not any(b.key == "ig_go" for b in at.button):
            at.button(key="ig_edit").click().run()
        at.selectbox(key="ig_how").set_value(how).run()
        at.button(key="ig_go").click().run()
        assert not at.exception, at.exception
        assert ws.store("integration")["setup"]["how"] == how
        assert any("Turned round to match: H3K27ac" in c.value for c in at.caption)
    for x in (ws.chrom, ws.results, ws.cache):
        x.clear()
    ws.set_data(None, None)
