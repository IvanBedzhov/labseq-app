import numpy as np
import pandas as pd

from labseq.analysis import qc
from labseq.analysis.deseq import DESettings, run_de
from labseq.analysis.enrichment import gsea_prerank, ora


def test_qc_pca_separates_groups(simulated):
    counts, samples = simulated
    v = qc.vst(qc.filter_low_counts(counts))
    res = qc.pca(v)
    pc1 = res.scores["PC1"]
    a, b = pc1[samples.condition == "A"], pc1[samples.condition == "B"]
    assert (a.max() < b.min()) or (b.max() < a.min())
    assert res.variance_ratio["PC1"] > 0.5


def test_size_factors_recover_depth():
    rng = np.random.default_rng(0)
    base = rng.poisson(200, size=(500, 1))
    counts = pd.DataFrame(np.hstack([base, base * 2, base * 4]), columns=["a", "b", "c"])
    sf = qc.size_factors(counts)
    assert np.allclose(sf["b"] / sf["a"], 2, rtol=0.05) and np.allclose(sf["c"] / sf["a"], 4, rtol=0.05)


def test_deseq_recovers_planted_genes(simulated):
    counts, samples = simulated
    res = run_de(counts, samples, DESettings("condition", "A", "B", covariates=["batch"]))
    sig = res.significant()
    up = set(sig.index[sig.log2FoldChange > 0])
    down = set(sig.index[sig.log2FoldChange < 0])
    planted_up = {f"G{i}" for i in range(100)}
    planted_down = {f"G{i}" for i in range(100, 200)}
    assert len(up & planted_up) / len(up) > 0.9 and len(up & planted_up) > 70
    assert len(down & planted_down) / len(down) > 0.9 and len(down & planted_down) > 70
    assert np.isclose(res.table.reindex(list(planted_up))["log2FoldChange"].median(), 2, atol=0.3)
    assert "log2FoldChange_shrunk" in res.table


def test_deseq_needs_replicates(simulated):
    counts, samples = simulated
    s = samples.copy()
    s.loc["S1", "condition"] = "C"
    s.loc["S2", "condition"] = "B"
    import pytest

    with pytest.raises(ValueError, match="replicates"):
        run_de(counts, s, DESettings("condition", "C", "B"))


def test_ora_and_gsea_find_planted_set(simulated):
    counts, samples = simulated
    res = run_de(counts, samples, DESettings("condition", "A", "B", shrink=False))
    rng = np.random.default_rng(3)
    genes = list(counts.index)
    sets = {f"random_{i}": list(rng.choice(genes, 40, replace=False)) for i in range(30)}
    sets["planted_up"] = [f"G{i}" for i in range(60)]
    sets["planted_down"] = [f"G{i}" for i in range(100, 160)]
    sig = res.significant()
    up = sig.index[sig.log2FoldChange > 0].tolist()
    o = ora(up, sets, res.table.index[res.table.padj.notna()].tolist())
    assert o.table.iloc[0]["term"] == "planted_up"
    assert o.table.iloc[0]["padj"] < 1e-10

    g = gsea_prerank(res.ranking(by="gene_id"), sets, permutations=200, min_size=10)
    top = g.table.set_index("term")
    assert top.loc["planted_up", "NES"] > 1.5 and top.loc["planted_up", "fdr"] < 0.05
    assert top.loc["planted_down", "NES"] < -1.5 and top.loc["planted_down", "fdr"] < 0.05
    assert "planted_up" in g.curves and len(g.curves["planted_up"]["hits"]) == top.loc["planted_up", "size"]
