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
