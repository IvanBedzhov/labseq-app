"""Messy real-world input files and a sweep over analysis settings: nothing may crash, problems must be named."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from labseq.analysis import sheetcheck as SC
from labseq.core import io as lio


def _counts(n=200, m=6):
    rng = np.random.default_rng(0)
    ids = [f"ENSMUSG{i:011d}.{i % 3 + 1}" for i in range(n)]
    return pd.DataFrame(rng.poisson(50, (n, m)), index=ids, columns=[f"S{i}" for i in range(1, m + 1)])


def test_semicolon_csv_with_bom_from_european_excel():
    c = _counts()
    data = ("\ufeff" + c.rename_axis("gene_id").reset_index().to_csv(sep=";", index=False)).encode()
    cd = lio.read_counts(data, "counts.csv")
    assert cd.counts.shape == (200, 6) and list(cd.counts.columns[:2]) == ["S1", "S2"]
    t = lio.read_table(b"gene;a;b\ng1;1,5;2\ng2;3;4,25\n", "x.csv")
    assert t["a"].tolist() == [1.5, 3.0] and t["b"].tolist() == [2.0, 4.25]


def test_excel_and_tab_and_whitespace_tables():
    c = _counts()
    buf = io.BytesIO()
    c.rename_axis("gene_id").reset_index().to_excel(buf, index=False)
    assert lio.read_counts(buf.getvalue(), "counts.xlsx").counts.shape == (200, 6)
    assert lio.read_counts(c.rename_axis("gene_id").reset_index().to_csv(sep="\t", index=False).encode(),
                           "c.tsv").counts.shape == (200, 6)
    text = c.rename_axis("gene_id").reset_index().to_string(index=False).encode()
    assert lio.read_counts(text, "c.txt").counts.shape == (200, 6)


def test_missing_values_and_duplicate_genes_are_handled():
    c = _counts().astype(float)
    c.iloc[3, 2] = np.nan
    c = pd.concat([c, c.iloc[:2]])
    cd = lio.read_counts(c.rename_axis("gene_id").reset_index().to_csv(index=False).encode(), "c.csv")
    assert cd.counts.index.is_unique and not cd.counts.isna().any().any()


def test_negative_values_are_refused_with_a_reason():
    c = _counts().astype(float)
    c.iloc[0, 0] = -1
    with pytest.raises(lio.InputError, match="negative"):
        lio.read_counts(c.rename_axis("gene_id").reset_index().to_csv(index=False).encode(), "c.csv")


def test_messy_sample_sheet_is_cleaned_and_explained():
    sheet = pd.DataFrame({"sample": [" S1", "S2 ", "S3", "S4", "S5", "S6"],
                          "condition": ["WT", "wt", "WT ", "KO", "ko", "KO"]})
    s = lio.read_samples(sheet.to_csv(index=False).encode(), "s.csv")
    assert s.index.tolist() == ["S1", "S2", "S3", "S4", "S5", "S6"]
    issues = SC.check(s, list(_counts().columns), ["condition"])
    text = " ".join(i.text for i in issues)
    assert "look like the same" in text and "fewer than 2 replicates" in text


def test_sample_sheet_names_that_do_not_match_the_counts():
    s = pd.DataFrame({"condition": ["A", "A", "B", "B"]}, index=["S1", "S2", "S3", "X9"])
    issues = SC.check(s, ["S1", "S2", "S3", "S4"], ["condition"])
    assert any("X9" in i.text or "S4" in i.text for i in issues)


@pytest.mark.parametrize("engine,shrink,lfc_test", [("deseq2", "apeglm", False), ("deseq2", "normal", True),
                                                    ("deseq2", "none", False), ("limma", "none", False),
                                                    ("limma", "none", True)])
def test_de_settings_sweep(engine, shrink, lfc_test):
    """Every combination of DE options runs on a small example and gives a sensible table."""
    from labseq.analysis.deseq import DESettings, run_de
    from labseq.core.io import example_dataset

    cd, samples = example_dataset()
    keep = cd.counts.mean(axis=1).sort_values(ascending=False).index[:1500]
    s = DESettings("genotype", "WT", "KO", ["treatment"], alpha=0.1, lfc_threshold=0.5, shrink=shrink != "none",
                   shrink_method=shrink, lfc_test=lfc_test, engine=engine)
    res = run_de(cd.counts.loc[keep], samples, s, cd.gene_names)
    t = res.table
    assert {"log2FoldChange", "pvalue", "padj"} <= set(t.columns)
    assert t["padj"].dropna().between(0, 1).all() and t["log2FoldChange"].notna().sum() > 1000
