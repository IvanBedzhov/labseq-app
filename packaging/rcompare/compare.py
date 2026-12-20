"""Compare IBlabSeq's DESeq2 (PyDESeq2) and limma-voom with the R/Bioconductor originals on the bundled example.

    python packaging/rcompare/compare.py prepare OUT     # write counts, sample sheet and IBlabSeq's results
    Rscript packaging/rcompare/run_r.R OUT               # DESeq2 and limma-voom in R
    python packaging/rcompare/compare.py check OUT       # agreement (fails below the thresholds)

Run in CI (Tests workflow, job "Compare with R"). Thresholds: Spearman r of log2 fold changes >= 0.98, the
genes called significant overlap (Jaccard) >= 0.85.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def prepare(out: Path) -> None:
    from labseq.analysis.deseq import DESettings, run_de
    from labseq.core.io import example_dataset

    out.mkdir(parents=True, exist_ok=True)
    cd, samples = example_dataset()
    counts = cd.counts
    keep = counts.index[(counts >= 10).sum(axis=1) >= 3]
    counts = counts.loc[keep]
    s = samples.loc[counts.columns, ["genotype", "treatment"]].astype(str)
    counts.to_csv(out / "counts.csv")
    s.to_csv(out / "samples.csv")
    for engine in ("deseq2", "limma"):
        st = DESettings("genotype", "WT", "KO", ["treatment"], alpha=0.05, lfc_threshold=0.0, shrink=False,
                        shrink_method="none", engine=engine, min_count=0)
        res = run_de(counts, s, st, cd.gene_names)
        res.table[["log2FoldChange", "pvalue", "padj"]].to_csv(out / f"py_{engine}.csv")
    print("prepared", counts.shape)


def check(out: Path) -> int:
    bad = 0
    for engine in ("deseq2", "limma"):
        py = pd.read_csv(out / f"py_{engine}.csv", index_col=0)
        r = pd.read_csv(out / f"r_{engine}.csv", index_col=0)
        common = py.index.intersection(r.index)
        a, b = py.loc[common], r.loc[common]
        ok = a["log2FoldChange"].notna() & b["log2FoldChange"].notna()
        rho = spearmanr(a.loc[ok, "log2FoldChange"], b.loc[ok, "log2FoldChange"]).statistic
        sa = set(a.index[a["padj"].fillna(1) < 0.05])
        sb = set(b.index[b["padj"].fillna(1) < 0.05])
        jac = len(sa & sb) / max(1, len(sa | sb))
        pr = spearmanr(-np.log10(a.loc[ok, "pvalue"].clip(1e-300)), -np.log10(b.loc[ok, "pvalue"].clip(1e-300))).statistic
        fine = rho >= 0.98 and jac >= 0.85
        bad += not fine
        print(f"{engine}: {len(common)} genes, log2FC Spearman {rho:.4f}, p-value Spearman {pr:.4f}, significant "
              f"{len(sa)} (IBlabSeq) vs {len(sb)} (R), overlap {jac:.3f} -> {'OK' if fine else 'DIFFERENT'}")
    return 1 if bad else 0


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "prepare":
        prepare(out)
    else:
        sys.exit(check(out))
