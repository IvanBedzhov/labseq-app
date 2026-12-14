"""Differential expression with PyDESeq2."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from labseq.analysis.qc import filter_low_counts


@dataclass
class DESettings:
    factor: str
    reference: str
    target: str
    covariates: list[str] = field(default_factory=list)
    min_count: int = 10
    min_samples: int | None = None
    alpha: float = 0.05
    lfc_threshold: float = 1.0  # |log2FC| used for "significant" calls and plots (not the test)
    shrink: bool = True

    @property
    def name(self) -> str:
        return f"{self.target} vs {self.reference}"

    @property
    def design(self) -> str:
        return "~ " + " + ".join([*self.covariates, self.factor])


@dataclass
class DEResult:
    settings: DESettings
    table: pd.DataFrame  # indexed by gene_id
    normalized: pd.DataFrame  # genes x samples (samples used in the model)
    samples: pd.DataFrame
    log: list[str] = field(default_factory=list)
    label: str = ""

    @property
    def name(self) -> str:
        return self.label or self.settings.name

    def significant(self, alpha: float | None = None, lfc: float | None = None) -> pd.DataFrame:
        a = self.settings.alpha if alpha is None else alpha
        t = self.settings.lfc_threshold if lfc is None else lfc
        d = self.table
        return d[(d["padj"] < a) & (d["log2FoldChange"].abs() >= t)]

    def summary(self) -> dict[str, int]:
        sig = self.significant()
        return {
            "tested": int(self.table["padj"].notna().sum()),
            "up": int((sig["log2FoldChange"] > 0).sum()),
            "down": int((sig["log2FoldChange"] < 0).sum()),
        }

    def ranking(self, by: str = "gene_name") -> pd.Series:
        """Ranking for GSEA: sign(log2FC) * -log10(pvalue), keyed by gene symbol or gene ID."""
        d = self.table.dropna(subset=["pvalue"])
        score = np.sign(d["log2FoldChange"]) * -np.log10(d["pvalue"].clip(lower=1e-300))
        keys = d.index.values if by == "gene_id" else d[by].values
        s = pd.Series(score.values, index=keys)
        s = s[~s.index.duplicated()]
        return s.sort_values(ascending=False)


def _safe(name: str) -> str:
    s = re.sub(r"\W+", "_", str(name)).strip("_") or "x"
    return s if not s[0].isdigit() else f"f_{s}"


def run_de(counts: pd.DataFrame, samples: pd.DataFrame, settings: DESettings,
           gene_names: pd.Series | None = None, n_cpus: int | None = None) -> DEResult:
    """Run DESeq2 (PyDESeq2) for ``target`` vs ``reference`` of ``factor``.

    Samples whose factor level is neither the reference nor the target are kept in the
    model (they help estimate dispersion) unless they lack a value.
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    from labseq.analysis.compute import LOCK
    from labseq.analysis.compute import inference as make_inference

    log: list[str] = []
    s = settings
    cols = [*s.covariates, s.factor]
    missing = [c for c in cols if c not in samples.columns]
    if missing:
        raise ValueError(f"Column(s) not in sample sheet: {', '.join(missing)}")

    meta = samples.loc[[c for c in counts.columns if c in samples.index], cols].astype(str)
    meta = meta[(meta != "").all(axis=1) & (meta.ne("nan")).all(axis=1)]
    levels = set(meta[s.factor])
    for lvl in (s.reference, s.target):
        if lvl not in levels:
            raise ValueError(f"'{lvl}' is not a value of '{s.factor}'.")
    if s.reference == s.target:
        raise ValueError("Pick two different groups to compare.")
    n_ref = int((meta[s.factor] == s.reference).sum())
    n_tgt = int((meta[s.factor] == s.target).sum())
    if n_ref < 2 or n_tgt < 2:
        raise ValueError(
            f"Each group needs at least 2 replicates ({s.reference}: {n_ref}, {s.target}: {n_tgt})."
        )

    rename = {c: _safe(c) for c in cols}
    meta = meta.rename(columns=rename)
    fac = rename[s.factor]
    other = [lv for lv in sorted(meta[fac].unique()) if lv not in (s.reference, s.target)]
    meta[fac] = pd.Categorical(meta[fac], categories=[s.reference, s.target, *other])
    for c in s.covariates:
        meta[rename[c]] = pd.Categorical(meta[rename[c]])

    sub = counts[meta.index]
    min_samples = s.min_samples if s.min_samples is not None else min(n_ref, n_tgt)
    sub = filter_low_counts(sub, s.min_count, min_samples)
    log.append(f"{sub.shape[0]} genes kept after filtering (>= {s.min_count} reads in >= {min_samples} samples).")
    log.append(f"Design: ~ {' + '.join(rename[c] for c in cols)}; {len(meta)} samples.")

    inference = make_inference(n_cpus)
    with LOCK:
        dds = DeseqDataSet(
            counts=sub.T, metadata=meta,
            design="~ " + " + ".join(rename[c] for c in cols),
            refit_cooks=True, inference=inference, quiet=True,
        )
        dds.deseq2()
        stats = DeseqStats(dds, contrast=[fac, s.target, s.reference], alpha=s.alpha,
                           inference=inference, quiet=True)
        stats.summary()
    res = stats.results_df.copy()

    if s.shrink:
        coeff = next((c for c in dds.obsm["design_matrix"].columns
                      if c.startswith(fac) and c.endswith(f"{s.target}]")), None)
        if coeff is not None:
            try:
                raw_lfc = res["log2FoldChange"].copy()
                with LOCK:
                    stats.lfc_shrink(coeff=coeff)
                res["log2FoldChange_shrunk"] = stats.results_df["log2FoldChange"]
                res["log2FoldChange"] = raw_lfc
                log.append("Log2 fold changes were also shrunk (apeGLM-like prior), see log2FoldChange_shrunk.")
            except Exception as e:  # noqa: BLE001
                log.append(f"LFC shrinkage skipped: {e}")

    res.index.name = "gene_id"
    names = gene_names.reindex(res.index) if gene_names is not None else pd.Series(res.index, index=res.index)
    res.insert(0, "gene_name", names.fillna(pd.Series(res.index, index=res.index)).astype(str))
    res = res.sort_values(["padj", "pvalue"], na_position="last")

    norm = pd.DataFrame(np.asarray(dds.layers["normed_counts"]).T, index=sub.index, columns=sub.columns)
    samples_used = samples.loc[meta.index]
    return DEResult(settings, res, norm, samples_used, log)
