"""Differential expression with PyDESeq2."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from labseq.analysis.qc import filter_low_counts

SHRINK_METHODS = {"apeglm": "apeGLM-type (heavy-tailed prior, PyDESeq2)",
                  "normal": "Normal prior (like DESeq2 type='normal')", "none": "No shrinkage"}
TESTS = {"wald": "Two groups (Wald test)", "interaction": "Does the effect differ between conditions? (interaction)",
         "lrt": "Any change across groups or time points (likelihood ratio test)"}
ENGINES = {"deseq2": "DESeq2 (PyDESeq2)", "limma": "limma-voom"}


@dataclass
class DESettings:
    factor: str
    reference: str
    target: str
    covariates: list[str] = field(default_factory=list)
    min_count: int = 10
    min_samples: int | None = None
    alpha: float = 0.05
    lfc_threshold: float = 1.0  # |log2FC| used for "significant" calls and plots
    shrink: bool = True
    shrink_method: str = "apeglm"  # apeglm / normal / none
    lfc_test: bool = False  # test H0: |log2FC| <= lfc_threshold (DESeq2 lfcThreshold, altHypothesis greaterAbs)
    independent_filter: bool = True
    engine: str = "deseq2"  # deseq2 / limma
    test: str = "wald"  # wald / interaction / lrt
    factor2: str = ""  # interaction: the second factor ...
    reference2: str = ""  # ... its reference level ...
    target2: str = ""  # ... and the level whose effect is compared
    norm: str = ""  # peaks: "peaks" (reads in peaks), "library" (all mapped reads), "spikein"; "" = as the dataset says

    @property
    def name(self) -> str:
        if self.test == "interaction":
            return f"Interaction: {self.target} vs {self.reference} × {self.target2} vs {self.reference2}"
        if self.test == "lrt":
            return f"Any change in {self.factor} (LRT)"
        return f"{self.target} vs {self.reference}"

    @property
    def terms(self) -> list[str]:
        t = [*self.covariates]
        if self.test == "interaction" and self.factor2 and self.factor2 not in t:
            t.append(self.factor2)
        return [*t, self.factor]

    @property
    def design(self) -> str:
        d = "~ " + " + ".join(self.terms)
        if self.test == "interaction":
            d += f" + {self.factor2}:{self.factor}"
        return d

    @property
    def reduced(self) -> str:
        """Reduced design of the likelihood ratio test."""
        rest = [t for t in self.terms if t != self.factor]
        return "~ " + (" + ".join(rest) if rest else "1")

    @property
    def shrink_kind(self) -> str:
        if not self.shrink:
            return "none"
        return self.shrink_method or "apeglm"


@dataclass
class DEResult:
    settings: DESettings
    table: pd.DataFrame  # indexed by gene_id
    normalized: pd.DataFrame  # genes x samples (samples used in the model)
    samples: pd.DataFrame
    log: list[str] = field(default_factory=list)
    label: str = ""
    diagnostics: dict = field(default_factory=dict)  # dispersions, Cook's distances, filtering counts

    @property
    def name(self) -> str:
        return self.label or self.settings.name

    def rank_stat(self) -> pd.Series:
        """Signed statistic that orders the genes (GSEA, activities). A test against a fold-change threshold gives
        0 to every gene below the threshold, which would tie most of the list: there it is log2FC / its error."""
        t = self.table
        if self.settings.lfc_test and self.settings.lfc_threshold > 0 and "lfcSE" in t:
            return (t["log2FoldChange"] / t["lfcSE"]).rename("stat")
        return t["stat"]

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
        """Ranking for GSEA: sign(log2FC) * -log10(pvalue), keyed by gene symbol or gene ID; genes with equal
        p-values are ordered by fold change. After a test against a fold-change threshold (p = 1 for most genes) the
        p-value is that of the plain test, or the order of those genes would be arbitrary."""
        from scipy.stats import norm

        if (self.diagnostics or {}).get("untested"):  # no p-values: by the fold change (weakly seen genes are pulled towards 0)
            d = self.table.dropna(subset=["log2FoldChange"])
            s = pd.Series(d["log2FoldChange"].to_numpy(), index=d.index.values if by == "gene_id" else d[by].values)
            return s[~s.index.duplicated()].sort_values(ascending=False, kind="stable")
        d = self.table.dropna(subset=["pvalue"])
        d = d.sort_values("log2FoldChange", ascending=False, kind="stable")
        p = d["pvalue"]
        if self.settings.lfc_test and self.settings.lfc_threshold > 0:
            p = pd.Series(2 * norm.sf(self.rank_stat().reindex(d.index).abs()), index=d.index).fillna(1.0)
        score = np.sign(d["log2FoldChange"]) * -np.log10(p.clip(lower=1e-300))
        keys = d.index.values if by == "gene_id" else d[by].values
        s = pd.Series(score.values, index=keys)
        s = s[~s.index.duplicated()]
        return s.sort_values(ascending=False, kind="stable")


def _safe(name: str) -> str:
    s = re.sub(r"\W+", "_", str(name)).strip("_") or "x"
    return s if not s[0].isdigit() else f"f_{s}"


def _prepare(counts: pd.DataFrame, samples: pd.DataFrame, s: DESettings):
    """Checked sample table (renamed columns, categorical levels with the reference first) and counts."""
    cols = list(dict.fromkeys(s.terms))
    missing = [c for c in cols if c not in samples.columns]
    if missing:
        raise ValueError(f"Column(s) not in sample sheet: {', '.join(missing)}")
    meta = samples.loc[[c for c in counts.columns if c in samples.index], cols].astype(str)
    meta = meta[(meta != "").all(axis=1) & (meta.ne("nan")).all(axis=1)]
    for c in s.covariates:  # continuous covariates (RUV factors, age…) stay numbers: one slope each
        if c in (s.factor, s.factor2):
            continue
        num = pd.to_numeric(meta[c], errors="coerce")
        if num.notna().all() and (c.startswith("RUV_") or num.nunique() > 4):
            meta[c] = num.astype(float)
    levels = set(meta[s.factor])
    if s.test != "lrt":
        for lvl in (s.reference, s.target):
            if lvl not in levels:
                raise ValueError(f"'{lvl}' is not a value of '{s.factor}'.")
        if s.reference == s.target:
            raise ValueError("Pick two different groups to compare.")
    if s.test == "interaction":
        if not s.factor2 or s.factor2 == s.factor:
            raise ValueError("Pick a second, different column for the interaction.")
        lv2 = set(meta[s.factor2])
        for lvl in (s.reference2, s.target2):
            if lvl not in lv2:
                raise ValueError(f"'{lvl}' is not a value of '{s.factor2}'.")
        if s.reference2 == s.target2:
            raise ValueError("Pick two different levels of the second factor.")
        cells = meta.groupby([s.factor, s.factor2]).size()
        for a in (s.reference, s.target):
            for b in (s.reference2, s.target2):
                if cells.get((a, b), 0) < 2:
                    raise ValueError(f"The interaction needs at least 2 samples in every combination; "
                                     f"{a} + {b} has {int(cells.get((a, b), 0))}.")
        meta = meta[meta[s.factor].isin([s.reference, s.target]) & meta[s.factor2].isin([s.reference2, s.target2])]
    if s.test == "lrt":
        if len(levels) < 2:
            raise ValueError(f"'{s.factor}' needs at least two groups.")
        small = meta[s.factor].value_counts()
        if (small < 2).any():
            raise ValueError("Every group needs at least 2 replicates: " +
                             ", ".join(f"{k}: {v}" for k, v in small.items() if v < 2))
        n_ref = n_tgt = int(small.min())
    else:
        n_ref = int((meta[s.factor] == s.reference).sum())
        n_tgt = int((meta[s.factor] == s.target).sum())
        if n_ref < 2 or n_tgt < 2:
            raise ValueError(
                f"Each group needs at least 2 replicates ({s.reference}: {n_ref}, {s.target}: {n_tgt})."
            )
    rename = {c: _safe(c) for c in cols}
    meta = meta.rename(columns=rename)
    fac = rename[s.factor]
    if s.test == "lrt":
        lv = list(dict.fromkeys(samples[s.factor].astype(str)))  # sheet order (e.g. time points in order)
        lv = [x for x in lv if x in levels]
        if s.reference in lv:
            lv.remove(s.reference)
            lv.insert(0, s.reference)
        meta[fac] = pd.Categorical(meta[fac], categories=lv)
    else:
        other = [lv for lv in sorted(meta[fac].unique()) if lv not in (s.reference, s.target)]
        meta[fac] = pd.Categorical(meta[fac], categories=[s.reference, s.target, *other])
    for c in cols:
        if c == s.factor:
            continue
        if s.test == "interaction" and c == s.factor2:
            meta[rename[c]] = pd.Categorical(meta[rename[c]], categories=[s.reference2, s.target2])
        elif not pd.api.types.is_float_dtype(meta[rename[c]]):
            meta[rename[c]] = pd.Categorical(meta[rename[c]])
    sub = counts[meta.index]
    min_samples = s.min_samples if s.min_samples is not None else min(n_ref, n_tgt)
    sub = filter_low_counts(sub, s.min_count, min_samples)
    return meta, sub, rename, min_samples


def normal_shrink(lfc: pd.Series, se: pd.Series) -> pd.Series:
    """Normal-prior shrinkage (DESeq2 ``type="normal"``): prior width from the upper quantile of the MLEs."""
    from scipy.stats import norm

    ok = lfc.notna() & se.notna() & np.isfinite(lfc) & np.isfinite(se)
    if ok.sum() < 10:
        return lfc.copy()
    prior_sd = float(np.quantile(np.abs(lfc[ok]), 0.95) / norm.ppf(0.975))
    prior_var = max(prior_sd**2, 1e-6)
    return lfc * prior_var / (prior_var + se**2)


def run_de(counts: pd.DataFrame, samples: pd.DataFrame, settings: DESettings,
           gene_names: pd.Series | None = None, n_cpus: int | None = None, progress=None,
           size_factors: pd.Series | None = None) -> DEResult:
    """Differential expression for ``settings``: DESeq2 (PyDESeq2) or limma-voom.

    Samples whose factor level is neither the reference nor the target are kept in the
    model (they help estimate dispersion) unless they lack a value. ``progress(frac, text)``
    is called between steps.
    """
    def step(f: float, text: str) -> None:
        if progress is not None:
            progress(f, text)

    s = settings
    step(0.02, "checking the samples")
    meta, sub, rename, min_samples = _prepare(counts, samples, s)
    log: list[str] = [f"{sub.shape[0]} genes kept after filtering (>= {s.min_count} reads in >= {min_samples} "
                      "samples)."]
    if s.engine == "limma":
        from labseq.analysis.limma import run_voom

        step(0.2, "fitting limma-voom")
        res, norm, extra = run_voom(sub, meta, s, rename)
        log += extra
        step(1.0, "done")
        return _finish(res, norm, samples.loc[meta.index], s, gene_names, log, {})
    return _run_deseq(sub, meta, s, rename, gene_names, samples, log, step, n_cpus, size_factors)


def fold_changes(counts: pd.DataFrame, samples: pd.DataFrame, settings: DESettings,
                 gene_names: pd.Series | None = None, size_factors: pd.Series | None = None, prior: float = 5.0
                 ) -> DEResult:
    """Fold changes between two groups without a test, for a group with a single sample. ``prior`` normalised reads
    are added to both groups, so that weakly covered peaks don't lead the list. p-values stay empty."""
    from labseq.analysis.qc import normalized_counts

    s = settings
    g = samples[s.factor].astype(str)
    ref, tgt = ([c for c in counts.columns if g.get(c) == lvl] for lvl in (s.reference, s.target))
    if not ref or not tgt:
        raise ValueError(f"'{s.target if ref else s.reference}' has no sample with counts.")
    sub = counts[[*ref, *tgt]]
    sub = sub[(sub >= s.min_count).any(axis=1)]
    if size_factors is not None:
        f = size_factors.reindex(sub.columns).astype(float)
        norm = sub / (f / np.exp(np.log(f).mean()))
    else:
        norm = normalized_counts(sub)
    a, b = norm[ref].mean(axis=1), norm[tgt].mean(axis=1)
    res = pd.DataFrame({"baseMean": (a + b) / 2, "log2FoldChange": np.log2((b + prior) / (a + prior))})
    for c in ("lfcSE", "stat", "pvalue", "padj"):
        res[c] = np.nan
    log = [f"{s.reference}: {len(ref)} sample(s), {s.target}: {len(tgt)}. No test: without replicates in both groups "
           "the variation between samples is unknown.",
           f"log2 fold change of the mean normalised reads, after adding {prior:g} reads to both groups."]
    out = _finish(res, norm, samples.loc[sub.columns], s, gene_names, log, {"untested": True})
    out.table = out.table.reindex(out.table["log2FoldChange"].abs().sort_values(ascending=False).index)
    return out


def _run_deseq(sub, meta, s: DESettings, rename, gene_names, samples, log, step, n_cpus,
               size_factors: pd.Series | None = None) -> DEResult:
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    from labseq.analysis.compute import LOCK
    from labseq.analysis.compute import inference as make_inference

    fac = rename[s.factor]
    design = "~ " + " + ".join(rename[c] for c in dict.fromkeys(s.terms))
    if s.test == "interaction":
        design += f" + {rename[s.factor2]}:{fac}"
    log.append(f"Design: {design}; {len(meta)} samples.")
    inference = make_inference(n_cpus)
    with LOCK:
        dds = DeseqDataSet(counts=sub.T, metadata=meta, design=design, refit_cooks=True, inference=inference,
                           quiet=True)
        def _size_factors() -> None:
            dds.fit_size_factors(fit_type=dds.size_factors_fit_type, control_genes=dds.control_genes)
            if size_factors is not None:  # given from outside: spike-in reads, library sizes, the genes of the samples
                sf = size_factors.reindex(meta.index).astype(float).to_numpy()
                sf = sf / np.exp(np.mean(np.log(sf)))
                # PyDESeq2 >= 0.5.4 reads obs["size_factors"], older versions obsm["size_factors"]
                dds.obs["size_factors"] = sf
                if "size_factors" in dds.obsm:
                    dds.obsm["size_factors"] = sf
                dds.layers["normed_counts"] = np.asarray(dds.X) / sf[:, None]
                log.append({"library": "Size factors from the library sizes (all mapped reads), not from the peak counts.",
                            "spikein": "Size factors from spike-in reads (not from the peak counts)."}.get(
                    s.norm, "Size factors given from outside (not from these counts)."))

        steps = [(0.08, "size factors", _size_factors),
                 (0.30, "gene-wise dispersions", dds.fit_genewise_dispersions),
                 (0.38, "dispersion trend", dds.fit_dispersion_trend),
                 (0.40, "dispersion prior", dds.fit_dispersion_prior),
                 (0.55, "final dispersions", dds.fit_MAP_dispersions),
                 (0.72, "fold changes", dds.fit_LFC),
                 (0.76, "Cook's distances", dds.calculate_cooks),
                 (0.84, "refitting outliers", dds.refit),
                 (0.85, "outlier flags", dds.cooks_outlier)]
        for f, text, fn in steps:
            step(f - 0.07, text)
            fn()
        step(0.86, "testing")
        dm = dds.obsm["design_matrix"]
        kw = dict(alpha=s.alpha, inference=inference, quiet=True, independent_filter=s.independent_filter)
        if s.test == "interaction":
            col = next((c for c in dm.columns if ":" in c and s.target in c and s.target2 in c), None)
            if col is None:
                raise ValueError(f"Could not find the interaction term in the design ({list(dm.columns)}).")
            vec = np.array([1.0 if c == col else 0.0 for c in dm.columns])
            stats = DeseqStats(dds, contrast=vec, **kw)
            coeff = col
        elif s.test == "lrt":
            red = "~ " + (" + ".join(rename[c] for c in s.terms if c != s.factor) or "1")
            levels = list(meta[fac].cat.categories)
            tgt = s.target if s.target in levels and s.target != levels[0] else levels[-1]
            stats = DeseqStats(dds, contrast=[fac, tgt, levels[0]], reduced=red, **kw)
            coeff = None
            log.append(f"Likelihood ratio test of {design} against {red}; log2 fold changes shown are "
                       f"{tgt} vs {levels[0]}.")
        else:
            if s.lfc_test and s.lfc_threshold > 0:
                kw.update(lfc_null=float(s.lfc_threshold), alt_hypothesis="greaterAbs")
            stats = DeseqStats(dds, contrast=[fac, s.target, s.reference], **kw)
            coeff = next((c for c in dm.columns if c.startswith(fac) and c.endswith(f"{s.target}]")), None)
        stats.summary()
    res = stats.results_df.copy()
    if s.lfc_test and s.test == "wald" and s.lfc_threshold > 0:
        log.append(f"Tested |log2FC| > {s.lfc_threshold:g} (lfcThreshold, greaterAbs), not just log2FC ≠ 0.")
    kind = s.shrink_kind if s.test != "lrt" else "none"
    if kind == "apeglm" and coeff is not None:
        step(0.92, "shrinking fold changes")
        try:
            raw_lfc = res["log2FoldChange"].copy()
            with LOCK:
                stats.lfc_shrink(coeff=coeff)
            res["log2FoldChange_shrunk"] = stats.results_df["log2FoldChange"]
            res["log2FoldChange"] = raw_lfc
            log.append("Log2 fold changes were also shrunk (apeGLM-type prior), see log2FoldChange_shrunk.")
        except Exception as e:  # noqa: BLE001
            log.append(f"LFC shrinkage skipped: {e}")
    elif kind == "normal":
        res["log2FoldChange_shrunk"] = normal_shrink(res["log2FoldChange"], res["lfcSE"])
        log.append("Log2 fold changes were also shrunk with a normal prior, see log2FoldChange_shrunk.")

    step(0.97, "collecting results")
    var = dds.var
    disp = pd.DataFrame({"baseMean": var.get("_normed_means"), "genewise": var.get("genewise_dispersions"),
                         "fitted": var.get("fitted_dispersions"), "final": var.get("dispersions")},
                        index=sub.index)
    diag: dict = {"dispersions": disp}
    try:
        cooks = pd.DataFrame(np.asarray(dds.layers["cooks"]), index=sub.columns, columns=sub.index)
        diag["cooks_per_sample"] = cooks.median(axis=1)
        diag["n_cooks_outliers"] = int(np.asarray(dds.var.get("replaced", pd.Series(False))).sum())
    except (KeyError, ValueError):
        pass
    tested = res["pvalue"].notna()
    diag["n_independent_filtered"] = int((tested & res["padj"].isna()).sum())
    diag["n_cooks_na"] = int(res["pvalue"].isna().sum())
    if s.independent_filter:
        log.append(f"Independent filtering: padj not computed for {diag['n_independent_filtered']:,} low-count "
                   "genes (they cannot reach significance).")
    norm = pd.DataFrame(np.asarray(dds.layers["normed_counts"]).T, index=sub.index, columns=sub.columns)
    step(1.0, "done")
    return _finish(res, norm, samples.loc[meta.index], s, gene_names, log, diag)


def _finish(res: pd.DataFrame, norm: pd.DataFrame, samples_used: pd.DataFrame, s: DESettings,
            gene_names: pd.Series | None, log: list[str], diag: dict) -> DEResult:
    res.index.name = "gene_id"
    names = gene_names.reindex(res.index) if gene_names is not None else pd.Series(res.index, index=res.index)
    res.insert(0, "gene_name", names.fillna(pd.Series(res.index, index=res.index)).astype(str))
    res = res.sort_values(["padj", "pvalue"], na_position="last")
    return DEResult(s, res, norm, samples_used, log, diagnostics=diag)


def all_pairs(levels: list[str], reference: str | None = None) -> list[tuple[str, str]]:
    """Every pair of groups as (reference, target). With ``reference``, only target vs reference."""
    if reference:
        return [(reference, x) for x in levels if x != reference]
    return [(a, b) for i, a in enumerate(levels) for b in levels[i + 1:]]
