"""Can I trust this? A green / amber / red label on every comparison, with the reasons in plain words and what to do.

It checks what usually goes wrong: too few replicates, few reads, a sample that looks like the other group, a batch
that coincides with the groups, a poor library, p-values with an odd shape. Green means that none of these was found,
not that the result is proven.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from labseq.analysis.deseq import DEResult

LEVELS = {"good": ("green", ":material/verified:", "Solid basis"),
          "care": ("orange", ":material/error:", "Use with care"),
          "poor": ("red", ":material/dangerous:", "Don't rely on this")}
ORDER = ["good", "care", "poor"]
BATCH = re.compile(r"batch|run|lane|flow.?cell|date|day|litter|plate|operator|donor", re.IGNORECASE)
FEW_READS = 10  # a gene or peak with a lower mean count is called unreliable


@dataclass
class Check:
    level: str  # good / care / poor
    text: str
    advice: str = ""


@dataclass
class Trust:
    checks: list[Check] = field(default_factory=list)

    @property
    def level(self) -> str:
        return max((c.level for c in self.checks), key=ORDER.index, default="good")

    def add(self, level: str, text: str, advice: str = "") -> None:
        self.checks.append(Check(level, text, advice))

    @property
    def label(self) -> str:
        return LEVELS[self.level][2]


def _groups(res: DEResult) -> pd.Series:
    f = res.settings.factor
    s = res.samples
    return s[f].astype(str) if f in s.columns else pd.Series(dtype=str)


def odd_samples(values: pd.DataFrame, groups: pd.Series) -> dict[str, str]:
    """Samples that resemble another group more than their own: sample -> that group. ``values``: log scale."""
    g = groups.reindex(values.columns).dropna()
    if g.nunique() < 2 or len(g) < 4:
        return {}
    v = values[g.index].dropna()
    v = v[v.var(axis=1) > 0]
    if len(v) < 50:
        return {}
    c = v.loc[v.var(axis=1).nlargest(2000).index].corr()
    out = {}
    for s in g.index:
        same = [x for x in g.index if x != s and g[x] == g[s]]
        if not same:
            continue
        others = {o: float(c.loc[s, list(g.index[g == o])].mean()) for o in g.unique() if o != g[s]}
        best = max(others, key=others.get)
        if others[best] > float(c.loc[s, same].mean()) + 0.02:
            out[s] = best
    return out


def confounded(samples: pd.DataFrame, factor: str) -> list[str]:
    """Batch-like columns whose values never occur in more than one group (the two effects can't be told apart)."""
    if factor not in samples:
        return []
    g = samples[factor].astype(str)
    out = []
    for c in samples.columns:
        b = samples[c].astype(str)
        if c == factor or not BATCH.search(str(c)) or b.nunique() < 2 or b.nunique() == len(b):
            continue
        if (pd.crosstab(b, g) > 0).sum(axis=1).max() == 1:
            out.append(str(c))
    return out


def assess(res: DEResult, what: str = "genes", cd=None) -> Trust:
    """The checks for one comparison. ``what``: genes, peaks or regions; ``cd``: its chromatin / methylation data."""
    t = Trust()
    s = res.settings
    meth = getattr(s, "engine", "") == "methylation"
    g = _groups(res)
    n = {k: int((g == k).sum()) for k in (s.reference, s.target)} if s.test != "lrt" else g.value_counts().to_dict()
    low = min(n.values(), default=0)
    each = ", ".join(f"{k}: {v}" for k, v in n.items())
    if low < 2:
        t.add("poor", f"A group has a single sample ({each}).", "Without replicates nobody can tell a real difference "
              "from a difference between two animals or dishes. Use the list only to pick candidates.")
    elif low == 2:
        t.add("care", f"Two samples per group ({each}).", "Strong changes are found; many real, smaller ones are "
              "missed. Three or more replicates are better, and confirm the key hits another way.")
    else:
        t.add("good", f"{low} or more samples per group.")

    v = res.normalized
    odd = odd_samples(v if meth else np.log2(v + 1), g) if v is not None and v.shape[1] else {}
    if odd:
        t.add("poor", "; ".join(f"{a} looks more like {b} than like its own group" for a, b in odd.items()) + ".",
              "Check whether samples were swapped or mislabelled (Quality control: correlation and PCA).")
    elif low >= 2:
        t.add("good", "Every sample resembles its own group most.")

    for c in confounded(res.samples, s.factor):
        t.add("poor", f"Each value of {c} occurs in one group only.",
              f"A difference between the {c} values can't be told apart from the difference between your groups; no "
              "statistics can repair that.")

    tab = res.table[res.table["pvalue"].notna()] if "pvalue" in res.table else res.table
    if not len(tab):
        t.add("poor", f"No {what} could be tested.")
        return t
    if meth:
        _meth(t, cd, set(res.samples.index))
    else:
        mid = float(tab["baseMean"].median())
        unit = what[:-1]
        if mid < 20:
            t.add("poor", f"Very few reads: a typical {unit} has {mid:.0f} per sample.",
                  "Sequence deeper, or read only the strongest changes.")
        elif mid < 50:
            t.add("care", f"Few reads: a typical {unit} has {mid:.0f} per sample.",
                  "Weakly covered " + what + " are uncertain; look at the count plot of each hit.")
        else:
            t.add("good", f"Enough reads: a typical {unit} has {mid:,.0f} per sample.")
        sig = res.significant()
        few = int((sig["baseMean"] < FEW_READS).sum())
        if len(sig) >= 10 and few > 0.2 * len(sig):
            t.add("care", f"{few:,} of {len(sig):,} significant {what} have fewer than {FEW_READS} reads on average.",
                  "They are marked in the table. Raise the minimum number of reads and run again.")
        _pvalues(t, res, tab, what)
    if (getattr(res, "diagnostics", None) or {}).get("paired") and "celltype" in res.diagnostics:  # single cell: groups of cells within animals
        t.add("care", "Both groups are cells of the same animals.", "If the groups were made from the gene expression (cell types, clusters), the genes that "
              "define them differ by design and the p-values are too small: use them to rank genes, not as proof.")
    if cd is not None and not meth:
        _chrom(t, cd, res, g)
    return t


def _pvalues(t: Trust, res: DEResult, tab: pd.DataFrame, what: str) -> None:
    if res.settings.lfc_test or res.settings.test == "lrt":
        return
    p = tab.loc[tab["baseMean"] >= FEW_READS, "pvalue"]
    if len(p) < 500:
        return
    h = np.histogram(p, bins=10, range=(0, 1))[0] / len(p)
    if h[8:].mean() > 2 * max(h[3:6].mean(), 0.02):
        t.add("care", "Many p-values are close to 1, more than chance gives.",
              "Often an unknown batch or one very different sample. Look at the PCA, and add the batch under "
              "'Account for'.")


def _chrom(t: Trust, cd, res: DEResult, groups: pd.Series) -> None:
    from labseq import chromui as CU
    from labseq.core import chromatin as C

    if str(cd.counts_source).startswith("estimated"):
        t.add("care", "The reads per peak were estimated from the bigWig signal.",
              "Load the pipeline's count table (Import page) before publishing.")
    if cd.frip is not None:
        f = cd.frip.reindex(res.samples.index).dropna()
        good, ok = CU.limits("frip", cd.assay)
        bad = f[f < ok]
        if len(bad):
            t.add("care", f"Weak enrichment in {', '.join(bad.index)}: only {bad.min():.1%} of the reads are in peaks "
                  f"(acceptable from {ok:.0%}).", "Peaks of weak samples look lost. See Quality control.")
        elif len(f):
            t.add("good", f"At least {f.min():.0%} of the reads are in peaks in every sample.")
    s = res.settings
    d = C.global_shift(cd, list(groups.index[groups == s.reference]), list(groups.index[groups == s.target]))
    if d is not None and abs(d) >= np.log2(1.5) and C.norm_of(cd, getattr(s, "norm", "")) != "spikein":
        t.add("care", f"The typical peak differs {2 ** abs(d):.1f}-fold between the groups.",
              "The way samples are made comparable then decides the result: compare 'Reads in peaks' with 'Library "
              "size', or use spike-in.")


def _meth(t: Trust, cd, used: set[str]) -> None:
    if cd is None or getattr(cd, "cov", None) is None:
        return
    c = np.asarray(cd.cov)
    step = max(1, len(c) // 200_000)
    c = c[::step]
    med = {s: float(np.median(c[:, i][c[:, i] > 0])) if (c[:, i] > 0).any() else 0.0
           for i, s in enumerate(cd.samples.index) if s in used}
    if not med:
        return
    worst = min(med, key=med.get)
    if med[worst] < 5:
        t.add("poor", f"Shallow: a typical covered CpG has {med[worst]:.0f} reads in {worst}.",
              "Test regions (promoters, islands, 1 kb windows) instead of single CpGs, or sequence deeper.")
    elif med[worst] < 10:
        t.add("care", f"A typical covered CpG has {med[worst]:.0f} reads in {worst}; 10 or more are recommended.",
              "Regions are more reliable than single CpGs here.")
    else:
        t.add("good", f"A typical covered CpG has {med[worst]:.0f} or more reads in every sample.")
    if cd.qc is not None and "conversion (%)" in cd.qc:
        conv = pd.to_numeric(cd.qc["conversion (%)"], errors="coerce").dropna()
        conv = conv[conv.index.isin(used)]
        bad = conv[conv < 99]
        if len(bad):
            t.add("care" if bad.min() >= 98 else "poor",
                  f"Incomplete conversion in {', '.join(bad.index)} (lowest {bad.min():.1f} %).",
                  "Unconverted bases look methylated. Compare only samples with similar conversion, or repeat them.")


def row_notes(res: DEResult) -> pd.Series:
    """What to know about single genes or peaks: few reads, seen in one group only. Empty where nothing stands out."""
    t = res.table
    out = pd.Series("", index=t.index)
    if "baseMean" not in t or getattr(res.settings, "engine", "") == "methylation":
        return out
    s, counts, g = res.settings, res.normalized, _groups(res)
    few = t["baseMean"] < FEW_READS
    out[few] = [f"few reads ({v:.0f})" for v in t.loc[few, "baseMean"]]  # also when there are none
    a, b = ([c for c in g.index[g == k] if c in counts.columns] for k in (s.reference, s.target))
    if a and b:
        ma, mb = counts[a].mean(axis=1).reindex(t.index), counts[b].mean(axis=1).reindex(t.index)
        for lo, hi, name in ((ma, mb, s.target), (mb, ma, s.reference)):
            only = (lo < 1) & (hi >= FEW_READS)
            out[only] = f"only detected in {name}"
        # one sample makes the difference: without the highest sample the group is at the other group's level
        for own, other, name in ((b, ma, s.target), (a, mb, s.reference)):
            if len(own) >= 3:
                x = np.sort(counts[own].reindex(t.index).to_numpy(float), axis=1)
                one = (x[:, -1] > 5 * (x[:, -2] + 1)) & (x[:, -1] > 5 * (other.to_numpy() + 1)) & (x[:, -1] > 50)
                out[one] = f"one {name} sample stands out"
    return out


def badge(res: DEResult, what: str = "genes", cd=None, key: str = "") -> Trust:
    """The label with its reasons behind a click."""
    import streamlit as st

    t = assess(res, what, cd)
    color, icon, text = LEVELS[t.level]
    worst = [c for c in t.checks if c.level == t.level]
    with st.popover(f":{color}[**{text}**] · {worst[0].text}" if t.level != "good" else
                    f":{color}[**{text}**] · no common problem found", icon=icon, width="stretch",
                    help="Can I trust this? Click for the checks.", key=f"trust_{key}" if key else None):
        for c in sorted(t.checks, key=lambda c: -ORDER.index(c.level)):
            col, ic, _ = LEVELS[c.level]
            st.markdown(f":{col}[{ic}] {c.text}" + (f"  \n:gray[{c.advice}]" if c.advice else ""))
        st.caption("Green means that none of the usual problems was found, not that every hit is true.")
    return t
