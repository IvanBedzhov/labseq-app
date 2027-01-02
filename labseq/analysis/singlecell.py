"""Calculations of the single-cell pages. Cells of one animal are not independent, so every test between groups
here compares replicates (one value per animal or embryo), never single cells.

- genes: raw counts summed per group and replicate (and cell type), tested with DESeq2 (:func:`compare_groups`);
- cell type shares: arcsine square root of the shares, moderated t-test (propeller, Phipson 2022);
- gene scores: mean of the set minus matched random genes (Tirosh 2016, as Scanpy's ``score_genes``), compared on
  the mean of each replicate, and compared with random gene sets of the same size and expression.
"""

from __future__ import annotations

import functools
import gzip
import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from labseq.core.singlecell import PHASE, SCData

MIN_CELLS = 20  # cells of a type per replicate for a test
CONTROL = "Liver genes (should show nothing)"
SMALL_SET = 10  # genes found: fewer make a score unreliable


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg; missing p-values stay missing."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = stats.false_discovery_control(p[ok])
    return out


def codes(values: pd.Series | np.ndarray, levels: list[str], mask: np.ndarray | None = None) -> np.ndarray:
    """Group number per cell (-1: left out)."""
    c = pd.Categorical(np.asarray(values, dtype=object), categories=levels).codes.astype(np.int64)
    return c if mask is None else np.where(mask, c, -1)


# ------------------------------------------------------------------------- sums and means per group


def group_sums(sd: SCData, group: np.ndarray, n: int, what: str = "values", progress=None) -> tuple[np.ndarray, np.ndarray]:
    """Genes x groups: sums, and the number of cells with the gene. ``what``: values (as plotted) or counts."""
    key = sd.values if what == "values" else sd.counts_key
    m = sd.slots[key].shape[1]
    total, seen = np.zeros((m, n)), np.zeros((m, n))
    for a, b in sd.blocks(key):
        x, cells, per = sd.block(key, a, b)
        g = group[cells]
        ok = g >= 0
        if what == "values":
            x = sd.shown(x, cells)
        at = np.repeat(np.arange(b - a), per)[ok] * n + g[ok]
        total[a:b] += np.bincount(at, weights=x[ok], minlength=(b - a) * n).reshape(b - a, n)
        seen[a:b] += np.bincount(at, weights=x[ok] != 0, minlength=(b - a) * n).reshape(b - a, n)
        if progress is not None:
            progress(b / m, "adding up the cells")
    return total, seen


@dataclass
class TypeMeans:
    """Mean expression and share of cells with the gene, per cell type and replicate."""

    mean: pd.DataFrame  # genes x (cell type, replicate)
    frac: pd.DataFrame
    n: pd.Series  # cells

    def per_type(self, what: str = "mean") -> pd.DataFrame:
        """Genes x cell types over all cells."""
        d = self.mean if what == "mean" else self.frac
        w = self.n.to_numpy(dtype=float)
        t = self.n.index.get_level_values(0)
        out = {}
        for k in dict.fromkeys(t):
            i = np.asarray(t == k)
            out[k] = d.to_numpy()[:, i] @ w[i] / max(w[i].sum(), 1)
        return pd.DataFrame(out, index=d.index)


def type_means(sd: SCData, mask: np.ndarray | None = None, by: str = "celltype", progress=None) -> TypeMeans:
    """``by``: another column instead of the cell type."""
    types = sd.levels(by) or ["All cells"]
    ct = sd.column(by)
    ct = np.full(sd.n_cells, "All cells", dtype=object) if ct is None else ct
    smp = sd.column("sample")
    samples = list(sd.samples.index.astype(str)) if smp is not None else ["All cells"]
    smp = np.full(sd.n_cells, "All cells", dtype=object) if smp is None else smp
    a, b = codes(ct, types, mask), codes(smp, samples, mask)
    g = np.where((a >= 0) & (b >= 0), a * len(samples) + b, -1)
    k = len(types) * len(samples)
    total, seen = group_sums(sd, g, k, progress=progress)
    n = np.bincount(g[g >= 0], minlength=k)
    ix = pd.MultiIndex.from_product([types, samples], names=["celltype", "sample"])
    keep = n > 0
    genes = sd.gene_names.index
    return TypeMeans(pd.DataFrame(total[:, keep] / n[keep], index=genes, columns=ix[keep]),
                     pd.DataFrame(seen[:, keep] / n[keep], index=genes, columns=ix[keep]), pd.Series(n[keep], index=ix[keep]))


def cells_table(sd: SCData, mask: np.ndarray | None = None) -> pd.DataFrame:
    """Cells per replicate (rows) and cell type (columns)."""
    s, t = sd.column("sample"), sd.column("celltype")
    if s is None or t is None:
        return pd.DataFrame()
    m = np.ones(len(s), dtype=bool) if mask is None else mask
    return pd.crosstab(s[m], t[m]).reindex(index=sd.samples.index.astype(str), columns=sd.levels("celltype"), fill_value=0)


# ------------------------------------------------------------------------- is the design fair?


@dataclass
class Check:
    level: str  # good / care / poor / note
    text: str


ONE_SAMPLE = ("With a single sample in a group you get fold changes, percent of cells and plots, but no p-values: one sample can't show how much two "
              "animals or batches differ anyway. Use the lists to pick candidates, and confirm them in more samples.")


def check_design(sd: SCData) -> list[Check]:
    """What the comparison can and cannot show, before anything is tested."""
    out: list[Check] = []
    s = sd.samples
    if sd.roles.get("sample") is None or s.empty:
        return [Check("poor", "The file has no column that says which animal or embryo a cell comes from. Plots work, but "
                              "groups cannot be tested: cells of one animal are not independent. Add the replicates under "
                              "'Samples & conditions'.")]
    g = s["group"].astype(str)
    if not sd.reference or not sd.target:
        if len(s) < 2:
            return [Check("care", "Only one sample: there are no two samples to compare. Plots, cell types, scores and the comparison of cell types or "
                                  "clusters work.")]
        what = f"Every sample has the same condition ({next(x for x in g if x)})" if (g != "").any() else "The file does not say which condition each sample has"
        return [Check("care", f"{what}, so there are no groups yet. Fill in the conditions under 'Samples & conditions', or use each "
                              "sample as its own group there. Plots, cell types and scores work without it.")]
    n = {k: int((g == k).sum()) for k in (sd.reference, sd.target)}
    each = " and ".join(f"{v} {k}" for k, v in n.items())
    low = min(n.values())
    if low < 2:
        out.append(Check("care", f"{each} sample{'s' * (sum(n.values()) != 1)}. {ONE_SAMPLE}"))
    elif low == 2:
        out.append(Check("care", f"{each} replicates. Only strong effects can be found, and one odd animal can make a result. "
                                 "Three or more per group are recommended."))
    else:
        out.append(Check("good", f"{each} replicates."))
    two = s[g.isin([sd.reference, sd.target])]
    same = [c for c in sd.obs if sd.holds(c) == "one value"]  # the same for every cell: named in the file, never confounded
    known = [*s.columns, *same]
    for c in s.columns:
        if c in ("group", "cells") or two[c].astype(str).nunique() < 2:
            continue
        v, gg = two[c].astype(str), two["group"].astype(str)
        if v.nunique() == len(two) or _same_thing(c, sd.roles.get("condition"), v, gg):
            continue
        per = pd.crosstab(v, gg).gt(0)
        if (per.sum(axis=1) == 1).all():
            out.append(Check("poor" if not _is_genotype(c) else "care",
                             f"'{c}' differs completely between {sd.reference} and {sd.target}: a difference could come from "
                             f"either, and no test can tell them apart."))
        elif _LITTER.search(c) and per.all(axis=1).all():
            out.append(Check("good", f"Every {c} has both {sd.reference} and {sd.target}. Tick '{c}' as a covariate to compare "
                                     "within it."))
        elif not per.all(axis=1).all():
            out.append(Check("care", f"'{c}' is not balanced: some values occur in one condition only."))
    lit = next((c for c in known if _LITTER.search(c)), None)
    if lit is not None and low >= 2 and (k := 1 if lit in same else two[lit].astype(str).nunique()) < low:
        out.append(Check("care", f"The animals come from {k} litter{'s' * (k != 1)} ('{lit}'). Animals of one litter are not fully independent."))
    cells = two["cells"].astype(float)
    if len(cells) and cells.max() > 5 * max(cells.min(), 1):
        out.append(Check("care", f"Very different numbers of cells per replicate ({int(cells.min()):,} to {int(cells.max()):,})."))
    return out


_LITTER = re.compile(r"litter|dam|mother", re.I)
_AGE = re.compile(r"^age|_age|months?|weeks?", re.I)


def _same_thing(c: str, condition: str | None, v: pd.Series, g: pd.Series) -> bool:
    """The condition once more in other words (age 'old' and stage '9 months')? One value for one value, and both columns are about it."""
    if not condition or v.nunique() != g.nunique() or not (pd.crosstab(v, g).gt(0).sum(axis=0) == 1).all():
        return False
    when = re.compile(r"^age|_age|months?|weeks?|stage", re.I)
    what = re.compile(r"geno|condition|group|status|allele|disease|diagnosis", re.I)  # a treatment is a second factor, not a name
    ageing = _AGE.search(condition) or when.search(condition)
    return bool((ageing and when.search(c)) or (what.search(condition) and what.search(c)))


def _is_genotype(c: str) -> bool:
    """A second name for the condition itself (genotype next to group) is not a problem."""
    return bool(re.search(r"geno|condition|group|status|treat|allele|cre", c, re.I))


REMINDER = "Check that your groups don't also differ in litter, stage, age or cycle day: a test cannot tell these apart from the effect you look for."


def regroup(sd: SCData, column: str, group: dict[str, str], reference: str, target: str) -> SCData:
    """The same data with other groups of replicates (replicate -> group name) in place of the condition, for :func:`check_design`."""
    import copy

    d = copy.copy(sd)
    s = sd.samples.copy()
    if column != "condition" and s["group"].astype(str).nunique() > 1:
        s["condition"] = s["group"]
    d.samples = s.drop(columns=column if column in s and column not in ("group", "cells", "condition") else []).assign(
        group=[group.get(str(i), "") for i in s.index])
    d.roles = {**sd.roles, "condition": sd.roles.get("condition") if column == "condition" else column}
    d.reference, d.target = reference, target
    return d


# ------------------------------------------------------------------------- marker genes


def top_markers(mk: pd.DataFrame, group: str, n: int | None = None, min_lfc: float = 0.0, min_pct: float = 0.0) -> list[str]:
    """The markers to show for a group: higher than in the others, by AUC, first the genes that are rarely seen in the other groups (a gene
    that is on in every cell and only somewhat higher here is a poor marker). Cut-offs: log2 fold change and percent of cells."""
    d = mk[(mk["celltype"] == group) & (mk["mean"] > mk["mean_rest"]) & (mk["log2fc"] >= min_lfc) & (mk["pct"] >= min_pct)]
    own = d["pct_rest"] < 0.5 * d["pct"]
    return list(dict.fromkeys([*d.index[own], *d.index]))[:n]


def log2_change(a, b) -> np.ndarray:
    """log2 fold change of two mean log values (natural log of 1 + normalised counts), as Scanpy; 0.05 is added to both, so that
    genes that are off in one group do not get endless values."""
    return np.log2((np.expm1(a) + 0.05) / (np.expm1(b) + 0.05))


def markers(sd: SCData, means: TypeMeans, per_type: int = 1000, min_frac: float = 0.1, mask: np.ndarray | None = None, by: str = "celltype",
            progress=None) -> pd.DataFrame:
    """Genes that tell each group (cell type, or another column ``by``) from the rest: every tested gene, one row per group and gene, the
    clearest first. ``means`` must come from the same cells and groups (:func:`type_means`).

    ``auc``: the chance that a cell of the group has more of the gene than another cell (0.5 = no difference). At most
    ``per_type`` random cells of each group are used, so a big one does not decide. No p-values: with thousands of
    cells and types defined by these same genes, they are always tiny and mean nothing.
    """
    types = [t for t in sd.levels(by) if (means.n.get(t) is not None)]
    c = codes(sd.column(by), types, mask)
    rng = np.random.default_rng(0)
    use = np.full(len(c), -1, dtype=np.int64)
    for i in range(len(types)):
        at = np.flatnonzero(c == i)
        at = rng.choice(at, per_type, replace=False) if len(at) > per_type else at
        use[at] = i
    k = len(types)
    size = np.bincount(use[use >= 0], minlength=k).astype(float)
    total = size.sum()
    mean, frac = means.per_type("mean")[types], means.per_type("frac")[types]
    M, F = mean.to_numpy(), frac.to_numpy()
    want = F.max(axis=1) >= min_frac
    auc = np.full(M.shape, np.nan)
    for a, b in sd.blocks(sd.values):
        x, cells, per = sd.block(sd.values, a, b)
        x = sd.shown(x, cells)
        ptr = np.r_[0, np.cumsum(per)]
        for j in np.flatnonzero(want[a:b]):
            g = use[cells[ptr[j]:ptr[j + 1]]]
            v = x[ptr[j]:ptr[j + 1]][g >= 0]
            g = g[g >= 0]
            zero = total - len(v)
            r = stats.rankdata(v) + zero if len(v) else v
            z = size - np.bincount(g, minlength=k)
            rs = np.bincount(g, weights=r, minlength=k) + z * (zero + 1) / 2
            auc[a + j] = (rs - size * (size + 1) / 2) / (size * (total - size))
        if progress is not None:
            progress(b / len(M), "comparing the groups")
    rows = []
    for i, t in enumerate(types):
        others = [j for j in range(k) if j != i]
        rest = M[:, others].mean(axis=1)
        d = pd.DataFrame({"celltype": t, "gene_name": sd.gene_names.to_numpy(), "auc": auc[:, i], "log2fc": log2_change(M[:, i], rest), "mean": M[:, i],
                          "mean_rest": rest, "pct": 100 * F[:, i], "pct_rest": 100 * F[:, others].mean(axis=1),
                          "next_best": np.array([types[j] for j in others])[M[:, others].argmax(axis=1)],
                          "ahead": M[:, i] - M[:, others].max(axis=1)}, index=mean.index)
        rows.append(d[want].sort_values("auc", ascending=False, kind="stable"))
    out = pd.concat(rows)
    out.index.name = "gene_id"
    return out


# ------------------------------------------------------------------------- two groups compared


@dataclass
class Pseudobulk:
    counts: dict[str, pd.DataFrame]  # cell type -> genes x replicates
    cells: pd.DataFrame  # replicates x cell types


def pseudobulk(sd: SCData, progress=None) -> Pseudobulk:
    """Raw counts summed per cell type and replicate."""
    if sd.counts_key is None:
        raise ValueError("This file has no raw counts (whole numbers), and the test needs them.")
    types, samples = sd.levels("celltype"), list(sd.samples.index.astype(str))
    a, b = codes(sd.column("celltype"), types), codes(sd.column("sample"), samples)
    g = np.where((a >= 0) & (b >= 0), a * len(samples) + b, -1)
    total, _ = group_sums(sd, g, len(types) * len(samples), "counts", progress)
    genes = sd.slots[sd.counts_key].genes.index
    return Pseudobulk({t: pd.DataFrame(total[:, i * len(samples):(i + 1) * len(samples)].round().astype(np.int64), index=genes,
                                       columns=samples) for i, t in enumerate(types)}, cells_table(sd))


ALL = "All chosen cells"
OTHERS = "all others"


@dataclass
class Comparison:
    """Which cells are compared. ``group1`` against ``group2`` (empty: all other cells) of ``column``; positive = higher in group 1."""

    column: str  # condition, celltype, sample or any column of the file
    group1: list[str]
    group2: list[str] = field(default_factory=list)
    per_type: bool = False  # one test per cell type, else all chosen cells together
    celltypes: list[str] = field(default_factory=list)  # empty: all
    cells: dict = field(default_factory=dict)  # the cell filter, see labseq.core.singlecell.filter_cells
    min_cells: int = MIN_CELLS

    @staticmethod
    def _name(lv: list[str]) -> str:
        return " + ".join(lv) if len(lv) < 4 else f"{lv[0]} + {len(lv) - 1} more"

    @property
    def target(self) -> str:
        return self._name(self.group1)

    @property
    def reference(self) -> str:
        return self._name(self.group2) if self.group2 else OTHERS

    @property
    def factor(self) -> str:
        return "condition" if self.column == "condition" else "group"

    def labels(self, sd: SCData) -> np.ndarray:
        """1 / 0 for a cell of group 1 / group 2, -1 for the others."""
        v = sd.column(self.column)
        if v is None:
            raise ValueError(f"The column '{self.column}' is not in this file.")
        one = v.isin(self.group1).to_numpy()
        two = (v.isin(self.group2) if self.group2 else v.ne("")).to_numpy() & ~one
        return np.where(one, 1, np.where(two, 0, -1))

    def within(self, sd: SCData) -> bool:
        """Does a replicate hold cells of both groups (clusters of one animal), so that they are compared within it?"""
        g = pd.Series(self.labels(sd)).where(sd.column("sample").ne("").to_numpy(), -1)
        d = pd.DataFrame({"s": sd.column("sample").to_numpy(), "g": g})
        return bool((d[d["g"] >= 0].groupby("s")["g"].nunique() > 1).any())


@dataclass
class Units:
    """Raw counts added up per cell type, replicate and group."""

    counts: dict[str, pd.DataFrame]  # cell type -> genes x units
    units: pd.DataFrame  # one row per unit: celltype, sample, side (1 / 0), cells
    pct: dict[str, pd.DataFrame]  # cell type -> gene: % of the cells of group 1 / group 2 with it


def add_up(sd: SCData, cmp: Comparison, progress=None) -> Units:
    """The counts a comparison is made of."""
    from labseq.core.singlecell import filter_cells

    if sd.counts_key is None:
        raise ValueError("This file has no raw counts (whole numbers), and the test needs them.")
    side, mask = cmp.labels(sd), filter_cells(sd, cmp.cells)[0]
    types = [t for t in sd.levels("celltype") if not cmp.celltypes or t in cmp.celltypes]
    ct = codes(sd.column("celltype"), types)
    if not cmp.per_type:
        ct = np.where(ct >= 0, 0, -1) if cmp.celltypes else np.zeros(sd.n_cells, dtype=np.int64)
        types = [ALL]
    samples = list(sd.samples.index.astype(str))
    smp = codes(sd.column("sample"), samples)
    g = np.where(mask & (side >= 0) & (ct >= 0) & (smp >= 0), (ct * len(samples) + smp) * 2 + side, -1)
    have = np.unique(g[g >= 0])
    at = np.where(g >= 0, np.searchsorted(have, g), -1)
    total, seen = group_sums(sd, at, max(len(have), 1), "counts", progress)
    n = np.bincount(at[at >= 0], minlength=len(have))
    u = pd.DataFrame({"celltype": [types[h // 2 // len(samples)] for h in have], "sample": [samples[h // 2 % len(samples)] for h in have],
                      "side": [int(h % 2) for h in have], "cells": n})
    genes = sd.slots[sd.counts_key].genes.index
    counts, pct = {}, {}
    both = bool(u.duplicated(["celltype", "sample"]).any())
    names = [f"{a} · {cmp.target if b else cmp.reference}" if both else a for a, b in zip(u["sample"], u["side"], strict=True)]
    u.index = names
    for t in types:
        i = np.flatnonzero((u["celltype"] == t).to_numpy())
        counts[t] = pd.DataFrame(total[:, i].round().astype(np.int64), index=genes, columns=[names[j] for j in i])
        sd_ = u["side"].to_numpy()[i]
        pct[t] = pd.DataFrame({v: 100 * seen[:, i[sd_ == v]].sum(axis=1) / max(n[i[sd_ == v]].sum(), 1) for v in (1, 0)}, index=genes)
    return Units(counts, u, pct)


def compare_groups(sd: SCData, cmp: Comparison, settings, progress=None) -> PseudobulkResult:
    """DESeq2 (or limma) on counts added up per replicate. Groups of replicates (WT, KO) are compared between replicates; groups that
    occur in the same replicate (two clusters) are compared within it, as pairs."""
    import dataclasses

    from labseq.analysis.deseq import fold_changes, run_de

    def tell(f: float, text: str) -> None:
        if progress is not None:
            progress(f, text)

    un = add_up(sd, cmp, lambda f, t: tell(0.3 * f, t))
    names = sd.slots[sd.counts_key].genes
    base = dataclasses.replace(settings, factor=cmp.factor, reference=cmp.reference, target=cmp.target)
    res, skipped = {}, {}
    who = un.units.groupby("side")["sample"].agg(set).reindex([0, 1])
    who = [x if isinstance(x, set) else set() for x in who]
    alone = min(len(x) for x in who) < 2  # a group with one sample: fold changes, no test
    for i, t in enumerate(un.counts):
        tell(0.3 + 0.7 * (i + 0.1) / max(len(un.counts), 1), t if t != ALL else "testing the genes")
        u = un.units[(un.units["celltype"] == t) & (un.units["cells"] >= cmp.min_cells)]
        if cmp.cells and len(un.units) and not (un.units["celltype"] == t).any():
            continue  # left out by the cell filter
        k = u.groupby("sample")["side"].nunique()
        both = set(k.index[k > 1])
        pairs = len(both) >= 2
        if alone:
            n = {cmp.target: int((u["side"] == 1).sum()), cmp.reference: int((u["side"] == 0).sum())}
            if not min(n.values()):
                skipped[t] = f"no sample of {min(n, key=n.get)} has at least {cmp.min_cells} cells"
                continue
            meta = pd.DataFrame({cmp.factor: np.where(u["side"] == 1, cmp.target, cmp.reference)}, index=u.index)
            r = fold_changes(un.counts[t][list(u.index)], meta, dataclasses.replace(base, covariates=[], shrink=False), names)
            r.label = f"{base.name} · {t}" if t != ALL else base.name
            r.diagnostics = {"untested": True, "celltype": t, "cells": u["cells"].astype(int).to_dict(), "paired": False}
            r.table["pct_target"], r.table["pct_reference"] = (un.pct[t][v].reindex(r.table.index) for v in (1, 0))
            res[t] = r
            continue
        if both:  # one animal on both sides only counts when it can be compared with itself
            u = u[u["sample"].isin(both)] if pairs else u[~u["sample"].isin(both)]
        n = {cmp.target: int((u["side"] == 1).sum()), cmp.reference: int((u["side"] == 0).sum())}
        if min(n.values()) < 2:
            skipped[t] = (f"needs 2 replicates per group with at least {cmp.min_cells} cells; " + ", ".join(f"{a} has {v}" for a, v in n.items()))
            continue
        meta = sd.samples.reindex(u["sample"]).set_axis(u.index).drop(columns=["group", cmp.factor], errors="ignore")
        meta[cmp.factor] = np.where(u["side"] == 1, cmp.target, cmp.reference)
        s = base
        if pairs:
            meta["replicate"] = ["r " + x for x in u["sample"]]  # never a number, or it would count as a measurement
            s = dataclasses.replace(base, covariates=["replicate"])
        try:
            r = run_de(un.counts[t][list(u.index)], meta, s, names)
        except Exception as e:  # noqa: BLE001 - one cell type must not stop the others
            if type(e).__name__ == "Stopped":
                raise
            skipped[t] = f"the test did not work here ({str(e).splitlines()[0][:160] if str(e) else type(e).__name__})"
            continue
        r.label = f"{s.name} · {t}" if t != ALL else s.name
        r.diagnostics = {**(r.diagnostics or {}), "celltype": t, "cells": u["cells"].astype(int).to_dict(), "paired": pairs}
        r.table["pct_target"], r.table["pct_reference"] = (un.pct[t][v].reindex(r.table.index) for v in (1, 0))
        res[t] = r
    tell(1.0, "done")
    return PseudobulkResult(base, res, skipped, cmp.min_cells, base.name, comparison=cmp)


def agree(res) -> pd.Series:
    """For each gene: do all replicates of one group lie above all of the other? Pairs: does every pair change the same way? Never with a
    single sample in a group."""
    if (res.diagnostics or {}).get("untested"):
        return pd.Series(False, index=res.normalized.index)
    g = res.samples[res.settings.factor].astype(str)
    x = res.normalized
    if (res.diagnostics or {}).get("paired"):
        one, two = ({res.samples.loc[c, "replicate"]: c for c in x if g[c] == v} for v in (res.settings.target, res.settings.reference))
        d = x[[one[r] for r in one]].to_numpy() - x[[two[r] for r in one]].to_numpy()
        return pd.Series((d > 0).all(axis=1) | (d < 0).all(axis=1), index=x.index)
    a = x[[c for c in x if g[c] == res.settings.reference]]
    b = x[[c for c in x if g[c] == res.settings.target]]
    return (b.min(axis=1) > a.max(axis=1)) | (b.max(axis=1) < a.min(axis=1))


def ko_check(sd: SCData, pb: Pseudobulk | None, means: TypeMeans, gene: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Is the gene lost? Per cell type and replicate: expression (counts per million of the summed cells, or the mean) and
    the share of cells with the gene. Returns (one row per type and replicate, one verdict per type)."""
    g = sd.groups()
    rows = []
    use_cpm = pb is not None and gene in next(iter(pb.counts.values())).index
    for (t, s), n in means.n.items():
        if g.get(s) not in (sd.reference, sd.target):
            continue
        if use_cpm:
            c = pb.counts[t][s]
            v = float(c[gene]) / max(float(c.sum()), 1) * 1e6
        else:
            v = float(means.mean.loc[gene, (t, s)])
        rows.append((t, s, g[s], v, 100 * float(means.frac.loc[gene, (t, s)]), int(n)))
    d = pd.DataFrame(rows, columns=["celltype", "sample", "condition", "value", "pct", "cells"])
    out = []
    for t, x in d.groupby("celltype", sort=False):
        x = x[x["cells"] >= MIN_CELLS]
        wt, ko = x[x["condition"] == sd.reference], x[x["condition"] == sd.target]
        if wt.empty or ko.empty:
            out.append((t, np.nan, np.nan, np.nan, "too few cells"))
            continue
        a, b = wt["value"].mean(), ko["value"].mean()
        left = b / a if a > 0 else np.nan
        if wt["pct"].mean() < 5 or a <= 0:
            v = f"hardly on in {sd.reference}"
        else:
            v = "lost" if left <= 0.1 else "reduced" if left <= 0.5 else "still there" if left < 2 else "higher"
        out.append((t, a, b, 100 * left if np.isfinite(left) else np.nan, v))
    return d, pd.DataFrame(out, columns=["Cell type", sd.reference, sd.target, "left %", "Verdict"])


# ------------------------------------------------------------------------- cell type shares


def moderated_t(y: np.ndarray, x: np.ndarray, extra: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rows of ``y`` (features x replicates) compared between x = 0 and 1 (limma: variances shared between rows)."""
    from labseq.analysis.limma import squeeze_var

    X = np.column_stack([np.ones(len(x)), x.astype(float), *([extra] if extra is not None else [])])
    df = len(x) - np.linalg.matrix_rank(X)
    nan = np.full(len(y), np.nan)
    if df < 1 or np.linalg.matrix_rank(X) < X.shape[1]:
        return nan, nan
    beta = np.linalg.lstsq(X, y.T, rcond=None)[0]
    s2 = ((y - (X @ beta).T) ** 2).sum(axis=1) / df
    se = np.sqrt(np.linalg.inv(X.T @ X)[1, 1])
    if len(y) >= 3 and (s2 > 0).sum() >= 3:
        s2, d0, _ = squeeze_var(np.maximum(s2, 1e-12), df)
    else:
        d0 = 0.0
    t = beta[1] / np.maximum(np.sqrt(s2) * se, 1e-12)
    dft = min(df + d0, df * len(y)) if np.isfinite(d0) else df * len(y)
    return t, 2 * stats.t.sf(np.abs(t), dft)


def share_test(share: pd.DataFrame, group: pd.Series, reference: str, target: str) -> pd.DataFrame:
    """Shares (0-1; rows replicates, columns features) compared between conditions on arcsine square root values."""
    use = [s for s in share.index if group.get(s) in (reference, target)]
    x = np.array([group[s] == target for s in use])
    p = share.loc[use]
    a, b = p[~x].mean() * 100, p[x].mean() * 100
    out = pd.DataFrame({reference: a, target: b, "difference": b - a, "ratio": b / a.where(a > 0)})
    if min(x.sum(), (~x).sum()) < 2:
        out["pvalue"], out["padj"], out["agree"] = np.nan, np.nan, False
        return out
    ok = (p.notna().all() & (p.max() > 0)).to_numpy()
    pv = np.full(p.shape[1], np.nan)
    pv[ok] = moderated_t(np.arcsin(np.sqrt(np.clip(p.loc[:, ok].to_numpy().T, 0, 1))), x)[1]
    out["pvalue"], out["padj"] = pv, bh(pv)
    out["agree"] = ((p[x].min() > p[~x].max()) | (p[x].max() < p[~x].min())).to_numpy()
    return out


def composition(cells: pd.DataFrame) -> pd.DataFrame:
    """Share of each cell type in each replicate."""
    return cells.div(cells.sum(axis=1).replace(0, np.nan), axis=0)


# ------------------------------------------------------------------------- scores


@functools.lru_cache(maxsize=1)
def _library() -> dict:
    from labseq.paths import data_dir

    with gzip.open(data_dir() / "sc_scores.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def ready_sets() -> list[dict]:
    """The ready-made scores: name, theme, genes (mouse and human), reference and context of each."""
    return _library()["sets"]


def find_genes(names: pd.Series, genes: list[str]) -> tuple[list[str], list[str]]:
    """Gene IDs in the file for a list of symbols or IDs, trying older symbols too."""
    from labseq.analysis.genelists import match_genes

    alias = {k.upper(): v for k, v in _library()["aliases"].items()}
    alias |= {v.upper(): k for k, v in _library()["aliases"].items()}
    found, missing = match_genes(genes, names)
    if missing:
        again = [alias[g.upper()] for g in missing if g.upper() in alias]
        more, _ = match_genes(again, names)
        have = {str(names[i]).upper() for i in more}
        missing = [g for g in missing if str(alias.get(g.upper(), "")).upper() not in have]
        found = list(dict.fromkeys([*found, *more]))
    return found, missing


@dataclass
class ScoreSet:
    name: str
    up: list[str]  # gene IDs in the file
    down: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    asked: int = 0
    ref: str = ""  # key in labseq.references
    about: str = ""  # species, context, conversion, version
    what: str = ""
    source: str = ""  # own list, bulk result...

    @property
    def found(self) -> int:
        return len(self.up) + len(self.down)


def ready_score(sd: SCData, set_id: str) -> ScoreSet:
    s = next(x for x in ready_sets() if x["id"] == set_id)
    sp = "human" if sd.organism == "human" else "mouse"
    up, m1 = find_genes(sd.gene_names, s["up"][sp])
    down, m2 = find_genes(sd.gene_names, s["down"][sp])
    about = f"Genes from: {s['context']}. Source: {s['version']}."
    if sp == "mouse":
        about += f" Mouse genes: {s['conversion']}" + (f", {s['lost']} human genes have no mouse match." if s["lost"] else ".")
    return ScoreSet(s["name"], up, down, m1 + m2, len(s["up"][sp]) + len(s["down"][sp]), s["ref"], about, s["what"], "published")


def bins(mean: np.ndarray, n: int = 25) -> np.ndarray:
    """Expression bin of each gene (ranks cut into ``n`` groups, as Scanpy)."""
    k = max(int(np.round(len(mean) / (n - 1))), 1)
    return (stats.rankdata(mean, method="min") // k).astype(int)


def control_genes(avg: pd.Series, genes: list[str], size: int = 50, seed: int = 0) -> list[str]:
    """Random genes with the same expression level as ``genes``: up to ``size`` from each of their bins."""
    b = pd.Series(bins(avg.to_numpy()), index=avg.index)
    rng = np.random.default_rng(seed)
    own, out = set(genes), []
    for k in sorted(set(b[genes])):
        pool = [g for g in b.index[b == k] if g not in own]
        out += list(rng.choice(pool, size, replace=False)) if len(pool) > size else pool
    return out


def score_cells(sd: SCData, sset: ScoreSet, avg: pd.Series, size: int = 50, seed: int = 0) -> np.ndarray:
    """One score per cell: mean of the genes minus the mean of matched random genes. With 'down' genes: their score is
    subtracted, each side weighted by its number of genes."""
    parts, n = np.zeros(sd.n_cells), 0
    for genes, sign in ((sset.up, 1), (sset.down, -1)):
        if genes:
            ctrl = control_genes(avg, genes, size, seed)
            parts += sign * len(genes) * (mean_of(sd, genes) - mean_of(sd, ctrl))
            n += len(genes)
    return (parts / max(n, 1)).astype(np.float32)


def mean_of(sd: SCData, genes: list[str]) -> np.ndarray:
    out = np.zeros(sd.n_cells)
    ix = sd.gene_names.index
    for i in ix.get_indexer(genes):
        x, cells, _ = sd.block(sd.values, i, i + 1)
        out[cells] += sd.shown(x, cells)
    return out / max(len(genes), 1)


def score_means(means: TypeMeans, sset: ScoreSet, avg: pd.Series, size: int = 50, seed: int = 0) -> pd.Series:
    """The mean score of each cell type and replicate (same numbers as averaging :func:`score_cells`)."""
    m, tot, n = means.mean, 0, 0
    for genes, sign in ((sset.up, 1), (sset.down, -1)):
        if genes:
            tot = tot + sign * len(genes) * (m.loc[genes].mean() - m.loc[control_genes(avg, genes, size, seed)].mean())
            n += len(genes)
    return tot / max(n, 1)


def random_scores(means: TypeMeans, sset: ScoreSet, avg: pd.Series, n: int = 300, seed: int = 1) -> np.ndarray:
    """Mean scores of ``n`` random gene sets with the same number and expression levels: sets x (type, replicate)."""
    b = pd.Series(bins(avg.to_numpy()), index=avg.index)
    pos = {g: i for i, g in enumerate(means.mean.index)}
    M = means.mean.to_numpy()
    used = set(sset.up) | set(sset.down)
    pools = {k: np.array([pos[g] for g in b.index[b == k] if g not in used], dtype=int) for k in set(b[list(used)])}
    level = {k: M[p].mean(axis=0) if len(p) else 0.0 for k, p in pools.items()}
    rng = np.random.default_rng(seed)
    out = np.zeros((n, M.shape[1]))
    for genes, sign in ((sset.up, 1), (sset.down, -1)):
        for k, c in b[genes].value_counts().items():
            if len(pools[k]):
                pick = pools[k][rng.integers(0, len(pools[k]), (n, int(c)))]
                out += sign * (M[pick].sum(axis=1) - c * level[k])
    return out / max(sset.found, 1)


def score_test(sd: SCData, means: TypeMeans, sset: ScoreSet, avg: pd.Series, min_cells: int = MIN_CELLS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score, compared per cell type: t-test on the replicate means, and how often random gene sets change as much.
    Returns (per replicate, per cell type)."""
    g = sd.groups()
    v = score_means(means, sset, avg)
    rnd = pd.DataFrame(random_scores(means, sset, avg), columns=means.mean.columns)
    d = pd.DataFrame({"value": v, "cells": means.n}).reset_index()
    d["condition"] = d["sample"].map(g)
    d = d[d["condition"].isin([sd.reference, sd.target])]
    rows = []
    for t, x in d.groupby("celltype", sort=False):
        x = x[x["cells"] >= min_cells]
        a, b = x[x["condition"] == sd.reference], x[x["condition"] == sd.target]
        if min(len(a), len(b)) < 1:
            rows.append((t, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False, len(a), len(b)))
            continue
        va, vb = a["value"].to_numpy(), b["value"].to_numpy()
        diff = vb.mean() - va.mean()
        r = rnd[[(t, s) for s in b["sample"]]].mean(axis=1) - rnd[[(t, s) for s in a["sample"]]].mean(axis=1)
        chance = (1 + int((r.abs() >= abs(diff)).sum())) / (len(r) + 1)
        tested = min(len(a), len(b)) >= 2  # one sample in a group: the difference, without a p-value
        p = float(stats.ttest_ind(vb, va).pvalue) if tested else np.nan
        rows.append((t, va.mean(), vb.mean(), diff, p, chance, diff / max(float(r.std()), 1e-9), tested and bool(vb.min() > va.max() or vb.max() < va.min()),
                     len(a), len(b)))
    out = pd.DataFrame(rows, columns=["celltype", sd.reference, sd.target, "difference", "pvalue", "random", "times_random", "agree", "n_ref",
                                      "n_target"]).set_index("celltype")
    out.insert(4, "padj", bh(out["pvalue"]))
    return d, out


def metabolic_sets() -> list[dict]:
    """The metabolic pathways of the Metabolism tab: glycolysis and respiration first, then the Reactome pathways."""
    s = {x["id"]: x for x in ready_sets()}
    return [s["h_glycolysis"], s["h_oxidative_phosphorylation"], *(x for k, x in s.items() if k.startswith("m_"))]


def metabolic_activity(sd: SCData, means: TypeMeans, avg: pd.Series, min_cells: int = MIN_CELLS, progress=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean score of every metabolic pathway in every cell type and replicate (pathways x (type, replicate)), and how many genes each used."""
    rows, used = {}, []
    sets = metabolic_sets()
    for i, s in enumerate(sets):
        sset = ready_score(sd, s["id"])
        used.append((s["name"], sset.found, sset.asked, s["what"]))
        if sset.found >= SMALL_SET:
            rows[s["name"]] = score_means(means, sset, avg)
        if progress is not None:
            progress((i + 1) / len(sets), s["name"])
    t = pd.DataFrame(rows).T
    if len(t):
        t = t.loc[:, (means.n >= min_cells).reindex(t.columns).fillna(False).to_numpy(dtype=bool)]
    return t, pd.DataFrame(used, columns=["pathway", "genes in this file", "genes in the pathway", "what it does"])


def all_scores(sd: SCData, means: TypeMeans, avg: pd.Series, min_cells: int = MIN_CELLS, metabolic: bool = False, progress=None) -> dict[str, ScoreResult]:
    """Every ready-made score, tested in every cell type; the adjusted p-values cover all of these tests together. The Reactome pathways of the
    Metabolism tab are a family of their own (``metabolic``), so that they don't make the other scores harder to pass."""
    out = {}
    sets = metabolic_sets() if metabolic else [s for s in ready_sets() if s["id"] not in ("tirosh_s", "tirosh_g2m") and not s["id"].startswith("m_")]
    for i, s in enumerate(sets):
        sset = ready_score(sd, s["id"])
        if sset.found >= SMALL_SET:
            reps, t = score_test(sd, means, sset, avg, min_cells)
            out[s["name"]] = ScoreResult(sset, reps, t, sd.reference, sd.target, {"score": s["name"], "min_cells": min_cells})
        if progress is not None:
            progress((i + 1) / len(sets), s["name"])
    real = [k for k in out if k != CONTROL]
    if real:
        q = bh(np.concatenate([out[k].table["pvalue"].to_numpy() for k in real]))
        at = 0
        for k in real:
            n = len(out[k].table)
            out[k].table["padj"] = q[at:at + n]
            at += n
    return out


def cell_cycle(sd: SCData, avg: pd.Series) -> pd.DataFrame:
    """S and G2/M score and the phase of every cell (Tirosh 2016; rule as in Seurat and Scanpy)."""
    s, g = ready_score(sd, "tirosh_s"), ready_score(sd, "tirosh_g2m")
    if min(s.found, g.found) < SMALL_SET:
        raise ValueError(f"Only {s.found} of 43 S-phase and {g.found} of 54 G2/M genes are in this file: too few to tell the phase.")
    size = min(s.found, g.found)
    a, b = score_cells(sd, s, avg, size), score_cells(sd, g, avg, size)
    phase = np.where(b > a, "G2M", "S")
    phase[(a < 0) & (b < 0)] = "G1"
    return pd.DataFrame({"S": a, "G2M": b, "phase": phase})


def file_phase(sd: SCData) -> str | None:
    """The file's own phase column, if it has one."""
    for c in sd.obs:
        if PHASE.match(c) and set(pd.unique(sd.column(c))) - {""} <= {"G1", "S", "G2M", "G2/M", "G0", "G1/S", "M", "G2"}:
            return c
    return None


def phase_shares(sd: SCData, phase: np.ndarray, min_cells: int = MIN_CELLS) -> pd.DataFrame:
    """Share of cells per phase, for each cell type and replicate (long table)."""
    s, t = sd.column("sample"), sd.column("celltype")
    d = pd.crosstab([t, s], pd.Series(phase, index=s.index).replace({"G2/M": "G2M"}))
    d = d.drop(index=[i for i in d.index if "" in i], errors="ignore")
    n = d.sum(axis=1)
    out = d.div(n, axis=0)
    out["cells"] = n
    out = out[n >= min_cells].reset_index()
    out.columns = ["celltype", "sample", *out.columns[2:]]
    out["condition"] = out["sample"].map(sd.groups())
    return out


def cycling_test(sd: SCData, shares: pd.DataFrame) -> pd.DataFrame:
    """Share of cycling cells (S + G2/M), compared per cell type, on replicates."""
    d = shares.assign(cycling=1 - shares["G1"] if "G1" in shares else 1.0)
    m = d.pivot(index="sample", columns="celltype", values="cycling")
    rows = []
    for t in [x for x in sd.levels("celltype") if x in m]:
        one = share_test(m[[t]].dropna(), sd.groups(), sd.reference, sd.target)
        rows.append(one)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows)
    out["padj"] = bh(out["pvalue"])
    return out


# ------------------------------------------------------------------------- main findings


def rate(n_ref: int, n_target: int, cells: int, agree_: bool, padj: float) -> tuple[str, str]:
    """strong / weak and why, for one finding."""
    why = []
    if min(n_ref, n_target) < 3:
        why.append(f"only {min(n_ref, n_target)} replicates in a group")
    if not agree_:
        why.append("replicates of the two conditions overlap")
    if cells < 50:
        why.append(f"as few as {cells} cells in a replicate")
    if not padj < 0.05:
        why.append("not significant after correction")
    return ("weak", "; ".join(why)) if why else ("strong", "all replicates agree, enough cells")


# ------------------------------------------------------------------------- stored results


@dataclass
class PseudobulkResult:
    """Two groups compared, in every cell type or in all chosen cells (one DESeq2 or limma result each)."""

    settings: Any  # DESettings
    results: dict[str, Any]
    skipped: dict[str, str]
    min_cells: int = MIN_CELLS
    label: str = ""
    log: list[str] = field(default_factory=list)
    comparison: Comparison | None = None  # None: made by 0.12.0, condition against condition
    cells_text: str = ""  # the cell filter in words

    @property
    def name(self) -> str:
        return self.label or self.settings.name

    @property
    def untested(self) -> bool:
        """A group with one sample: fold changes only."""
        return any((r.diagnostics or {}).get("untested") for r in self.results.values())

    def summary(self) -> dict[str, int]:
        s = [r.summary() for r in self.results.values()]
        return {k: sum(x[k] for x in s) for k in ("tested", "up", "down")}

    def per_type(self) -> pd.DataFrame:
        return pd.DataFrame({t: r.summary() for t, r in self.results.items()}, index=["tested", "up", "down"]).T

    def long(self) -> pd.DataFrame:
        """All cell types in one table."""
        out = [r.table.assign(celltype=t, replicates_agree=agree(r)).reset_index(names="gene_id") for t, r in self.results.items()]
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    def matrix(self, genes: list[str], column: str = "log2FoldChange") -> pd.DataFrame:
        return pd.DataFrame({t: r.table[column].reindex(genes) for t, r in self.results.items()})


MIN_PCT = 10.0  # percent of cells with a gene, in the group with more, for the lists of an untested comparison


def largest(res, lfc: float | None = None, pct: float = MIN_PCT) -> pd.DataFrame:
    """The genes of an untested comparison to look at first: |log2 fold change| of at least ``lfc`` (default: the comparison's cut-off) and seen
    in at least ``pct`` % of the cells of one group; the largest change first."""
    t = res.table
    cut = res.settings.lfc_threshold if lfc is None else lfc
    d = t[(t["log2FoldChange"].abs() >= cut) & (t[["pct_target", "pct_reference"]].max(axis=1) >= pct)]
    return d.reindex(d["log2FoldChange"].abs().sort_values(ascending=False).index)


MIN_REPS = 3  # replicates per group for :func:`typical_change`: with two, leaving one animal out leaves no spread to subtract


def typical_change(r: PseudobulkResult, min_count: float = 10, min_genes: int = 200) -> tuple[pd.DataFrame, int]:
    """How strongly each cell type changes, in a way that does not depend on how many cells it has (the number of significant genes does).

    For every gene the squared log2 difference of the group means, minus the part that the spread between the replicates makes by chance (the
    squared standard error); averaged over the same genes in every type, then the root. Without a real change the average is 0 however few cells
    there are, because a type with few cells has a bigger spread, which is subtracted. Columns: change, low, high (range when each replicate is
    left out once), replicates. Returns it with the number of genes used (0: too few genes are on in every type)."""
    use = {}
    for t, x in r.results.items():
        g = x.samples[x.settings.factor].astype(str)
        one, two = (list(x.samples.index[g == v]) for v in (x.settings.target, x.settings.reference))
        if (x.diagnostics or {}).get("paired") and "replicate" in x.samples:
            by = x.samples["replicate"].astype(str)
            both = sorted(set(by[one]) & set(by[two]))
            one, two = ([next(i for i in side if by[i] == k) for k in both] for side in (one, two))
            pairs = True
        else:
            pairs = False
        if min(len(one), len(two)) >= MIN_REPS:
            use[t] = (x.normalized, one, two, pairs)
    if not use:
        return pd.DataFrame(columns=["change", "low", "high", "replicates"], dtype=float), 0
    genes = None
    for n, one, two, _ in use.values():
        on = n.index[n[[*one, *two]].mean(axis=1) >= min_count]
        genes = on if genes is None else genes.intersection(on)
    if len(genes) < min_genes:
        return pd.DataFrame(columns=["change", "low", "high", "replicates"], dtype=float), 0

    def root(v: float) -> float:
        return float(np.sqrt(max(v, 0)))

    def size(a: np.ndarray, b: np.ndarray, pairs: bool) -> float:
        if pairs:
            d = a - b
            return float((d.mean(1) ** 2 - d.var(1, ddof=1) / d.shape[1]).mean())
        return float(((a.mean(1) - b.mean(1)) ** 2 - a.var(1, ddof=1) / a.shape[1] - b.var(1, ddof=1) / b.shape[1]).mean())

    out = {}
    for t, (n, one, two, pairs) in use.items():
        a, b = (np.log2(n.loc[genes, k].to_numpy(dtype=float) + 0.5) for k in (one, two))
        if pairs:
            left = [size(np.delete(a, i, 1), np.delete(b, i, 1), True) for i in range(a.shape[1])]
        else:
            left = [size(np.delete(a, i, 1), b, False) for i in range(a.shape[1])] + [size(a, np.delete(b, i, 1), False) for i in range(b.shape[1])]
        out[t] = (root(size(a, b, pairs)), root(min(left)), root(max(left)), min(len(one), len(two)))
    return pd.DataFrame.from_dict(out, orient="index", columns=["change", "low", "high", "replicates"]), len(genes)


def changed_genes(r: PseudobulkResult) -> pd.DataFrame:
    """One row per gene that is significant in at least one cell type: in how many types it goes up and down, and its log2 fold change in each
    (empty: not tested there). Genes that change in most types first."""
    sig = {t: x.significant()["log2FoldChange"] for t, x in r.results.items()}
    ids = pd.Index(sorted({g for v in sig.values() for g in v.index}))
    if not len(ids):
        return pd.DataFrame()
    names = pd.concat([x.table["gene_name"] for x in r.results.values()])
    s = pd.DataFrame({t: v.reindex(ids) for t, v in sig.items()})
    p = r.matrix(list(ids), "pvalue").min(axis=1)
    out = pd.DataFrame({"gene_name": names[~names.index.duplicated()].reindex(ids), "up": (s > 0).sum(axis=1), "down": (s < 0).sum(axis=1),
                        "tested": r.matrix(list(ids), "padj").notna().sum(axis=1)}).join(r.matrix(list(ids)).rename_axis(None, axis=1))
    return out.assign(_n=out["up"] + out["down"], _p=p).sort_values(["_n", "_p"], ascending=[False, True]).drop(columns=["_n", "_p"])


@dataclass
class ScoreResult:
    """A gene score compared between the conditions."""

    sset: ScoreSet
    reps: pd.DataFrame  # celltype, sample, value, cells, condition
    table: pd.DataFrame  # one row per cell type
    reference: str = ""
    target: str = ""
    settings: dict = field(default_factory=dict)


LEAKY = {"neutrophil granule genes": ["S100a8", "S100a9"], "haemoglobin": ["Hba-a1", "Hba-a2", "Hbb-bs", "Hbb-bt", "HBA1", "HBA2", "HBB"],
         "secreted endoderm / liver proteins": ["Ttr", "Afp", "Alb", "Apoa1"]}


def leaked(means: TypeMeans, names: pd.Series) -> list[str]:
    """Genes of one very active cell type that turn up in most cells of nearly every other type (RNA from burst cells)."""
    f, m = means.per_type("frac"), means.per_type("mean")
    if f.shape[1] < 4:
        return []
    out = []
    pos = {str(v).upper(): k for k, v in names.items()}
    for what, genes in LEAKY.items():
        hit = []
        for g in genes:
            k = pos.get(g.upper())
            if k is None:
                continue
            top = m.loc[k].idxmax()
            rest = f.loc[k].drop(top)
            if f.loc[k, top] > 0.5 and (rest > 0.3).mean() > 0.7:
                hit.append(str(names[k]))
        if hit:
            out.append(f"{', '.join(hit)} ({what})")
    return out


# ------------------------------------------------------------------------- main findings, collected


@dataclass
class Finding:
    topic: str  # KO check / Cell types / Genes / Cell cycle / Score
    celltype: str
    text: str
    strength: str  # strong / weak
    why: str
    page: str
    order: float = 0.0


def _pc(v: float) -> str:
    return f"{v:.1f} %" if v < 10 else f"{v:.0f} %"


def _span(v: pd.Series) -> str:
    a, b = f"{v.min():.0f}", f"{v.max():.0f}"
    return a if a == b else f"{a} to {b}"


def _min_cells(cells: pd.DataFrame, t: str, samples: list[str]) -> int:
    return int(cells.loc[[s for s in samples if s in cells.index], t].min()) if t in cells else 0


def findings(sd: SCData, cells: pd.DataFrame, share: pd.DataFrame | None, cycle: pd.DataFrame | None,
             de: PseudobulkResult | None, scores: dict[str, ScoreResult], ko: tuple[str, pd.DataFrame] | None = None) -> list[Finding]:
    """The main results in plain words, each marked strong or weak with the reason."""
    g = sd.groups()
    use = [s for s in g.index if g[s] in (sd.reference, sd.target)]
    n = {k: int((g == k).sum()) for k in (sd.reference, sd.target)}
    out: list[Finding] = []
    if ko is not None:
        gene, v = ko
        v = v[~v["Verdict"].isin(["too few cells", f"hardly on in {sd.reference}"])]
        for verdict, d in v.groupby("Verdict", sort=False):
            ty = ", ".join(d["Cell type"])
            ok = verdict == "lost"
            out.append(Finding("KO check", ty, f"{gene} RNA is {verdict} in {sd.target} ({_span(d['left %'])} % "
                               f"of {sd.reference} left).", "strong" if ok and min(n.values()) >= 3 else "weak",
                               "a knockout can still make RNA, so check the protein" if not ok else "seen in every type listed", "sc_de", 0))
    if de is not None:
        for t, r in de.results.items():
            sig = r.significant()
            sig = sig[sig["gene_name"].astype(str).str.upper() != (sd.ko_gene or "").upper()]
            if not len(sig):
                continue
            k = r.samples[r.settings.factor].astype(str).value_counts()
            same = agree(r).reindex(sig.index).mean()
            low = min(r.diagnostics.get("cells", {}).values(), default=0)
            st, why = rate(int(k.min()), int(k.max()), low, same >= 0.5, 0.0)
            if st == "strong" and len(sig) < 5:
                st, why = "weak", "only a few genes"
            top = ", ".join(sig.sort_values("pvalue")["gene_name"].astype(str).head(5))
            up = int((sig["log2FoldChange"] > 0).sum())
            out.append(Finding("Genes", t, f"{up} gene{'s' * (up != 1)} higher and {len(sig) - up} lower in {sd.target}. Clearest: {top}.", st, why, "sc_de",
                               1 - len(sig) / 1e5))
    for topic, page, d, what in (("Cell types", "sc_composition", share, "of all cells"), ("Cell cycle", "sc_scores", cycle, "of its cells cycle")):
        if d is None or d.empty:
            continue
        for t, r in d.iterrows():
            if not r["padj"] < 0.1:
                continue
            st, why = rate(n[sd.reference], n[sd.target], _min_cells(cells, t, use), bool(r["agree"]), r["padj"])
            verb = "more" if r["difference"] > 0 else "fewer"
            text = (f"{t}: {verb} cells in {sd.target} ({_pc(r[sd.target])} {what}, {_pc(r[sd.reference])} in {sd.reference})." if topic == "Cell types"
                    else f"{t}: {verb} cycling cells in {sd.target} ({_pc(r[sd.target])} against {_pc(r[sd.reference])}).")
            out.append(Finding(topic, t, text, st, why, page, 2 + r["padj"]))
    for name, s in scores.items():
        for t, r in s.table.iterrows():
            if not (r["padj"] < 0.05 and r["random"] < 0.05):
                continue
            a, b = int(r["n_ref"]), int(r["n_target"])
            st, why = rate(a, b, _min_cells(cells, t, use), bool(r["agree"]), r["padj"])
            if s.sset.found < SMALL_SET:
                st, why = "weak", f"only {s.sset.found} genes in the score"
            out.append(Finding("Score", t, f"{name} is {'higher' if r['difference'] > 0 else 'lower'} in {sd.target}.", st, why, "sc_scores", 3 + r["padj"]))
    return sorted(out, key=lambda f: (f.strength != "strong", f.order))
