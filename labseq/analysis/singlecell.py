"""Calculations of the single-cell pages. Cells of one animal are not independent, so every WT vs KO test here
compares replicates (one value per animal or embryo), never single cells.

- pseudobulk: raw counts summed per cell type and replicate, tested with DESeq2 (:func:`run_pseudobulk`);
- cell type shares: arcsine square root of the shares, moderated t-test (propeller, Phipson 2022);
- gene scores: mean of the set minus matched random genes (Tirosh 2016, as Scanpy's ``score_genes``), WT vs KO on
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


def type_means(sd: SCData, mask: np.ndarray | None = None, progress=None) -> TypeMeans:
    types = sd.levels("celltype") or ["All cells"]
    ct = sd.column("celltype")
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
    level: str  # good / care / poor
    text: str


def check_design(sd: SCData) -> list[Check]:
    """What the comparison can and cannot show, before anything is tested."""
    out: list[Check] = []
    s = sd.samples
    if sd.roles.get("sample") is None or s.empty:
        return [Check("poor", "The file has no column that says which animal or embryo a cell comes from. Plots work, but WT vs "
                              "KO cannot be tested: cells of one animal are not independent. Add the replicates under "
                              "'Samples & conditions'.")]
    g = s["group"].astype(str)
    if not sd.reference or not sd.target:
        return [Check("care", "Only one condition: there is nothing to compare. Plots, cell types and scores work.")]
    n = {k: int((g == k).sum()) for k in (sd.reference, sd.target)}
    each = " and ".join(f"{v} {k}" for k, v in n.items())
    low = min(n.values())
    if low < 2:
        out.append(Check("poor", f"{each} replicate(s). With one replicate in a group nothing can be tested."))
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
    if sd.project in ("embryo", "diapause"):
        if lit is None:
            out.append(Check("care", "The litter of each embryo is not in the file. Embryos of one litter resemble each other: if "
                                     f"all {sd.reference} come from one litter and all {sd.target} from another, that alone can look like an effect. "
                                     "Add a 'litter' column under 'Samples & conditions'."))
        elif (k := 1 if lit in same else two[lit].astype(str).nunique()) < max(2, low) and low >= 2:
            out.append(Check("care", f"The embryos come from {k} litter(s). Embryos of one litter are "
                                     "not fully independent."))
        if not any(_STAGE.search(c) for c in known):
            out.append(Check("care", "The stage is not in the file. Embryos that develop more slowly look different in many "
                                     f"genes: check that {sd.reference} and {sd.target} have the same stage."))
    if sd.project == "ageing" and not any(_AGE.search(c) for c in known) and sd.roles.get("condition") and not _AGE.search(
            sd.roles["condition"]):
        out.append(Check("care", "The age of the animals is not in the file. Add an 'age' column under 'Samples & conditions'."))
    if sd.project == "uterus":
        if not any(_PREG.search(c) for c in known):
            out.append(Check("care", "The estrous stage or pregnancy day is not in the file. The cycle changes immune cells and "
                                     "hormone genes a lot, so unequal stages can look like an effect."))
    cells = two["cells"].astype(float)
    if len(cells) and cells.max() > 5 * max(cells.min(), 1):
        out.append(Check("care", f"Very different numbers of cells per replicate ({int(cells.min()):,} to {int(cells.max()):,})."))
    return out


_LITTER = re.compile(r"litter|dam|mother", re.I)
_STAGE = re.compile(r"stage|^e\d|embryonic|day|dpc|time", re.I)
_AGE = re.compile(r"^age|_age|months?|weeks?", re.I)
_PREG = re.compile(r"estrous|oestrous|cycle_stage|pregnan|gestation|day|dpc", re.I)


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


# ------------------------------------------------------------------------- marker genes


def top_markers(mk: pd.DataFrame, celltype: str, n: int) -> list[str]:
    """The markers to show for a type: by AUC, first the genes that are rarely seen in the other types (a gene that is on in
    every cell and only somewhat higher here is a poor marker)."""
    d = mk[mk["celltype"] == celltype]
    own = d[d["pct_rest"] < 0.5 * d["pct"]]
    return list(dict.fromkeys([*own.index, *d.index]))[:n]


def markers(sd: SCData, means: TypeMeans, per_type: int = 1000, min_frac: float = 0.1, progress=None) -> pd.DataFrame:
    """Genes that tell each cell type from the rest, one row per cell type and gene.

    ``auc``: the chance that a cell of the type has more of the gene than another cell (0.5 = no difference). At most
    ``per_type`` random cells of each type are used, so a big type does not decide. No p-values: with thousands of
    cells and types defined by these same genes, they are always tiny and mean nothing.
    """
    types = [t for t in sd.levels("celltype") if (means.n.get(t) is not None)]
    c = codes(sd.column("celltype"), types)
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
    test = np.flatnonzero(F.max(axis=1) >= min_frac)
    auc = np.full(M.shape, np.nan)
    want = np.zeros(len(M), dtype=bool)
    want[test] = True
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
            progress(b / len(M), "comparing the cell types")
    rows = []
    for i, t in enumerate(types):
        others = [j for j in range(k) if j != i]
        d = pd.DataFrame({"celltype": t, "gene_name": sd.gene_names.to_numpy(), "auc": auc[:, i], "mean": M[:, i],
                          "mean_rest": M[:, others].mean(axis=1), "pct": 100 * F[:, i], "pct_rest": 100 * F[:, others].mean(axis=1),
                          "next_best": np.array([types[j] for j in others])[M[:, others].argmax(axis=1)],
                          "ahead": M[:, i] - M[:, others].max(axis=1)}, index=mean.index)
        d = d[want & (d["pct"] >= 100 * min_frac) & (d["mean"] > d["mean_rest"])]
        rows.append(d.sort_values("auc", ascending=False).head(200))
    out = pd.concat(rows)
    out.index.name = "gene_id"
    return out


# ------------------------------------------------------------------------- KO vs WT per cell type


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


def run_pseudobulk(sd: SCData, pb: Pseudobulk, settings, types: list[str], min_cells: int = MIN_CELLS, progress=None
                   ) -> tuple[dict[str, Any], dict[str, str]]:
    """One DESeq2 (or limma) test per cell type. Returns the results and why types were left out."""
    from labseq.analysis.deseq import run_de

    res, skipped = {}, {}
    names = sd.slots[sd.counts_key].genes
    s = settings
    g = sd.groups()
    for i, t in enumerate(types):
        if progress is not None:
            progress((i + 0.1) / max(len(types), 1), t)
        n = pb.cells[t]
        use = [x for x in g.index if n[x] >= min_cells and g[x] in (s.reference, s.target)]
        k = {v: sum(g[x] == v for x in use) for v in (s.reference, s.target)}
        if min(k.values()) < 2:
            skipped[t] = (f"needs 2 replicates per condition with at least {min_cells} cells; there are "
                          + " and ".join(f"{v} {a}" for a, v in k.items()))
            continue
        meta = sd.samples.loc[use]
        if s.factor != "group":
            meta = meta.drop(columns=s.factor, errors="ignore").rename(columns={"group": s.factor})
        try:
            r = run_de(pb.counts[t][use], meta, s, names)
        except Exception as e:  # noqa: BLE001 - one cell type must not stop the others
            if type(e).__name__ == "Stopped":
                raise
            skipped[t] = f"the test did not work here ({str(e).splitlines()[0][:160] if str(e) else type(e).__name__})"
            continue
        r.label = f"{s.name} · {t}"
        r.diagnostics = {**(r.diagnostics or {}), "celltype": t, "cells": {x: int(n[x]) for x in use}}
        res[t] = r
    if progress is not None:
        progress(1.0, "done")
    return res, skipped


def agree(res) -> pd.Series:
    """For each gene: do all replicates of one condition lie above all of the other?"""
    g = res.samples[res.settings.factor].astype(str)
    x = res.normalized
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


THEMES = {  # themes that come first for a project type
    "embryo": ["Signalling (response genes)", "Development", "Cell cycle & growth"],
    "uterus": ["Hormones", "Inflammation", "Signalling (response genes)"],
    "ageing": ["Ageing & senescence", "Inflammation", "Metabolism & stress"],
    "diapause": ["Cell cycle & growth", "Metabolism & stress", "Signalling (response genes)"], "other": []}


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
    """Score, WT vs KO per cell type: t-test on the replicate means, and how often random gene sets change as much.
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
        if min(len(a), len(b)) < 2:
            rows.append((t, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False, len(a), len(b)))
            continue
        va, vb = a["value"].to_numpy(), b["value"].to_numpy()
        diff = vb.mean() - va.mean()
        r = rnd[[(t, s) for s in b["sample"]]].mean(axis=1) - rnd[[(t, s) for s in a["sample"]]].mean(axis=1)
        chance = (1 + int((r.abs() >= abs(diff)).sum())) / (len(r) + 1)
        p = float(stats.ttest_ind(vb, va).pvalue)
        rows.append((t, va.mean(), vb.mean(), diff, p, chance, diff / max(float(r.std()), 1e-9), bool(vb.min() > va.max() or vb.max() < va.min()), len(a), len(b)))
    out = pd.DataFrame(rows, columns=["celltype", sd.reference, sd.target, "difference", "pvalue", "random", "times_random", "agree", "n_ref",
                                      "n_target"]).set_index("celltype")
    out.insert(4, "padj", bh(out["pvalue"]))
    return d, out


def all_scores(sd: SCData, means: TypeMeans, avg: pd.Series, min_cells: int = MIN_CELLS, progress=None) -> dict[str, ScoreResult]:
    """Every ready-made score, tested in every cell type; the adjusted p-values cover all of these tests together."""
    out = {}
    sets = [s for s in ready_sets() if s["id"] not in ("tirosh_s", "tirosh_g2m")]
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
    """Share of cycling cells (S + G2/M), WT vs KO per cell type, on replicates."""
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
    """WT vs KO in every cell type (one DESeq2 or limma result each)."""

    settings: Any  # DESettings
    results: dict[str, Any]
    skipped: dict[str, str]
    min_cells: int = MIN_CELLS
    label: str = ""
    log: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.label or self.settings.name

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
