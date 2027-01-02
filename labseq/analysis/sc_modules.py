"""Co-expression modules in single cells: WGCNA on small groups of similar cells (metacells), the idea of hdWGCNA (Morabito et al. 2023).

One cell holds too few reads to correlate genes, so most correlations between cells are close to zero. Here the cells of one type are first joined
into groups of about 25 similar cells, always within one sample and every cell in one group only (groups that share cells would correlate by
themselves). The network, the modules and the hub genes then come from the same code as the bulk page (:mod:`labseq.analysis.coexpression`).

Every gene is centred within each sample before the correlation, so a module means "these genes go together from cell to cell inside the samples".
That keeps differences between animals or batches out of the modules, and it makes a later test between groups fair: the modules were found without
knowing about the groups.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from labseq.analysis import coexpression as CX
from labseq.analysis import singlecell as A
from labseq.core.singlecell import SCALE, SCData

SIZE = 25  # cells per group, as in hdWGCNA
MOST_CELLS = 20_000  # of one type; more add time, not information
FEWEST = 15  # groups of cells needed for a network
HUBS = 25
DEPTH_R = 0.5  # a module that follows the reads per cell this closely is suspicious


@dataclass
class Metacells:
    values: pd.DataFrame  # genes x groups of cells, log scale
    names: pd.Series
    sample: pd.Series  # of each group of cells
    depth: pd.Series  # log mean reads per cell
    cells: int  # cells used
    size: int = SIZE
    left_out: dict[str, int] = field(default_factory=dict)  # samples with too few cells

    def centred(self, depth: bool = False) -> pd.DataFrame:
        """Values with the sample means taken away (and, if wanted, the part that follows the reads per cell)."""
        x = self.values.to_numpy(dtype=np.float64)
        out = np.empty_like(x)
        d = self.depth.to_numpy(dtype=float).copy()
        for s in pd.unique(self.sample):
            i = np.flatnonzero((self.sample == s).to_numpy())
            out[:, i] = x[:, i] - x[:, i].mean(axis=1, keepdims=True)
            d[i] -= d[i].mean()
        if depth and (d @ d) > 1e-9:
            out -= np.outer(out @ d / (d @ d), d)
        return pd.DataFrame(out + x.mean(axis=1, keepdims=True), index=self.values.index, columns=self.values.columns)


@dataclass
class ModuleRun:
    column: str
    cell_type: str
    res: CX.ModuleResult
    values: pd.DataFrame  # what the network was made from
    sample: pd.Series
    depth: pd.Series
    settings: dict
    cells: int
    left_out: dict[str, int]
    checks: pd.DataFrame | None = None
    other: dict[str, pd.DataFrame] = field(default_factory=dict)  # name of the other data -> preservation
    go: dict = field(default_factory=dict)

    def hubs(self, m: int, n: int = HUBS) -> list[str]:
        g = self.res.genes
        return list(g[g["module"] == m].sort_values("kME", ascending=False)["gene_id"].head(n))

    @property
    def modules(self) -> list[int]:
        return [int(m) for m in self.res.sizes.index]


def _matrix(sd: SCData, ix: np.ndarray, min_pct: float, progress=None):
    """Cells ``ix`` x genes seen in at least ``min_pct`` % of them (sparse): raw counts if there are any, else the normalised values without the log."""
    from scipy.sparse import coo_matrix, vstack

    key = sd.counts_key or sd.values
    at = np.full(sd.n_cells, -1)
    at[ix] = np.arange(len(ix))
    need = max(1, int(np.ceil(min_pct / 100 * len(ix))))
    parts, keep, total = [], [], np.zeros(len(ix))
    m = sd.slots[key].shape[1]
    for a, b in sd.blocks(key):
        x, cells, per = sd.block(key, a, b)
        g = np.repeat(np.arange(b - a), per)
        ok = (at[cells] >= 0) & (x != 0)
        x, c, g = x[ok], at[cells[ok]], g[ok]
        x = x.astype(np.float64) if sd.counts_key else np.expm1(sd.shown(x, ix[c]).astype(np.float64))
        total += np.bincount(c, weights=x, minlength=len(ix))
        seen = np.bincount(g, minlength=b - a) >= need
        new = np.cumsum(seen) - 1
        ok = seen[g]
        parts.append(coo_matrix((x[ok], (new[g[ok]], c[ok])), shape=(int(seen.sum()), len(ix))).tocsr())
        keep.append(a + np.flatnonzero(seen))
        if progress is not None:
            progress(b / m, "reading the genes of these cells")
    ids = sd.slots[key].genes.index[np.concatenate(keep)]
    return vstack(parts).tocsr(), ids, total


def _similar(x, total: np.ndarray, seed: int) -> np.ndarray:
    """20 principal components of the 1,500 most variable genes (cells x 20)."""
    from scipy.sparse.linalg import svds

    y = x.multiply(SCALE / np.maximum(total, 1)[None, :]).tocsr()
    y.data = np.log1p(y.data)
    mean = np.asarray(y.mean(axis=1)).ravel()
    var = np.asarray(y.multiply(y).mean(axis=1)).ravel() - mean ** 2
    top = np.argsort(_excess(mean, var))[::-1][:1500]
    d = y[top].toarray().astype(np.float32)
    d -= d.mean(axis=1, keepdims=True)
    d /= np.maximum(d.std(axis=1, keepdims=True), 1e-6)
    d = np.clip(d, -10, 10)
    k = min(20, min(d.shape) - 1)
    _u, s, vt = svds(d, k=k, random_state=seed)
    return (vt * s[:, None]).T


def _excess(mean: np.ndarray, var: np.ndarray, n: int = 20) -> np.ndarray:
    """How much more variable a gene is than genes with the same expression (log ratio to their median)."""
    b = np.minimum(np.argsort(np.argsort(mean)) * n // max(len(mean), 1), n - 1)
    lv = np.log(np.maximum(var, 1e-12))
    med = pd.Series(lv).groupby(b).median()
    return lv - med.reindex(b).to_numpy()


def _groups(z: np.ndarray, size: int) -> np.ndarray:
    """Every cell in one group of ``size`` near neighbours; the few cells left at the end stay out (-1). Starts with the cells furthest from the
    middle, so that they don't end up together as leftovers."""
    g = np.full(len(z), -1)
    free = np.ones(len(z), dtype=bool)
    far = np.argsort(((z - z.mean(axis=0)) ** 2).sum(axis=1))[::-1]
    k = 0
    for c in far:
        if not free[c]:
            continue
        ix = np.flatnonzero(free)
        if len(ix) < size:
            break
        d = ((z[ix] - z[c]) ** 2).sum(axis=1)
        pick = ix[np.argpartition(d, size - 1)[:size]] if len(ix) > size else ix
        g[pick] = k
        free[pick] = False
        k += 1
    return g


def metacells(sd: SCData, cells: np.ndarray, size: int = SIZE, min_pct: float = 5.0, seed: int = 0, progress=None) -> Metacells:
    """Groups of similar cells within each sample, and their mean expression (log of counts per 10,000)."""
    from scipy.sparse import csr_matrix

    ix = np.flatnonzero(cells)
    if len(ix) > MOST_CELLS:
        ix = np.sort(np.random.default_rng(seed).choice(ix, MOST_CELLS, replace=False))
    smp = sd.column("sample")
    smp = np.full(len(ix), "all cells", dtype=object) if smp is None else smp.to_numpy()[ix]
    n = pd.Series(smp).value_counts()
    small = {str(k): int(v) for k, v in n.items() if v < 2 * size}
    ix, smp = ix[~np.isin(smp, list(small))], smp[~np.isin(smp, list(small))]
    possible = sum(int(v) // size for k, v in n.items() if str(k) not in small)
    if possible < FEWEST:
        raise ValueError(f"These cells make only {possible} groups of {size} similar cells, and a network needs at least {FEWEST} "
                         f"(about {FEWEST * size:,} cells of this type in samples with {2 * size} or more). Choose a larger cell type or smaller groups.")
    x, ids, total = _matrix(sd, ix, min_pct, None if progress is None else lambda f, t: progress(0.6 * f, t))
    if progress is not None:
        progress(0.65, "finding similar cells")
    z = _similar(x, total, seed)
    lab, k = np.full(len(ix), -1), 0
    for s in pd.unique(smp):
        i = np.flatnonzero(smp == s)
        g = _groups(z[i], size)
        lab[i[g >= 0]] = g[g >= 0] + k
        k += g.max() + 1
    ok = lab >= 0
    to = csr_matrix((np.ones(ok.sum()), (np.flatnonzero(ok), lab[ok])), shape=(len(ix), k))
    sums, lib = (x @ to).toarray(), np.bincount(lab[ok], weights=total[ok], minlength=k)
    names = [f"g{i + 1}" for i in range(k)]
    first = pd.Series(smp[ok]).groupby(lab[ok]).first()
    v = pd.DataFrame(np.log1p(sums / lib[None, :] * SCALE), index=ids, columns=names)
    if sd.counts_key:
        depth = np.log(lib / size)
    else:  # without counts: the genes seen per cell tell the same
        depth = np.log(np.bincount(lab[ok], weights=np.diff(x.tocsc().indptr)[ok], minlength=k) / size)
    return Metacells(v, sd.gene_names.reindex(ids), pd.Series(first.to_numpy(), index=names), pd.Series(depth, index=names), int(ok.sum()), size, small)


def pick_genes(v: pd.DataFrame, n: int) -> pd.Index:
    """The ``n`` genes that vary most for their expression level."""
    x = v.to_numpy()
    return v.index[np.argsort(_excess(x.mean(axis=1), x.var(axis=1)))[::-1][:n]]


def run(sd: SCData, column: str, cell_type: str, mask: np.ndarray | None = None, size: int = SIZE, n_genes: int = 3000, min_pct: float = 5.0,
        power: int | None = None, min_size: int = 30, deep_split: int = 2, merge: float = 0.25, signed: bool = True, depth: bool = False,
        seed: int = 0, progress=None) -> ModuleRun:
    """Metacells of one cell type, then WGCNA on them."""
    cells = (sd.column(column) == cell_type).to_numpy() if cell_type else np.ones(sd.n_cells, dtype=bool)
    if mask is not None:
        cells = cells & mask
    mc = metacells(sd, cells, size, min_pct, seed, None if progress is None else lambda f, t: progress(0.4 * f, t))
    v = mc.centred(depth)
    v = v.loc[pick_genes(v, n_genes)]
    res = CX.find_modules(v, mc.names, 0, power, signed, min_size, 0.99, merge, None if progress is None else lambda f, t: progress(0.4 + 0.6 * f, t),
                          deep_split, 10_000)
    st = dict(size=size, n_genes=n_genes, min_pct=min_pct, power=res.power, automatic=not power, min_size=min_size, deep_split=deep_split, merge=merge,
              signed=signed, depth=depth, seed=seed)
    return ModuleRun(column, cell_type, res, v, mc.sample, mc.depth, st, mc.cells, mc.left_out)


# ------------------------------------------------------------------------- scores


def score_set(r: ModuleRun, m: int, n: int = HUBS) -> A.ScoreSet:
    ids = r.hubs(m, n)
    return A.ScoreSet(r.res.label(m), ids, asked=len(ids), source=f"co-expression module in {r.cell_type or 'the chosen cells'}", about=f"The {len(ids)} hub genes of the module.")


def score_all(r: ModuleRun, sd: SCData, means: A.TypeMeans, avg: pd.Series, min_cells: int = A.MIN_CELLS) -> pd.DataFrame:
    """Mean score of every module in every (cell type, sample)."""
    t = pd.DataFrame({r.res.label(m): A.score_means(means, score_set(r, m), avg) for m in r.modules}).T
    return t.loc[:, (means.n >= min_cells).reindex(t.columns).fillna(False).to_numpy(dtype=bool)]


def compare(r: ModuleRun, sd: SCData, means: A.TypeMeans, avg: pd.Series, min_cells: int = A.MIN_CELLS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every module between the two conditions, in the cell type it was found in: one value per sample; p-values adjusted over the modules."""
    reps, rows = [], {}
    for m in r.modules:
        d, t = A.score_test(sd, means, score_set(r, m), avg, min_cells)
        k = r.res.label(m)
        reps.append(d[d["celltype"] == r.cell_type].assign(group=k))
        if r.cell_type in t.index:
            rows[k] = t.loc[r.cell_type]
    t = pd.DataFrame(rows).T
    d = pd.concat(reps, ignore_index=True) if reps else pd.DataFrame(columns=["group", "condition", "sample", "value", "cells"])
    if len(t):
        t = t.infer_objects()
        for c in t.columns:
            t[c] = t[c].astype(bool) if c == "agree" else pd.to_numeric(t[c])
        t["padj"] = A.bh(t["pvalue"])
    return d[d["cells"] >= min_cells], t.rename_axis("module")


# ------------------------------------------------------------------------- can the modules be trusted?


def _halves(r: ModuleRun, groups: pd.Series | None, seed: int = 0) -> tuple[list[np.ndarray], bool]:
    """The groups of cells in two halves: different samples in each half when there are at least four, else at random."""
    smp = r.sample.astype(str)
    names = list(pd.unique(smp))
    rng = np.random.default_rng(seed)
    if len(names) >= 4:
        g = {s: "" if groups is None else str(groups.get(s, "")) for s in names}
        names.sort(key=lambda s: (g[s], -int((smp == s).sum())))
        half = {s: ((i + 1) // 2) % 2 for i, s in enumerate(names)}  # A B B A: both halves get large and small samples of every group
        h = smp.map(half).to_numpy()
        if min((h == 0).sum(), (h == 1).sum()) >= FEWEST:
            return [h == 0, h == 1], True
    h = np.zeros(len(smp), dtype=int)
    h[rng.permutation(len(smp))[: len(smp) // 2]] = 1
    return [h == 0, h == 1], False


def stability(r: ModuleRun, groups: pd.Series | None = None, progress=None) -> pd.DataFrame:
    """Each module looked for again in two halves of the data. ``overlap``: genes in both the module and its best match, as a share of the genes in either
    (mean of the two halves); ``chance``: the same for random groups of genes (95 % of them stay below)."""
    halves, by_sample = _halves(r, groups)
    s, g = r.settings, r.res.genes.set_index("gene_id")["module"]
    if min(h.sum() for h in halves) < FEWEST:
        raise ValueError(f"Only {len(r.sample)} groups of cells: too few to split them in two halves of {FEWEST}.")
    rng, got, chance = np.random.default_rng(0), {m: [] for m in r.modules}, {m: [] for m in r.modules}
    for i, h in enumerate(halves):
        v = r.values.loc[g.index, h]
        v = v[v.std(axis=1) > 0]
        res = CX.find_modules(v, r.res.genes.set_index("gene_id")["gene_name"], 0, r.res.power, s["signed"], s["min_size"], 0.99, s["merge"],
                              None if progress is None else lambda f, t, i=i: progress((i + f) / 2, f"half {i + 1}: {t}"), s["deep_split"], 10_000)
        b = res.genes.set_index("gene_id")["module"].reindex(g.index).fillna(0).astype(int).to_numpy()
        nb = np.bincount(b)
        for m in r.modules:
            a = (g == m).to_numpy()
            got[m].append(_jaccard(a, b, nb))
            rand = []
            for _ in range(100):
                x = np.zeros(len(a), dtype=bool)
                x[rng.choice(len(a), int(a.sum()), replace=False)] = True
                rand.append(_jaccard(x, b, nb))
            chance[m].append(np.quantile(rand, 0.95))
    smp = r.sample.astype(str).to_numpy()
    d = r.depth.to_numpy(dtype=float).copy()
    for x in np.unique(smp):
        d[smp == x] -= d[smp == x].mean()
    rows = []
    for m in r.modules:
        o, c = float(np.mean(got[m])), float(np.mean(chance[m]))
        x = r.values.loc[r.hubs(m)]
        z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0).mean().to_numpy()
        depth = float(np.corrcoef(z, d)[0, 1]) if d.std() > 1e-9 else np.nan
        rows.append((r.res.label(m), int(r.res.sizes[m]), 100 * o, 100 * c, min(got[m]) > max(chance[m]) and o >= 0.2, depth))
    t = pd.DataFrame(rows, columns=["module", "genes", "overlap", "chance", "found again", "depth"]).set_index("module")
    t.attrs["by_sample"] = by_sample
    return t


def _jaccard(a: np.ndarray, b: np.ndarray, nb: np.ndarray) -> float:
    """Best overlap of the genes ``a`` with one of the modules ``b`` (0 = no module)."""
    both = np.bincount(b[a], minlength=len(nb)).astype(float)
    j = both / (a.sum() + nb - both)
    return float(j[1:].max()) if len(j) > 1 else 0.0


def _cor(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return np.clip(x @ x.T, -1, 1)


def _stats(c1: np.ndarray, c2: np.ndarray, i: np.ndarray, j: np.ndarray, power: int, signed: bool) -> tuple[float, ...]:
    """Density and connectivity of the module ``i`` among the genes ``j`` of the other data (Langfelder 2011). ``j`` = ``i``: the real match; other genes:
    what comes out by chance."""
    a, b = c1[np.ix_(i, i)], c2[np.ix_(j, j)]
    up = np.triu_indices(len(i), 1)
    adj = (lambda c: ((1 + c) / 2) ** power) if signed else (lambda c: np.abs(c) ** power)

    def r(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0
    return float((b if signed else np.abs(b))[up].mean()), float(adj(b)[up].mean()), r(adj(a).sum(axis=1), adj(b).sum(axis=1)), r(a[up], b[up])


def preserved(r: ModuleRun, other: pd.DataFrame, names: pd.Series, perms: int = 200, seed: int = 0, progress=None) -> pd.DataFrame:
    """Are the modules also there in other data (genes x samples or groups of cells, log scale; matched by gene name)? Z > 2: some evidence, Z > 10: strong
    evidence, against random groups of as many genes of the network (module preservation, Langfelder et al. 2011)."""
    mine = r.res.genes.assign(key=r.res.genes["gene_name"].astype(str).str.upper())
    have = pd.Series(other.index, index=names.reindex(other.index).astype(str).str.upper())
    have = have[~have.index.duplicated()]
    mine = mine[mine["key"].isin(have.index) & ~mine["key"].duplicated()]
    x2 = other.loc[have[mine["key"]].to_numpy()].to_numpy(dtype=float)
    ok = x2.std(axis=1) > 1e-9
    mine, x2 = mine[ok], x2[ok]
    if len(mine) < 200 or other.shape[1] < 6:
        raise ValueError(f"Only {len(mine)} genes of the network and {other.shape[1]} samples or groups of cells are in the other data: too few to check.")
    c1, c2 = _cor(r.values.loc[mine["gene_id"]].to_numpy(dtype=float)), _cor(x2)
    mods, rng, rows = mine["module"].to_numpy(), np.random.default_rng(seed), []
    for n, m in enumerate(r.modules):
        i = np.flatnonzero(mods == m)
        if len(i) >= 10:
            real = np.array(_stats(c1, c2, i, i, r.res.power, r.settings["signed"]))
            rand = np.array([_stats(c1, c2, i, rng.choice(len(mods), len(i), replace=False), r.res.power, r.settings["signed"]) for _ in range(perms)])
            z = (real - rand.mean(axis=0)) / np.maximum(rand.std(axis=0, ddof=1), 1e-9)
            dens, conn = float(np.median(z[:2])), float(np.median(z[2:]))
            rows.append((r.res.label(m), len(i), int(r.res.sizes[m]), dens, conn, (dens + conn) / 2, real[0], float(rand[:, 0].mean())))
        else:
            rows.append((r.res.label(m), len(i), int(r.res.sizes[m]), *[np.nan] * 5))
        if progress is not None:
            progress((n + 1) / len(r.modules), r.res.label(m))
    return pd.DataFrame(rows, columns=["module", "genes found", "genes", "z_density", "z_connectivity", "z", "correlation", "random"]).set_index("module")


def verdict(z: float) -> str:
    return "not measured" if not np.isfinite(z) else "strong evidence" if z >= 10 else "some evidence" if z >= 2 else "no evidence"
