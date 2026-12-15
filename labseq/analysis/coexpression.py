"""Co-expression modules, WGCNA-style (Langfelder & Horvath 2008), in NumPy / SciPy.

1. The most variable genes (log scale) are correlated with each other.
2. A soft-threshold power is picked so the network is close to scale-free.
3. Topological overlap (TOM) measures shared neighbours; genes are clustered on 1 - TOM.
4. The tree is cut into modules (minimum size), similar modules are merged by eigengene correlation.
5. Each module's eigengene (first principal component) is correlated with the sample sheet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MODULE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#bcbd22",
                 "#17becf", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173", "#3182bd", "#e6550d",
                 "#31a354", "#756bb1", "#636363", "#9c9ede"]


def _adjacency(cor: np.ndarray, power: float, signed: bool) -> np.ndarray:
    a = ((1 + cor) / 2) ** power if signed else np.abs(cor) ** power
    np.fill_diagonal(a, 0)
    return a


def scale_free_fit(cor: np.ndarray, powers: list[int], signed: bool = True, bins: int = 10) -> pd.DataFrame:
    """R² of log10 p(k) vs log10 k (scale-free topology fit) and mean connectivity for each power."""
    rows = []
    for p in powers:
        k = _adjacency(cor, p, signed).sum(axis=1)
        hist, edges = np.histogram(k, bins=bins)
        mids = (edges[:-1] + edges[1:]) / 2
        ok = (hist > 0) & (mids > 0)
        if ok.sum() < 3:
            rows.append({"power": p, "r2": np.nan, "slope": np.nan, "mean_k": float(k.mean())})
            continue
        x, y = np.log10(mids[ok]), np.log10(hist[ok] / hist.sum())
        slope, intercept = np.polyfit(x, y, 1)
        pred = slope * x + intercept
        r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
        rows.append({"power": p, "r2": float(-np.sign(slope) * r2), "slope": float(slope), "mean_k": float(k.mean())})
    return pd.DataFrame(rows)


def pick_power(fit: pd.DataFrame, target: float = 0.8) -> int:
    ok = fit[fit["r2"] >= target]
    if len(ok):
        return int(ok["power"].iloc[0])
    return int(fit.loc[fit["r2"].idxmax(), "power"]) if fit["r2"].notna().any() else 6


def eigengenes(values: pd.DataFrame, modules: pd.Series) -> pd.DataFrame:
    """First PC of each module's standardised expression (modules x samples), signed to follow the mean."""
    out = {}
    for m in sorted(modules.unique()):
        if m == 0:
            continue
        genes = modules.index[modules == m]
        x = values.loc[genes]
        z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1).replace(0, 1), axis=0).T.values  # samples x genes
        u, s, _vt = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)
        pc = u[:, 0] * s[0]
        if np.corrcoef(pc, z.mean(axis=1))[0, 1] < 0:
            pc = -pc
        out[m] = pc / (np.std(pc) or 1)
    return pd.DataFrame(out, index=values.columns).T


@dataclass
class ModuleResult:
    genes: pd.DataFrame  # gene_id, gene_name, module, kME
    eigengenes: pd.DataFrame  # modules x samples
    power: int
    fit: pd.DataFrame
    signed: bool
    linkage: np.ndarray | None = None
    order: list[int] = field(default_factory=list)
    log: list[str] = field(default_factory=list)

    @property
    def sizes(self) -> pd.Series:
        return self.genes[self.genes["module"] > 0]["module"].value_counts().sort_index()


def find_modules(values: pd.DataFrame, gene_names: pd.Series, n_genes: int = 2000, power: int | None = None,
                 signed: bool = True, min_size: int = 30, cut_height: float = 0.99, merge: float = 0.25,
                 progress=None) -> ModuleResult:
    """Co-expression modules from log-scale expression (genes x samples)."""
    from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
    from scipy.spatial.distance import squareform

    def step(f, t):
        if progress is not None:
            progress(f, t)

    if values.shape[1] < 6:
        raise ValueError("Co-expression modules need at least 6 samples (15 or more is better).")
    var = values.var(axis=1).sort_values(ascending=False)
    v = values.loc[var.index[: min(n_genes, len(var))]]
    step(0.1, "correlating genes")
    cor = np.corrcoef(v.values)
    cor = np.nan_to_num(cor)
    step(0.25, "choosing the soft-threshold power")
    fit = scale_free_fit(cor, list(range(1, 21)), signed)
    pw = int(power) if power else pick_power(fit)
    step(0.4, "topological overlap")
    a = _adjacency(cor, pw, signed)
    k = a.sum(axis=1)
    num = a @ a + a
    den = np.minimum.outer(k, k) + 1 - a
    tom = num / den
    np.fill_diagonal(tom, 1)
    diss = np.clip(1 - tom, 0, 1)
    step(0.7, "clustering")
    z = linkage(squareform(diss, checks=False), method="average")
    raw = fcluster(z, t=cut_height, criterion="distance")
    lab = pd.Series(raw, index=v.index)
    counts = lab.value_counts()
    big = [c for c in counts.index if counts[c] >= min_size]
    remap = {c: i + 1 for i, c in enumerate(sorted(big, key=lambda c: -counts[c]))}
    mods = lab.map(lambda c: remap.get(c, 0))
    if (mods > 0).sum() == 0:
        # tree too flat for the cut: cut into clusters of the minimum size instead
        kk = max(2, len(v) // max(min_size * 3, 1))
        raw = fcluster(z, t=kk, criterion="maxclust")
        lab = pd.Series(raw, index=v.index)
        counts = lab.value_counts()
        big = [c for c in counts.index if counts[c] >= min_size]
        remap = {c: i + 1 for i, c in enumerate(sorted(big, key=lambda c: -counts[c]))}
        mods = lab.map(lambda c: remap.get(c, 0))
    step(0.85, "merging similar modules")
    if merge and (mods > 0).sum():
        for _ in range(20):
            me = eigengenes(v, mods)
            if len(me) < 2:
                break
            c = np.corrcoef(me.values)
            np.fill_diagonal(c, -1)
            i, j = np.unravel_index(np.argmax(c), c.shape)
            if 1 - c[i, j] >= merge:
                break
            a_, b_ = me.index[i], me.index[j]
            mods[mods == b_] = a_
        uniq = sorted(m for m in mods.unique() if m > 0)
        sizes = {m: int((mods == m).sum()) for m in uniq}
        order = sorted(uniq, key=lambda m: -sizes[m])
        mods = mods.map({**{m: i + 1 for i, m in enumerate(order)}, 0: 0})
    me = eigengenes(v, mods)
    step(0.95, "module membership")
    kme = np.full(len(v), np.nan)
    for i, g in enumerate(v.index):
        m = mods[g]
        if m > 0:
            kme[i] = np.corrcoef(v.loc[g].values, me.loc[m].values)[0, 1]
    genes = pd.DataFrame({"gene_id": v.index, "gene_name": [str(gene_names.get(g, g)) for g in v.index],
                          "module": mods.values.astype(int), "kME": kme})
    log = [f"{len(v)} most variable genes; {'signed' if signed else 'unsigned'} network, soft-threshold power {pw} "
           f"(scale-free fit R² {fit.set_index('power').loc[pw, 'r2']:.2f}); modules of at least {min_size} genes, "
           f"merged when eigengenes correlate above {1 - merge:.2f}; {int((mods == 0).sum())} genes in no module "
           "(module 0, grey)."]
    step(1.0, "done")
    return ModuleResult(genes, me, pw, fit, signed, z, list(leaves_list(z)), log)


def trait_table(samples: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Sample-sheet columns as numbers: numeric columns as is, each group of a categorical column as 0/1."""
    out = {}
    for c in columns:
        v = samples[c]
        num = pd.to_numeric(v, errors="coerce")
        if num.notna().mean() > 0.9 and num.nunique() > 2:
            out[c] = num
            continue
        levels = [x for x in sorted(v.astype(str).unique()) if x not in ("", "nan")]
        for lvl in levels if len(levels) > 2 else levels[1:]:
            out[f"{c}: {lvl}"] = (v.astype(str) == lvl).astype(float)
    return pd.DataFrame(out, index=samples.index)


def module_trait(me: pd.DataFrame, traits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pearson r and p between module eigengenes and traits (modules x traits)."""
    from scipy.stats import pearsonr

    t = traits.reindex(me.columns)
    r = pd.DataFrame(index=me.index, columns=t.columns, dtype=float)
    p = r.copy()
    for m in me.index:
        for c in t.columns:
            ok = t[c].notna()
            if ok.sum() > 2 and t.loc[ok, c].std() > 0:
                rr, pp = pearsonr(me.loc[m, ok.values].values, t.loc[ok, c].values)
                r.loc[m, c], p.loc[m, c] = rr, pp
    return r, p
