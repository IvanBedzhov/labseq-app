"""Compare gene sets across comparisons: UpSet intersections, Venn counts, fold change vs fold change."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def intersections(sets: dict[str, set[str]], min_size: int = 1, max_bars: int = 40) -> pd.DataFrame:
    """Exclusive intersections (as in UpSet plots): genes in exactly these sets and no other.

    Returns one row per non-empty combination with a boolean column per set, ``size`` and
    ``genes``, sorted by size (largest first).
    """
    names = list(sets)
    membership: dict[str, tuple[bool, ...]] = {}
    for g in set().union(*sets.values()) if sets else set():
        membership[g] = tuple(g in sets[n] for n in names)
    groups: dict[tuple[bool, ...], list[str]] = {}
    for g, key in membership.items():
        groups.setdefault(key, []).append(g)
    rows = []
    for key, genes in groups.items():
        if len(genes) < min_size:
            continue
        row = dict(zip(names, key, strict=True))
        row["degree"] = int(sum(key))
        row["size"] = len(genes)
        row["genes"] = sorted(genes)
        rows.append(row)
    cols = [*names, "degree", "size", "genes"]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    df = df.sort_values(["size", "degree"], ascending=[False, True]).head(max_bars).reset_index(drop=True)
    df["label"] = [" & ".join(n for n in names if r[n]) for _, r in df.iterrows()]
    return df


def venn_counts(sets: dict[str, set[str]]) -> dict[tuple[str, ...], int]:
    """Exclusive region sizes for 2 or 3 sets, keyed by the tuple of sets the region belongs to."""
    names = list(sets)
    if not 2 <= len(names) <= 3:
        raise ValueError("Venn diagrams need 2 or 3 gene sets; use the UpSet plot for more.")
    out = {}
    for r in range(1, len(names) + 1):
        for combo in combinations(names, r):
            inside = set.intersection(*(sets[n] for n in combo))
            others = set().union(*(sets[n] for n in names if n not in combo)) if len(combo) < len(names) else set()
            out[combo] = len(inside - others)
    return out


def jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def fc_table(a: pd.DataFrame, b: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0,
             column: str = "log2FoldChange") -> pd.DataFrame:
    """Merge two DE tables on gene ID with a category: significant in A only, B only, both, neither."""
    m = a[["gene_name"]].join(a[[column, "padj"]].add_suffix("_a")).join(b[[column, "padj"]].add_suffix("_b"),
                                                                         how="inner")
    m = m.dropna(subset=[f"{column}_a", f"{column}_b"])
    sa = (m["padj_a"] < alpha) & (m[f"{column}_a"].abs() >= lfc)
    sb = (m["padj_b"] < alpha) & (m[f"{column}_b"].abs() >= lfc)
    cat = np.select([sa & sb, sa, sb], ["Both", "First only", "Second only"], "Neither")
    m["category"] = cat
    m = m.rename(columns={f"{column}_a": "lfc_a", f"{column}_b": "lfc_b"})
    return m


def shared_samples(a, b) -> dict[str, list[str]]:
    """Samples used on both sides of the test in two comparisons: ``same`` (same role, e.g. one control group for
    two treatments) and ``opposite`` (test group of one, reference of the other). Two fold changes that share a
    group are correlated without any biology: about +0.5 (same role) or -0.5 (opposite)."""
    def groups(r):
        s = r.settings
        if s.test != "wald" or s.factor not in r.samples:
            return set(), set()
        g = r.samples[s.factor].astype(str)
        return set(g.index[g == str(s.reference)]), set(g.index[g == str(s.target)])

    (ra, ta), (rb, tb) = groups(a), groups(b)
    return {"same": sorted((ra & rb) | (ta & tb)), "opposite": sorted((ra & tb) | (ta & rb)),
            "all": sorted((ra | ta) & (rb | tb)) if (ra | ta) == (rb | tb) and ra else []}


def fc_correlation(m: pd.DataFrame) -> tuple[float, float]:
    """Pearson r on all genes and on genes significant in at least one comparison."""
    r_all = float(np.corrcoef(m["lfc_a"], m["lfc_b"])[0, 1]) if len(m) > 2 else float("nan")
    s = m[m["category"] != "Neither"]
    r_sig = float(np.corrcoef(s["lfc_a"], s["lfc_b"])[0, 1]) if len(s) > 2 else float("nan")
    return r_all, r_sig


# --------------------------------------------------------------------------- quadrants and concordance

QUADRANTS = {"up_up": ("Up in both", 1, 1), "up_down": ("Up in first, down in second", 1, -1),
             "down_up": ("Down in first, up in second", -1, 1), "down_down": ("Down in both", -1, -1)}


def quadrant_genes(m: pd.DataFrame, require: str = "either") -> dict[str, list[str]]:
    """Genes per quadrant of the fold-change scatter.

    ``require``: "both" = significant in both comparisons, "either" = in at least one, "all" = every gene.
    """
    if require == "both":
        d = m[m["category"] == "Both"]
    elif require == "either":
        d = m[m["category"] != "Neither"]
    else:
        d = m
    out = {}
    for q, (_label, sa, sb) in QUADRANTS.items():
        sel = (np.sign(d["lfc_a"]) == sa) & (np.sign(d["lfc_b"]) == sb)
        out[q] = list(d.index[sel])
    return out


def concordance(m: pd.DataFrame) -> dict[str, float]:
    """Agreement between two comparisons: correlations and % of genes changing in the same direction."""
    out: dict[str, float] = {}
    out["pearson_all"], out["pearson_sig"] = fc_correlation(m)
    from scipy.stats import spearmanr

    out["spearman_all"] = float(spearmanr(m["lfc_a"], m["lfc_b"]).statistic) if len(m) > 2 else float("nan")
    for label, d in (("either", m[m["category"] != "Neither"]), ("both", m[m["category"] == "Both"])):
        same = (np.sign(d["lfc_a"]) == np.sign(d["lfc_b"])).mean() * 100 if len(d) else float("nan")
        out[f"same_direction_{label}"] = float(same)
        out[f"n_{label}"] = float(len(d))
    return out


def rrho(score_a: pd.Series, score_b: pd.Series, steps: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Rank-rank hypergeometric overlap (RRHO2 layout).

    Genes are ranked from most up to most down in each comparison. Cell (i, j) holds the -log10
    hypergeometric p of the overlap between the genes in the matching extreme parts of both lists:
    bottom-left = up in both, top-right = down in both, the other corners = opposite directions.
    Returns (matrix, positions along the ranking).
    """
    from scipy.stats import hypergeom

    common = score_a.index.intersection(score_b.index)
    a = score_a[common].sort_values(ascending=False)
    b = score_b[common].sort_values(ascending=False)
    n = len(common)
    pos_a = {g: i for i, g in enumerate(a.index)}
    rb = np.array([pos_a[g] for g in b.index])  # rank in A of the genes in B's order
    half = steps // 2
    edges = np.linspace(0, n, steps + 1).astype(int)[1:-1]
    mat = np.zeros((steps - 1, steps - 1))
    for ii, i in enumerate(edges):
        a_up = ii < half  # left half of the x axis: A's up end
        k_a = i if a_up else n - i
        for jj, j in enumerate(edges):
            b_up = jj < half
            k_b = j if b_up else n - j
            sel_b = rb[:j] if b_up else rb[j:]
            hits = int(np.sum(sel_b < i)) if a_up else int(np.sum(sel_b >= i))
            p = hypergeom.sf(hits - 1, n, k_a, k_b) if hits > 0 else 1.0
            mat[jj, ii] = -np.log10(max(p, 1e-300))
    return np.maximum(mat, 0), edges


def lfc_matrix(tables: dict[str, pd.DataFrame], genes: list[str], column: str = "log2FoldChange") -> pd.DataFrame:
    """log2 fold changes of ``genes`` (rows) in each comparison (columns)."""
    out = pd.DataFrame({n: t[column].reindex(genes) for n, t in tables.items()})
    return out.dropna(how="all")


def trend_clusters(mat: pd.DataFrame, k: int = 4, scale: bool = True, method: str = "ward") -> pd.Series:
    """Cluster genes by their pattern across columns (comparisons or time points). Returns gene -> cluster."""
    from labseq.analysis.heatmap import cluster

    m = mat.fillna(0)
    if scale:
        sd = m.std(axis=1).replace(0, 1)
        m = m.sub(m.mean(axis=1), axis=0).div(sd, axis=0)
    if len(m) < max(3, k):
        return pd.Series(1, index=m.index)
    c = cluster(m, method=method, metric="euclidean", k=k)
    return c.clusters
