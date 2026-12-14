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
    cols = ["gene_name", column, "padj"]
    m = a[cols].join(b[[column, "padj"]], how="inner", lsuffix="_a", rsuffix="_b")
    m = m.dropna(subset=[f"{column}_a", f"{column}_b"])
    sa = (m["padj_a"] < alpha) & (m[f"{column}_a"].abs() >= lfc)
    sb = (m["padj_b"] < alpha) & (m[f"{column}_b"].abs() >= lfc)
    cat = np.select([sa & sb, sa, sb], ["Both", "First only", "Second only"], "Neither")
    m["category"] = cat
    m = m.rename(columns={f"{column}_a": "lfc_a", f"{column}_b": "lfc_b"})
    return m


def fc_correlation(m: pd.DataFrame) -> tuple[float, float]:
    """Pearson r on all genes and on genes significant in at least one comparison."""
    r_all = float(np.corrcoef(m["lfc_a"], m["lfc_b"])[0, 1]) if len(m) > 2 else float("nan")
    s = m[m["category"] != "Neither"]
    r_sig = float(np.corrcoef(s["lfc_a"], s["lfc_b"])[0, 1]) if len(s) > 2 else float("nan")
    return r_all, r_sig
