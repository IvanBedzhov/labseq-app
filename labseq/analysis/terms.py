"""Helpers for enrichment visualisation: term-term similarity, redundancy clusters, network layout."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


def term_genes(table: pd.DataFrame) -> dict[str, set[str]]:
    """Genes per term from an ORA ('genes', ';'-separated) or GSEA ('leading_edge') table."""
    col = "genes" if "genes" in table.columns else "leading_edge"
    out = {}
    for t, g in zip(table["term"], table[col], strict=False):
        out[str(t)] = {x for x in re.split(r"[;,/\s]+", str(g)) if x and x != "nan"}
    return out


def similarity(genes: dict[str, set[str]], kind: str = "jaccard") -> pd.DataFrame:
    """Pairwise term similarity: Jaccard or overlap coefficient (|A∩B| / min(|A|,|B|))."""
    terms = list(genes)
    n = len(terms)
    m = np.eye(n)
    for i in range(n):
        a = genes[terms[i]]
        for j in range(i + 1, n):
            b = genes[terms[j]]
            inter = len(a & b)
            if kind == "overlap":
                den = min(len(a), len(b))
            else:
                den = len(a | b)
            m[i, j] = m[j, i] = inter / den if den else 0.0
    return pd.DataFrame(m, index=terms, columns=terms)


@dataclass
class TermClusters:
    table: pd.DataFrame  # input rows + 'cluster' and 'representative' columns
    similarity: pd.DataFrame


def cluster_terms(table: pd.DataFrame, threshold: float = 0.4, kind: str = "jaccard",
                  pcol: str = "padj") -> TermClusters:
    """Group redundant terms: terms linked by similarity >= threshold share a cluster
    (connected components). The representative is the most significant term of each cluster."""
    t = table.reset_index(drop=True).copy()
    genes = term_genes(t)
    sim = similarity(genes, kind)
    terms = list(sim.index)
    parent = list(range(len(terms)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    a = sim.values
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            if a[i, j] >= threshold:
                parent[find(i)] = find(j)
    roots = [find(i) for i in range(len(terms))]
    t["_root"] = roots
    t = t.sort_values(pcol)
    remap = {r: k + 1 for k, r in enumerate(dict.fromkeys(t["_root"]))}
    t["cluster"] = t["_root"].map(remap)
    rep = t.groupby("cluster")["term"].first()
    t["representative"] = t["cluster"].map(rep)
    t = t.drop(columns="_root").sort_values([pcol]).reset_index(drop=True)
    return TermClusters(t, sim)


def simplify(table: pd.DataFrame, threshold: float = 0.4, kind: str = "jaccard", pcol: str = "padj") -> pd.DataFrame:
    """Keep only the representative (most significant) term of each redundancy cluster."""
    c = cluster_terms(table, threshold, kind, pcol).table
    out = c[c["term"] == c["representative"]].copy()
    sizes = c.groupby("cluster").size()
    out["n_similar_terms"] = out["cluster"].map(sizes) - 1
    return out.reset_index(drop=True)


def spring_layout(sim: pd.DataFrame, threshold: float = 0.2, iterations: int = 300, seed: int = 0) -> np.ndarray:
    """Fruchterman-Reingold layout of terms; edges where similarity >= threshold, weighted by it."""
    n = len(sim)
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1, 1, (n, 2))
    if n <= 1:
        return np.zeros((n, 2))
    w = sim.values.copy()
    np.fill_diagonal(w, 0)
    w[w < threshold] = 0
    k = 1.8 / np.sqrt(n)  # ideal edge length: larger spreads clusters of similar terms
    t = 0.1
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=-1)
        np.fill_diagonal(dist, 1)
        dist = np.clip(dist, 0.01, None)
        rep = (k * k / dist ** 2)[:, :, None] * delta
        att = (w * dist / k)[:, :, None] * delta
        disp = (rep - att).sum(axis=1)
        # weak pull to the centre keeps unconnected terms on screen
        disp -= 0.05 * pos
        length = np.clip(np.linalg.norm(disp, axis=1), 1e-9, None)
        pos += disp / length[:, None] * np.minimum(length, t)[:, None]
        t *= 0.985
    pos -= pos.mean(axis=0)
    scale = np.abs(pos).max() or 1
    return pos / scale


def edges(sim: pd.DataFrame, threshold: float) -> list[tuple[int, int, float]]:
    a = sim.values
    return [(i, j, float(a[i, j])) for i in range(len(a)) for j in range(i + 1, len(a)) if a[i, j] >= threshold]


def gene_term_matrix(table: pd.DataFrame, lfc: pd.Series | None = None, top: int = 10,
                     max_genes: int = 60) -> pd.DataFrame:
    """Terms x genes matrix for a 'heatplot': log2FC where a gene belongs to a term, NaN otherwise.

    ``lfc`` maps upper-case symbols (or IDs) to log2 fold change; without it cells are 1.
    Genes are ordered by how many of the shown terms they belong to.
    """
    t = table.head(top)
    genes = term_genes(t)
    count: dict[str, int] = {}
    for gs in genes.values():
        for g in gs:
            count[g] = count.get(g, 0) + 1
    cols = sorted(count, key=lambda g: (-count[g], g))[:max_genes]
    m = pd.DataFrame(np.nan, index=list(genes), columns=cols)
    lf = None
    if lfc is not None:
        lf = pd.Series(lfc.values, index=lfc.index.astype(str).str.upper())
        lf = lf[~lf.index.duplicated()]
    for term, gs in genes.items():
        for g in gs:
            if g in m.columns:
                m.loc[term, g] = float(lf.get(g.upper(), np.nan)) if lf is not None else 1.0
                if lf is not None and np.isnan(m.loc[term, g]):
                    m.loc[term, g] = 0.0
    return m
