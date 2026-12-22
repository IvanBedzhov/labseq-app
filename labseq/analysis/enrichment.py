"""Gene-set enrichment: over-representation (ORA) and GSEA prerank, via gseapy.

Gene sets come either from a GMT file the user provides (works offline) or from an
Enrichr library downloaded once and cached under ``~/.labseq/cache/genesets``.
Gene symbols are matched case-insensitively, so mouse symbols (``Uchl1``) match the
upper-case symbols used by most Enrichr libraries (``UCHL1``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from labseq.paths import cache_dir

# Shown when the Enrichr library list cannot be fetched (offline).
COMMON_LIBRARIES = [
    "GO_Biological_Process_2025",
    "GO_Molecular_Function_2025",
    "GO_Cellular_Component_2025",
    "MSigDB_Hallmark_2020",
    "KEGG_2021_Human",
    "KEGG_2019_Mouse",
    "Reactome_Pathways_2024",
    "WikiPathways_2024_Human",
    "WikiPathways_2024_Mouse",
]
ORGANISMS = ["Human", "Mouse", "Fly", "Yeast", "Worm", "Fish"]


def _cache_file(library: str, organism: str):
    safe = re.sub(r"\W+", "_", f"{organism}_{library}")
    return cache_dir("genesets") / f"{safe}.json"


def is_cached(library: str, organism: str = "Human") -> bool:
    return _cache_file(library, organism).exists()


def cached_libraries() -> list[str]:
    return sorted(p.stem for p in cache_dir("genesets").glob("*.json"))


ENRICHR_URLS = {
    "Human": "https://maayanlab.cloud/Enrichr/datasetStatistics",
    "Mouse": "https://maayanlab.cloud/Enrichr/datasetStatistics",
    "Fly": "https://maayanlab.cloud/FlyEnrichr/datasetStatistics",
    "Yeast": "https://maayanlab.cloud/YeastEnrichr/datasetStatistics",
    "Worm": "https://maayanlab.cloud/WormEnrichr/datasetStatistics",
    "Fish": "https://maayanlab.cloud/FishEnrichr/datasetStatistics",
}
_offline: set[str] = set()  # organisms whose list could not be fetched this session


def available_libraries(organism: str = "Human") -> list[str]:
    """Enrichr library names (fetched once, 5 s timeout); falls back to a short built-in list."""
    f = cache_dir("genesets") / f"_names_{organism}.json"
    if f.exists():
        return json.loads(f.read_text())
    if organism not in _offline:
        try:
            import requests

            r = requests.get(ENRICHR_URLS.get(organism, ENRICHR_URLS["Human"]), timeout=5)
            r.raise_for_status()
            names = sorted(d["libraryName"] for d in r.json()["statistics"])
            if names:
                f.write_text(json.dumps(names))
                return names
        except Exception:  # noqa: BLE001 - offline
            _offline.add(organism)
    return COMMON_LIBRARIES


def load_library(library: str, organism: str = "Human") -> dict[str, list[str]]:
    """Download (first time) and return an Enrichr gene-set library as {term: genes}."""
    f = _cache_file(library, organism)
    if f.exists():
        return json.loads(f.read_text())
    import gseapy

    try:
        sets = gseapy.get_library(name=library, organism=organism)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"Could not download '{library}' from Enrichr ({e}). Check the internet connection, "
            "or load a GMT file instead."
        ) from e
    f.write_text(json.dumps(sets))
    return sets


def _upper_sets(sets: dict[str, list[str]], universe: set[str] | None = None) -> dict[str, list[str]]:
    out = {}
    for term, genes in sets.items():
        g = sorted({str(x).upper() for x in genes})
        if universe is not None:
            g = [x for x in g if x in universe]
        out[term] = g
    return out


@dataclass
class ORAResult:
    name: str
    table: pd.DataFrame
    n_genes: int
    n_background: int
    library: str
    log: list[str] = field(default_factory=list)
    genes: list[str] = field(default_factory=list)  # the genes tested (in the background), for 'Show code'


def ora(genes: list[str], gene_sets: dict[str, list[str]], background: list[str],
        library: str = "", name: str = "", min_size: int = 5, max_size: int = 1000) -> ORAResult:
    """Hypergeometric over-representation test of ``genes`` against ``background``."""
    import gseapy

    universe = {str(g).upper() for g in background}
    query = sorted({str(g).upper() for g in genes} & universe)
    sets = {t: g for t, g in _upper_sets(gene_sets, universe).items() if min_size <= len(g) <= max_size}
    log = [f"{len(query)} of {len(genes)} genes found in the background of {len(universe)} genes; "
           f"{len(sets)} gene sets of size {min_size}-{max_size}."]
    if not query or not sets:
        return ORAResult(name, pd.DataFrame(), len(query), len(universe), library, log + ["Nothing to test."])
    res = gseapy.enrich(gene_list=query, gene_sets=sets, background=sorted(universe), outdir=None,
                        no_plot=True, verbose=False)
    if not isinstance(res.results, pd.DataFrame) or res.results.empty:
        # gseapy returns an empty list when no gene set overlaps the query
        return ORAResult(name, pd.DataFrame(), len(query), len(universe), library,
                         log + ["None of the gene sets contain these genes."])
    t = res.results.rename(columns={"P-value": "pvalue", "Adjusted P-value": "padj",
                                    "Odds Ratio": "odds_ratio", "Combined Score": "combined_score",
                                    "Overlap": "overlap", "Genes": "genes", "Term": "term"})
    t = t.drop(columns=[c for c in ("Gene_set",) if c in t.columns])
    t["n_overlap"] = t["overlap"].str.split("/").str[0].astype(int)
    t["set_size"] = t["overlap"].str.split("/").str[1].astype(int)
    t["gene_ratio"] = t["n_overlap"] / max(len(query), 1)
    t = t.sort_values("pvalue").reset_index(drop=True)
    return ORAResult(name, t, len(query), len(universe), library, log, genes=query)


@dataclass
class GSEAResult:
    name: str
    table: pd.DataFrame
    ranking: pd.Series
    curves: dict[str, dict]  # term -> {"res": [...], "hits": [...]}
    library: str
    log: list[str] = field(default_factory=list)


def gsea_prerank(ranking: pd.Series, gene_sets: dict[str, list[str]], library: str = "", name: str = "",
                 permutations: int = 1000, min_size: int = 15, max_size: int = 500,
                 seed: int = 42, threads: int = 2) -> GSEAResult:
    """GSEA prerank on a ranked gene list (e.g. sign(log2FC) * -log10(p))."""
    import gseapy

    r = ranking.copy()
    r.index = r.index.astype(str).str.upper()
    r = r[~r.index.duplicated()].dropna().sort_values(ascending=False, kind="stable")
    # Break ties so the ranking is deterministic.
    r = r + np.linspace(1e-9, 0, len(r))
    sets = {t: g for t, g in _upper_sets(gene_sets, set(r.index)).items() if min_size <= len(g) <= max_size}
    log = [f"{len(r)} ranked genes; {len(sets)} gene sets of size {min_size}-{max_size}; "
           f"{permutations} permutations."]
    if not sets:
        return GSEAResult(name, pd.DataFrame(), r, {}, library, log + ["No gene set had enough genes in the ranking."])
    pre = gseapy.prerank(rnk=r, gene_sets=sets, permutation_num=permutations, min_size=min_size,
                         max_size=max_size, seed=seed, threads=threads, outdir=None, no_plot=True,
                         verbose=False)
    t = pre.res2d.rename(columns={"Term": "term", "NOM p-val": "pvalue", "FDR q-val": "fdr",
                                  "FWER p-val": "fwer", "Lead_genes": "leading_edge",
                                  "Tag %": "tag_pct", "Gene %": "gene_pct"})
    t = t.drop(columns=[c for c in ("Name",) if c in t.columns])
    for c in ("ES", "NES", "pvalue", "fdr", "fwer"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["size"] = t["term"].map(lambda x: len(sets.get(x, [])))
    t = t.sort_values(["fdr", "pvalue"]).reset_index(drop=True)
    curves = {}
    for term, d in pre.results.items():
        curves[term] = {"res": list(map(float, d.get("RES", []))), "hits": list(map(int, d.get("hits", [])))}
    return GSEAResult(name, t, r, curves, library, log)
