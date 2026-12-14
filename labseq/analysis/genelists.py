"""Gene lists: typed or pasted lists, selections from plots, heatmap clusters, set intersections.

Saved lists live in the workspace under the kind ``genelists`` (name -> :class:`GeneList`)
so every page can reuse them: highlight on a volcano/MA plot, draw a heatmap, test for
GO enrichment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

_SPLIT = re.compile(r"[\s,;|]+")


@dataclass
class GeneList:
    name: str
    genes: list[str]  # gene IDs (as in the count table) when known, else what the user typed
    source: str = ""
    created: datetime = field(default_factory=datetime.now)

    def __len__(self) -> int:
        return len(self.genes)


def parse_genes(text: str) -> list[str]:
    """Split pasted text (one per line, or separated by commas, tabs, spaces, semicolons) into genes.

    A header such as ``gene`` or ``symbol`` from a pasted Excel column is dropped. Order is kept,
    duplicates removed.
    """
    if not text:
        return []
    out = [t.strip().strip("\"'") for t in _SPLIT.split(text)]
    out = [t for t in out if t and t.lower() not in {"gene", "genes", "symbol", "gene_name", "gene_id", "id"}]
    return list(dict.fromkeys(out))


def match_genes(genes: list[str], gene_names: pd.Series) -> tuple[list[str], list[str]]:
    """Map typed genes to gene IDs: by ID first, then by symbol (case-insensitive).

    ``gene_names`` is indexed by gene ID with symbols as values. Returns (matched IDs, not found).
    A symbol shared by several IDs maps to all of them.
    """
    ids_upper = {str(i).upper(): i for i in gene_names.index}
    by_symbol: dict[str, list[str]] = {}
    for gid, sym in gene_names.items():
        by_symbol.setdefault(str(sym).upper(), []).append(gid)
    found: list[str] = []
    missing: list[str] = []
    for g in genes:
        u = str(g).upper()
        if u in ids_upper:
            found.append(ids_upper[u])
        elif u.split(".")[0] in ids_upper:  # Ensembl version suffix
            found.append(ids_upper[u.split(".")[0]])
        elif u in by_symbol:
            found.extend(by_symbol[u])
        else:
            missing.append(g)
    return list(dict.fromkeys(found)), missing


def to_symbols(gene_ids: list[str], gene_names: pd.Series) -> list[str]:
    return [str(gene_names.get(g, g)) for g in gene_ids]
