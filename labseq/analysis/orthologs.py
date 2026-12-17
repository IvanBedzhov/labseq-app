"""Mouse <-> human gene symbol conversion with HCOP orthologs (HGNC Comparison of Orthology Predictions).

The HCOP table is downloaded once (storage.googleapis.com, ~5 MB) and cached. Pairs need support from at least 3
of HCOP's sources. Without the table (offline), symbols are converted by spelling only (Trp53 -> TRP53), which is
right for most genes but not all; such rows say so.
"""

from __future__ import annotations

import pandas as pd

ORGANISMS = ("human", "mouse")


def _table(min_evidence: int = 3) -> pd.DataFrame:
    from labseq.analysis import activity as AC

    return AC.orthologs("mouse", min_evidence)


def convert(genes: list[str], source: str, target: str, offline_ok: bool = True) -> pd.DataFrame:
    """One row per input gene: ``ortholog`` (best match), ``all_orthologs`` (;-joined), ``kind`` (one-to-one,
    one-to-many, not found, by spelling). Case-insensitive input."""
    if source == target:
        return pd.DataFrame({"gene": genes, "ortholog": genes, "all_orthologs": genes, "kind": "same organism"})
    if {source, target} != set(ORGANISMS):
        raise ValueError("Only mouse <-> human conversion is available.")
    try:
        t = _table()
        offline = False
    except RuntimeError:
        if not offline_ok:
            raise
        t, offline = pd.DataFrame(columns=["human_symbol", "other"]), True
    src_col, dst_col = ("human_symbol", "other") if source == "human" else ("other", "human_symbol")
    t = t.assign(_k=t[src_col].str.upper())
    groups = t.groupby("_k")[dst_col].apply(lambda s: list(dict.fromkeys(s))).to_dict()
    # how many source genes share each target (many-to-one)
    rows = []
    for g in genes:
        hits = groups.get(str(g).upper(), [])
        if hits:
            kind = "one-to-one" if len(hits) == 1 else "one-to-many"
            best = next((h for h in hits if h.upper() == str(g).upper()), hits[0])
            rows.append((g, best, ";".join(hits), kind))
        elif offline:
            guess = str(g).upper() if target == "human" else str(g).capitalize()
            rows.append((g, guess, guess, "by spelling (offline)"))
        else:
            rows.append((g, "", "", "not found"))
    return pd.DataFrame(rows, columns=["gene", "ortholog", "all_orthologs", "kind"])


def summary(df: pd.DataFrame) -> str:
    c = df["kind"].value_counts()
    parts = [f"{int(v):,} {k}" for k, v in c.items()]
    return ", ".join(parts)


def guess_organism(genes) -> str:
    """'mouse' when most symbols look like Abc1, 'human' when they look like ABC1."""
    s = [str(g) for g in genes if str(g)[:1].isalpha()][:2000]
    if not s:
        return "human"
    upper = sum(x.isupper() for x in s)
    return "human" if upper > len(s) / 2 else "mouse"
