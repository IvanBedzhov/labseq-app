"""Protein interaction networks of DE genes from STRING (Szklarczyk et al. 2023), with hub genes."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

from labseq.paths import cache_dir

STRING_API = "https://version-12-0.string-db.org/api"
SPECIES = {"Human": 9606, "Mouse": 10090, "Rat": 10116, "Zebrafish": 7955, "Fly": 7227, "Worm": 6239,
           "Yeast": 4932}


def fetch_string(genes: list[str], species: int, min_score: int = 400) -> pd.DataFrame:
    """Interactions among ``genes`` (symbols) from the STRING API: columns a, b, score (0-1).

    Answers are cached per gene set, so re-drawing works offline.
    """
    import hashlib

    import requests

    genes = sorted(dict.fromkeys(g for g in genes if g))
    if len(genes) < 2:
        return pd.DataFrame(columns=["a", "b", "score"])
    key = hashlib.sha1(f"{species}|{min_score}|{'|'.join(genes)}".encode()).hexdigest()[:16]
    f = cache_dir("string") / f"{key}.json"
    if f.exists():
        data = json.loads(f.read_text())
    else:
        try:
            r = requests.post(f"{STRING_API}/json/network",
                              data={"identifiers": "\r".join(genes), "species": species,
                                    "required_score": min_score, "caller_identity": "iblabseq_desktop"},
                              timeout=90)
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Could not reach STRING ({e}). Check the internet connection, or upload an "
                               "interaction table (two gene columns).") from e
        f.write_text(json.dumps(data))
    rows = [(d.get("preferredName_A"), d.get("preferredName_B"), float(d.get("score", 0))) for d in data]
    df = pd.DataFrame(rows, columns=["a", "b", "score"]).dropna()
    df = df[df["a"] != df["b"]]
    key2 = df[["a", "b"]].apply(lambda r: tuple(sorted(r)), axis=1)
    return df.loc[~key2.duplicated()].reset_index(drop=True)


def read_edges(data: bytes, name: str = "") -> pd.DataFrame:
    """An interaction table from the user (first two columns are genes, an optional third is the score)."""
    if name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data))
    else:
        text = data.decode("utf-8", errors="replace")
        sep = "\t" if text.count("\t") > text.count(",") else ","
        df = pd.read_csv(io.StringIO(text), sep=sep)
    if df.shape[1] < 2:
        raise ValueError("The table needs two gene columns.")
    out = pd.DataFrame({"a": df.iloc[:, 0].astype(str), "b": df.iloc[:, 1].astype(str)})
    out["score"] = pd.to_numeric(df.iloc[:, 2], errors="coerce").fillna(1.0) if df.shape[1] > 2 else 1.0
    return out[out["a"] != out["b"]]


def hubs(edges: pd.DataFrame) -> pd.DataFrame:
    """Degree and a betweenness-like score per gene (shortest paths through it), most connected first."""
    deg = pd.concat([edges["a"], edges["b"]]).value_counts()
    nodes = list(deg.index)
    idx = {n: i for i, n in enumerate(nodes)}
    adj: list[list[int]] = [[] for _ in nodes]
    for a, b in edges[["a", "b"]].itertuples(index=False):
        adj[idx[a]].append(idx[b])
        adj[idx[b]].append(idx[a])
    between = np.zeros(len(nodes))
    for s in range(len(nodes)):  # Brandes' algorithm, unweighted
        stack, pred = [], [[] for _ in nodes]
        sigma = np.zeros(len(nodes))
        sigma[s] = 1
        dist = np.full(len(nodes), -1)
        dist[s] = 0
        queue = [s]
        while queue:
            v = queue.pop(0)
            stack.append(v)
            for w in adj[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    queue.append(w)
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        delta = np.zeros(len(nodes))
        while stack:
            w = stack.pop()
            for v in pred[w]:
                delta[v] += sigma[v] / sigma[w] * (1 + delta[w])
            if w != s:
                between[w] += delta[w]
    n = len(nodes)
    norm = (n - 1) * (n - 2) if n > 2 else 1
    return pd.DataFrame({"gene": nodes, "degree": deg.values, "betweenness": between / norm}).sort_values(
        ["degree", "betweenness"], ascending=False).reset_index(drop=True)


def layout(edges: pd.DataFrame, nodes: list[str], seed: int = 1) -> np.ndarray:
    """Spring layout positions (n x 2) for ``nodes``."""
    from labseq.analysis.terms import spring_layout

    idx = {n: i for i, n in enumerate(nodes)}
    sim = np.zeros((len(nodes), len(nodes)))
    for a, b, s in edges[["a", "b", "score"]].itertuples(index=False):
        if a in idx and b in idx:
            sim[idx[a], idx[b]] = sim[idx[b], idx[a]] = max(float(s), 0.05)
    return spring_layout(pd.DataFrame(sim, index=nodes, columns=nodes), threshold=0.0, seed=seed)
