"""Transcription factor and pathway activity (decoupler-style univariate linear model, ULM).

Networks (downloaded once, then kept in ``~/.labseq/cache/networks``):

- **CollecTRI** TF → target genes with signed weights (Müller-Dott et al. 2023, via Zenodo, as decoupler does);
- **PROGENy** 14 signalling pathways → responsive genes with weights (Schubert et al. 2018, via OmniPath);
- or your own table (``source, target, weight`` columns).

Mouse genes are matched through HCOP human–mouse orthologs (like ``decoupler.op.translate``), falling back to
upper-case symbol matching.

The score of a TF / pathway in a sample (or a comparison) is the t-value of the slope of a linear model
``gene values ~ gene weights`` over all genes (Badia-i-Mompel et al. 2022): positive = targets go up.
"""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
from scipy import sparse, stats

from labseq.paths import cache_dir

COLLECTRI_URL = "https://zenodo.org/records/8192729/files/CollecTRI_regulons.csv?download=1"
PROGENY_URL = "https://omnipathdb.org/annotations?databases=PROGENy&license=academic"
HCOP_URL = "https://storage.googleapis.com/public-download-files/hcop/human_{org}_hcop_fifteen_column.txt.gz"
NETWORKS = {"collectri": "CollecTRI (transcription factors)", "progeny": "PROGENy (14 signalling pathways)"}


def _get(url: str, timeout: int = 120) -> bytes:
    import requests

    r = requests.get(url, timeout=timeout, headers={"User-Agent": "IBlabSeq (bioinformatics desktop app)"})
    r.raise_for_status()
    return r.content


def _cached(name: str, fetch) -> pd.DataFrame:
    f = cache_dir("networks") / f"{name}.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    try:
        df = fetch()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Could not download {name} ({e}). Check the internet connection, or upload the "
                           "network as a table (source, target, weight).") from e
    df.to_csv(f, index=False)
    return df


def collectri() -> pd.DataFrame:
    def fetch():
        ct = pd.read_csv(io.BytesIO(_get(COLLECTRI_URL)))
        ct = ct[["source", "target", "weight"]].dropna()
        return ct.drop_duplicates(["source", "target"])

    return _cached("collectri_human", fetch)


def progeny(top: int = 500) -> pd.DataFrame:
    def fetch():
        df = pd.read_csv(io.BytesIO(_get(PROGENY_URL)), sep="\t")
        df = df[["genesymbol", "label", "value", "record_id"]]
        wide = df.pivot_table(index=["genesymbol", "record_id"], columns="label", values="value",
                              aggfunc="first").reset_index()
        wide["weight"] = pd.to_numeric(wide["weight"], errors="coerce")
        wide["p_value"] = pd.to_numeric(wide["p_value"], errors="coerce")
        out = wide.rename(columns={"pathway": "source", "genesymbol": "target"})
        return out[["source", "target", "weight", "p_value"]].dropna(subset=["weight"])

    net = _cached("progeny_human", fetch)
    if "p_value" in net.columns and top:
        net = net.sort_values("p_value").groupby("source").head(top)
    return net[["source", "target", "weight"]]


def orthologs(organism: str = "mouse", min_evidence: int = 3) -> pd.DataFrame:
    """Human → other-organism gene symbols from HCOP (pairs supported by at least ``min_evidence`` sources)."""
    def fetch():
        df = pd.read_csv(io.BytesIO(_get(HCOP_URL.format(org=organism))), sep="\t", compression="gzip", dtype=str)
        sym = f"{organism}_symbol"
        df = df[["human_symbol", sym, "support"]].dropna()
        df = df[(df["human_symbol"] != "-") & (df[sym] != "-")]
        df["n"] = df["support"].astype(str).str.count(",") + 1
        df = df[df["n"] >= min_evidence]
        return df.rename(columns={sym: "other"})[["human_symbol", "other"]].drop_duplicates()

    return _cached(f"hcop_human_{organism}", fetch)


def translate(net: pd.DataFrame, organism: str, max_one_to_many: int = 5) -> pd.DataFrame:
    """Translate a human network's symbols to ``organism`` (mouse / rat / zebrafish …) with HCOP."""
    if organism in ("", "human"):
        return net
    orth = orthologs(organism)
    counts = orth.groupby("human_symbol")["other"].nunique()
    orth = orth[orth["human_symbol"].map(counts) <= max_one_to_many]
    m = dict(zip(orth["human_symbol"], orth["other"], strict=False))
    multi = orth.groupby("human_symbol")["other"].apply(list).to_dict()
    rows = []
    for s_, t_, w_ in net[["source", "target", "weight"]].itertuples(index=False):
        srcs = multi.get(s_, [m.get(s_)]) if s_ in m else [s_.capitalize() if s_.isupper() else s_]
        tgts = multi.get(t_, [m.get(t_)]) if t_ in m else []
        for a in srcs:
            for b in tgts:
                rows.append((a, b, w_))
    out = pd.DataFrame(rows, columns=["source", "target", "weight"])
    return out.drop_duplicates(["source", "target"])


def read_network(data: bytes, name: str = "") -> pd.DataFrame:
    """A network table from the user: columns source, target and (optional) weight; CSV, TSV or Excel."""
    if name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data))
    else:
        text = data.decode("utf-8", errors="replace")
        sep = "\t" if text.count("\t") > text.count(",") else ","
        df = pd.read_csv(io.StringIO(text), sep=sep)
    cols = {c.lower().strip(): c for c in df.columns}
    src = next((cols[c] for c in ("source", "tf", "pathway", "regulator", "set", "term") if c in cols), None)
    tgt = next((cols[c] for c in ("target", "gene", "genesymbol", "symbol") if c in cols), None)
    if src is None or tgt is None:
        if df.shape[1] < 2:
            raise ValueError("The table needs a source column and a target column.")
        src, tgt = df.columns[:2]
    w = next((cols[c] for c in ("weight", "mor", "sign", "score") if c in cols), None)
    out = pd.DataFrame({"source": df[src].astype(str), "target": df[tgt].astype(str),
                        "weight": pd.to_numeric(df[w], errors="coerce").fillna(1.0) if w else 1.0})
    return out.drop_duplicates(["source", "target"])


def match_network(net: pd.DataFrame, gene_names: pd.Series) -> pd.DataFrame:
    """Map network targets to the data's gene IDs (by symbol, case-insensitive)."""
    up = {}
    for gid, sym in gene_names.items():
        up.setdefault(str(sym).upper(), gid)
    n = net.copy()
    n["gene_id"] = n["target"].astype(str).str.upper().map(up)
    return n.dropna(subset=["gene_id"])


def ulm(mat: pd.DataFrame, net: pd.DataFrame, min_n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Univariate linear model. ``mat``: genes x observations (e.g. samples, or one DE statistic column);
    ``net``: source, gene_id, weight. Returns (scores, p-values), sources x observations."""
    net = net[net["gene_id"].isin(mat.index)]
    sizes = net.groupby("source").size()
    keep = sizes[sizes >= min_n].index
    net = net[net["source"].isin(keep)]
    if net.empty:
        return pd.DataFrame(), pd.DataFrame()
    genes = {g: i for i, g in enumerate(mat.index)}
    srcs = list(keep)
    sidx = {s_: j for j, s_ in enumerate(srcs)}
    net = net.groupby(["source", "gene_id"], as_index=False)["weight"].mean()
    x = sparse.csr_matrix((net["weight"].astype(float), (net["gene_id"].map(genes), net["source"].map(sidx))),
                          shape=(len(genes), len(srcs)))
    y = mat.values.astype(float)
    y = np.nan_to_num(y - np.nanmean(y, axis=0))
    n = y.shape[0]
    xs = np.asarray(x.sum(axis=0)).ravel()
    xx = np.asarray(x.multiply(x).sum(axis=0)).ravel() - xs**2 / n  # sum of squares of centred weights
    xy = np.asarray(x.T @ y)  # sum x*y_centred (centring x adds mean(x) * sum(y_c) = 0)
    yy = (y**2).sum(axis=0)
    beta = xy / xx[:, None]
    resid = np.maximum(yy[None, :] - beta**2 * xx[:, None], 1e-12)
    se = np.sqrt(resid / (n - 2) / xx[:, None])
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - 2)
    return (pd.DataFrame(t, index=srcs, columns=mat.columns), pd.DataFrame(p, index=srcs, columns=mat.columns))


def contrast_activity(de_table: pd.DataFrame, net: pd.DataFrame, min_n: int = 5) -> pd.DataFrame:
    """Activity of each source in a comparison, from the DE statistic (Wald stat) of all genes."""
    col = "stat" if "stat" in de_table.columns else "log2FoldChange"
    mat = de_table[[col]].dropna()
    t, p = ulm(mat, net, min_n)
    if t.empty:
        return pd.DataFrame(columns=["source", "score", "pvalue", "padj", "n_targets"])
    from labseq.analysis.limma import bh

    out = pd.DataFrame({"source": t.index, "score": t.iloc[:, 0].values, "pvalue": p.iloc[:, 0].values})
    out["padj"] = bh(out["pvalue"]).values
    sizes = net[net["gene_id"].isin(mat.index)].groupby("source").size()
    out["n_targets"] = out["source"].map(sizes).astype(int)
    return out.sort_values("pvalue").reset_index(drop=True)


def sample_activity(normalized: pd.DataFrame, net: pd.DataFrame, min_n: int = 5) -> pd.DataFrame:
    """Activity per sample from gene-wise z-scores of log expression (sources x samples)."""
    lg = np.log2(normalized + 1)
    sd = lg.std(axis=1).replace(0, np.nan)
    z = lg.sub(lg.mean(axis=1), axis=0).div(sd, axis=0).dropna()
    t, _p = ulm(z, net, min_n)
    return t


def target_table(de_table: pd.DataFrame, net: pd.DataFrame, source: str) -> pd.DataFrame:
    """Targets of one source with their weight and DE result (for the 'why' behind a score)."""
    sub = net[net["source"] == source]
    t = de_table.reindex(sub["gene_id"])
    out = pd.DataFrame({"gene_id": sub["gene_id"].values, "gene_name": t["gene_name"].values,
                        "weight": sub["weight"].values, "log2FoldChange": t["log2FoldChange"].values,
                        "padj": t["padj"].values})
    out["agrees"] = np.sign(out["weight"]) == np.sign(out["log2FoldChange"])
    return out.sort_values("padj")


def safe_name(s: str) -> str:
    return re.sub(r"\W+", "_", s)
