"""Combining several datasets: chromatin with chromatin (shared regions) and chromatin with RNA (genes).

Peak-gene links, region overlaps, BETA-style activator/repressor prediction (Wang et al. 2013), ABC-style
enhancer-gene links (Fulco et al. 2019) and chromatin states from combinations of marks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LINK_MODES = {"promoter": "Promoter: the gene whose TSS is within ±2 kb",
              "nearest": "Nearest gene (TSS) within 50 kb",
              "window": "Every gene with its TSS within 50 kb"}


# --------------------------------------------------------------------------- intervals


def merge_intervals(regions: pd.DataFrame, gap: int = 0) -> pd.DataFrame:
    """Merge overlapping (or closer than ``gap``) intervals: chrom, start, end."""
    if regions is None or not len(regions):
        return pd.DataFrame(columns=["chrom", "start", "end"])
    rows = []
    for c, g in regions[["chrom", "start", "end"]].sort_values(["chrom", "start"]).groupby("chrom", sort=False):
        s, e = g["start"].to_numpy(np.int64), g["end"].to_numpy(np.int64)
        cur_s, cur_e = s[0], e[0]
        for a, b in zip(s[1:], e[1:], strict=True):
            if a <= cur_e + gap:
                cur_e = max(cur_e, b)
            else:
                rows.append((c, cur_s, cur_e))
                cur_s, cur_e = a, b
        rows.append((c, cur_s, cur_e))
    out = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    out.index = out["chrom"].astype(str) + ":" + out["start"].astype(str) + "-" + out["end"].astype(str)
    return out


def overlaps(a: pd.DataFrame, b: pd.DataFrame, slop: int = 0) -> pd.DataFrame:
    """Pairs of overlapping intervals (index of ``a``, index of ``b``), with ``slop`` bp of tolerance."""
    out_a, out_b = [], []
    for c, ga in a.groupby(a["chrom"].astype(str), sort=False):
        gb = b[b["chrom"].astype(str) == c]
        if gb.empty:
            continue
        gb = gb.sort_values("start")
        bs, be = gb["start"].to_numpy(np.int64), gb["end"].to_numpy(np.int64)
        maxlen = int((be - bs).max()) if len(bs) else 0
        ids_b = gb.index.to_numpy()
        for ia, s, e in zip(ga.index, ga["start"].to_numpy(np.int64), ga["end"].to_numpy(np.int64), strict=True):
            lo = np.searchsorted(bs, s - slop - maxlen, side="left")
            hi = np.searchsorted(bs, e + slop, side="left")
            if hi <= lo:
                continue
            k = np.flatnonzero(be[lo:hi] + slop > s) + lo
            out_a += [ia] * len(k)
            out_b += list(ids_b[k])
    return pd.DataFrame({"a": out_a, "b": out_b})


# --------------------------------------------------------------------------- peak -> gene


def tss_table(genes: pd.DataFrame) -> pd.DataFrame:
    g = genes.copy()
    if "tss" not in g.columns:
        g["tss"] = np.where(g["strand"] == "-", g["end"], g["start"])
    g["sym"] = g["gene_name"].astype(str).str.upper()
    return g[["chrom", "tss", "sym", "gene_name", "strand"]]


def peak_gene_links(regions: pd.DataFrame, genes: pd.DataFrame, mode: str = "nearest", window: int = 50_000,
                    promoter: int = 2_000) -> pd.DataFrame:
    """Peak -> gene links: peak, sym (upper-case symbol), gene_name, distance (peak centre - TSS, strand-aware)."""
    t = tss_table(genes)
    reach = promoter if mode == "promoter" else window
    rows = []
    for c, g in regions.groupby(regions["chrom"].astype(str), sort=False):
        tc = t[t["chrom"].astype(str) == c].sort_values("tss")
        if tc.empty:
            continue
        pos = tc["tss"].to_numpy(np.int64)
        mids = ((g["start"].to_numpy(np.int64) + g["end"].to_numpy(np.int64)) // 2)
        half = (g["end"].to_numpy(np.int64) - g["start"].to_numpy(np.int64)) // 2
        lo = np.searchsorted(pos, mids - half - reach, side="left")
        hi = np.searchsorted(pos, mids + half + reach, side="right")
        sym, name, strand = tc["sym"].to_numpy(), tc["gene_name"].to_numpy(), tc["strand"].to_numpy()
        for pid, m, h, a, b in zip(g.index, mids, half, lo, hi, strict=True):
            if b <= a:
                continue
            d = m - pos[a:b]
            edge = np.maximum(np.abs(d) - h, 0)  # distance from the peak's edge
            ok = edge <= reach
            if not ok.any():
                continue
            idx = np.flatnonzero(ok)
            if mode == "nearest":
                idx = idx[[int(np.argmin(edge[idx]))]]
            for i in idx:
                dd = int(d[i]) * (-1 if strand[a + i] == "-" else 1)
                rows.append((pid, sym[a + i], name[a + i], dd))
    out = pd.DataFrame(rows, columns=["peak", "sym", "gene_name", "distance"])
    return out.drop_duplicates(["peak", "sym"])


def gene_changes(table: pd.DataFrame, links: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0) -> pd.DataFrame:
    """Per gene, the change of its linked peaks: lfc / padj of the strongest-changing peak, how many linked peaks
    went up / down, and that peak's id. Index = upper-case symbol."""
    d = links.join(table[["log2FoldChange", "padj"]], on="peak", how="inner").dropna(subset=["log2FoldChange"])
    if d.empty:
        return pd.DataFrame(columns=["gene_name", "lfc", "padj", "n_peaks", "n_up", "n_down", "peak", "distance"])
    sig = (d["padj"] < alpha) & (d["log2FoldChange"].abs() >= lfc)
    d["up"] = sig & (d["log2FoldChange"] > 0)
    d["down"] = sig & (d["log2FoldChange"] < 0)
    d["abs"] = d["log2FoldChange"].abs()
    best = d.sort_values("abs", ascending=False).drop_duplicates("sym").set_index("sym")
    agg = d.groupby("sym").agg(n_peaks=("peak", "size"), n_up=("up", "sum"), n_down=("down", "sum"))
    out = best[["gene_name", "log2FoldChange", "padj", "peak", "distance"]].rename(
        columns={"log2FoldChange": "lfc"}).join(agg)
    return out


def rna_by_symbol(table: pd.DataFrame) -> pd.DataFrame:
    r = table.dropna(subset=["log2FoldChange"]).copy()
    r["gene_id"] = r.index
    r["sym"] = r["gene_name"].astype(str).str.upper()
    return r[~r["sym"].duplicated()].set_index("sym")


def call(lfc: pd.Series, padj: pd.Series, alpha: float, cut: float) -> pd.Series:
    """'up' / 'down' / '' per row."""
    sig = (padj < alpha) & (lfc.abs() >= cut)
    return pd.Series(np.select([sig & (lfc > 0), sig & (lfc < 0)], ["up", "down"], ""), index=lfc.index)


# --------------------------------------------------------------------------- chromatin vs chromatin


def shared_regions(ta: pd.DataFrame, ra: pd.DataFrame, tb: pd.DataFrame, rb: pd.DataFrame, slop: int = 0
                   ) -> pd.DataFrame:
    """Consensus peaks of dataset A overlapping peaks of B, with both changes (one row per A peak, the B peak
    with the strongest change)."""
    pairs = overlaps(ra.loc[ra.index.intersection(ta.index)], rb.loc[rb.index.intersection(tb.index)], slop)
    if pairs.empty:
        return pd.DataFrame(columns=["peak_a", "peak_b", "lfc_a", "padj_a", "lfc_b", "padj_b"])
    pairs["lfc_a"] = ta["log2FoldChange"].reindex(pairs["a"]).to_numpy()
    pairs["padj_a"] = ta["padj"].reindex(pairs["a"]).to_numpy()
    pairs["lfc_b"] = tb["log2FoldChange"].reindex(pairs["b"]).to_numpy()
    pairs["padj_b"] = tb["padj"].reindex(pairs["b"]).to_numpy()
    pairs = pairs.dropna(subset=["lfc_a", "lfc_b"])
    pairs["abs_b"] = pairs["lfc_b"].abs()
    pairs = pairs.sort_values("abs_b", ascending=False).drop_duplicates("a").drop(columns="abs_b")
    pairs = pairs.rename(columns={"a": "peak_a", "b": "peak_b"}).set_index("peak_a", drop=False)
    for col in ("chrom", "start", "end"):
        pairs[col] = ra[col].reindex(pairs.index).to_numpy()
    return pairs


def quadrants(m: pd.DataFrame, a: str, b: str, alpha_a: float, cut_a: float, alpha_b: float, cut_b: float,
              names: tuple[str, str]) -> pd.Series:
    ca = call(m[f"lfc_{a}"], m[f"padj_{a}"], alpha_a, cut_a)
    cb = call(m[f"lfc_{b}"], m[f"padj_{b}"], alpha_b, cut_b)
    lab = np.where((ca != "") & (cb != ""), names[0] + " " + ca + ", " + names[1] + " " + cb,
                   np.where(ca != "", names[0] + " only", np.where(cb != "", names[1] + " only", "neither")))
    return pd.Series(lab, index=m.index)


def changed_union(sets: Mapping[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, set]]:
    """Union of all changed regions (merged) and, per named set, which union regions it touches (for UpSet)."""
    allr = pd.concat([r[["chrom", "start", "end"]] for r in sets.values() if len(r)], ignore_index=True) \
        if any(len(r) for r in sets.values()) else pd.DataFrame(columns=["chrom", "start", "end"])
    union = merge_intervals(allr)
    member = {}
    for n, r in sets.items():
        ov = overlaps(union, r) if len(r) else pd.DataFrame({"a": []})
        member[n] = set(ov["a"])
    return union, member


# --------------------------------------------------------------------------- BETA


def regulatory_potential(regions: pd.DataFrame, genes: pd.DataFrame, distance: int = 100_000) -> pd.Series:
    """BETA regulatory potential per gene: sum over peaks within ``distance`` of the TSS of
    exp(-(0.5 + 4 * d / distance)) (Wang et al. 2013). Index = upper-case symbol."""
    links = peak_gene_links(regions, genes, "window", distance)
    if links.empty:
        return pd.Series(dtype=float)
    links["rp"] = np.exp(-(0.5 + 4 * links["distance"].abs() / distance))
    return links.groupby("sym")["rp"].sum().sort_values(ascending=False)


@dataclass
class BetaResult:
    curves: dict[str, pd.Series]  # up / down / static: cumulative fraction by RP rank
    pvalues: dict[str, float]  # up / down vs static (one-sided KS)
    function: str  # activator / repressor / both / unclear
    n_genes: dict[str, int] = field(default_factory=dict)


def beta(rp: pd.Series, rna: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0) -> BetaResult:
    """Do genes near the factor's/mark's regions go up (activator) or down (repressor)? Ranks all expressed genes
    by regulatory potential and compares up, down and unchanged genes (one-sided Kolmogorov-Smirnov)."""
    from scipy.stats import ks_2samp

    r = rna_by_symbol(rna)
    score = rp.reindex(r.index).fillna(0.0)
    rank = score.rank(ascending=False, method="first")
    c = call(r["log2FoldChange"], r["padj"].fillna(1), alpha, lfc)
    groups = {"up": rank[c == "up"], "down": rank[c == "down"], "static": rank[c == ""]}
    n = len(rank)
    curves, p = {}, {}
    grid = np.linspace(0, n, 200)
    for k, v in groups.items():
        curves[k] = pd.Series(np.searchsorted(np.sort(v.to_numpy()), grid, side="right") / max(len(v), 1),
                              index=grid)
    for k in ("up", "down"):
        if len(groups[k]) >= 5 and len(groups["static"]) >= 5:
            p[k] = float(ks_2samp(groups[k], groups["static"], alternative="greater").pvalue)
        else:
            p[k] = float("nan")
    act, rep = p["up"] < 1e-3, p["down"] < 1e-3
    fn = "activator and repressor" if act and rep else "activator" if act else "repressor" if rep else "unclear"
    return BetaResult(curves, p, fn, {k: len(v) for k, v in groups.items()})


# --------------------------------------------------------------------------- enhancer -> gene (ABC-style)


def abc_links(regions: pd.DataFrame, activity: pd.Series, genes: pd.DataFrame, window: int = 100_000,
              min_score: float = 0.02, promoter: int = 2_000) -> pd.DataFrame:
    """ABC-style enhancer-gene links: score = activity x contact / sum over all elements near the gene, with
    contact ~ 1 / distance (power-law decay, no Hi-C needed). ``activity``: e.g. mean signal per peak
    (geometric mean of ATAC and H3K27ac when both are given)."""
    links = peak_gene_links(regions, genes, "window", window)
    if links.empty:
        return links.assign(activity=[], contact=[], abc=[], kind=[])
    links["activity"] = activity.reindex(links["peak"]).fillna(0).to_numpy()
    links["contact"] = 1.0 / np.maximum(links["distance"].abs(), 5_000) ** 0.87 * 5_000 ** 0.87
    links["ac"] = links["activity"] * links["contact"]
    links["abc"] = links["ac"] / links.groupby("sym")["ac"].transform("sum").replace(0, np.nan)
    links["kind"] = np.where(links["distance"].abs() <= promoter, "promoter", "distal")
    links["n_elements"] = links.groupby("sym")["peak"].transform("size")
    out = links[links["abc"] >= min_score].rename(columns={"ac": "abc_raw"})
    # the raw score (activity x contact) ranks links across genes; the relative ABC (share of the gene's
    # total) is 1.0 whenever a gene has a single element in the window
    return out.sort_values(["abc_raw", "abc"], ascending=False)


def link_correlation(links: pd.DataFrame, peak_values: pd.DataFrame, expr: pd.DataFrame,
                     sample_pairs: Mapping[str, str]) -> pd.Series:
    """Pearson r across paired samples between each linked peak's signal and its gene's expression.
    ``expr`` indexed by upper-case symbol; ``sample_pairs``: chromatin sample -> RNA sample."""
    cs = [s for s in sample_pairs if s in peak_values.columns and sample_pairs[s] in expr.columns]
    if len(cs) < 3:
        return pd.Series(np.nan, index=links.index)
    pv = np.log2(peak_values[cs].astype(float) + 1)
    ev = np.log2(expr[[sample_pairs[s] for s in cs]].astype(float) + 1)
    ev.columns = cs
    a = pv.reindex(links["peak"]).to_numpy()
    b = ev.reindex(links["sym"]).to_numpy()
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return pd.Series(r, index=links.index)


# --------------------------------------------------------------------------- chromatin states

MARKS = ["ATAC / DNase (open chromatin)", "H3K4me3", "H3K27ac", "H3K4me1", "H3K27me3", "H3K36me3", "H3K9me3",
         "Transcription factor", "Other"]
STATE_COLORS = {"Active promoter": "#d7191c", "Bivalent promoter": "#a05195", "Active enhancer": "#fdae61",
                "Primed enhancer": "#fee08b", "Open, unmarked": "#abd9e9", "Polycomb repressed": "#5e7fb1",
                "Heterochromatin": "#6a6a6a", "Transcribed": "#1a9641", "TF bound": "#66c2a5",
                "Quiet": "#e8e8e8"}


def mark_key(mark: str) -> str:
    m = mark.upper()
    for k in ("H3K4ME3", "H3K27AC", "H3K4ME1", "H3K27ME3", "H3K36ME3", "H3K9ME3"):
        if k in m:
            return k
    if "ATAC" in m or "DNASE" in m or "OPEN" in m:
        return "OPEN"
    if "TRANSCRIPTION" in m or "TF" == m:
        return "TF"
    return m


def guess_mark(text: str) -> str:
    t = text.upper().replace("-", "").replace("_", "")
    for k, lab in (("H3K4ME3", "H3K4me3"), ("H3K27AC", "H3K27ac"), ("H3K4ME1", "H3K4me1"), ("H3K27ME3", "H3K27me3"),
                   ("H3K36ME3", "H3K36me3"), ("H3K9ME3", "H3K9me3"), ("ATAC", MARKS[0]), ("DNASE", MARKS[0])):
        if k in t:
            return lab
    return "Other"


def state_label(marks: set[str], promoter: bool) -> str:
    """Standard names for combinations of marks (Roadmap-style, simplified)."""
    k4m3, k27ac, k4m1 = "H3K4ME3" in marks, "H3K27AC" in marks, "H3K4ME1" in marks
    k27m3, k36, k9, open_, tf = ("H3K27ME3" in marks, "H3K36ME3" in marks, "H3K9ME3" in marks, "OPEN" in marks,
                                 "TF" in marks)
    if k4m3 and k27m3:
        return "Bivalent promoter"
    if k4m3 or (k27ac and promoter):
        return "Active promoter"
    if k27ac:
        return "Active enhancer"
    if k4m1:
        return "Primed enhancer"
    if k27m3:
        return "Polycomb repressed"
    if k9:
        return "Heterochromatin"
    if k36:
        return "Transcribed"
    if tf:
        return "TF bound"
    if open_:
        return "Open, unmarked"
    return "Quiet"


def chromatin_states(present: Mapping[str, Mapping[str, pd.DataFrame]], genes: pd.DataFrame | None = None,
                     learned: bool = False) -> pd.DataFrame:
    """``present``: mark -> condition -> regions where the mark is present. Returns union regions with one
    ``state <condition>`` column per condition (standard names, or the plain combination when ``learned``)."""
    allr = pd.concat([r[["chrom", "start", "end"]] for c in present.values() for r in c.values() if len(r)],
                     ignore_index=True)
    union = merge_intervals(allr)
    conds = sorted({c for v in present.values() for c in v})
    prom = pd.Series(False, index=union.index)
    if genes is not None and len(genes):
        pl = peak_gene_links(union, genes, "promoter")
        prom.loc[pl["peak"].unique()] = True
    for c in conds:
        have = {}
        for mark, by in present.items():
            r = by.get(c)
            hit = set(overlaps(union, r)["a"]) if r is not None and len(r) else set()
            have[mark] = union.index.isin(list(hit))
            union[f"{mark} {c}"] = have[mark]
        labels = []
        for i in range(len(union)):
            on = {mark_key(m) for m, v in have.items() if v[i]}
            if learned:
                labels.append(" + ".join(sorted(m for m, v in have.items() if v[i])) or "none")
            else:
                labels.append(state_label(on, bool(prom.iloc[i])))
        union[f"state {c}"] = labels
    union["promoter"] = prom.to_numpy()
    return union


def transitions(states: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    t = states.groupby([f"state {a}", f"state {b}"]).size().reset_index(name="n")
    t.columns = ["from", "to", "n"]
    return t.sort_values("n", ascending=False)


# --------------------------------------------------------------------------- TF -> target network


def tf_edges(hits: pd.DataFrame, links: pd.DataFrame, rna: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0,
             peak_change: pd.Series | None = None) -> pd.DataFrame:
    """Edges TF -> target gene: the TF's motif is in a (changed) peak linked to a differentially expressed gene.
    ``hits``: peaks x motifs (bool). Returns tf, gene, peaks, rna_lfc, direction."""
    r = rna_by_symbol(rna)
    c = call(r["log2FoldChange"], r["padj"].fillna(1), alpha, lfc)
    de = set(c[c != ""].index)
    # motif names repeat (several matrices per TF): one column per TF, any of its matrices
    hits = pd.DataFrame(np.asarray(hits, dtype=bool), index=list(hits.index), columns=[str(c) for c in hits.columns])
    hits = hits.T.groupby(level=0, sort=False).any().T
    lk = links[links["sym"].isin(de) & links["peak"].isin(hits.index)]
    rows = []
    idx = np.asarray(hits.index, dtype=object)
    for tf in hits.columns:
        pk = set(idx[np.asarray(hits[tf], dtype=bool)])
        sub = lk[lk["peak"].isin(pk)]
        for sym, g in sub.groupby("sym"):
            rows.append((tf, r.loc[sym, "gene_name"], len(g), float(r.loc[sym, "log2FoldChange"]), c[sym]))
    out = pd.DataFrame(rows, columns=["tf", "gene", "n_peaks", "rna_lfc", "direction"])
    return out


def hub_table(edges: pd.DataFrame) -> pd.DataFrame:
    if edges.empty:
        return pd.DataFrame(columns=["tf", "targets", "up", "down"])
    h = edges.groupby("tf").agg(targets=("gene", "nunique"), up=("direction", lambda x: (x == "up").sum()),
                                down=("direction", lambda x: (x == "down").sum()))
    return h.sort_values("targets", ascending=False).reset_index()


def group_presence(peaks: Mapping[str, pd.DataFrame], samples: list[str], min_frac: float = 0.5) -> pd.DataFrame:
    """Regions with a peak in at least ``min_frac`` of ``samples`` (from each sample's own peaks)."""
    ps = [peaks[s][["chrom", "start", "end"]] for s in samples if s in peaks and len(peaks[s])]
    if not ps:
        return pd.DataFrame(columns=["chrom", "start", "end"])
    union = merge_intervals(pd.concat(ps, ignore_index=True))
    n = pd.Series(0, index=union.index)
    for p in ps:
        hit = overlaps(union, p)["a"].unique()
        n.loc[hit] += 1
    need = max(1, int(np.ceil(min_frac * len(ps))))
    return union[n >= need]


def organism_of_genes(ids) -> str:
    """Guess the organism from gene IDs or symbols (Ensembl prefixes, yeast systematic names)."""
    ids = [str(i) for i in list(ids)[:500]]
    if not ids:
        return ""
    frac = lambda f: sum(map(f, ids)) / len(ids)  # noqa: E731
    if frac(lambda x: x.startswith("ENSG")) > 0.5:
        return "Human"
    if frac(lambda x: x.startswith("ENSMUSG")) > 0.5:
        return "Mouse"
    if frac(lambda x: len(x) >= 7 and x[0] == "Y" and x[2] in "LR" and x[3:6].isdigit()) > 0.3:
        return "Yeast"
    up = frac(lambda x: x.isupper() and x[:1].isalpha())
    cap = frac(lambda x: x[:1].isupper() and x[1:].islower() and len(x) > 2)
    if up > 0.6:
        return "Human?"
    if cap > 0.6:
        return "Mouse?"
    return ""
