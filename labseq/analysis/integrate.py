"""Combining several datasets: chromatin with chromatin (shared regions) and chromatin with RNA (genes).

Peak-gene links, region overlaps, BETA-style activator/repressor prediction (Wang et al. 2013), ABC-style
enhancer-gene links (Fulco et al. 2019) and chromatin states from combinations of marks."""

from __future__ import annotations

import re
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


PEAK_CHOICES = {"sum": "All nearby peaks added together", "strongest": "Peak with the largest change", "nearest": "Peak nearest to the TSS",
                "promoter": "Strongest peak in the promoter (±2 kb)", "mean": "Mean of all linked peaks"}


def simes(p: np.ndarray) -> float:
    """One p-value for a group of tests (Simes 1986): is any of them changed?"""
    p = np.sort(np.asarray(p, float)[np.isfinite(np.asarray(p, float))])
    return float(min(1.0, (p * len(p) / np.arange(1, len(p) + 1)).min())) if len(p) else np.nan


def gene_changes(table: pd.DataFrame, links: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0,
                 how: str = "strongest") -> pd.DataFrame:
    """Per gene, the change of its linked peaks: lfc / padj of one peak (``how``, see PEAK_CHOICES; the mean gets the
    Simes p of all its peaks; "sum" needs the reads, see :func:`gene_test`, and falls back to the mean here), how many linked peaks went up / down, and that peak's id. Index = upper-case symbol."""
    how = "mean" if how == "sum" else how
    d = links.join(table[["log2FoldChange", "padj"]], on="peak", how="inner").dropna(subset=["log2FoldChange"])
    if d.empty:
        return pd.DataFrame(columns=["gene_name", "lfc", "padj", "n_peaks", "n_up", "n_down", "peak", "distance"])
    sig = (d["padj"] < alpha) & (d["log2FoldChange"].abs() >= lfc)
    d["up"] = sig & (d["log2FoldChange"] > 0)
    d["down"] = sig & (d["log2FoldChange"] < 0)
    d["abs"] = d["log2FoldChange"].abs()
    d["off"] = d["distance"].abs()
    if how == "promoter":
        d = d[d["off"] <= 2_000]
    order = d.sort_values(["off", "abs"], ascending=[True, False]) if how in ("nearest", "mean") else \
        d.sort_values("abs", ascending=False)
    best = order.drop_duplicates("sym").set_index("sym")
    if how == "mean" and len(d):
        g = d.groupby("sym")
        best["log2FoldChange"] = g["log2FoldChange"].mean()
        best["padj"] = g["padj"].apply(simes)
    agg = d.groupby("sym").agg(n_peaks=("peak", "size"), n_up=("up", "sum"), n_down=("down", "sum"))
    out = best[["gene_name", "log2FoldChange", "padj", "peak", "distance"]].rename(
        columns={"log2FoldChange": "lfc"}).join(agg)
    return out


def gene_test(res, cd, links: pd.DataFrame):
    """The comparison ``res`` repeated per gene: the reads of all regions linked to a gene are added up and tested as
    one (methylation: the reads of all its regions pooled). Several weak changes in the same direction count
    together, and a small peak no longer speaks for the gene. Returns a DEResult indexed by upper-case symbol, or
    None when the dataset has no counts."""
    from dataclasses import replace

    from labseq.analysis.deseq import DEResult, run_de

    lk = links[links["peak"].isin(res.table.index)]
    if lk.empty:
        return None
    names = lk.drop_duplicates("sym").set_index("sym")["gene_name"]
    s = res.settings
    if getattr(cd, "assay", "") == "meth":
        from labseq.analysis import methylation as MA
        from labseq.core import methylation as ME

        reg = cd.consensus.loc[lk["peak"].unique()]
        M, N, _ = ME.region_sums(cd, reg)
        meta = res.diagnostics.get("methylation", {})
        Mm, Nm, cols = ME.mark_counts(cd, meta.get("mark") or cd.marks()[0], M, N)
        at = reg.index.get_indexer(lk["peak"])
        ms, ns = (pd.DataFrame(np.asarray(x, float)[at], columns=cols).groupby(lk["sym"].to_numpy()).sum()
                  for x in (Mm, Nm))
        grp = cd.samples.loc[cols, s.factor].astype(str).to_numpy()
        use = np.isin(grp, [s.reference, s.target])
        t = MA.diff_test(ms.to_numpy()[:, use], ns.to_numpy()[:, use], grp[use] == s.target,
                         min_cov=int(meta.get("min_cov", 5)))
        t.index = ms.index
        t.insert(0, "gene_name", names.reindex(t.index))
        t["log2FoldChange"] = t["delta"]
        with np.errstate(invalid="ignore", divide="ignore"):
            pct = (ms / ns * 100).loc[:, use]
        return DEResult(s, t, pct, cd.samples.loc[pct.columns], label=res.label)
    if cd.counts is None or res.normalized is None:
        return None
    cols = [c for c in res.normalized.columns if c in cd.counts.columns]
    ids = res.normalized.index.intersection(cd.counts.index)
    lk = lk[lk["peak"].isin(cd.counts.index)]
    if not cols or lk.empty or not len(ids):
        return None
    # the size factors the comparison used, whatever the normalisation was
    sf = cd.counts.loc[ids, cols].sum() / res.normalized.loc[ids, cols].sum()
    sums = cd.counts.loc[lk["peak"], cols].groupby(lk["sym"].to_numpy()).sum()
    try:
        return run_de(sums, cd.samples.loc[cols], replace(s), names, size_factors=sf)
    except Exception:  # noqa: BLE001 - too few genes or samples for the model: the caller uses the mean change
        return None


def flipped(res):
    """The same comparison the other way round: B vs A instead of A vs B."""
    from dataclasses import replace

    s = replace(res.settings, reference=res.settings.target, target=res.settings.reference)
    t = res.table.copy()
    for c in ("log2FoldChange", "log2FoldChange_shrunk", "stat", "delta", "delta_vs_genome"):
        if c in t:
            t[c] = -t[c]
    swap = {"meth_ref": "meth_test", "meth_test": "meth_ref", "n_ref": "n_test", "n_test": "n_ref"}
    t = t.rename(columns={k: v for k, v in swap.items() if k in t})
    return replace(res, settings=s, table=t, label="")


def is_opposite(a, b) -> bool:
    """Do two comparisons test the same two groups in opposite directions?"""
    x, y = a.settings, b.settings
    if x.test != "wald" or y.test != "wald":
        return False
    return (str(x.target).lower(), str(x.reference).lower()) == (str(y.reference).lower(), str(y.target).lower())


def chance_overlap(calls: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Combinations of changes against chance. ``calls``: genes x datasets with 'up', 'down' or '' and missing where
    the dataset has no value. Only genes measured in every dataset count. Expected: the number if each dataset
    changed its share of genes independently of the others. Returns (table, number of genes)."""
    c = calls.dropna()
    n = len(c)
    if not n:
        return pd.DataFrame(columns=["combination", "datasets", "observed", "expected", "ratio"]), 0
    share = {d: c[d].value_counts(normalize=True) for d in c}
    rows = []
    for key, obs in c.value_counts().items():
        key = key if isinstance(key, tuple) else (key,)
        exp = n * float(np.prod([share[d][v] for d, v in zip(c.columns, key, strict=True)]))
        on = [f"{d} {v}" for d, v in zip(c.columns, key, strict=True) if v]
        rows.append((" + ".join(on) or "no change", len(on), int(obs), exp, obs / exp))
    out = pd.DataFrame(rows, columns=["combination", "datasets", "observed", "expected", "ratio"])
    return out.sort_values(["datasets", "observed"], ascending=False).reset_index(drop=True), n


def region_calls(changes: Mapping[str, tuple[pd.DataFrame, pd.Series]]) -> pd.DataFrame:
    """``changes``: dataset -> (all its tested regions, call per region). Regions of all datasets are merged where they
    overlap; per merged region and dataset 'up', 'down' or '' ('mixed' ones count as ''), missing where the dataset
    has no region there."""
    union = merge_intervals(pd.concat([r[["chrom", "start", "end"]] for r, _ in changes.values()], ignore_index=True))
    out = pd.DataFrame(index=union.index)
    for name, (reg, c) in changes.items():
        ov = overlaps(union, reg)
        v = c.reindex(ov["b"]).fillna("").to_numpy()
        up = set(ov["a"][v == "up"])
        down = set(ov["a"][v == "down"])
        col = pd.Series(np.nan, index=union.index, dtype=object)
        col[ov["a"].unique()] = ""
        col[list(up - down)] = "up"
        col[list(down - up)] = "down"
        out[name] = col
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


def fold_words(lfc: float, ref_mean: float, test_mean: float, ref: str, test: str, low: float = 5.0) -> str:
    """A fold change in words that hold up: with almost no reads in one group the ratio is arbitrary, so say where
    the signal is; very large folds are given as 'more than'."""
    up = lfc > 0
    if np.isfinite(ref_mean) and np.isfinite(test_mean):
        weak, strong, where = (ref_mean, test_mean, test) if up else (test_mean, ref_mean, ref)
        if weak < low <= strong:
            return f"only detected in {where}"
        if max(ref_mean, test_mean) < 2 * low:
            return f"{'up' if up else 'down'}, but on very few reads"
    f = 2 ** abs(lfc)
    return f"{'up' if up else 'down'} " + ("more than 100×" if f > 100 else f"{f:.1f}×")


def change_groups(calls: pd.DataFrame, meth: list[str], by: str = "agree", max_patterns: int = 6) -> pd.Series:
    """Label genes (rows) by their calls per dataset: whether the changed datasets agree (less methylation counts as
    up), or the exact pattern; rare patterns become "other"."""
    if by == "agree":
        signs = calls.replace({"up": 1, "down": -1, "": 0}).astype(float)
        signs[meth] = -signs[meth]
        n = (signs != 0).sum(axis=1)
        lab = np.select([n == 0, n == 1, signs.abs().sum(axis=1) == signs.sum(axis=1).abs()],
                        ["No significant change", "Changed in one dataset", "Datasets agree"], "Datasets disagree")
        order = ["Datasets agree", "Datasets disagree", "Changed in one dataset", "No significant change"]
        out = pd.Series(lab, index=calls.index)
        return out.iloc[np.argsort([order.index(v) for v in out], kind="stable")]
    arrow = {"up": "↑", "down": "↓"}
    out = calls.apply(lambda r: " ".join(f"{c}{arrow[v]}" for c, v in r.items() if v) or "none", axis=1)
    keep = list(out.value_counts().index[:max_patterns])
    out = out.where(out.isin(keep), "other")
    keep = [*(x for x in keep if x != "none"), "other", "none"]
    return out.iloc[np.argsort([keep.index(v) for v in out], kind="stable")]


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


BETA_P = 1e-3  # BETA's default cut-off for calling an activator / repressor


def regulatory_potential(regions: pd.DataFrame, genes: pd.DataFrame, distance: int = 100_000) -> pd.Series:
    """BETA regulatory potential per gene: sum over peaks within ``distance`` of the TSS of
    exp(-(0.5 + 4 * d / distance)) (Wang et al. 2013). Index = upper-case symbol."""
    links = rp_links(regions, genes, distance)
    if links.empty:
        return pd.Series(dtype=float)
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
    # ties (all genes without a region nearby) share one rank: the RNA table is sorted by p-value, so ranking them in
    # table order would put changed genes first and call any random set of regions "activator and repressor"
    rank = score.rank(ascending=False, method="average")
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
    act, rep = p["up"] < BETA_P, p["down"] < BETA_P
    fn = "activator and repressor" if act and rep else "activator" if act else "repressor" if rep else "unclear"
    return BetaResult(curves, p, fn, {k: len(v) for k, v in groups.items()})



def rp_links(regions: pd.DataFrame, genes: pd.DataFrame, distance: int = 100_000) -> pd.DataFrame:
    """Peak -> gene links within ``distance`` of the TSS with each peak's BETA weight
    exp(-(0.5 + 4 * d / distance))."""
    links = peak_gene_links(regions, genes, "window", distance)
    if links.empty:
        return links.assign(rp=[])
    links["rp"] = np.exp(-(0.5 + 4 * links["distance"].abs() / distance))
    return links


def beta_verdict(res: BetaResult, label: str) -> tuple[str, str]:
    """('Activator' / 'Repressor' / 'Both' / 'Unclear', one plain sentence)."""
    pu, pd_ = res.pvalues.get("up", np.nan), res.pvalues.get("down", np.nan)
    f = res.function
    if f == "activator":
        return "Activator", (f"Genes with more {label} regions nearby tend to go up (p = {pu:.1e}); down genes are "
                             f"{'also mildly enriched' if pd_ < 0.05 else 'not enriched'}.")
    if f == "repressor":
        return "Repressor", (f"Genes with more {label} regions nearby tend to go down (p = {pd_:.1e}); up genes are "
                             f"{'also mildly enriched' if pu < 0.05 else 'not enriched'}.")
    if f == "activator and repressor":
        which = "up" if pu < pd_ else "down"
        return "Both", (f"Genes near {label} regions go up (p = {pu:.1e}) and down (p = {pd_:.1e}) more than "
                        f"unchanged genes; the {which} side is stronger. Common for marks at many active genes.")
    return "Unclear", (f"Genes near {label} regions are not clearly more often up (p = {pu:.2g}) or down "
                       f"(p = {pd_:.2g}) than unchanged genes (cut-off p < {BETA_P:g}).")


def beta_permutation(rp: pd.Series, rna: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0, n: int = 200,
                     seed: int = 0) -> pd.DataFrame:
    """Robustness: shuffle which genes are up / down / unchanged ``n`` times and recompute the KS statistic.
    Empirical p = share of shuffles at least as extreme as the real data."""
    from scipy.stats import ks_2samp

    r = rna_by_symbol(rna)
    rank = rp.reindex(r.index).fillna(0.0).rank(ascending=False, method="average").to_numpy()
    c = call(r["log2FoldChange"], r["padj"].fillna(1), alpha, lfc).to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for k in ("up", "down"):
        a, b = rank[c == k], rank[c == ""]
        if len(a) < 5 or len(b) < 5:
            rows.append({"direction": k, "KS D": np.nan, "shuffled D (95th pct)": np.nan, "empirical p": np.nan})
            continue
        obs = ks_2samp(a, b, alternative="greater").statistic
        pool = np.concatenate([a, b])
        null = np.empty(n)
        for i in range(n):
            rng.shuffle(pool)
            null[i] = ks_2samp(pool[:len(a)], pool[len(a):], alternative="greater").statistic
        rows.append({"direction": k, "KS D": float(obs), "shuffled D (95th pct)": float(np.quantile(null, 0.95)),
                     "empirical p": float((1 + (null >= obs).sum()) / (n + 1))})
    return pd.DataFrame(rows)


def beta_direct_targets(links: pd.DataFrame, rna: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0,
                        function: str = "", peak_table: pd.DataFrame | None = None,
                        max_rank_product: float = 0.05) -> pd.DataFrame:
    """Direct target candidates as in BETA: changed genes ranked by the rank product of their regulatory-potential
    rank and their differential-expression rank (both as fractions; small = strong peak and strong change). Only
    the direction(s) the verdict supports; rank product <= ``max_rank_product``."""
    cols = ["gene", "direction", "RNA log2FC", "RNA padj", "regulatory potential", "regions", "closest (kb)",
            "strongest region", "region log2FC", "rank product"]
    if links.empty:
        return pd.DataFrame(columns=cols)
    r = rna_by_symbol(rna)
    rp = links.groupby("sym")["rp"].sum().reindex(r.index).fillna(0.0)
    n = len(r)
    rp_rank = rp.rank(ascending=False, method="average") / n
    c = call(r["log2FoldChange"], r["padj"].fillna(1), alpha, lfc)
    want = {"activator": ["up"], "repressor": ["down"]}.get(function, ["up", "down"])
    rows = []
    for d in want:
        sign = 1 if d == "up" else -1
        de_rank = (sign * r["log2FoldChange"] * -np.log10(r["padj"].fillna(1).clip(lower=1e-300))).rank(
            ascending=False, method="average") / n
        prod = rp_rank * de_rank
        ok = (c == d) & (rp > 0) & (prod <= max_rank_product)
        for sym in r.index[ok]:
            lk = links[links["sym"] == sym].sort_values("rp", ascending=False)
            best = lk.iloc[0]
            v = np.nan
            if peak_table is not None and best["peak"] in peak_table.index:
                v = float(peak_table.loc[best["peak"], "log2FoldChange"])
            rows.append({"gene": r.loc[sym, "gene_name"], "direction": d,
                         "RNA log2FC": float(r.loc[sym, "log2FoldChange"]), "RNA padj": float(r.loc[sym, "padj"]),
                         "regulatory potential": float(rp[sym]), "regions": len(lk),
                         "closest (kb)": float(lk["distance"].abs().min()) / 1000, "strongest region": best["peak"],
                         "region log2FC": v, "rank product": float(prod[sym])})
    return pd.DataFrame(rows, columns=cols).sort_values("rank product").reset_index(drop=True)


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


MIN_PAIRS = 8  # paired samples from which a correlation of an element with a gene means something


def link_correlation(links: pd.DataFrame, peak_values: pd.DataFrame, expr: pd.DataFrame,
                     sample_pairs: Mapping[str, str]) -> pd.Series:
    """(Below :data:`MIN_PAIRS` samples most links reach an r near 1 or -1 by chance.) Pearson r across paired samples between each linked peak's signal and its gene's expression.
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
         "Transcription factor", "DNA methylation", "Other"]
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
    if "METHYL" in m:
        return "METH"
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
                     learned: bool = False, covered: Mapping[str, Mapping[str, pd.DataFrame]] | None = None,
                     changed: Mapping[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """``present``: mark -> condition -> regions where the mark is present. Returns union regions with one
    ``state <condition>`` column per condition (standard names, or the plain combination when ``learned``).
    ``covered``: methylation layer -> condition -> regions where it was measured; other regions are labelled
    "no methylation data" instead of "unmethylated". ``changed``: mark -> regions where it changes significantly
    between the conditions. A mark that is called in one condition only, without such a change, sits near the peak
    caller's cut-off: it counts as present in both. Column ``unsure`` marks the regions where that happened."""
    # DNA methylation is a layer on the other marks' regions (methylated / unmethylated), not regions of its own
    layer = {m for m in present if mark_key(m) == "METH"}
    allr = pd.concat([r[["chrom", "start", "end"]] for m, c in present.items() if m not in layer for r in c.values()
                      if len(r)], ignore_index=True)
    union = merge_intervals(allr)
    conds = sorted({c for v in present.values() for c in v})
    prom = pd.Series(False, index=union.index)
    if genes is not None and len(genes):
        pl = peak_gene_links(union, genes, "promoter")
        prom.loc[pl["peak"].unique()] = True
    on_in = {(mark, c): union.index.isin(overlaps(union, by[c])["a"].unique()) if c in by and len(by[c])
             else np.zeros(len(union), bool) for mark, by in present.items() for c in conds}
    unsure = np.zeros(len(union), bool)
    for mark in present:
        if changed is None or mark not in changed:
            continue
        r = changed[mark]
        real = union.index.isin(overlaps(union, r)["a"].unique()) if len(r) else np.zeros(len(union), bool)
        any_ = np.any([on_in[mark, c] for c in conds], axis=0)
        all_ = np.all([on_in[mark, c] for c in conds], axis=0)
        doubt = any_ & ~all_ & ~real
        if mark in layer and covered:  # not measured in one condition is no change either way
            for c in conds:
                r = covered.get(mark, {}).get(c)
                if r is not None:
                    doubt &= union.index.isin(overlaps(union, r)["a"].unique()) if len(r) else False
        unsure |= doubt
        for c in conds:
            on_in[mark, c] = on_in[mark, c] | doubt
    for c in conds:
        have = {}
        for mark in present:
            have[mark] = on_in[mark, c]
            union[f"{mark} {c}"] = have[mark]
        known = np.zeros(len(union), bool)
        for m in layer:
            r = (covered or {}).get(m, {}).get(c)
            known |= True if r is None else union.index.isin(overlaps(union, r)["a"].unique() if len(r) else [])
        labels = []
        for i in range(len(union)):
            on = {mark_key(m) for m, v in have.items() if v[i] and m not in layer}
            if learned:
                labels.append(" + ".join(sorted(m for m, v in have.items() if v[i])) or "none")
            else:
                lab = state_label(on, bool(prom.iloc[i]))
                if layer and lab != "Quiet":
                    lab += (", methylated" if any(have[m][i] for m in layer) else
                            ", unmethylated" if known[i] else ", no methylation data")
                labels.append(lab)
        union[f"state {c}"] = labels
    union["promoter"] = prom.to_numpy()
    union["unsure"] = unsure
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


def tf_ranking(hits: pd.DataFrame, links: pd.DataFrame, rna: pd.DataFrame, alpha: float = 0.05, lfc: float = 1.0
               ) -> pd.DataFrame:
    """Do genes with a TF's motif in their changed peaks change more often than genes whose changed peaks lack it?
    Genes with more peaks have more motifs and also change more often, so genes are compared within groups with the
    same number of peaks (1, 2, 3 or more; Mantel-Haenszel test, one-sided). Index: tf; columns: genes (with the
    motif), changed (% of them), others (% changed without the motif), odds, pvalue, padj."""
    from scipy.stats import norm

    from labseq.analysis.methylation import bh

    r = rna_by_symbol(rna)
    c = call(r["log2FoldChange"], r["padj"].fillna(1), alpha, lfc)
    hits = pd.DataFrame(np.asarray(hits, dtype=bool), index=list(hits.index), columns=[str(x) for x in hits.columns])
    hits = hits.T.groupby(level=0, sort=False).any().T
    lk = links[links["sym"].isin(r.index) & links["peak"].isin(hits.index)]
    if lk.empty:
        return pd.DataFrame(columns=["genes", "changed", "others", "odds", "pvalue", "padj"])
    has = hits.loc[lk["peak"]].groupby(lk["sym"].to_numpy()).any()
    de = (c.reindex(has.index) != "").to_numpy()
    layer = lk.groupby("sym")["peak"].nunique().reindex(has.index).clip(upper=3).to_numpy()
    rows = []
    for tf in has.columns:
        m = has[tf].to_numpy()
        obs = exp = var = num = den = 0.0
        for k in np.unique(layer):
            w = layer == k
            n, n1, d1 = w.sum(), (w & m).sum(), (w & de).sum()
            a = (w & m & de).sum()
            if n < 2:
                continue
            obs, exp = obs + a, exp + n1 * d1 / n
            var += n1 * (n - n1) * d1 * (n - d1) / (n * n * (n - 1))
            num += a * (n - n1 - d1 + a) / n
            den += (n1 - a) * (d1 - a) / n
        p = float(norm.sf((obs - exp - 0.5) / np.sqrt(var))) if var > 0 else 1.0
        rows.append((tf, int(m.sum()), 100 * de[m].mean() if m.any() else np.nan,
                     100 * de[~m].mean() if (~m).any() else np.nan, num / den if den else np.inf if num else np.nan, p))
    out = pd.DataFrame(rows, columns=["tf", "genes", "changed", "others", "odds", "pvalue"]).set_index("tf")
    out["padj"] = bh(out["pvalue"].to_numpy())
    return out.sort_values(["pvalue", "genes"], ascending=[True, False])


def hub_table(edges: pd.DataFrame) -> pd.DataFrame:
    if edges.empty:
        return pd.DataFrame(columns=["tf", "targets", "up", "down"])
    h = edges.groupby("tf").agg(targets=("gene", "nunique"), up=("direction", lambda x: (x == "up").sum()),
                                down=("direction", lambda x: (x == "down").sum()))
    return h.sort_values("targets", ascending=False).reset_index()


# ---------------------------------------------------------------- TF network helpers
def tf_info(names, rna: pd.DataFrame, measured=None, min_count: float = 10.0) -> pd.DataFrame:
    """The TF genes behind motif names: ``symbol`` as written in the RNA-seq data (JASPAR mixes human and mouse
    names: ZNF395, Erg), their own ``lfc`` and mean normalised count ``base``, and ``status``: expressed, low (below
    ``min_count``, or removed as too low) or not measured. Dimers (A::B) count as low when one partner is low."""
    r = rna_by_symbol(rna)
    known = {str(g).upper(): str(g) for g in (measured if measured is not None else [])}
    rows = []
    for name in dict.fromkeys(map(str, names)):
        syms, base, lfcs, states = [], [], [], []
        for part in name.split("::"):
            up = part.upper()
            sym = next((x for x in (up, re.sub("^ZNF", "ZFP", up)) if x in r.index or x in known), None)
            if sym is None:
                syms.append(part)
                states.append("not measured")
            elif sym in r.index:
                syms.append(str(r.loc[sym, "gene_name"]))
                b = float(r.loc[sym].get("baseMean", np.nan))
                base.append(b)
                lfcs.append(float(r.loc[sym, "log2FoldChange"]))
                states.append("low" if b < min_count else "expressed")
            else:
                syms.append(known[sym])
                base.append(0.0)
                states.append("low")
        state = next(x for x in ("low", "not measured", "expressed") if x in states)
        rows.append((name, "::".join(syms), max(lfcs, key=abs) if lfcs else np.nan, min(base) if base else np.nan,
                     state))
    return pd.DataFrame(rows, columns=["tf", "symbol", "lfc", "base", "status"]).set_index("tf")


def group_similar_tfs(edges: pd.DataFrame, info: pd.DataFrame, family: dict[str, str],
                      min_shared: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One node per kind of motif: TFs of the same family with at least ``min_shared`` of their target genes in
    common (shared / all), or of any family with 80 % and at least 10 genes in common, cannot be told apart by their motif, so the best expressed one stands for them. A link
    keeps the largest number of peaks of any member. Returns the edges with the new TF names and a table with
    ``tf`` (node name), ``symbol``, ``similar`` (the other members), ``lfc``, ``base``, ``status`` and ``motif`` (the
    name of the member that stands for the group)."""
    cols = ["tf", "symbol", "similar", "lfc", "base", "status", "motif"]
    if edges.empty:
        return edges, pd.DataFrame(columns=cols)
    sets = {str(tf): set(g) for tf, g in edges.groupby("tf")["gene"]}
    # measured TFs first, best expressed on top
    order = sorted(sets, key=lambda t: (-np.nan_to_num(info["base"].get(t, np.nan), nan=-1.0), t))
    groups: list[list[str]] = []
    for tf in order:
        for g in groups:
            a, b = sets[g[0]], sets[tf]
            same = info["symbol"][tf] == info["symbol"][g[0]]
            fam = family.get(tf) and family.get(tf) == family.get(g[0])
            both = len(a & b) / max(len(a | b), 1)
            if same or (fam and both >= min_shared) or (both >= 0.8 and len(a & b) >= 10):
                g.append(tf)
                break
        else:
            groups.append([tf])
    rows, name_of = [], {}
    for g in groups:
        sym = info["symbol"][g[0]]
        other = [x for x in dict.fromkeys(info["symbol"][t] for t in g) if x != sym]
        node = f"{sym} +{len(other)}" if other else sym
        name_of.update(dict.fromkeys(g, node))
        rows.append((node, sym, ", ".join(other), *info.loc[g[0], ["lfc", "base", "status"]], g[0]))
    e = edges.assign(tf=edges["tf"].astype(str).map(name_of))
    keys = ["tf", "gene"] + (["dataset"] if "dataset" in e else [])
    e = e.sort_values("n_peaks", ascending=False, kind="stable").drop_duplicates(keys).sort_index()
    return e.reset_index(drop=True), pd.DataFrame(rows, columns=cols)


NET_TARGETS = {"both": "Up and down genes", "up": "Up genes only", "down": "Down genes only"}


def filter_edges(edges: pd.DataFrame, top_tfs: int | None = None, targets: str = "both", min_peaks: int = 1,
                 datasets=None, focus_tf: str | None = None, focus_gene: str | None = None,
                 order: list[str] | None = None) -> pd.DataFrame:
    """Subset of TF -> gene edges for drawing: target direction, minimum peaks per edge, datasets, the ``top_tfs``
    TFs that come first in ``order`` (without it: those with most targets), and an optional focus on one TF (its targets) or one gene (its TFs)."""
    e = edges
    if e.empty:
        return e
    if targets in ("up", "down"):
        e = e[e["direction"] == targets]
    e = e[e["n_peaks"] >= int(min_peaks)]
    if datasets is not None and "dataset" in e:
        e = e[e["dataset"].isin(list(datasets))]
    if focus_tf:
        e = e[e["tf"] == focus_tf]
    if focus_gene:
        e = e[e["gene"].astype(str).str.upper() == str(focus_gene).upper()]
    if top_tfs and not (focus_tf or focus_gene):
        n = e.groupby("tf")["gene"].nunique().sort_values(ascending=False)
        keep = [t for t in order if t in n.index][: int(top_tfs)] if order is not None else n.index[: int(top_tfs)]
        e = e[e["tf"].isin(keep)]
    return e.reset_index(drop=True)


def collapse_edges(edges: pd.DataFrame) -> pd.DataFrame:
    """One edge per TF-gene pair (several datasets add up their peaks)."""
    if edges.empty or "dataset" not in edges:
        return edges
    agg = edges.groupby(["tf", "gene"], sort=False).agg(n_peaks=("n_peaks", "sum"), rna_lfc=("rna_lfc", "first"),
                                                        direction=("direction", "first"),
                                                        dataset=("dataset", lambda x: ", ".join(dict.fromkeys(x))))
    return agg.reset_index()


def tf_modules(edges: pd.DataFrame, min_shared: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TFs that share targets: Jaccard similarity of their target sets, average-linkage clusters cut at
    1 - ``min_shared``. Returns (tf, module, targets, top partner) and the similarity matrix."""
    if edges.empty:
        return pd.DataFrame(columns=["tf", "module", "targets", "closest TF", "shared"]), pd.DataFrame()
    sets = {tf: set(g) for tf, g in edges.groupby("tf")["gene"]}
    tfs = sorted(sets, key=lambda t: -len(sets[t]))
    n = len(tfs)
    m = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = sets[tfs[i]], sets[tfs[j]]
            m[i, j] = m[j, i] = len(a & b) / max(len(a | b), 1)
    sim = pd.DataFrame(m, index=tfs, columns=tfs)
    if n == 1:
        labels = np.array([1])
    else:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        z = linkage(squareform(1 - m, checks=False), "average")
        labels = fcluster(z, 1 - float(min_shared), "distance")
    # number modules by size; singletons are "-"
    sizes = pd.Series(labels).value_counts()
    order = {lab: k + 1 for k, lab in enumerate(sizes[sizes > 1].index)}
    rows = []
    for i, tf in enumerate(tfs):
        other = m[i].copy()
        other[i] = -1
        j = int(np.argmax(other)) if n > 1 else i
        rows.append({"tf": tf, "module": f"M{order[labels[i]]}" if labels[i] in order else "-",
                     "targets": len(sets[tf]), "closest TF": tfs[j] if n > 1 else "",
                     "shared": len(sets[tf] & sets[tfs[j]]) if n > 1 else 0})
    out = pd.DataFrame(rows)
    out["_single"] = out["module"] == "-"
    out["_n"] = out["module"].str[1:].replace("", "0").astype(int)
    out = out.sort_values(["_single", "_n", "targets"], ascending=[True, True, False])
    return out.drop(columns=["_single", "_n"]).reset_index(drop=True), sim


def network_tables(edges: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Node and edge tables for Cytoscape (File > Import > Network / Table from file)."""
    if edges.empty:
        return pd.DataFrame(columns=["id", "type", "targets", "rna_lfc"]), edges
    deg = edges.groupby("tf")["gene"].nunique()
    g = edges.drop_duplicates("gene").set_index("gene")
    ntf = edges.groupby("gene")["tf"].nunique()
    nodes = pd.concat([
        pd.DataFrame({"id": deg.index, "type": "TF", "targets": deg.to_numpy(), "n_tfs": np.nan, "rna_lfc": np.nan,
                      "direction": ""}),
        pd.DataFrame({"id": g.index, "type": "gene", "targets": np.nan, "n_tfs": ntf.reindex(g.index).to_numpy(),
                      "rna_lfc": g["rna_lfc"].to_numpy(), "direction": g["direction"].to_numpy()}),
    ], ignore_index=True)
    e = edges.rename(columns={"tf": "source", "gene": "target"}).copy()
    e.insert(1, "interaction", "motif_in_linked_peak")
    return nodes, e


def to_sif(edges: pd.DataFrame) -> str:
    return "".join(f"{r.tf}\tregulates\t{r.gene}\n" for r in edges.itertuples(index=False))


def to_graphml(edges: pd.DataFrame) -> bytes:
    import io

    import networkx as nx

    nodes, e = network_tables(edges)
    g = nx.DiGraph()
    for r in nodes.itertuples(index=False):
        attrs = {"type": r.type, "direction": r.direction}
        for k in ("targets", "n_tfs", "rna_lfc"):
            v = getattr(r, k)
            if pd.notna(v):
                attrs[k] = float(v)
        g.add_node(str(r.id), **attrs)
    for r in e.itertuples(index=False):
        g.add_edge(str(r.source), str(r.target), n_peaks=int(r.n_peaks), interaction=r.interaction)
    buf = io.BytesIO()
    nx.write_graphml(g, buf)
    return buf.getvalue()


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
