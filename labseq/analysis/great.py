"""GREAT-style region enrichment (McLean et al. 2010) and peak-to-gene links."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from labseq.analysis.motifs import bh
from labseq.analysis.peaks import merge_regions


def regulatory_domains(genes: pd.DataFrame, chrom_sizes: Mapping[str, int] | None = None, upstream: int = 5000,
                       downstream: int = 1000, extension: int = 1_000_000, rule: str = "basal_plus_ext"
                       ) -> pd.DataFrame:
    """GREAT regulatory domains: a basal domain (``upstream``/``downstream`` of the TSS) extended up to
    ``extension`` in both directions until the nearest basal domains (``basal_plus_ext``), or the nearest
    TSSs (``two_nearest``), or a single fixed window (``one_nearest`` = basal only)."""
    g = genes.dropna(subset=["tss"]).copy()
    g = g[~g.index.duplicated()]
    out = []
    for chrom, d in g.groupby("chrom"):
        d = d.sort_values("tss")
        tss = d["tss"].to_numpy()
        plus = d["strand"].to_numpy() != "-"
        bs = np.where(plus, tss - upstream, tss - downstream).clip(min=0)
        be = np.where(plus, tss + downstream, tss + upstream)
        size = (chrom_sizes or {}).get(chrom, int(max(be.max(), d["end"].max()) + extension))
        if rule == "one_nearest":
            s, e = bs, be
        else:
            ref_left = np.r_[-np.inf, (be[:-1] if rule == "basal_plus_ext" else tss[:-1])]
            ref_right = np.r_[(bs[1:] if rule == "basal_plus_ext" else tss[1:]), np.inf]
            # extend to the previous basal domain end and next basal domain start, within the limit
            s = np.minimum(bs, np.maximum(tss - extension, np.maximum.accumulate(np.nan_to_num(ref_left,
                                                                                               neginf=0))))
            e = np.maximum(be, np.minimum(tss + extension, ref_right))
        e = np.minimum(e, size)
        out.append(pd.DataFrame({"chrom": chrom, "start": s.astype(int), "end": e.astype(int),
                                 "gene_name": d["gene_name"].to_numpy(), "gene_id": d.index.to_numpy(), "tss": tss}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["chrom", "start", "end", "gene_name"])


def region_genes(regions: pd.DataFrame, domains: pd.DataFrame) -> pd.DataFrame:
    """Each region (centre) with every gene whose regulatory domain contains it: columns region, gene_name, distance."""
    rows = []
    centre = ((regions["start"] + regions["end"]) // 2).to_numpy()
    for chrom, idx in regions.groupby("chrom").groups.items():
        d = domains[domains["chrom"] == chrom]
        if d.empty:
            continue
        ds, de = d["start"].to_numpy(), d["end"].to_numpy()
        names = d["gene_name"].to_numpy()
        tss_mid = d["tss"].to_numpy()
        pos = pd.Series(centre, index=regions.index).loc[idx]
        for rid, p in pos.items():
            hit = np.flatnonzero((ds <= p) & (de > p))
            for h in hit:
                rows.append((rid, names[h], int(p - tss_mid[h])))
    return pd.DataFrame(rows, columns=["region", "gene_name", "offset"])


@dataclass
class GreatResult:
    name: str
    table: pd.DataFrame
    links: pd.DataFrame  # region -> gene
    n_regions: int
    settings: dict


def great(regions: pd.DataFrame, genes: pd.DataFrame, gene_sets: Mapping[str, list[str]],
          chrom_sizes: Mapping[str, int], rule: str = "basal_plus_ext", extension: int = 1_000_000,
          min_genes: int = 3, max_genes: int = 2000, name: str = "", library: str = "",
          background: pd.DataFrame | None = None, chroms: set[str] | None = None) -> GreatResult:
    """Binomial test over genomic regions (GREAT) plus the hypergeometric test over genes.

    Without ``background`` the expected fraction of regions in a term's domains is the fraction of the
    genome they cover; with ``background`` regions (e.g. all consensus peaks) it is the fraction of background
    regions falling there (a test of the peak subset against all peaks). ``chroms``: the chromosomes the data cover;
    the others count neither as genome nor as genes, or every term with genes on the covered ones looks enriched."""
    from scipy.stats import binom, hypergeom

    if chroms:
        genes = genes[genes["chrom"].astype(str).isin(chroms | set(regions["chrom"].astype(str)))]
    dom = regulatory_domains(genes, chrom_sizes, extension=extension, rule=rule)
    dom["sym"] = dom["gene_name"].astype(str).str.upper()
    links = region_genes(regions, dom)
    links["sym"] = links["gene_name"].astype(str).str.upper()
    genome = float(sum(chrom_sizes[c] for c in dom["chrom"].unique() if c in chrom_sizes)) or float(
        (dom.groupby("chrom")["end"].max()).sum())
    n = len(regions)
    bg_links = None
    if background is not None:
        bg_links = region_genes(background, dom)
        bg_links["sym"] = bg_links["gene_name"].astype(str).str.upper()
    universe = set(dom["sym"])
    hit_genes = set(links["sym"])
    rows = []
    for term, gl in gene_sets.items():
        gs = {g.upper() for g in gl} & universe
        if not (min_genes <= len(gs) <= max_genes):
            continue
        k = links.loc[links["sym"].isin(gs), "region"].nunique()
        if bg_links is not None:
            p_t = bg_links.loc[bg_links["sym"].isin(gs), "region"].nunique() / max(len(background), 1)
        else:
            d = dom[dom["sym"].isin(gs)]
            cov = merge_regions(d[["chrom", "start", "end"]])
            p_t = float((cov["end"] - cov["start"]).sum()) / genome
        p_t = min(max(p_t, 1e-12), 1.0)
        pb = float(binom.sf(k - 1, n, p_t)) if k > 0 else 1.0
        kg = len(gs & hit_genes)
        ph = float(hypergeom.sf(kg - 1, len(universe), len(gs), len(hit_genes))) if kg > 0 else 1.0
        rows.append({"term": term, "regions_hit": int(k), "expected": n * p_t, "fold": k / (n * p_t),
                     "binom_p": pb, "genes_hit": kg, "term_genes": len(gs), "hyper_p": ph,
                     "genes": ";".join(sorted(gs & hit_genes))})
    t = pd.DataFrame(rows)
    if t.empty:
        return GreatResult(name, t, links, n, {"rule": rule, "library": library})
    t["binom_padj"] = bh(t["binom_p"].to_numpy())
    t["hyper_padj"] = bh(t["hyper_p"].to_numpy())
    t["neg_log10_padj"] = -np.log10(t["binom_padj"].clip(lower=1e-300))
    t = t.sort_values("binom_p").set_index("term")
    return GreatResult(name, t, links, n, {"rule": rule, "library": library, "extension": extension,
                                           "background": "peaks" if background is not None else "genome",
                                           "chromosomes": sorted(dom["chrom"].astype(str).unique())})


def as_ora_table(t: pd.DataFrame) -> pd.DataFrame:
    """GREAT results in the shape the GO plots expect (term, padj, n_overlap, overlap, gene_ratio, genes)."""
    out = pd.DataFrame({"term": t.index, "padj": t["binom_padj"].to_numpy(), "pvalue": t["binom_p"].to_numpy(),
                        "n_overlap": t["regions_hit"].to_numpy(),
                        "overlap": [f"{k}/{e:.0f} expected" for k, e in zip(t["regions_hit"], t["expected"],
                                                                            strict=True)],
                        "gene_ratio": (t["genes_hit"] / t["term_genes"].clip(lower=1)).to_numpy(),
                        "odds_ratio": t["fold"].to_numpy(), "genes": t["genes"].to_numpy()})
    return out


# --------------------------------------------------------------------------- RNA + chromatin


def link_peaks(table: pd.DataFrame, consensus: pd.DataFrame, max_distance: int = 50_000,
               how: str = "strongest") -> pd.DataFrame:
    """Per gene (nearest-TSS gene of each peak within ``max_distance``), one chromatin change: the peak with
    the strongest change (``strongest``), the promoter-most peak (``closest``) or the mean of all (``mean``).

    ``table``: a peak DE table (log2FoldChange, padj) indexed by peak ID; ``consensus`` must be annotated
    (nearest_gene, distance_to_tss). Returns gene_name, chrom_lfc, chrom_padj, n_peaks, peak."""
    d = table.join(consensus[["nearest_gene", "distance_to_tss"]], how="inner")
    d = d[d["distance_to_tss"].abs() <= max_distance].dropna(subset=["log2FoldChange", "nearest_gene"])
    d["sym"] = d["nearest_gene"].astype(str).str.upper()
    rows = []
    for sym, g in d.groupby("sym"):
        if how == "closest":
            r = g.loc[g["distance_to_tss"].abs().idxmin()]
            lfc, padj, pk = r["log2FoldChange"], r["padj"], r.name
        elif how == "mean":
            lfc, padj, pk = g["log2FoldChange"].mean(), g["padj"].min(), ",".join(map(str, g.index[:5]))
        else:
            r = g.loc[g["log2FoldChange"].abs().idxmax()]
            lfc, padj, pk = r["log2FoldChange"], r["padj"], r.name
        rows.append({"sym": sym, "gene": g["nearest_gene"].iloc[0], "chrom_lfc": lfc, "chrom_padj": padj,
                     "n_peaks": len(g), "peak": pk})
    return pd.DataFrame(rows).set_index("sym") if rows else pd.DataFrame(
        columns=["gene", "chrom_lfc", "chrom_padj", "n_peaks", "peak"])


def integrate(rna: pd.DataFrame, chrom_genes: pd.DataFrame, alpha: float = 0.05, lfc_rna: float = 1.0,
              lfc_chrom: float = 1.0) -> pd.DataFrame:
    """Join an RNA DE table with gene-level chromatin changes (from :func:`link_peaks`) on gene symbol.

    Columns follow :func:`labseq.analysis.compare.fc_table` (lfc_a = RNA, lfc_b = chromatin, category) so
    the fold-change scatter and quadrant tools can be used."""
    r = rna.dropna(subset=["log2FoldChange"]).copy()
    r["sym"] = r["gene_name"].astype(str).str.upper()
    r = r[~r["sym"].duplicated()].reset_index().set_index("sym")
    m = r[["gene_id" if "gene_id" in r.columns else r.columns[0], "gene_name", "log2FoldChange", "padj"]].join(
        chrom_genes, how="inner")
    m = m.rename(columns={"log2FoldChange": "lfc_a", "padj": "padj_a", "chrom_lfc": "lfc_b", "chrom_padj": "padj_b"})
    sa = (m["padj_a"] < alpha) & (m["lfc_a"].abs() >= lfc_rna)
    sb = (m["padj_b"] < alpha) & (m["lfc_b"].abs() >= lfc_chrom)
    m["category"] = np.select([sa & sb, sa, sb], ["Both", "First only", "Second only"], "Neither")
    m["quadrant"] = np.select(
        [sa & sb & (m["lfc_a"] > 0) & (m["lfc_b"] > 0), sa & sb & (m["lfc_a"] < 0) & (m["lfc_b"] < 0),
         sa & sb & (m["lfc_a"] > 0) & (m["lfc_b"] < 0), sa & sb & (m["lfc_a"] < 0) & (m["lfc_b"] > 0)],
        ["RNA up, chromatin up", "RNA down, chromatin down", "RNA up, chromatin down", "RNA down, chromatin up"],
        "")
    idcol = "gene_id" if "gene_id" in m.columns else m.columns[0]
    m = m.reset_index(drop=True).set_index(idcol)
    return m
