"""Transposable elements across the assays.

* RNA-seq: TE expression per subfamily, from a TEtranscripts / TEcount table, from BAM files (multi-mapping reads
  shared 1/NH between their positions, as TEtranscripts' multi mode) or from coverage bigWigs (an estimate), and
  DESeq2 per subfamily with size factors from the gene counts (as TEtranscripts does).
* ChIP / CUT&RUN / ATAC: enrichment of peaks (all, gained, lost) over TE subfamilies / families compared with the
  genome share of each (binomial test).
* Methylation: methylation per TE group, young vs old elements (divergence), full-length elements, Δ per group
  (quasi-binomial test on reads pooled over all elements of a group).
* Integrate: one table / heatmap per TE group across assays, and TEs near changed genes.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from labseq.analysis import methylation as MA
from labseq.core import methylation as ME
from labseq.core.io import InputError
from labseq.core.repeats import LEVELS, Repeats

# --------------------------------------------------------------------------- RNA: counts


def read_counts(src, name: str = "") -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """TE counts table -> (TE groups x samples, gene counts x samples or None).

    Accepts TEtranscripts / TEcount ``.cntTable`` (rows ``gene_id`` and ``subfamily:family:class``), featureCounts
    run on a TE GTF (Geneid = subfamily or ``subfamily:family:class``) or any table with TE names in the first
    column and samples in the others."""
    raw = src.read() if hasattr(src, "read") else Path(src).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        import gzip

        raw = gzip.decompress(raw)
    text = raw.decode(errors="replace")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="\t" if "\t" in lines[0] else ",", index_col=0)
    if {"Chr", "Start", "End", "Strand", "Length"} <= set(df.columns):  # featureCounts
        df = df.drop(columns=["Chr", "Start", "End", "Strand", "Length"])
    df = df.select_dtypes("number")
    if df.empty:
        raise InputError(f"{name or 'This file'}: no sample columns with numbers.")
    df.columns = [re.sub(r"(\.bam|\.sorted|Aligned\.sortedByCoord\.out|\.markdup)+$", "", Path(str(c)).name)
                  for c in df.columns]
    is_te = df.index.astype(str).str.count(":") >= 2
    if not is_te.any():  # plain subfamily names: everything is a TE
        return df.round().astype(int), None
    te = df[is_te].round().astype(int)
    genes = df[~is_te].round().astype(int)
    return te, genes if len(genes) else None


def split_name(names) -> pd.DataFrame:
    """'subfamily:family:class' -> columns name, family, cls."""
    p = pd.Series(names, index=names).astype(str).str.split(":", expand=True)
    while p.shape[1] < 3:
        p[p.shape[1]] = ""
    return pd.DataFrame({"name": p[0], "family": p[1], "cls": p[2]}, index=names)


def collapse(te: pd.DataFrame, level: str) -> pd.DataFrame:
    """Sum subfamily counts to families or classes (rows stay 'group:family:class', e.g. 'L1:L1:LINE')."""
    if level == "name":
        return te
    info = split_name(te.index)
    key = info[level] + ":" + (info["family"] if level == "family" else info["cls"]) + ":" + info["cls"]
    return te.groupby(key.to_numpy()).sum()


def size_factors(counts: pd.DataFrame) -> pd.Series:
    """DESeq2 median-of-ratios size factors (genes with reads in every sample)."""
    c = counts[(counts > 0).all(axis=1)].astype(float)
    if len(c) < 10:
        tot = counts.sum()
        return tot / np.exp(np.log(tot).mean())
    lg = np.log(c)
    ref = lg.mean(axis=1)
    return np.exp((lg.sub(ref, axis=0)).median())


def count_bam(path: str, rep: Repeats, unique_only: bool = False, min_mapq: int = 0, progress=None,
              max_reads: int | None = None) -> pd.Series:
    """Reads per TE subfamily in one BAM. A read placed at several positions (NH > 1) adds 1/NH at each; with
    ``unique_only`` such reads are skipped. Read pairs count once (first mate)."""
    from labseq.analysis.bam import Bam

    t = rep.table
    lab = (t["name"].astype(str) + ":" + t["family"].astype(str) + ":" + t["cls"].astype(str)).to_numpy()
    acc: dict[str, float] = {}
    n = 0
    with Bam(path) as b:
        for chrom, size in b.refs:
            if chrom not in rep._idx:
                continue
            for a in b.alignments(chrom, 0, size, min_mapq=min_mapq, skip_flags=0x4 | 0x200 | 0x400 | 0x80,
                                  max_reads=max_reads or 10**12):
                nh = a["tags"].get("NH", 1) or 1
                if unique_only and nh > 1:
                    continue
                k = rep.overlaps(chrom, a["pos"], a["end"])
                if len(k):
                    w = 1.0 / nh / len(k)
                    for i in k:
                        acc[lab[i]] = acc.get(lab[i], 0.0) + w
                n += 1
                if progress and n % 200_000 == 0:
                    progress(min(0.95, n / 3e7), f"{n:,} reads")
    return pd.Series(acc, dtype=float).round()


def count_bigwigs(bws: dict[str, list[str]], rep: Repeats, gene_counts: pd.DataFrame | None,
                  exons: pd.DataFrame | None, read_len: int = 100) -> pd.DataFrame:
    """Estimated reads per TE subfamily from coverage bigWigs (strand files summed). Without matching gene counts
    the signal is divided by the read length; with them, a per-sample factor (gene counts / signal over their exons)
    puts the estimate on the scale of the counts. Unique-read bigWigs miss most reads of young TEs."""
    import pybigtools

    t = rep.table
    lab = (t["name"].astype(str) + ":" + t["family"].astype(str) + ":" + t["cls"].astype(str))
    out = {}
    for sample, files in bws.items():
        te_sum = np.zeros(len(t))
        g_sum = None
        for f in files:
            bw = pybigtools.open(f)
            chroms = bw.chroms()
            for c, sub in t.groupby("chrom", observed=True):
                if str(c) not in chroms:
                    continue
                vals = bw.values(str(c), 0, int(chroms[str(c)]), fillna=0)
                cs = np.concatenate([[0.0], np.cumsum(vals)])
                te_sum[sub.index] += cs[np.minimum(sub["end"], len(vals))] - cs[np.minimum(sub["start"], len(vals))]
                if exons is not None and gene_counts is not None and sample in gene_counts:
                    e = exons[exons["chrom"].astype(str) == str(c)]
                    gs = pd.Series(cs[np.minimum(e["end"], len(vals))] - cs[np.minimum(e["start"], len(vals))],
                                   index=e.index).groupby(e["gene_id"]).sum()
                    g_sum = gs if g_sum is None else g_sum.add(gs, fill_value=0)
        k = 1.0 / read_len
        if g_sum is not None:
            both = pd.DataFrame({"s": g_sum, "c": gene_counts[sample].reindex(g_sum.index)}).dropna()
            both = both[(both["c"] > 100) & (both["s"] > 0)]
            if len(both) >= 20:
                k = float(np.median(both["c"] / both["s"]))
        out[sample] = pd.Series(te_sum * k).groupby(lab.to_numpy()).sum().round()
    return pd.DataFrame(out).fillna(0).astype(int)


def te_de(te: pd.DataFrame, samples: pd.DataFrame, settings, genes: pd.DataFrame | None = None, progress=None):
    """DESeq2 on TE groups, with size factors from the gene counts of the same samples when given."""
    from labseq.analysis.deseq import run_de

    cols = [c for c in te.columns if c in samples.index]
    if len(cols) < 2:
        raise InputError("The TE counts and the sample sheet have fewer than two samples in common. Check that the "
                         "column names match the sample names.")
    te = te[cols]
    sf = None
    if genes is not None and set(cols) <= set(genes.columns):
        sf = size_factors(genes[cols])
    names = pd.Series(te.index.astype(str).str.split(":").str[0], index=te.index)
    res = run_de(te, samples.loc[cols], settings, gene_names=names, progress=progress, size_factors=sf)
    res.log.append("Size factors from the gene counts (as TEtranscripts)." if sf is not None else
                   "Size factors from the TE counts themselves (no gene counts to go with them).")
    return res


def class_summary(res_table: pd.DataFrame, alpha: float, lfc: float) -> pd.DataFrame:
    """Up / down / unchanged TE groups per class (from a DE table indexed by subfamily:family:class)."""
    info = split_name(res_table.index)
    t = res_table.join(info, rsuffix="_te")
    sig = (t["padj"] < alpha) & (t["log2FoldChange"].abs() >= lfc)
    t["direction"] = np.where(sig & (t["log2FoldChange"] > 0), "up", np.where(sig, "down", "unchanged"))
    return t.groupby(["cls", "direction"]).size().unstack(fill_value=0)


# --------------------------------------------------------------------------- chromatin: peak enrichment


def peak_enrichment(rep: Repeats, regions: pd.DataFrame, level: str = "family", min_n: int = 5,
                    sizes: dict[str, int] | None = None, background: pd.DataFrame | None = None) -> pd.DataFrame:
    """Peaks whose centre falls in each TE group vs the share of the genome that group covers (binomial test).
    With ``background`` regions (e.g. all tested regions, for changed peaks or DMRs), the expected share is that of
    the background instead of the genome.

    Columns: group, class, peaks, expected, log2 obs/exp, pvalue, padj."""
    if regions is None or regions.empty:
        raise InputError("No regions to test.")
    chroms = set(rep.chroms)
    reg = regions[regions["chrom"].astype(str).isin(chroms)]
    if reg.empty:
        raise InputError("None of the peaks is on a chromosome of the RepeatMasker table (check the genome).")
    mid = ((reg["start"] + reg["end"]) // 2).astype(int)
    pts = pd.DataFrame({"chrom": reg["chrom"].astype(str), "start": mid, "end": mid + 1}, index=reg.index)
    lab = rep.assign(pts, level)
    n = len(pts)
    obs = lab[lab != ""].value_counts()
    if background is not None and len(background):
        bg = background[background["chrom"].astype(str).isin(chroms)]
        bmid = ((bg["start"] + bg["end"]) // 2).astype(int)
        blab = rep.assign(pd.DataFrame({"chrom": bg["chrom"].astype(str), "start": bmid, "end": bmid + 1}), level)
        frac = blab[blab != ""].value_counts() / max(len(bg), 1)
    else:
        sub = {c: s for c, s in (sizes or {}).items() if c in chroms} or None
        frac = rep.genome_fraction(level, sub)
    frac = frac[frac.index.isin(obs.index) | (frac > 0)]
    obs = obs.reindex(frac.index).fillna(0).astype(int)
    exp = frac * n
    with np.errstate(divide="ignore", invalid="ignore"):
        l2 = np.log2((obs + 0.5) / (exp + 0.5))
    p = np.array([stats.binomtest(int(o), n, min(max(f, 1e-12), 1)).pvalue for o, f in zip(obs, frac, strict=True)])
    cls = rep.table.groupby(rep.table[level].astype(str), observed=True)["cls"].first().astype(str)
    out = pd.DataFrame({"group": obs.index, "class": cls.reindex(obs.index).to_numpy(), "peaks": obs.to_numpy(),
                        "expected": exp.to_numpy(), "log2 obs/exp": l2.to_numpy(), "pvalue": p})
    out = out[(out["peaks"] >= min_n) | (out["expected"] >= min_n)]
    out["padj"] = MA.bh(out["pvalue"].to_numpy())
    return out.sort_values("pvalue").reset_index(drop=True)


def peak_te_fc(rep: Repeats, table: pd.DataFrame, level: str = "family", min_n: int = 5) -> pd.DataFrame:
    """Mean log2 fold change of the peaks (or DMRs) that sit in each TE group. ``padj``: do these peaks change
    differently from all other peaks (Mann-Whitney test, Benjamini-Hochberg)?"""
    reg = table.dropna(subset=["log2FoldChange"])
    lab = rep.assign(reg, level)
    d = pd.DataFrame({"group": lab, "lfc": reg["log2FoldChange"]})
    d = d[d["group"] != ""]
    g = d.groupby("group")["lfc"].agg(["mean", "size"])
    g = g[g["size"] >= min_n].rename(columns={"mean": "mean change", "size": "regions"})
    allv, of = reg["log2FoldChange"].to_numpy(float), lab.to_numpy()
    p = [stats.mannwhitneyu(allv[of == n], allv[of != n]).pvalue if (of != n).any() else np.nan for n in g.index]
    g["pvalue"] = p
    g["padj"] = MA.bh(np.asarray(p, float)) if len(p) else []
    return g


# --------------------------------------------------------------------------- methylation


def element_regions(rep: Repeats, groups: list[str] | None = None, level: str = "name",
                    full_length: bool = False, min_cons: float = 0.8) -> pd.DataFrame:
    t = rep.table
    m = np.ones(len(t), bool)
    if groups:
        m &= t[level].astype(str).isin(groups).to_numpy()
    if full_length:
        m &= (t["cons_frac"].fillna(0) >= min_cons).to_numpy()
    sub = t[m]
    out = sub[["chrom", "start", "end", "strand", "name", "family", "cls", "div"]].copy()
    out["chrom"] = out["chrom"].astype(str)
    out.index = "te_" + sub.index.astype(str)
    return out


def meth_by_group(md: ME.MethData, rep: Repeats, mark: str, level: str = "family", min_cov: int = 5,
                  min_elements: int = 20, groups: list[str] | None = None) -> pd.DataFrame:
    """Pooled % methylation of all elements of each TE group per sample (reads summed over elements).

    Long table: group, class, sample, condition, pct, elements (with data)."""
    reg = element_regions(rep, groups, level)
    reg = reg[reg["chrom"].isin(set(md.cpg["chrom"].astype(str)))]
    if reg.empty:
        raise InputError("No TE is on a chromosome of the methylation data (check the genome).")
    M, N, ncpg = ME.region_sums(md, reg)
    Mm, Nm, names = ME.mark_counts(md, mark, M, N)
    keep = ncpg > 0
    lab = reg[level].astype(str).to_numpy()[keep]
    Mm, Nm = Mm[keep], Nm[keep]
    rows = []
    for g in pd.unique(lab):
        sel = lab == g
        if sel.sum() < min_elements:
            continue
        cls = str(reg.loc[reg[level].astype(str) == g, "cls"].iloc[0])
        for j, s in enumerate(names):
            n = Nm[sel, j].sum()
            if n >= min_cov:
                rows.append({"group": g, "class": cls, "sample": s,
                             "condition": str(md.samples.loc[s, "group"]), "pct": Mm[sel, j].sum() / n * 100,
                             "elements": int((Nm[sel, j] > 0).sum())})
    return pd.DataFrame(rows)


def meth_diff_by_group(md: ME.MethData, rep: Repeats, mark: str, ref: str, test: str, level: str = "family",
                       min_elements: int = 20, group_col: str = "group") -> pd.DataFrame:
    """Δ methylation (test − ref) of each TE group: reads pooled over its elements per sample, quasi-binomial test
    across replicates (as for DMRs)."""
    reg = element_regions(rep, None, level)
    reg = reg[reg["chrom"].isin(set(md.cpg["chrom"].astype(str)))]
    M, N, ncpg = ME.region_sums(md, reg)
    Mm, Nm, names = ME.mark_counts(md, mark, M, N)
    grp = md.samples.loc[names, group_col].astype(str).to_numpy()
    use = np.isin(grp, [ref, test])
    if (grp == ref).sum() < 1 or (grp == test).sum() < 1:
        raise InputError(f"Both groups ({ref}, {test}) need samples with this mark.")
    lab = reg[level].astype(str).to_numpy()
    df_m = pd.DataFrame(Mm[:, use]).groupby(lab).sum()
    df_n = pd.DataFrame(Nm[:, use]).groupby(lab).sum()
    n_el = pd.Series(ncpg > 0).groupby(lab).sum()
    keep = n_el[n_el >= min_elements].index
    df_m, df_n = df_m.loc[keep], df_n.loc[keep]
    t = MA.diff_test(df_m.to_numpy(), df_n.to_numpy(), grp[use] == test, min_cov=10)
    t.index = df_m.index
    cls = reg.groupby(level)["cls"].first().astype(str)
    t["class"] = cls.reindex(t.index)
    t["elements"] = n_el.reindex(t.index)
    return t.sort_values("pvalue")


def genome_change(md: ME.MethData, mark: str, ref: str, test: str, group_col: str = "group") -> float:
    """Δ methylation (test − ref, percentage points) of all CpGs together: mean of the samples' overall levels."""
    M, N, names = ME.mark_counts(md, mark, md.meth, md.cov)
    pct = np.asarray(M, float).sum(axis=0) / np.maximum(np.asarray(N, float).sum(axis=0), 1) * 100
    grp = md.samples.loc[names, group_col].astype(str).to_numpy()
    return float(pct[grp == test].mean() - pct[grp == ref].mean())


def age_table(md: ME.MethData, rep: Repeats, groups: list[str], mark: str, level: str = "name",
              min_cov: int = 5, bins=(0, 2, 4, 6, 8, 10, 15, 20, 30, 50)) -> pd.DataFrame:
    """% methylation per condition and divergence bin (younger = lower divergence) for the chosen TE groups."""
    reg = element_regions(rep, groups, level)
    reg = reg.dropna(subset=["div"])
    if reg.empty:
        raise InputError("These TEs have no divergence values (needs the RepeatMasker table, not a plain BED).")
    M, N, _ = ME.region_sums(md, reg)
    Mm, Nm, names = ME.mark_counts(md, mark, M, N)
    reg["age"] = pd.cut(reg["div"], list(bins), include_lowest=True).astype(str)
    rows = []
    cond = md.samples.loc[names, "group"].astype(str)
    for g in reg[level].astype(str).unique():
        for a in reg["age"].unique():
            sel = ((reg[level].astype(str) == g) & (reg["age"] == a)).to_numpy()
            if sel.sum() < 3:
                continue
            for cnd in cond.unique():
                cols = [j for j, s in enumerate(names) if cond[s] == cnd]
                n = Nm[sel][:, cols].sum()
                if n >= min_cov:
                    rows.append({"group": g, "divergence": a, "condition": cnd,
                                 "pct": Mm[sel][:, cols].sum() / n * 100, "elements": int(sel.sum()),
                                 "div_mid": float(reg.loc[sel, "div"].median())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- integration


def te_near_genes(rep: Repeats, genes: pd.DataFrame, gene_ids, level: str = "family", window: int = 10_000,
                  groups: list[str] | None = None) -> pd.DataFrame:
    """TEs within ``window`` bp of the TSS of the given genes: gene, TE group, distance."""
    g = genes.loc[genes.index.intersection(list(gene_ids))]
    rows = []
    lab = rep.table[level].astype(str).to_numpy()
    name = rep.table["name"].astype(str).to_numpy()
    for gid, r in g.iterrows():
        tss = int(r["end"]) if r["strand"] == "-" else int(r["start"])
        k = rep.overlaps(str(r["chrom"]), tss - window, tss + window)
        for i in k:
            if groups and lab[i] not in groups:
                continue
            mid = (rep.table["start"].iat[i] + rep.table["end"].iat[i]) // 2
            d = int(mid - tss) * (-1 if r["strand"] == "-" else 1)
            rows.append({"gene_id": gid, "gene": r["gene_name"], "TE": name[i], LEVELS[level]: lab[i],
                         "distance to TSS": d, "chrom": str(r["chrom"]),
                         "start": int(rep.table["start"].iat[i]), "end": int(rep.table["end"].iat[i])})
    return pd.DataFrame(rows)


def near_gene_enrichment(rep: Repeats, genes: pd.DataFrame, changed, background, level: str = "family",
                         window: int = 10_000, min_n: int = 5) -> pd.DataFrame:
    """Do changed genes have more TEs of a group near their TSS than the other expressed genes? (Fisher's test)"""
    a = te_near_genes(rep, genes, changed, level, window)
    b = te_near_genes(rep, genes, background, level, window)
    n_ch, n_bg = len(set(changed) & set(genes.index)), len(set(background) & set(genes.index))
    col = LEVELS[level]
    rows = []
    for grp in sorted(set(a.get(col, [])) | set(b.get(col, []))):
        x = a[a[col] == grp]["gene_id"].nunique() if len(a) else 0
        y = b[b[col] == grp]["gene_id"].nunique() if len(b) else 0
        if x + y < min_n:
            continue
        odds, p = stats.fisher_exact([[x, n_ch - x], [y, n_bg - y]], alternative="greater")
        rows.append({col: grp, "changed genes with it": x, "of": n_ch, "other genes with it": y, "of other": n_bg,
                     "odds ratio": odds, "pvalue": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["padj"] = MA.bh(out["pvalue"].to_numpy())
        out = out.sort_values("pvalue")
    return out
