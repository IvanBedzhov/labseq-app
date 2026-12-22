"""Peak sets: intervals, consensus peaks, overlaps between sets, annotation to genes."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- intervals


def sort_regions(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["chrom", "start", "end"], kind="mergesort")


def merge_regions(df: pd.DataFrame, gap: int = 0) -> pd.DataFrame:
    """Merge overlapping (or closer than ``gap``) intervals. Returns chrom, start, end, n (merged count)."""
    if df.empty:
        return pd.DataFrame(columns=["chrom", "start", "end", "n"])
    out = []
    for chrom, d in df.groupby("chrom", sort=True):
        s = d["start"].to_numpy()
        e = d["end"].to_numpy()
        o = np.argsort(s, kind="mergesort")
        s, e = s[o], e[o]
        run_end = np.maximum.accumulate(e)
        new = np.ones(len(s), bool)
        new[1:] = s[1:] > run_end[:-1] + gap
        gid = np.cumsum(new) - 1
        starts = s[new]
        ends = np.maximum.reduceat(e, np.flatnonzero(new))
        n = np.bincount(gid)
        out.append(pd.DataFrame({"chrom": chrom, "start": starts, "end": ends, "n": n}))
    return pd.concat(out, ignore_index=True)


def overlaps(a: pd.DataFrame, b: pd.DataFrame, min_overlap: int = 1) -> np.ndarray:
    """For each interval of ``a``: does it overlap any interval of ``b`` (by >= ``min_overlap`` bp)?"""
    hit = np.zeros(len(a), bool)
    if a.empty or b.empty:
        return hit
    a = a.reset_index(drop=True)
    bm = merge_regions(b[["chrom", "start", "end"]])
    for chrom, idx in a.groupby("chrom").groups.items():
        bb = bm[bm["chrom"] == chrom]
        if bb.empty:
            continue
        bs, be = bb["start"].to_numpy(), bb["end"].to_numpy()
        s = a.loc[idx, "start"].to_numpy()
        e = a.loc[idx, "end"].to_numpy()
        # candidate: last merged b interval starting before a's end
        j = np.searchsorted(bs, e, side="left") - 1
        ok = j >= 0
        jj = np.clip(j, 0, None)
        ov = np.minimum(e, be[jj]) - np.maximum(s, bs[jj])
        hit[np.asarray(idx)] = ok & (ov >= min_overlap)
    return hit


def overlap_index(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """For each row of ``a`` (by index), the index of one overlapping row of ``b`` (or NaN)."""
    out = pd.Series(np.nan, index=a.index, dtype=object)
    for chrom, d in a.groupby("chrom"):
        bb = b[b["chrom"] == chrom].sort_values("start")
        if bb.empty:
            continue
        bs, be = bb["start"].to_numpy(), bb["end"].to_numpy()
        bmax = np.maximum.accumulate(be)
        for i, s, e in zip(d.index, d["start"].to_numpy(), d["end"].to_numpy(), strict=True):
            j = np.searchsorted(bs, e) - 1
            while j >= 0 and bmax[j] > s:
                if be[j] > s:
                    out[i] = bb.index[j]
                    break
                j -= 1
    return out


def width(df: pd.DataFrame) -> pd.Series:
    return df["end"] - df["start"]


# --------------------------------------------------------------------------- consensus


def consensus_peaks(peaks: Mapping[str, pd.DataFrame], samples: pd.DataFrame | None = None, group_col: str = "group",
                    min_samples: int = 1, min_in_group: int = 1) -> pd.DataFrame:
    """Union of all samples' peaks, merged (like nf-core). Keeps peaks found in >= ``min_samples`` samples and
    in >= ``min_in_group`` replicates of one group (all of them in a smaller group). Columns: chrom, start,
    end, n_samples, samples, groups."""
    frames = [p[["chrom", "start", "end"]].assign(sample=s) for s, p in peaks.items() if len(p)]
    if not frames:
        return pd.DataFrame(columns=["chrom", "start", "end", "n_samples"])
    allp = pd.concat(frames, ignore_index=True)
    merged = merge_regions(allp)[["chrom", "start", "end"]]
    merged.index = [f"peak_{i + 1}" for i in range(len(merged))]
    merged.index.name = "peak_id"
    present = pd.DataFrame({s: overlaps(merged, p) for s, p in peaks.items()}, index=merged.index)
    merged["n_samples"] = present.sum(axis=1)
    merged["samples"] = present.apply(lambda r: ",".join(present.columns[r.to_numpy()]), axis=1)
    keep = merged["n_samples"] >= min_samples
    if samples is not None and group_col in samples.columns:
        grp = samples[group_col].astype(str).reindex(present.columns)
        per_group = present.T.groupby(grp.values).sum().T
        ok = per_group >= grp.value_counts().reindex(per_group.columns).clip(upper=min_in_group)
        merged["groups"] = ok.apply(lambda r: ",".join(ok.columns[r.to_numpy()]), axis=1)
        if min_in_group > 1:
            keep &= ok.any(axis=1)
    return merged[keep]


def presence(regions: pd.DataFrame, peaks: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """regions x samples: does the sample have a peak there?"""
    return pd.DataFrame({s: overlaps(regions, p) for s, p in peaks.items()}, index=regions.index)


def group_peak_sets(regions: pd.DataFrame, peaks: Mapping[str, pd.DataFrame], groups: pd.Series,
                    min_reps: int = 1) -> dict[str, set[str]]:
    """Consensus peak IDs found in >= ``min_reps`` replicates of each group."""
    pres = presence(regions, peaks)
    out = {}
    for g in sorted(groups.unique()):
        cols = [s for s in pres.columns if groups.get(s) == g]
        if cols:
            out[g] = set(pres.index[pres[cols].sum(axis=1) >= min(min_reps, len(cols))])
    return out


def unique_peaks(p: pd.DataFrame) -> pd.DataFrame:
    """One row per peak, at its strongest summit. MACS writes a peak with several summits
    (``--call-summits``) once per summit."""
    if not p.duplicated(["chrom", "start", "end"]).any():
        return p
    if "signal" in p.columns and p["signal"].notna().any():
        top = p.sort_values("signal", ascending=False, kind="stable").drop_duplicates(["chrom", "start", "end"])
        return p.loc[p.index.isin(top.index)] if p.index.is_unique else top
    return p.drop_duplicates(["chrom", "start", "end"])


def peak_stats(peaks: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Peaks per sample (each counted once, however many summits it has), widths and signal."""
    rows = []
    for s, p in peaks.items():
        p = unique_peaks(p)
        w = width(p)
        rows.append({"sample": s, "peaks": len(p), "median_width": float(w.median()) if len(p) else np.nan,
                     "total_bp": int(w.sum()), "mean_signal": float(p["signal"].mean()) if len(p) else np.nan})
    return pd.DataFrame(rows).set_index("sample")


# --------------------------------------------------------------------------- annotation

ANNOT_ORDER = ["Promoter (<=1 kb)", "Promoter (1-3 kb)", "5' UTR / first exon", "Exon", "Intron",
               "Downstream (<=3 kb)", "Distal intergenic"]


def nearest_tss(regions: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """Nearest TSS for each region (by its centre / summit). Distance is signed by gene strand
    (negative = upstream of the TSS)."""
    centre = ((regions["start"] + regions["end"]) // 2).to_numpy()
    if "summit_pos" in regions.columns:
        centre = np.where(regions["summit_pos"].notna(), regions["summit_pos"], centre).astype(int)
    out = pd.DataFrame(index=regions.index, columns=["nearest_gene", "gene_id", "distance_to_tss", "gene_strand"])
    out["distance_to_tss"] = np.nan
    for chrom, idx in regions.groupby("chrom").groups.items():
        g = genes[genes["chrom"] == chrom]
        if g.empty:
            continue
        g = g.sort_values("tss")
        t = g["tss"].to_numpy()
        pos = pd.Series(centre, index=regions.index).loc[idx].to_numpy()
        j = np.searchsorted(t, pos)
        left = np.clip(j - 1, 0, len(t) - 1)
        right = np.clip(j, 0, len(t) - 1)
        pick = np.where(np.abs(pos - t[left]) <= np.abs(t[right] - pos), left, right)
        d = pos - t[pick]
        strand = g["strand"].to_numpy()[pick]
        d = np.where(strand == "-", -d, d)
        out.loc[idx, "nearest_gene"] = g["gene_name"].to_numpy()[pick]
        out.loc[idx, "gene_id"] = g.index.to_numpy()[pick]
        out.loc[idx, "distance_to_tss"] = d
        out.loc[idx, "gene_strand"] = strand
    out["distance_to_tss"] = pd.to_numeric(out["distance_to_tss"])
    return out


def annotate(regions: pd.DataFrame, genes, promoter: int = 1000, promoter_far: int = 3000) -> pd.DataFrame:
    """ChIPseeker-style annotation: nearest gene, distance to its TSS and the genomic feature of the
    region centre (promoter / UTR+first exon / exon / intron / downstream / distal)."""
    near = nearest_tss(regions, genes.genes)
    centre = ((regions["start"] + regions["end"]) // 2)
    feat = pd.Series("Distal intergenic", index=regions.index, dtype=object)
    d = near["distance_to_tss"]
    ex = genes.exons
    body = pd.Series(False, index=regions.index)
    exon_hit = pd.Series(False, index=regions.index)
    first_exon = pd.Series(False, index=regions.index)
    downstream = pd.Series(False, index=regions.index)
    gg = genes.genes
    pts = pd.DataFrame({"chrom": regions["chrom"], "start": centre, "end": centre + 1}, index=regions.index)
    if len(gg):
        body = pd.Series(overlaps(pts, gg[["chrom", "start", "end"]].reset_index(drop=True)), index=regions.index)
        ds = gg.assign(start=np.where(gg["strand"] == "-", gg["start"] - 3000, gg["end"]),
                       end=np.where(gg["strand"] == "-", gg["start"], gg["end"] + 3000))
        ds["start"] = ds["start"].clip(lower=0)
        downstream = pd.Series(overlaps(pts, ds[["chrom", "start", "end"]].reset_index(drop=True)),
                               index=regions.index)
    if len(ex):
        exon_hit = pd.Series(overlaps(pts, ex[["chrom", "start", "end"]]), index=regions.index)
        e = ex.copy()
        e["rank"] = np.where(e["strand"] == "-", -e["end"], e["start"])
        first = e.sort_values("rank").groupby("transcript_id" if e["transcript_id"].ne("").any() else "gene_id").head(1)
        first_exon = pd.Series(overlaps(pts, first[["chrom", "start", "end"]]), index=regions.index)
    feat[downstream & ~body] = "Downstream (<=3 kb)"
    feat[body] = "Intron"
    feat[exon_hit] = "Exon"
    feat[first_exon] = "5' UTR / first exon"
    feat[d.abs() <= promoter_far] = "Promoter (1-3 kb)"
    feat[d.abs() <= promoter] = "Promoter (<=1 kb)"
    out = near.copy()
    out["feature"] = pd.Categorical(feat, categories=ANNOT_ORDER)
    return out


def feature_counts(ann: pd.DataFrame) -> pd.Series:
    return ann["feature"].value_counts().reindex(ANNOT_ORDER).fillna(0).astype(int)


TSS_BINS = [-np.inf, -100_000, -10_000, -5_000, -1_000, 0, 1_000, 5_000, 10_000, 100_000, np.inf]
TSS_LABELS = ["< -100 kb", "-100 to -10 kb", "-10 to -5 kb", "-5 to -1 kb", "-1 to 0 kb", "0 to 1 kb",
              "1 to 5 kb", "5 to 10 kb", "10 to 100 kb", "> 100 kb"]


def distance_bins(d: pd.Series) -> pd.Series:
    return pd.cut(d, TSS_BINS, labels=TSS_LABELS).value_counts().reindex(TSS_LABELS).fillna(0).astype(int)


def regions_to_bed(df: pd.DataFrame, name_col: str | None = None) -> str:
    cols = ["chrom", "start", "end"]
    d = df[cols].copy()
    d["name"] = df[name_col] if name_col and name_col in df.columns else df.index.astype(str)
    return d.to_csv(sep="\t", header=False, index=False)


def peak_label(df: pd.DataFrame) -> pd.Series:
    return df["chrom"].astype(str) + ":" + df["start"].astype(str) + "-" + df["end"].astype(str)
