"""Methylation-specific tools: heterogeneity, UMR / LMR / PMD segmentation (MethylSeekR-style), the mouse
multi-tissue epigenetic clock, imprinting control regions, CpG density and promoter classes, 5hmC ratios and
TET-target-like regions, motif sites and expression-stratified profiles.

All functions take a :class:`~labseq.core.methylation.MethData` and return plain tables for the pages and plots.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from labseq.analysis import methylation as MA
from labseq.core import methylation as ME
from labseq.core.io import InputError
from labseq.paths import data_dir

# --------------------------------------------------------------------------- per-CpG values


def _pooled(md: ME.MethData, mark: str, samples: list[str] | None = None, min_cov: int = 5
            ) -> tuple[np.ndarray, np.ndarray]:
    """Pooled fraction methylated per CpG over ``samples`` (of one mark) and pooled coverage."""
    M, N, names = ME.mark_counts(md, mark, md.meth, md.cov)
    if not names:
        raise InputError(f"No {ME.MARK_SHORT.get(mark, mark)} samples.")
    cols = [i for i, n in enumerate(names) if samples is None or n in samples]
    if not cols:
        raise InputError("None of the chosen samples has this mark.")
    m = M[:, cols].sum(axis=1).astype(float)
    n = N[:, cols].sum(axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(n >= min_cov, m / n, np.nan)
    return b, n


def group_samples(md: ME.MethData, mark: str, group: str, group_col: str = "group") -> list[str]:
    _M, _N, names = ME.mark_counts(md, mark, md.meth[:1], md.cov[:1])
    return [n for n in names if str(md.samples.loc[n, group_col]) == str(group)]


# --------------------------------------------------------------------------- heterogeneity


def binary_entropy(b: np.ndarray) -> np.ndarray:
    """0 for fully methylated or unmethylated CpGs, 1 for 50 %: how mixed the cells are at that CpG."""
    with np.errstate(invalid="ignore", divide="ignore"):
        h = -(b * np.log2(b) + (1 - b) * np.log2(1 - b))
    return np.where((b <= 0) | (b >= 1), 0.0, h)


def heterogeneity(md: ME.MethData, regions: pd.DataFrame, mark: str, min_cov: int = 5, min_cpg: int = 3
                  ) -> pd.DataFrame:
    """Per region and sample: mean CpG entropy (0 = uniform, 1 = half the cells methylated at every CpG).

    A CpG-level stand-in for read-level methylation entropy (Xie et al. 2011): high values mark mixed cell
    populations, allele-specific methylation or partially methylated regions."""
    M, N, names = ME.mark_counts(md, mark, md.meth, md.cov)
    if not names:
        raise InputError(f"No {ME.MARK_SHORT.get(mark, mark)} samples.")
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(N >= min_cov, M / N, np.nan)
    h = binary_entropy(b)
    ok = ~np.isnan(b)
    pos_all = md.cpg["pos"].to_numpy(np.int64)
    out = np.full((len(regions), len(names)), np.nan)
    rch = regions["chrom"].astype(str).to_numpy()
    rs, re_ = regions["start"].to_numpy(np.int64), regions["end"].to_numpy(np.int64)
    for c in pd.unique(rch):
        a, z = ME.site_index(md, c)
        if z <= a:
            continue
        sel = np.flatnonzero(rch == c)
        pos = pos_all[a:z]
        hs = np.vstack([np.zeros((1, len(names))), np.cumsum(np.nan_to_num(h[a:z]) * ok[a:z], axis=0)])
        ks = np.vstack([np.zeros((1, len(names))), np.cumsum(ok[a:z], axis=0)])
        lo, hi = np.searchsorted(pos, rs[sel]), np.searchsorted(pos, re_[sel])
        k = ks[hi] - ks[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[sel] = np.where(k >= min_cpg, (hs[hi] - hs[lo]) / k, np.nan)
    return pd.DataFrame(out, index=regions.index, columns=names)


def entropy_hist(md: ME.MethData, mark: str, min_cov: int = 5, bins: int = 20) -> pd.DataFrame:
    """Share of CpGs per entropy bin, per sample."""
    M, N, names = ME.mark_counts(md, mark, md.meth, md.cov)
    edges = np.linspace(0, 1, bins + 1)
    out = {}
    for j, s in enumerate(names):
        o = N[:, j] >= min_cov
        h = binary_entropy(M[o, j] / N[o, j])
        c = np.histogram(h, edges)[0]
        out[s] = c / max(c.sum(), 1) * 100
    return pd.DataFrame(out, index=np.round((edges[:-1] + edges[1:]) / 2, 3))


# --------------------------------------------------------------------------- UMR / LMR / PMD


@dataclass
class SegmentSettings:
    min_cov: int = 5
    low: float = 0.5  # below this (smoothed) fraction a CpG counts as low-methylated
    min_cpg: int = 4  # CpGs in a low-methylated region at least
    umr_cpg: int = 30  # UMR when it holds more CpGs than this (CpG-rich, usually promoters); else LMR (enhancers)
    pmd_window: int = 101  # CpGs per window for PMDs
    pmd_mean: float = 0.7  # windows with mean methylation below this…
    pmd_mixed: float = 0.4  # …and at least this share of intermediate CpGs (0.2-0.8) are PMD-like
    pmd_min_bp: int = 100_000


def segments(md: ME.MethData, mark: str = "total", samples: list[str] | None = None,
             st: SegmentSettings | None = None) -> pd.DataFrame:
    """Unmethylated regions (UMRs), low-methylated regions (LMRs) and partially methylated domains (PMDs), as in
    MethylSeekR (Burger et al. 2013): PMDs first (long stretches of intermediate methylation), then UMRs / LMRs
    outside them from runs of low-methylated CpGs.

    Returns chrom, start, end, type, n_cpg, meth (mean %), length."""
    st = st or SegmentSettings()
    b, _n = _pooled(md, mark, samples, st.min_cov)
    pos_all = md.cpg["pos"].to_numpy(np.int64)
    chroms = md.cpg["chrom"].astype(str).to_numpy()
    rows = []
    for c in pd.unique(chroms):
        a, z = ME.site_index(md, c)
        ok = ~np.isnan(b[a:z])
        if ok.sum() < st.min_cpg:
            continue
        pos = pos_all[a:z][ok]
        v = b[a:z][ok]
        # PMDs: windows of CpGs with low mean and many intermediate CpGs
        in_pmd = np.zeros(len(v), bool)
        w = st.pmd_window
        if len(v) >= w:
            k = np.ones(w) / w
            mean = np.convolve(v, k, "same")
            mixed = np.convolve(((v > 0.2) & (v < 0.8)).astype(float), k, "same")
            flag = (mean < st.pmd_mean) & (mixed >= st.pmd_mixed)
            for s0, e0 in _runs(flag):
                if pos[e0 - 1] - pos[s0] >= st.pmd_min_bp:
                    in_pmd[s0:e0] = True
                    rows.append((c, int(pos[s0]), int(pos[e0 - 1]) + 2, "PMD", e0 - s0, float(v[s0:e0].mean() * 100)))
        # UMR / LMR: runs of low CpGs (smoothed over 3 CpGs) outside PMDs
        sm = np.convolve(v, np.ones(3) / 3, "same")
        low = (sm < st.low) & ~in_pmd
        for s0, e0 in _runs(low):
            n = e0 - s0
            if n < st.min_cpg:
                continue
            kind = "UMR" if n > st.umr_cpg else "LMR"
            rows.append((c, int(pos[s0]), int(pos[e0 - 1]) + 2, kind, n, float(v[s0:e0].mean() * 100)))
    out = pd.DataFrame(rows, columns=["chrom", "start", "end", "type", "n_cpg", "meth"])
    out["length"] = out["end"] - out["start"]
    out.index = out["type"] + "_" + out["chrom"] + ":" + out["start"].astype(str)
    return out[~out.index.duplicated()]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def segment_counts(seg: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Number of segments per type for each sample / group (for the bar chart)."""
    return pd.DataFrame({k: v["type"].value_counts() for k, v in seg.items()}).fillna(0).astype(int).reindex(
        ["UMR", "LMR", "PMD"]).fillna(0).astype(int)


# --------------------------------------------------------------------------- epigenetic clock

CLOCK_FILE = "clocks/thompson2018_mm10.tsv"
CLOCK_NAME = "Thompson et al. 2018 multi-tissue clock (mouse, mm10)"


def clock_table() -> tuple[pd.DataFrame, float]:
    f = data_dir() / CLOCK_FILE
    inter = 0.0
    for line in f.read_text().splitlines():
        if line.startswith("# intercept"):
            inter = float(line.split("\t")[1])
    t = pd.read_csv(f, sep="\t", comment="#")
    return t, inter


def clock(md: ME.MethData, mark: str = "total", min_cov: int = 5) -> tuple[pd.DataFrame, dict]:
    """DNA methylation age (months) per sample with the mouse multi-tissue clock (582 CpGs).

    Missing clock CpGs are filled with the mean of the covered clock CpGs (as in Kerepesi et al. 2021). The
    clock was trained on bisulfite data (5mC + 5hmC), so use total-methylation samples (EM-seq / WGBS)."""
    t, inter = clock_table()
    build = (md.genome_build or "").lower()
    if build and build not in ("mm10", "grcm38"):
        raise InputError(f"The mouse clock uses mm10 coordinates and these data are {md.genome_build}. Convert the "
                         "coordinates (liftOver) or load the files aligned to mm10.")
    M, N, names = ME.mark_counts(md, mark, md.meth, md.cov)
    if not names:
        raise InputError(f"No {ME.MARK_SHORT.get(mark, mark)} samples.")
    key = pd.Series(np.arange(len(md.cpg)), index=md.cpg["chrom"].astype(str) + ":" + md.cpg["pos"].astype(str))
    key = key[~key.index.duplicated()]
    # our positions are the 0-based C on the + strand; the clock's are 1-based Cs on either strand
    plus = key.reindex(t["chrom"] + ":" + (t["pos"] - 1).astype(str)).to_numpy()
    minus = key.reindex(t["chrom"] + ":" + (t["pos"] - 2).astype(str)).to_numpy()
    row = np.where(~np.isnan(plus), plus, minus)
    have = ~np.isnan(row)
    w = t["weight"].to_numpy()
    out = []
    for j, s in enumerate(names):
        v = np.full(len(t), np.nan)
        r = row[have].astype(int)
        with np.errstate(invalid="ignore", divide="ignore"):
            v[have] = np.where(N[r, j] >= min_cov, M[r, j] / N[r, j], np.nan)
        n_ok = int((~np.isnan(v)).sum())
        fill = np.nanmean(v) if n_ok else np.nan
        age = inter + float(np.sum(w * np.where(np.isnan(v), fill, v))) if n_ok else np.nan
        out.append({"sample": s, "group": str(md.samples.loc[s, "group"]), "age (months)": age,
                    "clock CpGs covered": n_ok, "of": len(t)})
    res = pd.DataFrame(out).set_index("sample")
    return res, {"name": CLOCK_NAME, "n": len(t), "covered_any": int(have.sum())}


# --------------------------------------------------------------------------- imprinting

# Known mouse imprinting control regions (germline DMRs), placed relative to the gene they control so they work
# with any gene annotation / build. (anchor gene, from, to relative to its TSS in bp along the gene, methylated
# parental allele.) Positions are approximate (± 1 kb); the expected methylation in normal somatic tissue is
# about 50 % (one allele methylated).
ICRS = [
    ("H19 ICR", "H19", -4000, -2000, "paternal"),
    ("IG-DMR (Dlk1-Meg3)", "Meg3", -15000, -12000, "paternal"),
    ("Rasgrf1 DMR", "Rasgrf1", -32000, -29000, "paternal"),
    ("Snrpn DMR (PWS-IC)", "Snrpn", -1000, 1500, "maternal"),
    ("KvDMR1 (Kcnq1ot1)", "Kcnq1ot1", -1500, 1500, "maternal"),
    ("Peg3 DMR", "Peg3", -1500, 1500, "maternal"),
    ("Mest / Peg1 DMR", "Mest", -1500, 1500, "maternal"),
    ("Plagl1 / Zac1 DMR", "Plagl1", -1500, 1500, "maternal"),
    ("Nespas / Gnas DMR", "Nespas", -1500, 1500, "maternal"),
    ("Grb10 DMR", "Grb10", -1500, 1500, "maternal"),
    ("Airn / Igf2r region 2", "Airn", -1500, 1500, "maternal"),
    ("Peg10 / Sgce DMR", "Peg10", -1500, 1500, "maternal"),
    ("Impact DMR", "Impact", -1500, 1500, "maternal"),
    ("Zrsr1 / Commd1 DMR", "Zrsr1", -1500, 1500, "maternal"),
    ("Peg13 DMR", "Peg13", -1500, 1500, "maternal"),
    ("Nnat DMR", "Nnat", -1500, 1500, "maternal"),
    ("Slc38a4 DMR", "Slc38a4", -1500, 1500, "maternal"),
    ("Zdbf2 / Gpr1 DMR", "Gpr1", -1500, 1500, "paternal"),
]


def icr_regions(genes: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Coordinates of the ICRs whose anchor gene is in ``genes``; also the names not found."""
    g = genes.copy()
    g["sym"] = g["gene_name"].astype(str).str.upper()
    g = g.drop_duplicates("sym").set_index("sym")
    rows, missing = [], []
    for name, gene, a, b, origin in ICRS:
        if gene.upper() not in g.index:
            missing.append(name)
            continue
        r = g.loc[gene.upper()]
        if r["strand"] == "-":
            tss = int(r["end"])
            s, e = tss - b, tss - a
        else:
            tss = int(r["start"])
            s, e = tss + a, tss + b
        rows.append({"name": name, "chrom": str(r["chrom"]), "start": max(0, s), "end": e, "gene_name": gene,
                     "methylated allele": origin})
    out = pd.DataFrame(rows)
    if len(out):
        out.index = out["name"]
    return out, missing


def icr_levels(md: ME.MethData, mark: str = "total", min_cov: int = 5) -> tuple[pd.DataFrame, list[str]]:
    if md.genes is None:
        raise InputError("The imprinting panel needs gene models (choose the genome or a GTF on the Import page).")
    reg, missing = icr_regions(md.genes.genes)
    if reg.empty:
        return reg, missing
    lev = MA.region_levels(md, reg, mark, min_cov=min_cov, min_cpg=3)
    return reg.join(lev), missing


# --------------------------------------------------------------------------- CpG density, promoter classes


def seq_stats(seq: str) -> tuple[float, float]:
    """GC fraction and CpG observed / expected (Gardiner-Garden & Frommer) of a sequence."""
    s = seq.upper()
    n = max(len(s) - s.count("N"), 1)
    c, g, cg = s.count("C"), s.count("G"), s.count("CG")
    gc = (c + g) / n
    oe = cg * n / (c * g) if c and g else 0.0
    return gc, oe


def promoter_classes(md: ME.MethData, src=None, mark: str = "total", min_cov: int = 5,
                     window: tuple[int, int] = (-700, 500)) -> tuple[pd.DataFrame, str]:
    """High / intermediate / low CpG promoters (HCP / ICP / LCP, Weber et al. 2007) with % methylation per group.

    With the genome sequence (``src``, a motifs.Sequences): GC and CpG o/e of TSS −700 to +500 (HCP: o/e > 0.75
    and GC > 55 %; LCP: o/e < 0.48). Without it, CpG o/e is estimated from the CpGs in the data and a mouse-average
    GC of 42 % (method says which)."""
    if md.genes is None:
        raise InputError("Promoter classes need gene models (choose the genome or a GTF on the Import page).")
    prom = ME.promoters(md.genes.genes, up=-window[0], down=window[1])
    L = (prom["end"] - prom["start"]).to_numpy()
    gc = np.full(len(prom), np.nan)
    oe = np.full(len(prom), np.nan)
    how = "sequence"
    if src is not None:
        for i, (c, a, b) in enumerate(zip(prom["chrom"], prom["start"], prom["end"], strict=True)):
            s = src.fetch(str(c), int(a), int(b))
            if s:
                gc[i], oe[i] = seq_stats(s)
    if np.isnan(oe).all():
        how = "estimate"
        _M, _N, ncpg = ME.region_sums(md, prom)
        gc[:] = 0.42
        oe = ncpg / L / (0.21 * 0.21)
    cls = np.where((oe > 0.75) & (gc > 0.55), "HCP", np.where(oe < 0.48, "LCP", "ICP"))
    if how == "estimate":
        cls = np.where(oe > 0.75, "HCP", np.where(oe < 0.48, "LCP", "ICP"))
    out = prom.assign(gc=gc * 100, cpg_oe=oe, cls=cls)
    out = out[~np.isnan(out["cpg_oe"])]
    lev = MA.region_levels(md, out, mark, min_cov=min_cov, min_cpg=1)
    grp = md.samples.loc[lev.columns, "group"].astype(str)
    for g_ in pd.unique(grp):
        out[f"% {g_}"] = lev.loc[:, grp[grp == g_].index].mean(axis=1)
    return out, how


def density_vs_meth(md: ME.MethData, mark: str = "total", min_cov: int = 5, size: int = 1000) -> pd.DataFrame:
    """CpGs per 100 bp against % methylation of 1 kb windows (pooled over all samples of the mark)."""
    reg = ME.tiles(md, size, 1)
    lev = MA.region_levels(md, reg, mark, min_cov=min_cov, min_cpg=1)
    _M, _N, ncpg = ME.region_sums(md, reg)
    return pd.DataFrame({"density": ncpg / size * 100, "meth": lev.mean(axis=1).to_numpy()},
                        index=reg.index).dropna()


# --------------------------------------------------------------------------- 5hmC


def hmc_ratio(md: ME.MethData, regions: pd.DataFrame, min_cov: int = 5, min_cpg: int = 3,
              group_col: str = "group") -> pd.DataFrame:
    """Long table per region and group: % total, % 5hmC, % 5mC and 5hmC / total (the share of modified CpGs that
    are hydroxymethylated)."""
    j = MA.joint_levels(md, regions, group_col=group_col, min_cov=min_cov, min_cpg=min_cpg)
    out = []
    for g in pd.unique(md.samples[group_col].astype(str)):
        if f"{g} 5hmC" not in j or f"{g} total" not in j:
            continue
        d = pd.DataFrame({"total": j[f"{g} total"], "5hmC": j[f"{g} 5hmC"], "5mC": j[f"{g} 5mC"]})
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(d["total"] > 0, d["5hmC"] / d["total"], np.nan)
        out.append(d.assign(ratio=np.clip(r, 0, 1), group=g))
    if not out:
        raise InputError("5mC and 5hmC samples of the same groups are needed.")
    return pd.concat(out).dropna(subset=["total", "5hmC"])


def tet_like(j: pd.DataFrame, ref: str, min_hmc: float = 10.0, min_ratio: float = 0.3) -> pd.DataFrame:
    """TET-target-like regions: high 5hmC and a large 5hmC share in the reference group (actively oxidised)."""
    d = j[j["group"] == ref]
    return d[(d["5hmC"] >= min_hmc) & (d["ratio"] >= min_ratio)].sort_values("5hmC", ascending=False)


# --------------------------------------------------------------------------- expression strata


def expression_quintiles(expr: pd.Series, n: int = 5) -> pd.Series:
    """Gene symbol (upper case) -> 'Q1 (lowest)'… 'Q5 (highest)'; genes with no reads form 'not expressed'."""
    e = expr.groupby(expr.index.astype(str).str.upper()).max()
    on = e[e > 0]
    q = pd.qcut(on.rank(method="first"), n, labels=False) + 1
    lab = q.map(lambda k: f"Q{k}" + (" (lowest)" if k == 1 else " (highest)" if k == n else ""))
    return pd.concat([lab, pd.Series("not expressed", index=e.index[e <= 0])])


def stratified_metaplot(md: ME.MethData, genes: pd.DataFrame, strata: pd.Series, mark: str, bins: int = 30,
                        flank: int = 2000, max_per: int = 3000) -> pd.DataFrame:
    """Metaplot over gene bodies (TSS → TES) for each expression stratum (pooled over samples of ``mark``)."""
    g = genes.copy()
    g["sym"] = g["gene_name"].astype(str).str.upper()
    g["stratum"] = g["sym"].map(strata)
    g = g.dropna(subset=["stratum"])
    rows = []
    for s, sub in g.groupby("stratum"):
        if len(sub) > max_per:
            sub = sub.sample(max_per, random_state=0)
        reg = sub[["chrom", "start", "end"]]
        mp = MA.metaplot(md, reg, mark, scaled=True, flank=flank, bins=bins, strand=sub["strand"])
        mp = mp.groupby("position", as_index=False)["pct"].mean()
        rows.append(mp.assign(group=f"{s} ({len(sub):,})"))
    if not rows:
        raise InputError("No genes of the RNA-seq data were found in the gene models.")
    out = pd.concat(rows)
    order = sorted(out["group"].unique(), key=lambda x: (x.startswith("not"), x))
    out["group"] = pd.Categorical(out["group"], order, ordered=True)
    return out.sort_values(["group", "position"])


# --------------------------------------------------------------------------- motif sites

METH_SENSITIVE = {  # TF: how methylation of its site affects binding (Yin et al. 2017; Domcke et al. 2015)
    "CTCF": "blocked by methylation", "NRF1": "blocked by methylation", "YY1": "blocked by methylation",
    "MAX": "blocked by methylation", "MYC": "blocked by methylation", "E2F1": "blocked by methylation",
    "CREB1": "blocked by methylation", "ZFP57": "needs methylation", "KLF4": "prefers methylation",
    "CEBPB": "prefers methylation", "HOXB13": "prefers methylation", "POU5F1": "prefers methylation",
}


def motif_site_levels(md: ME.MethData, sites: pd.DataFrame, mark: str, min_cov: int = 5, flank: int = 0
                      ) -> pd.DataFrame:
    """% methylation of the CpGs inside each motif site (± flank) per sample (sites without a CpG are dropped)."""
    reg = sites[["chrom", "start", "end"]].copy()
    reg["start"] = (reg["start"] - flank).clip(lower=0)
    reg["end"] = reg["end"] + flank
    lev = MA.region_levels(md, reg, mark, min_cov=min_cov, min_cpg=1)
    return lev.dropna(how="all")
