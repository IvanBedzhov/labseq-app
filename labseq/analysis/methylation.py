"""Methylation statistics: differential methylation (DMCs, DMRs, region tests), 5mC / 5hmC states, profiles.

Differential methylation follows methylKit's logistic regression with over-dispersion correction (McCullagh &
Nelder scaling, as ``calculateDiffMeth(overdispersion="MN")``), written out in closed form so it runs on millions
of CpGs at once:

* per CpG or region, the methylated and total reads of each sample; groups are pooled (the binomial MLE)
* the change is a Wald test of the logit difference between the groups, its variance scaled by the Pearson
  dispersion of the replicates (floored at 1), so replicates that disagree give larger p-values
* Benjamini-Hochberg FDR; the effect size is Δ methylation in percentage points (test − reference)

DMRs are merged from significant CpGs in the same direction (at most ``gap`` bp apart, at least ``min_cpg``
CpGs) and tested again as one region, the way DSS ``callDMR`` and methylKit tiling are used in practice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from labseq.analysis.deseq import DEResult, DESettings
from labseq.core import methylation as ME
from labseq.core.io import InputError


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    n = len(q)
    if not n:
        return out
    o = np.argsort(q)
    r = q[o] * n / np.arange(1, n + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    res = np.empty(n)
    res[o] = np.clip(r, 0, 1)
    out[ok] = res
    return out


@dataclass
class TestOut:
    table: pd.DataFrame
    beta: pd.DataFrame  # % methylation per row and sample used
    log: list[str] = field(default_factory=list)


def diff_test(M: np.ndarray, N: np.ndarray, is_test: np.ndarray, min_cov: int = 5, min_per_group: int = 1
              ) -> pd.DataFrame:
    """Quasi-binomial Wald test per row: pooled % per group, Δ (pp), dispersion, p-value (see module doc)."""
    M = np.asarray(M, dtype=float)
    N = np.asarray(N, dtype=float)
    ok = N >= min_cov
    Mg = np.where(ok, M, 0.0)
    Ng = np.where(ok, N, 0.0)
    t, r = is_test, ~is_test
    n_t, n_r = ok[:, t].sum(axis=1), ok[:, r].sum(axis=1)
    m1, c1 = Mg[:, t].sum(axis=1), Ng[:, t].sum(axis=1)
    m0, c0 = Mg[:, r].sum(axis=1), Ng[:, r].sum(axis=1)
    keep = (n_t >= min_per_group) & (n_r >= min_per_group)
    with np.errstate(invalid="ignore", divide="ignore"):
        p1 = m1 / c1
        p0 = m0 / c0
        # 0.5 pseudo-reads so fully (un)methylated groups get finite logits
        q1 = (m1 + 0.5) / (c1 + 1)
        q0 = (m0 + 0.5) / (c0 + 1)
        v = 1 / (c1 * q1 * (1 - q1)) + 1 / (c0 * q0 * (1 - q0))
        # Pearson dispersion over the samples, k - 2 degrees of freedom
        exp = np.where(t[None, :], q1[:, None], q0[:, None])
        x2 = np.where(ok, (Mg - Ng * exp) ** 2 / (Ng * exp * (1 - exp)), 0.0).sum(axis=1)
        df_ = n_t + n_r - 2
        phi = np.where(df_ > 0, np.maximum(x2 / np.maximum(df_, 1), 1.0), 1.0)
        z = (np.log(q1 / (1 - q1)) - np.log(q0 / (1 - q0))) / np.sqrt(phi * v)
    p = 2 * stats.norm.sf(np.abs(z))
    p[~keep | ~np.isfinite(z)] = np.nan
    out = pd.DataFrame({"meth_ref": p0 * 100, "meth_test": p1 * 100, "delta": (p1 - p0) * 100,
                        "coverage": (c0 + c1) / np.maximum(n_t + n_r, 1), "n_test": n_t, "n_ref": n_r,
                        "dispersion": phi, "pvalue": p})
    out.loc[~keep, ["delta"]] = np.nan
    out["padj"] = bh(out["pvalue"].to_numpy())
    return out


def _settings(group_col: str, ref: str, test: str, alpha: float, delta: float) -> DESettings:
    return DESettings(group_col, ref, test, alpha=alpha, lfc_threshold=delta, shrink=False, engine="methylation",
                      independent_filter=False)


def _result(md: ME.MethData, table: pd.DataFrame, regions: pd.DataFrame, beta: pd.DataFrame, samples: list[str],
            s: DESettings, label: str, log: list[str], meta: dict) -> DEResult:
    t = table.copy()
    t.index = regions.index
    for c in ("chrom", "start", "end"):
        t[c] = regions[c].to_numpy()
    if "gene_name" in regions:
        t["gene_name"] = regions["gene_name"].fillna("").astype(str).to_numpy()
        t["gene_name"] = np.where(t["gene_name"] == "", t.index, t["gene_name"])
    else:
        t["gene_name"] = t.index
    # the columns other pages read: log2FoldChange holds Δ methylation (percentage points) for methylation
    t["log2FoldChange"] = t["delta"]
    t["baseMean"] = t["coverage"]
    t = t[["gene_name", "chrom", "start", "end", "n_cpg", "meth_ref", "meth_test", "delta", "log2FoldChange",
           "baseMean", "coverage", "n_ref", "n_test", "dispersion", "pvalue", "padj"]]
    b = beta.copy()
    b.index = regions.index
    sm = md.samples.loc[samples].copy()
    res = DEResult(s, t, b, sm, log=log, label=label, diagnostics={"methylation": meta})
    return res


def region_test(md: ME.MethData, regions: pd.DataFrame, mark: str, group_col: str, ref: str, test: str,
                min_cov: int = 5, min_cpg: int = 3, alpha: float = 0.05, delta: float = 10.0,
                level: str = "") -> DEResult:
    """Differential methylation of regions (promoters, CpG islands, windows, peaks…) between two groups."""
    M, N, ncpg = ME.region_sums(md, regions)
    Mm, Nm, names = ME.mark_counts(md, mark, M, N)
    if not names:
        raise InputError(f"No {ME.MARK_SHORT.get(mark, mark)} samples in this dataset.")
    grp = md.samples.loc[names, group_col].astype(str)
    is_t = (grp == test).to_numpy()
    is_r = (grp == ref).to_numpy()
    if not is_t.any() or not is_r.any():
        raise InputError(f"Both groups need {ME.MARK_SHORT.get(mark, mark)} samples: {test} has {int(is_t.sum())}, "
                         f"{ref} has {int(is_r.sum())}.")
    use = is_t | is_r
    Mm, Nm, names = Mm[:, use], Nm[:, use], [n for n, u in zip(names, use, strict=True) if u]
    is_t = is_t[use]
    enough = ncpg >= min_cpg
    tab = diff_test(Mm[enough], Nm[enough], is_t, min_cov=min_cov)
    tab["n_cpg"] = ncpg[enough]
    reg = regions[enough]
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(Nm[enough] >= min_cov, Mm[enough] / Nm[enough] * 100, np.nan)
    beta = pd.DataFrame(b, columns=names)
    tested = int(tab["pvalue"].notna().sum())
    log = [f"{len(regions):,} regions, {int(enough.sum()):,} with ≥ {min_cpg} CpGs; {tested:,} tested (≥ {min_cov} "
           f"reads in ≥ 1 sample per group). Left out: {len(regions) - tested:,} with too few CpGs or reads."]
    reps = min(int(is_t.sum()), int((~is_t).sum()))
    if reps < 2:
        log.append("Fewer than two replicates in a group: p-values can't account for differences between "
                   "animals, so treat them as a ranking.")
    s = _settings(group_col, ref, test, alpha, delta)
    lab = f"{ME.MARK_SHORT.get(mark, mark)} {test} vs {ref}" + (f" ({level})" if level else "")
    meta = {"mark": mark, "level": level, "min_cov": min_cov, "min_cpg": min_cpg, "kind": "regions"}
    return _result(md, tab, reg, beta, names, s, lab, log, meta)


def dmc_dmr(md: ME.MethData, mark: str, group_col: str, ref: str, test: str, min_cov: int = 5,
            alpha: float = 0.05, delta: float = 10.0, gap: int = 300, min_cpg: int = 3, progress=None
            ) -> tuple[pd.DataFrame, DEResult]:
    """Single-CpG test (DMCs) and DMRs merged from them; returns (DMC table, DMR result)."""
    Mm, Nm, names = ME.mark_counts(md, mark, md.meth, md.cov)
    if not names:
        raise InputError(f"No {ME.MARK_SHORT.get(mark, mark)} samples in this dataset.")
    grp = md.samples.loc[names, group_col].astype(str)
    is_t = (grp == test).to_numpy()
    is_r = (grp == ref).to_numpy()
    if not is_t.any() or not is_r.any():
        raise InputError(f"Both groups need {ME.MARK_SHORT.get(mark, mark)} samples.")
    use = is_t | is_r
    Mm, Nm = Mm[:, use], Nm[:, use]
    names = [n for n, u in zip(names, use, strict=True) if u]
    is_t = is_t[use]
    if progress:
        progress(0.2, "Testing every CpG")
    dmc = diff_test(Mm, Nm, is_t, min_cov=min_cov)
    dmc.insert(0, "chrom", md.cpg["chrom"].astype(str).to_numpy())
    dmc.insert(1, "pos", md.cpg["pos"].to_numpy())
    tested = dmc["pvalue"].notna()
    sig = tested & (dmc["padj"] < alpha) & (dmc["delta"].abs() >= delta)
    if progress:
        progress(0.6, "Merging CpGs into regions")
    # merge significant CpGs (same direction, same chromosome, within gap)
    d = dmc[sig]
    rows = []
    if len(d):
        ch = d["chrom"].to_numpy()
        ps = d["pos"].to_numpy()
        up = (d["delta"] > 0).to_numpy()
        brk = np.flatnonzero((ch[1:] != ch[:-1]) | (ps[1:] - ps[:-1] > gap) | (up[1:] != up[:-1])) + 1
        for seg in np.split(np.arange(len(d)), brk):
            if len(seg) >= min_cpg:
                rows.append((ch[seg[0]], int(ps[seg[0]]), int(ps[seg[-1]]) + 2))
    regions = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    regions.index = "DMR_" + regions["chrom"] + ":" + regions["start"].astype(str) + "-" + regions["end"].astype(str)
    if md.genes is not None and len(regions):
        regions["gene_name"] = nearest_gene(regions, md.genes.genes)
    s = _settings(group_col, ref, test, alpha, delta)
    lab = f"{ME.MARK_SHORT.get(mark, mark)} {test} vs {ref} (DMRs)"
    log = [f"{int(tested.sum()):,} CpGs tested (≥ {min_cov} reads in ≥ 1 sample per group), {int(sig.sum()):,} "
           f"differentially methylated (FDR < {alpha:g}, |Δ| ≥ {delta:g} %); merged into {len(regions):,} DMRs "
           f"(≥ {min_cpg} CpGs, gaps ≤ {gap} bp)."]
    if regions.empty:
        tab = pd.DataFrame(columns=["meth_ref", "meth_test", "delta", "coverage", "n_ref", "n_test", "dispersion",
                                    "pvalue", "padj"])
        tab["n_cpg"] = []
        res = _result(md, tab, regions.assign(gene_name=[]) if "gene_name" not in regions else regions,
                      pd.DataFrame(columns=names), names, s, lab, log, {"mark": mark, "kind": "dmr"})
        return dmc, res
    if progress:
        progress(0.8, "Testing the regions")
    M, N, ncpg = ME.region_sums(md, regions)
    Mr, Nr, nm = ME.mark_counts(md, mark, M, N)
    keep = [nm.index(n) for n in names]
    Mr, Nr = Mr[:, keep], Nr[:, keep]
    tab = diff_test(Mr, Nr, is_t, min_cov=min_cov)
    tab["n_cpg"] = ncpg
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = pd.DataFrame(np.where(Nr >= min_cov, Mr / Nr * 100, np.nan), columns=names)
    meta = {"mark": mark, "level": "DMRs", "min_cov": min_cov, "min_cpg": min_cpg, "gap": gap, "kind": "dmr",
            "n_dmc": int(sig.sum()), "n_tested_cpg": int(tested.sum())}
    return dmc, _result(md, tab, regions, beta, names, s, lab, log, meta)


def nearest_gene(regions: pd.DataFrame, genes: pd.DataFrame) -> np.ndarray:
    out = np.array([""] * len(regions), dtype=object)
    tss = np.where(genes["strand"] == "-", genes["end"], genes["start"]).astype(np.int64)
    g = pd.DataFrame({"chrom": genes["chrom"].astype(str).to_numpy(), "tss": tss,
                      "name": genes["gene_name"].astype(str).to_numpy()}).sort_values(["chrom", "tss"])
    rch = regions["chrom"].astype(str).to_numpy()
    mid = ((regions["start"] + regions["end"]) // 2).to_numpy(np.int64)
    for c in pd.unique(rch):
        gc = g[g["chrom"] == c]
        if gc.empty:
            continue
        sel = np.flatnonzero(rch == c)
        pos = gc["tss"].to_numpy()
        i = np.clip(np.searchsorted(pos, mid[sel]), 1, len(pos)) if len(pos) > 1 else np.zeros(len(sel), int)
        if len(pos) > 1:
            left = np.abs(mid[sel] - pos[i - 1]) <= np.abs(pos[np.minimum(i, len(pos) - 1)] - mid[sel])
            j = np.where(left, i - 1, np.minimum(i, len(pos) - 1))
        else:
            j = i
        out[sel] = gc["name"].to_numpy()[j]
    return out


# --------------------------------------------------------------------------- summaries


def region_levels(md: ME.MethData, regions: pd.DataFrame, mark: str, min_cov: int = 5, min_cpg: int = 3
                  ) -> pd.DataFrame:
    """% methylation per region and sample of one mark (NaN where too few reads / CpGs)."""
    M, N, ncpg = ME.region_sums(md, regions)
    Mm, Nm, names = ME.mark_counts(md, mark, M, N)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where((Nm >= min_cov) & (ncpg[:, None] >= min_cpg), Mm / Nm * 100, np.nan)
    return pd.DataFrame(b, index=regions.index, columns=names)


def summary_by_region(md: ME.MethData, kinds: dict[str, pd.DataFrame], mark: str, min_cov: int = 5
                      ) -> pd.DataFrame:
    """Long table: region set, sample, group, median % and number of regions with data."""
    rows = []
    for name, reg in kinds.items():
        lev = region_levels(md, reg, mark, min_cov=min_cov, min_cpg=1)
        for s in lev.columns:
            v = lev[s].dropna()
            rows.append({"regions": name, "sample": s, "group": str(md.samples.loc[s, "group"]),
                         "median": float(v.median()) if len(v) else np.nan,
                         "mean": float(v.mean()) if len(v) else np.nan, "n": len(v)})
    return pd.DataFrame(rows)


def sample_matrix(md: ME.MethData, mark: str | None = None, min_cov: int = 5, max_sites: int = 200_000,
                  tile: int = 1000) -> pd.DataFrame:
    """% methylation of 1 kb windows covered in every sample (for correlation and PCA)."""
    reg = ME.tiles(md, tile, 3)
    M, N, _ = ME.region_sums(md, reg)
    if mark:
        M, N, names = ME.mark_counts(md, mark, M, N)
    else:
        names = list(md.samples.index)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(N >= min_cov, M / N * 100, np.nan)
    df = pd.DataFrame(b, index=reg.index, columns=names).dropna()
    if len(df) > max_sites:
        df = df.sample(max_sites, random_state=0)
    return df


def coverage_hist(md: ME.MethData, cap: int = 60) -> pd.DataFrame:
    """CpGs per coverage (capped) for each sample."""
    out = {}
    for j, s in enumerate(md.samples.index):
        c = md.cov[:, j]
        c = c[c > 0]
        out[s] = np.bincount(np.minimum(c, cap), minlength=cap + 1)[1:]
    df = pd.DataFrame(out, index=np.arange(1, cap + 1))
    df.index.name = "coverage"
    return df


def beta_hist(md: ME.MethData, min_cov: int = 5, bins: int = 20) -> pd.DataFrame:
    edges = np.linspace(0, 100, bins + 1)
    out = {}
    for j, s in enumerate(md.samples.index):
        n = md.cov[:, j]
        ok = n >= min_cov
        b = md.meth[ok, j] / n[ok] * 100
        h, _ = np.histogram(b, edges)
        out[s] = h / max(h.sum(), 1) * 100
    return pd.DataFrame(out, index=(edges[:-1] + edges[1:]) / 2)


# --------------------------------------------------------------------------- 5mC + 5hmC together

STATES = ["unmethylated", "5mC", "5hmC", "5mC + 5hmC"]


def joint_levels(md: ME.MethData, regions: pd.DataFrame | None, group_col: str = "group", min_cov: int = 5,
                 min_cpg: int = 1) -> pd.DataFrame:
    """Per region (or CpG when ``regions`` is None) and group: 5hmC %, total % and 5mC % (= total − 5hmC).

    Columns: '<group> total', '<group> 5hmC', '<group> 5mC'. Groups pool their replicates' reads."""
    if regions is None:
        M, N = md.meth.astype(np.int64), md.cov.astype(np.int64)
        index = md.cpg["chrom"].astype(str) + ":" + md.cpg["pos"].astype(str)
        ncpg = np.ones(len(M), dtype=np.int64)
    else:
        M, N, ncpg = ME.region_sums(md, regions)
        index = regions.index
    s = md.samples
    cols = {}
    for g in pd.unique(s[group_col].astype(str)):
        for mark in ("total", "5hmC"):
            sel = np.flatnonzero((s[group_col].astype(str) == g).to_numpy() & (s["mark"] == mark).to_numpy())
            if not len(sel):
                continue
            m = M[:, sel].sum(axis=1)
            n = N[:, sel].sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                cols[f"{g} {mark}"] = np.where((n >= min_cov) & (ncpg >= min_cpg), m / n * 100, np.nan)
        if f"{g} total" in cols and f"{g} 5hmC" in cols:
            cols[f"{g} 5mC"] = np.clip(cols[f"{g} total"] - cols[f"{g} 5hmC"], 0, 100)
    out = pd.DataFrame(cols, index=index)
    return out


def classify(total: pd.Series, hmc: pd.Series, low: float = 20.0, hmc_min: float = 10.0) -> pd.Series:
    """State of each region from total (5mC + 5hmC) and 5hmC %:

    unmethylated: total < low; 5hmC: 5hmC ≥ hmc_min and 5mC (total − 5hmC) < low; 5mC + 5hmC: both ≥ thresholds;
    5mC: the rest (methylated, little 5hmC)."""
    mc = (total - hmc).clip(lower=0)
    st = np.select([total < low, (hmc >= hmc_min) & (mc < low), (hmc >= hmc_min) & (mc >= low)],
                   ["unmethylated", "5hmC", "5mC + 5hmC"], "5mC")
    st = pd.Series(st, index=total.index)
    st[total.isna() | hmc.isna()] = ""
    return st


def transitions(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    """State in group A (rows) x state in group B (columns): number of regions."""
    ok = (a != "") & (b != "")
    t = pd.crosstab(a[ok], b[ok]).reindex(index=STATES, columns=STATES, fill_value=0)
    t.index.name = "from"
    t.columns.name = "to"
    return t


def quadrants(d5mc: pd.Series, d5hmc: pd.Series, cut: float = 10.0) -> pd.Series:
    """Joint change of 5mC and 5hmC (percentage points): e.g. '5mC↓ 5hmC↑' (TET-like oxidation)."""

    def arrow(v):
        return np.select([v >= cut, v <= -cut], ["↑", "↓"], "=")

    a, b = arrow(d5mc.to_numpy()), arrow(d5hmc.to_numpy())
    lab = np.char.add(np.char.add("5mC", a.astype(str)), np.char.add(" 5hmC", b.astype(str)))
    out = pd.Series(lab, index=d5mc.index)
    out[d5mc.isna() | d5hmc.isna()] = ""
    return out


QUADRANT_NOTE = {
    "5mC↓ 5hmC↑": "5mC turned into 5hmC (oxidation, TET-like gain)",
    "5mC↑ 5hmC↓": "5hmC lost, 5mC kept or gained (less oxidation, e.g. TET loss)",
    "5mC↓ 5hmC↓": "demethylated (both marks lost)",
    "5mC↑ 5hmC↑": "gained methylation of both kinds",
    "5mC= 5hmC↑": "5hmC gained only",
    "5mC= 5hmC↓": "5hmC lost only",
    "5mC↑ 5hmC=": "5mC gained only",
    "5mC↓ 5hmC=": "5mC lost only",
}


# --------------------------------------------------------------------------- profiles


def metaplot(md: ME.MethData, regions: pd.DataFrame, mark: str, scaled: bool = True, flank: int = 2000,
             bins: int = 40, min_cov: int = 3, strand: pd.Series | None = None, group_col: str = "group"
             ) -> pd.DataFrame:
    """Average % methylation along regions (scaled from start to end, with flanks) or around their centres.

    Returns a long table: bin position (−1..2 for scaled: 0 = start, 1 = end; bp for centred), group, %."""
    nb_f = bins // 4
    if scaled:
        edges_rel = np.concatenate([np.linspace(-1, 0, nb_f + 1)[:-1], np.linspace(0, 1, bins + 1)[:-1],
                                    np.linspace(1, 2, nb_f + 1)])
    else:
        edges_rel = np.linspace(-flank, flank, bins + 1)
    s = md.samples
    Mm, Nm, names = ME.mark_counts(md, mark, md.meth, md.cov)
    if not names:
        raise InputError(f"No {ME.MARK_SHORT.get(mark, mark)} samples.")
    grp = s.loc[names, group_col].astype(str).to_numpy()
    groups = list(dict.fromkeys(grp))
    nbin = len(edges_rel) - 1
    accM = np.zeros((len(groups), nbin))
    accN = np.zeros((len(groups), nbin))
    gi = np.array([groups.index(g) for g in grp])
    pos_all = md.cpg["pos"].to_numpy(np.int64)
    rch = regions["chrom"].astype(str).to_numpy()
    rs = regions["start"].to_numpy(np.int64)
    re_ = regions["end"].to_numpy(np.int64)
    rstr = (strand.reindex(regions.index).fillna("+").astype(str).to_numpy() if strand is not None
            else np.array(["+"] * len(regions)))
    for c in pd.unique(rch):
        a, b = ME.site_index(md, c)
        if b <= a:
            continue
        pos = pos_all[a:b]
        sel = np.flatnonzero(rch == c)
        for k in sel:
            L = max(re_[k] - rs[k], 1)
            if scaled:
                lo_bp, hi_bp = rs[k] - flank, re_[k] + flank
            else:
                mid = (rs[k] + re_[k]) // 2
                lo_bp, hi_bp = mid - flank, mid + flank
            i0, i1 = np.searchsorted(pos, lo_bp), np.searchsorted(pos, hi_bp)
            if i1 <= i0:
                continue
            p = pos[i0:i1]
            if scaled:
                rel = np.where(p < rs[k], -1 + (p - lo_bp) / flank, np.where(p >= re_[k], 1 + (p - re_[k]) / flank,
                                                                              (p - rs[k]) / L))
                if rstr[k] == "-":
                    rel = 1 - rel
            else:
                rel = (p - (rs[k] + re_[k]) // 2).astype(float)
                if rstr[k] == "-":
                    rel = -rel
            bi = np.clip(np.searchsorted(edges_rel, rel, "right") - 1, 0, nbin - 1)
            m = Mm[a + i0:a + i1]
            n = Nm[a + i0:a + i1]
            okc = n >= 1
            for j in range(len(names)):
                o = okc[:, j]
                if o.any():
                    np.add.at(accM[gi[j]], bi[o], m[o, j])
                    np.add.at(accN[gi[j]], bi[o], n[o, j])
    mids = (edges_rel[:-1] + edges_rel[1:]) / 2
    rows = []
    for g_i, g in enumerate(groups):
        with np.errstate(invalid="ignore", divide="ignore"):
            pct = np.where(accN[g_i] >= min_cov, accM[g_i] / accN[g_i] * 100, np.nan)
        rows += [{"position": float(x), "group": g, "pct": float(v)} for x, v in zip(mids, pct, strict=True)]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- with expression


def promoter_vs_expression(meth: DEResult, rna: DEResult) -> pd.DataFrame:
    """Join a promoter / gene-body methylation result to an RNA-seq result by gene symbol."""
    m = meth.table.dropna(subset=["delta"]).copy()
    m["sym"] = m["gene_name"].astype(str).str.upper()
    m = m.sort_values("pvalue").drop_duplicates("sym").set_index("sym")
    r = rna.table.dropna(subset=["log2FoldChange"]).copy()
    r["sym"] = r["gene_name"].astype(str).str.upper()
    r = r.sort_values("pvalue").drop_duplicates("sym").set_index("sym")
    j = m[["gene_name", "delta", "meth_ref", "meth_test", "padj"]].rename(columns={"padj": "meth_padj"}).join(
        r[["log2FoldChange", "padj"]].rename(columns={"log2FoldChange": "rna_log2FC", "padj": "rna_padj"}),
        how="inner")
    return j


def expression_classes(j: pd.DataFrame, meth_alpha: float, meth_delta: float, rna_alpha: float, rna_lfc: float
                       ) -> pd.Series:
    hyper = (j["meth_padj"] < meth_alpha) & (j["delta"] >= meth_delta)
    hypo = (j["meth_padj"] < meth_alpha) & (j["delta"] <= -meth_delta)
    up = (j["rna_padj"] < rna_alpha) & (j["rna_log2FC"] >= rna_lfc)
    down = (j["rna_padj"] < rna_alpha) & (j["rna_log2FC"] <= -rna_lfc)
    lab = np.select([hyper & down, hypo & up, hyper & up, hypo & down, hyper | hypo, up | down],
                    ["hypermethylated + down (silenced)", "hypomethylated + up (activated)", "hypermethylated + up",
                     "hypomethylated + down", "methylation only", "expression only"], "neither")
    return pd.Series(lab, index=j.index)
