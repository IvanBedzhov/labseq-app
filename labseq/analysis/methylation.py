"""Methylation statistics: differential methylation (DMCs, DMRs, region tests), 5mC / 5hmC states, profiles.

Differential methylation follows methylKit's logistic regression with over-dispersion correction (McCullagh &
Nelder scaling, as ``calculateDiffMeth(overdispersion="MN")``), written out in closed form so it runs on millions
of CpGs at once:

* per CpG or region, the methylated and total reads of each sample; groups are pooled (the binomial MLE)
* the change is a test of the logit difference between the groups, its variance scaled by the Pearson dispersion
  of the replicates (floored at 1), so replicates that disagree give larger p-values
* 2 or 3 replicates can't tell the dispersion of one row, so it is moderated with that of all rows of similar depth
  (empirical Bayes, as limma and DSS do) and the test is a t-test with the matching degrees of freedom
* Benjamini-Hochberg FDR; the effect size is Δ methylation in percentage points (test − reference)

For DMRs each CpG is tested together with its neighbours (500 bp, as DSS smooths). DMRs are merged from significant
CpGs in the same direction (at most ``gap`` bp apart, at least ``min_cpg`` CpGs) and tested again as one region, the
way DSS ``callDMR`` and methylKit tiling are used in practice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from labseq.analysis.deseq import DEResult, DESettings
from labseq.analysis.limma import squeeze_var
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


def diff_test(M: np.ndarray, N: np.ndarray, is_test: np.ndarray, min_cov: int = 5, min_per_group: int = 2,
              share: bool = True) -> pd.DataFrame:
    """Quasi-binomial test per row: pooled % per group, Δ (pp), dispersion, p-value (see module doc). ``share``: the
    dispersion of each row is moderated with that of all rows; without it each row stands alone (too few samples to
    know its own dispersion, so too many false hits). ``min_per_group``: samples of each group with enough reads
    (never more than the group has)."""
    t = np.asarray(is_test, dtype=bool)
    need_t, need_r = (min(min_per_group, int(g.sum())) for g in (t, ~t))
    step = 1_000_000  # in blocks: a whole genome has 20 million CpGs and more
    r: dict[str, np.ndarray] = {}
    for a in range(0, max(len(M), 1), step):
        for k, x in _row_stats(M[a:a + step], N[a:a + step], t, min_cov).items():
            if k not in r:  # half precision is plenty for what is only shown or averaged; the test itself keeps it
                r[k] = np.empty(len(M), dtype=np.int32 if k in ("n_t", "n_r") else
                                np.float64 if k in ("logit", "v") else np.float32)
            r[k][a:a + len(x)] = x
    n_t, n_r, s2 = r["n_t"], r["n_r"], r["s2"]
    keep = (n_t >= need_t) & (n_r >= need_r)
    df_ = n_t + n_r - 2
    if share:
        phi, d0 = share_dispersion(s2, df_, r["cov"], keep & (r["few"] >= 5))
        dof = np.where(df_ > 0, df_ + d0, np.inf)
    else:
        phi, dof = s2, np.full(len(s2), np.inf)
    phi = np.where(df_ > 0, np.maximum(phi, 1.0), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = r.pop("logit") / np.sqrt(phi * r.pop("v"))
    p = 2 * stats.t.sf(np.abs(z), dof)
    p0, p1, cov = r["p0"], r["p1"], r["cov"]
    p[~keep | ~np.isfinite(z)] = np.nan
    out = pd.DataFrame({"meth_ref": p0 * 100, "meth_test": p1 * 100, "delta": (p1 - p0) * 100,
                        "coverage": cov, "n_test": n_t, "n_ref": n_r, "dispersion": phi, "pvalue": p})
    out.loc[~keep, ["delta"]] = np.nan
    out["padj"] = bh(out["pvalue"].to_numpy())
    return out


def _row_stats(M: np.ndarray, N: np.ndarray, t: np.ndarray, min_cov: int) -> dict[str, np.ndarray]:
    """What :func:`diff_test` needs of each row: pooled fractions, logit difference, its binomial variance and the
    Pearson dispersion over the samples (k - 2 degrees of freedom)."""
    ok = np.asarray(N) >= min_cov
    Mg = np.where(ok, M, 0).astype(float)
    Ng = np.where(ok, N, 0).astype(float)
    r = ~t
    n_t, n_r = ok[:, t].sum(axis=1), ok[:, r].sum(axis=1)
    m1, c1 = Mg[:, t].sum(axis=1), Ng[:, t].sum(axis=1)
    m0, c0 = Mg[:, r].sum(axis=1), Ng[:, r].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        # 0.5 pseudo-reads so fully (un)methylated groups get finite logits
        q1 = (m1 + 0.5) / (c1 + 1)
        q0 = (m0 + 0.5) / (c0 + 1)
        v = 1 / (c1 * q1 * (1 - q1)) + 1 / (c0 * q0 * (1 - q0))
        x2 = np.zeros(len(Mg))
        for k in range(Mg.shape[1]):
            e = q1 if t[k] else q0
            x2 += np.where(ok[:, k], (Mg[:, k] - Ng[:, k] * e) ** 2 / (Ng[:, k] * e * (1 - e)), 0.0)
        df_ = n_t + n_r - 2
        return {"n_t": n_t, "n_r": n_r, "p0": m0 / c0, "p1": m1 / c1, "cov": (c0 + c1) / np.maximum(n_t + n_r, 1),
                "logit": np.log(q1 / (1 - q1)) - np.log(q0 / (1 - q0)), "v": v,
                "s2": np.where(df_ > 0, x2 / np.maximum(df_, 1), np.nan),
                # the rarer kind of read in either group: rows with hardly any say nothing about the dispersion
                "few": np.minimum(np.minimum(m0, c0 - m0), np.minimum(m1, c1 - m1))}


def neighbour_sum(chrom: np.ndarray, pos: np.ndarray, X: np.ndarray, span: int = 500) -> np.ndarray:
    """Reads around each CpG: the sum over all CpGs within ``span`` / 2 bp on either side, itself included (rows
    sorted by chromosome and position). Neighbouring CpGs share their methylation, so together they show changes
    that ~10 reads per CpG can't."""
    out = np.zeros(X.shape, dtype=np.int32)
    ends = np.append(np.flatnonzero(chrom[1:] != chrom[:-1]) + 1, len(chrom))
    a = 0
    for b in ends:
        ps = pos[a:b]
        lo = np.searchsorted(ps, ps - span // 2, "left")
        hi = np.searchsorted(ps, ps + span // 2, "right")
        for k in range(X.shape[1]):
            cs = np.concatenate([[0], np.cumsum(X[a:b, k], dtype=np.int64)])
            out[a:b, k] = cs[hi] - cs[lo]
        a = b
    return out


def share_dispersion(s2: np.ndarray, df: np.ndarray, coverage: np.ndarray, use: np.ndarray, max_fit: int = 200_000
                     ) -> tuple[np.ndarray, float]:
    """Moderated dispersion per row and the prior's degrees of freedom (limma's empirical Bayes, Smyth 2004).

    Differences between animals weigh more the deeper a row is read (beta-binomial: dispersion = 1 + rho x
    (reads - 1)), so the typical dispersion for the row's depth is the prior, not one number for all rows.
    ``use``: rows with enough reads of both kinds to judge the dispersion."""
    s2 = np.asarray(s2, dtype=float)
    deep = np.maximum(np.asarray(coverage, dtype=float) - 1, 0)
    ok = use & np.isfinite(s2) & (df > 0)
    if ok.sum() < 50:  # too few rows to learn from: each row on its own, with a t-test for its few samples
        return s2, 0.0
    d = int(np.bincount(df[ok]).argmax())  # prior from the rows with the usual number of samples
    rows = np.flatnonzero(ok & (df == d))
    if len(rows) > max_fit:
        rows = np.random.default_rng(0).choice(rows, max_fit, replace=False)
    top = np.quantile(s2[rows], 0.99)
    x, y = deep[rows], np.minimum(s2[rows], top)
    rho = max(0.0, float((x * (y - 1)).sum() / max((x * x).sum(), 1e-12)))
    trend = 1 + rho * deep
    ratio = s2[rows] / trend[rows]
    lo, hi = np.quantile(ratio, [0.01, 0.99])  # a few odd rows must not decide the prior
    _, d0, s0 = squeeze_var(np.clip(ratio, max(lo, 1e-4), hi), d)
    prior = s0 * trend
    if not np.isfinite(d0):
        return prior, 1e6
    return (d0 * prior + df * np.nan_to_num(s2)) / (d0 + df), d0


def _settings(group_col: str, ref: str, test: str, alpha: float, delta: float) -> DESettings:
    return DESettings(group_col, ref, test, alpha=alpha, lfc_threshold=delta, shrink=False, engine="methylation",
                      independent_filter=False)


def genome_levels(md: ME.MethData, mark: str, group_col: str = "group") -> pd.Series:
    """% methylation of all measured CpGs together per group: mean of its samples' overall levels."""
    M, N, names = ME.mark_counts(md, mark, md.meth, md.cov)
    pct = np.asarray(M, float).sum(axis=0) / np.maximum(np.asarray(N, float).sum(axis=0), 1) * 100
    grp = md.samples.loc[names, group_col].astype(str).to_numpy()
    return pd.Series(pct).groupby(grp, sort=False).mean()


def genome_change(md: ME.MethData, mark: str, ref: str, test: str, group_col: str = "group") -> float:
    """Δ methylation (test − ref, percentage points) of all CpGs together."""
    lv = genome_levels(md, mark, group_col)
    return float(lv.get(test, np.nan) - lv.get(ref, np.nan))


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
    if meta.get("mark"):
        meta = {**meta, "genome_change": genome_change(md, meta["mark"], s.reference, s.target, s.factor)}
        t.insert(list(t.columns).index("delta") + 1, "delta_vs_genome", t["delta"] - meta["genome_change"])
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
           f"reads in ≥ 2 samples per group, or in all of a smaller group). Left out: {len(regions) - tested:,} with too few CpGs or reads."]
    reps = min(int(is_t.sum()), int((~is_t).sum()))
    if reps < 2:
        log.append("Fewer than two replicates in a group: p-values can't account for differences between "
                   "animals, so treat them as a ranking.")
    s = _settings(group_col, ref, test, alpha, delta)
    lab = f"{ME.MARK_SHORT.get(mark, mark)} {test} vs {ref}" + (f" ({level})" if level else "")
    meta = {"mark": mark, "level": level, "min_cov": min_cov, "min_cpg": min_cpg, "kind": "regions"}
    return _result(md, tab, reg, beta, names, s, lab, log, meta)


def dmc_dmr(md: ME.MethData, mark: str, group_col: str, ref: str, test: str, min_cov: int = 5,
            alpha: float = 0.05, delta: float = 10.0, gap: int = 300, min_cpg: int = 3, progress=None,
            span: int = 500
            ) -> tuple[pd.DataFrame, DEResult]:
    """CpG test (DMCs) and DMRs merged from them; returns (DMC table, DMR result). Each CpG is tested with the reads
    of its neighbours (``span`` bp around it, like the smoothing of DSS; 0: every CpG alone)."""
    M0, N0 = md.meth, md.cov
    if span:
        where = md.cpg["chrom"].cat.codes.to_numpy(), md.cpg["pos"].to_numpy(np.int64)
        M0, N0 = (neighbour_sum(*where, x, span) for x in (M0, N0))
    Mm, Nm, names = ME.mark_counts(md, mark, M0, N0)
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
    if span:
        # ``min_cov`` counts the CpG's own reads: neighbours add power, they don't replace missing data
        Mo, No, _n = ME.mark_counts(md, mark, md.meth, md.cov)
        Mo, No = Mo[:, use], No[:, use]
        Mm, Nm = np.where(No >= min_cov, Mm, 0), np.where(No >= min_cov, Nm, 0)
    if progress:
        progress(0.2, "Testing every CpG")
    dmc = diff_test(Mm, Nm, is_t, min_cov=min_cov)
    dmc.insert(0, "chrom", md.cpg["chrom"].astype(str).to_numpy())
    dmc.insert(1, "pos", md.cpg["pos"].to_numpy())
    tested = dmc["pvalue"].notna()
    sig = np.array(tested & (dmc["padj"] < alpha) & (dmc["delta"].abs() >= delta))
    if span:  # its own reads must point the same way, or the DMR would run on into its unchanged surroundings
        with np.errstate(invalid="ignore", divide="ignore"):
            own = 100 * (Mo[:, is_t].sum(axis=1) / No[:, is_t].sum(axis=1) - Mo[:, ~is_t].sum(axis=1)
                         / No[:, ~is_t].sum(axis=1))
        sig &= np.nan_to_num(own * np.sign(dmc["delta"].to_numpy())) >= delta / 2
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
    log = [f"{int(tested.sum()):,} CpGs tested (≥ {min_cov} reads in ≥ 2 samples per group"
           + (f", with their neighbours within {span // 2} bp" if span else "") + f"), {int(sig.sum()):,} "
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
    meta = {"mark": mark, "level": "DMRs", "min_cov": min_cov, "min_cpg": min_cpg, "gap": gap, "span": span, "kind": "dmr",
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


def promoter_test(md: ME.MethData, meth: DEResult) -> DEResult:
    """The same comparison as ``meth``, tested on the average of each gene's whole promoter."""
    s, meta = meth.settings, meth.diagnostics.get("methylation", {})
    return region_test(md, ME.build_regions(md, "promoters"), meta.get("mark") or md.marks()[0], s.factor, s.reference,
                       s.target, int(meta.get("min_cov", 5)), int(meta.get("min_cpg", 3)), s.alpha, s.lfc_threshold,
                       level="promoters")


def promoter_vs_expression(meth: DEResult, rna: DEResult) -> pd.DataFrame:
    """Join a methylation result to an RNA-seq result by gene symbol. A gene with several regions is represented by
    the one with the lowest p-value (with :func:`promoter_test` each gene has one region)."""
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


# --------------------------------------------------------------------------- 0.7.0: profiles, annotation


def profile_matrix(md: ME.MethData, regions: pd.DataFrame, mark: str, scaled: bool = True, flank: int = 2000,
                   bins: int = 40, min_cov: int = 1, strand: pd.Series | None = None, group_col: str = "group",
                   max_regions: int = 2000) -> dict[str, pd.DataFrame]:
    """Per group: regions x bins of % methylation (pooled replicates), for profile heatmaps. Bins as
    :func:`metaplot` (−1..2 scaled, bp when centred)."""
    reg = regions if len(regions) <= max_regions else regions.sample(max_regions, random_state=0)
    nb_f = bins // 4
    if scaled:
        edges = np.concatenate([np.linspace(-1, 0, nb_f + 1)[:-1], np.linspace(0, 1, bins + 1)[:-1],
                                np.linspace(1, 2, nb_f + 1)])
    else:
        edges = np.linspace(-flank, flank, bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    Mm, Nm, names = ME.mark_counts(md, mark, md.meth, md.cov)
    if not names:
        raise InputError(f"No {ME.MARK_SHORT.get(mark, mark)} samples.")
    grp = md.samples.loc[names, group_col].astype(str).to_numpy()
    groups = list(dict.fromkeys(grp))
    nbin = len(mids)
    accM = np.zeros((len(groups), len(reg), nbin))
    accN = np.zeros((len(groups), len(reg), nbin))
    pos_all = md.cpg["pos"].to_numpy(np.int64)
    rch = reg["chrom"].astype(str).to_numpy()
    rs, re_ = reg["start"].to_numpy(np.int64), reg["end"].to_numpy(np.int64)
    rstr = (strand.reindex(reg.index).fillna("+").astype(str).to_numpy() if strand is not None
            else np.array(["+"] * len(reg)))
    gcols = [np.flatnonzero(grp == g) for g in groups]
    for c in pd.unique(rch):
        a, b = ME.site_index(md, c)
        if b <= a:
            continue
        pos = pos_all[a:b]
        for k in np.flatnonzero(rch == c):
            L = max(re_[k] - rs[k], 1)
            lo, hi = (rs[k] - flank, re_[k] + flank) if scaled else ((rs[k] + re_[k]) // 2 - flank,
                                                                     (rs[k] + re_[k]) // 2 + flank)
            i0, i1 = np.searchsorted(pos, lo), np.searchsorted(pos, hi)
            if i1 <= i0:
                continue
            p = pos[i0:i1]
            if scaled:
                rel = np.where(p < rs[k], -1 + (p - lo) / flank, np.where(p >= re_[k], 1 + (p - re_[k]) / flank,
                                                                          (p - rs[k]) / L))
                if rstr[k] == "-":
                    rel = 1 - rel
            else:
                rel = (p - (rs[k] + re_[k]) // 2).astype(float) * (-1 if rstr[k] == "-" else 1)
            bi = np.clip(np.searchsorted(edges, rel, "right") - 1, 0, nbin - 1)
            for gi, cols in enumerate(gcols):
                np.add.at(accM[gi, k], bi, Mm[a + i0:a + i1][:, cols].sum(axis=1))
                np.add.at(accN[gi, k], bi, Nm[a + i0:a + i1][:, cols].sum(axis=1))
    out = {}
    for gi, g in enumerate(groups):
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where(accN[gi] >= min_cov, accM[gi] / accN[gi] * 100, np.nan)
        out[g] = pd.DataFrame(v, index=reg.index, columns=np.round(mids, 4))
    return out


def order_rows(mats: dict[str, pd.DataFrame], by: str = "mean", group: str | None = None) -> list:
    """Row order for profile heatmaps: by mean methylation (of one group or all), by Δ between the first two
    groups, or by position (as given)."""
    names = list(mats)
    if by == "position" or not names:
        return list(mats[names[0]].index) if names else []
    if by == "delta" and len(names) >= 2:
        v = mats[names[-1]].mean(axis=1) - mats[names[0]].mean(axis=1)
    else:
        v = (mats[group] if group in mats else sum(m.fillna(50) for m in mats.values()) / len(mats)).mean(axis=1)
    return list(v.sort_values(ascending=False).index)


def drop_empty(mats: dict[str, pd.DataFrame], min_frac: float = 0.25) -> tuple[dict[str, pd.DataFrame], int]:
    """Leave out regions without methylation data (e.g. genes outside the covered part of the genome): a row is kept
    when, in every panel, at least ``min_frac`` of its bins have a value. Returns (kept matrices, number dropped)."""
    if not mats:
        return mats, 0
    keep = None
    for m in mats.values():
        ok = m.notna().mean(axis=1) >= min_frac
        keep = ok if keep is None else keep & ok
    return {g: m.loc[keep] for g, m in mats.items()}, int((~keep).sum())


def cluster_rows(mats: dict[str, pd.DataFrame], k: int = 3, seed: int = 0) -> pd.Series:
    """k-means of the regions on their profiles (all panels side by side; gaps filled with the row mean). Clusters are
    numbered 1..k from the most to the least methylated."""
    from sklearn.cluster import KMeans

    X = pd.concat([m.apply(lambda r: r.fillna(r.mean()), axis=1).fillna(50) for m in mats.values()], axis=1)
    k = max(1, min(int(k), len(X)))
    lab = KMeans(k, n_init=4, random_state=seed).fit_predict(X.to_numpy()) if k > 1 else np.zeros(len(X), int)
    mean = pd.Series(X.mean(axis=1).to_numpy()).groupby(lab).mean().sort_values(ascending=False)
    rank = {c: i + 1 for i, c in enumerate(mean.index)}
    return pd.Series([f"cluster {rank[c]}" for c in lab], index=X.index)


def order_split(mats: dict[str, pd.DataFrame], split: pd.Series | None, by: str = "mean",
                group: str | None = None) -> tuple[list, pd.Series | None]:
    """Row order within each split level (levels in their given order), and the split label of each ordered row."""
    if split is None:
        return order_rows(mats, by, group), None
    split = split.reindex(next(iter(mats.values())).index).fillna("other")
    order: list = []
    levels = [lv for lv in dict.fromkeys(split.sort_values(key=_split_key).tolist())]
    for lv in levels:
        rows = split.index[split == lv]
        order += order_rows({g: m.loc[rows] for g, m in mats.items()}, by, group)
    return order, split.loc[order]


def _split_key(s: pd.Series) -> pd.Series:
    """Natural order for split labels: Q1 < Q2 < …, cluster 1 < cluster 2, hyper / hypo before 'no DMR', 'other' last."""
    def k(x):
        x = str(x)
        if x in ("other", "not expressed", "no DMR", "not in the list"):
            return (2, x)
        digits = "".join(ch for ch in x if ch.isdigit())
        return (0 if digits else 1, int(digits) if digits else 0, x)
    return s.map(k)


def delta_matrix(mats: dict[str, pd.DataFrame], a: str, b: str) -> pd.DataFrame:
    """Per region and bin: % methylation of ``a`` minus ``b`` (percentage points)."""
    return mats[a] - mats[b]


def mean_profile(m: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mean over regions per bin and its standard error."""
    v = m.to_numpy(float)
    n = np.isfinite(v).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(v, axis=0) if len(v) else np.full(v.shape[1], np.nan)
        se = np.nanstd(v, axis=0, ddof=1) / np.sqrt(n) if len(v) > 1 else np.zeros(v.shape[1])
    return mu, np.nan_to_num(se)


FEATURES = ["promoter", "CpG island", "shore", "shelf", "gene body", "intergenic"]


def annotate_regions(md: ME.MethData, regions: pd.DataFrame) -> pd.Series:
    """One feature per region (first that overlaps, in FEATURES order): promoter, CpG island, shore (≤ 2 kb),
    shelf (2-4 kb), gene body, else intergenic."""
    sets: dict[str, pd.DataFrame] = {}
    if md.genes is not None:
        sets["promoter"] = ME.build_regions(md, "promoters")
    cgi = ME.build_regions(md, "cgi")
    sets["CpG island"] = cgi
    sets["shore"] = ME.shores(cgi, 2000)
    sets["shelf"] = shelves(cgi)
    if md.genes is not None:
        sets["gene body"] = ME.build_regions(md, "bodies")
    lab = pd.Series("intergenic", index=regions.index, dtype=object)
    mid = ((regions["start"] + regions["end"]) // 2).astype(np.int64)
    for name in reversed([f for f in FEATURES if f in sets]):
        s = sets[name]
        for c in pd.unique(regions["chrom"].astype(str)):
            sc = s[s["chrom"].astype(str) == c].sort_values("start")
            if sc.empty:
                continue
            sel = (regions["chrom"].astype(str) == c).to_numpy()
            m = mid[sel].to_numpy()
            st_, en = sc["start"].to_numpy(), sc["end"].to_numpy()
            cmax = np.maximum.accumulate(en)
            j = np.searchsorted(st_, m, "right") - 1
            hit = (j >= 0) & (cmax[np.clip(j, 0, None)] > m)
            idx = regions.index[sel][hit]
            lab.loc[idx] = name
    return lab


def shelves(cgi: pd.DataFrame, inner: int = 2000, outer: int = 4000) -> pd.DataFrame:
    left = pd.DataFrame({"chrom": cgi["chrom"], "start": (cgi["start"] - outer).clip(lower=0),
                         "end": (cgi["start"] - inner).clip(lower=0)})
    right = pd.DataFrame({"chrom": cgi["chrom"], "start": cgi["end"] + inner, "end": cgi["end"] + outer})
    out = pd.concat([left, right])
    out.index = "shelf_" + out["chrom"].astype(str) + ":" + out["start"].astype(str)
    return out[~out.index.duplicated()]


def background_regions(md: ME.MethData, res, n: int = 20_000, seed: int = 0) -> tuple[pd.DataFrame, str]:
    """What changed regions are compared with, and its name. For fixed regions (promoters, windows…): all tested
    ones. DMRs are only drawn where CpGs change, so the other DMR candidates say nothing about the genome: they are
    compared with regions of the same lengths around randomly chosen CpGs that were tested."""
    t = res.table.dropna(subset=["delta"])
    meta = (res.diagnostics or {}).get("methylation", {})
    if meta.get("kind") != "dmr" or t.empty:
        return t[["chrom", "start", "end"]], "all tested regions"
    s = res.settings
    grp = md.samples[s.factor].astype(str)
    ok = md.cov >= meta.get("min_cov", 5)
    has = [ok[:, [i for i, x in enumerate(md.samples.index) if x in set(res.samples.index) and grp[x] == g]].any(axis=1)
           for g in (s.target, s.reference)]
    tested = np.flatnonzero(has[0] & has[1])
    if not len(tested):
        return t[["chrom", "start", "end"]], "all tested regions"
    rng = np.random.default_rng(seed)
    pick = rng.choice(tested, n)
    width = rng.choice((t["end"] - t["start"]).to_numpy(np.int64), n)
    pos = md.cpg["pos"].to_numpy(np.int64)[pick]
    start = np.maximum(pos - (rng.random(n) * width).astype(np.int64), 0)
    bg = pd.DataFrame({"chrom": md.cpg["chrom"].astype(str).to_numpy()[pick], "start": start, "end": start + width})
    bg.index = [f"bg_{i}" for i in range(n)]
    # like a DMR, each needs enough CpGs
    _, _, ncpg = ME.region_sums(md, bg, [0])
    return bg[ncpg >= meta.get("min_cpg", 3)], "random tested regions"


def feature_table(md: ME.MethData, res, alpha: float | None = None, delta: float | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counts of hyper / hypo / background regions per feature, and enrichment of the changed ones vs the background
    of :func:`background_regions` (log2 observed / expected, Fisher's exact test)."""
    from scipy import stats as _st

    t = res.table.dropna(subset=["delta"])
    a = res.settings.alpha if alpha is None else alpha
    d = res.settings.lfc_threshold if delta is None else delta
    feat = annotate_regions(md, t)
    sig = (t["padj"] < a) & (t["delta"].abs() >= d)
    direction = np.where(sig & (t["delta"] > 0), "hypermethylated", np.where(sig, "hypomethylated", "not changed"))
    counts = pd.crosstab(pd.Series(direction, index=t.index), feat).reindex(columns=[f for f in FEATURES
                                                                                     if f in set(feat)])
    bg, bg_name = background_regions(md, res)
    own = bg_name == "all tested regions"  # the changed regions are part of the background
    bg_feat = feat if own else annotate_regions(md, bg)
    tested = bg_feat.value_counts()
    counts = counts.reindex(columns=[f for f in FEATURES if f in set(feat) | set(bg_feat)])
    rows = []
    for dname in ("hypermethylated", "hypomethylated"):
        sel = direction == dname
        n = int(sel.sum())
        if not n:
            continue
        for f in tested.index:
            x = int((feat[sel] == f).sum())
            exp = tested[f] / len(bg) * n
            rest, nrest = int(tested[f]) - x * own, len(bg) - n * own
            odds, p = _st.fisher_exact([[x, n - x], [rest, nrest - rest]])
            rows.append({"direction": dname, "feature": f, "n": x, "expected": exp,
                         "log2 obs/exp": np.log2((x + 0.5) / (exp + 0.5)), "pvalue": p})
    enr = pd.DataFrame(rows)
    if len(enr):
        enr["padj"] = bh(enr["pvalue"].to_numpy())
    counts.loc[bg_name] = tested.reindex(counts.columns).fillna(0).astype(int)
    return counts.fillna(0).astype(int), enr


def dmr_sets(results: dict[str, object], alpha: float | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Membership of changed regions of several comparisons, merged where they overlap (for an UpSet plot).
    Returns (union regions x comparison booleans, set sizes)."""
    parts = []
    for name, res in results.items():
        sig = res.significant(alpha) if alpha is not None else res.significant()
        if len(sig):
            parts.append(sig[["chrom", "start", "end"]].assign(src=name))
    if not parts:
        return pd.DataFrame(), {}
    allr = pd.concat(parts).sort_values(["chrom", "start"])
    rows, cur = [], None
    for c, s, e, src in allr[["chrom", "start", "end", "src"]].itertuples(index=False):
        if cur and cur[0] == c and s <= cur[2]:
            cur[2] = max(cur[2], e)
            cur[3].add(src)
        else:
            if cur:
                rows.append(cur)
            cur = [c, s, e, {src}]
    if cur:
        rows.append(cur)
    names = list(results)
    mem = pd.DataFrame([{n: n in r[3] for n in names} for r in rows],
                       index=[f"{r[0]}:{r[1]}-{r[2]}" for r in rows])
    return mem, {n: int(mem[n].sum()) for n in names}


def overlaps_any(regions: pd.DataFrame, others: pd.DataFrame) -> np.ndarray:
    """True for regions that overlap any of ``others``."""
    out = np.zeros(len(regions), bool)
    rch = regions["chrom"].astype(str).to_numpy()
    for c in pd.unique(rch):
        o = others[others["chrom"].astype(str) == c].sort_values("start")
        if o.empty:
            continue
        sel = np.flatnonzero(rch == c)
        a = regions["start"].to_numpy(np.int64)[sel]
        b = regions["end"].to_numpy(np.int64)[sel]
        st_, cmax = o["start"].to_numpy(np.int64), np.maximum.accumulate(o["end"].to_numpy(np.int64))
        j = np.searchsorted(st_, b, "left") - 1  # last other starting before our end
        out[sel] = (j >= 0) & (cmax[np.clip(j, 0, None)] > a)
    return out
