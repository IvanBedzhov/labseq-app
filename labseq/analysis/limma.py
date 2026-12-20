"""limma-voom in plain NumPy: an alternative to DESeq2 for comparing results.

Follows Law et al. 2014 (voom) and Smyth 2004 (limma eBayes):

1. TMM normalisation factors (edgeR calcNormFactors) and log2 counts per million;
2. a per-gene linear model, a mean-variance trend (robust lowess of sqrt(residual SD) vs mean log count,
   as R's lowess with f = 0.5) and precision weights from that trend;
3. weighted least squares per gene and empirical Bayes moderation of the variances
   (squeezeVar / fitFDist), giving moderated t statistics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special, stats


def design_matrix(meta: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    """Treatment coding: intercept + one column per non-reference level (first category = reference)."""
    cols = {"Intercept": np.ones(len(meta))}
    for t in terms:
        v = meta[t]
        if pd.api.types.is_float_dtype(v):  # continuous covariate (e.g. RUV factors): one slope
            cols[t] = v.astype(float).values
            continue
        cats = list(v.cat.categories) if hasattr(v, "cat") else sorted(v.unique())
        for lvl in cats[1:]:
            col = (v.astype(str) == str(lvl)).astype(float).values
            if col.any():
                cols[f"{t}[T.{lvl}]"] = col
    return pd.DataFrame(cols, index=meta.index)


def r_lowess(x: np.ndarray, y: np.ndarray, frac: float = 0.5) -> callable:
    """R's lowess (3 robustness iterations, delta = 1% of the x range) as an interpolating function with constant
    ends, like voom's approxfun(rule = 2)."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    fit = lowess(y, x, frac=frac, it=3, delta=0.01 * float(np.ptp(x)), return_sorted=True)
    gx, gy = fit[:, 0], fit[:, 1]
    return lambda v: np.interp(v, gx, gy)


def _rank_avg(a: np.ndarray) -> np.ndarray:
    return stats.rankdata(a, method="average")


def tmm_factors(counts: np.ndarray, logratio_trim: float = 0.3, sum_trim: float = 0.05) -> np.ndarray:
    """edgeR calcNormFactors(method = "TMM"): trimmed mean of M-values against the reference sample (the one with
    the largest sum of square-root counts, edgeR 4), precision-weighted; scaled to a geometric mean of 1."""
    x = np.asarray(counts, dtype=float)
    x = x[x.sum(axis=1) > 0]
    lib = x.sum(axis=0)
    ref = int(np.argmax(np.sqrt(x).sum(axis=0)))
    out = np.ones(x.shape[1])
    for j in range(x.shape[1]):
        obs, rf, n_o, n_r = x[:, j], x[:, ref], lib[j], lib[ref]
        with np.errstate(divide="ignore", invalid="ignore"):
            log_r = np.log2((obs / n_o) / (rf / n_r))
            abs_e = (np.log2(obs / n_o) + np.log2(rf / n_r)) / 2
            v = (n_o - obs) / n_o / obs + (n_r - rf) / n_r / rf
        fin = np.isfinite(log_r) & np.isfinite(abs_e)
        log_r, abs_e, v = log_r[fin], abs_e[fin], v[fin]
        if not len(log_r) or np.max(np.abs(log_r)) < 1e-6:
            continue
        n = len(log_r)
        lo_l, hi_l = np.floor(n * logratio_trim) + 1, n + 1 - (np.floor(n * logratio_trim) + 1)
        lo_s, hi_s = np.floor(n * sum_trim) + 1, n + 1 - (np.floor(n * sum_trim) + 1)
        rl, rs = _rank_avg(log_r), _rank_avg(abs_e)
        keep = (rl >= lo_l) & (rl <= hi_l) & (rs >= lo_s) & (rs <= hi_s)
        f = np.sum(log_r[keep] / v[keep]) / np.sum(1 / v[keep])
        out[j] = 2 ** (f if np.isfinite(f) else 0.0)
    return out / np.exp(np.mean(np.log(out)))


def trigamma_inverse(x: np.ndarray) -> np.ndarray:
    """Inverse of the trigamma function (limma's Newton iteration)."""
    x = np.asarray(x, dtype=float)
    y = 0.5 + 1 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if np.all(-dif / y < 1e-8):
            break
    return y


def squeeze_var(s2: np.ndarray, df: float) -> tuple[np.ndarray, float, float]:
    """Empirical Bayes variance moderation. Returns (posterior variances, prior df d0, prior variance s0^2)."""
    ok = np.isfinite(s2) & (s2 > 0)
    z = np.log(s2[ok])
    e = z - special.digamma(df / 2) + np.log(df / 2)
    emean = e.mean()
    evar = ((e - emean) ** 2).sum() / max(len(e) - 1, 1) - special.polygamma(1, df / 2)
    if evar > 0:
        d0 = float(2 * trigamma_inverse(evar))
        s0 = float(np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2)))
        post = (d0 * s0 + df * s2) / (d0 + df)
    else:
        d0 = np.inf
        s0 = float(np.exp(emean))
        post = np.full_like(s2, s0)
    return post, d0, s0


def voom_fit(counts: pd.DataFrame, design: pd.DataFrame, contrast: np.ndarray, tmm: bool = True) -> pd.DataFrame:
    """voom + weighted linear model + eBayes for one contrast (a vector over the design columns)."""
    c = counts.values.astype(float)  # genes x samples
    lib = c.sum(axis=0) * (tmm_factors(c) if tmm else 1.0)
    y = np.log2((c + 0.5) / (lib + 1) * 1e6)
    x = design.values
    n, p = x.shape
    # unweighted fit for the mean-variance trend
    beta, *_ = np.linalg.lstsq(x, y.T, rcond=None)  # p x genes
    fitted = (x @ beta).T
    res = y - fitted
    sigma = np.sqrt((res**2).sum(axis=1) / (n - p))
    amean = y.mean(axis=1)
    sx = amean + np.mean(np.log2(lib + 1)) - np.log2(1e6)
    sy = np.sqrt(sigma)
    f = r_lowess(sx, sy)
    fitted_count = np.log2(2**fitted * 1e-6 * (lib + 1))
    w = 1 / np.maximum(f(fitted_count), 1e-6) ** 4  # genes x samples
    # weighted least squares per gene
    coef = np.empty(len(y))
    unscaled = np.empty(len(y))
    s2 = np.empty(len(y))
    for g in range(len(y)):
        wg = w[g]
        xtw = x.T * wg
        try:
            cov = np.linalg.inv(xtw @ x)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(xtw @ x)
        b = cov @ (xtw @ y[g])
        r = y[g] - x @ b
        s2[g] = (wg * r**2).sum() / (n - p)
        coef[g] = contrast @ b
        unscaled[g] = np.sqrt(max(contrast @ cov @ contrast, 1e-12))
    df_res = n - p
    post, d0, _s0 = squeeze_var(s2, df_res)
    t = coef / (unscaled * np.sqrt(post))
    df_tot = df_res + d0 if np.isfinite(d0) else np.inf
    pval = 2 * (stats.t.sf(np.abs(t), df_tot) if np.isfinite(df_tot) else stats.norm.sf(np.abs(t)))
    return pd.DataFrame({"log2FoldChange": coef, "lfcSE": unscaled * np.sqrt(post), "stat": t, "pvalue": pval,
                         "AveExpr": amean}, index=counts.index)


def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (NaN kept)."""
    out = pd.Series(np.nan, index=p.index)
    ok = p.dropna()
    if ok.empty:
        return out
    order = np.argsort(ok.values)
    ranked = ok.values[order] * len(ok) / (np.arange(len(ok)) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out[ok.index[order]] = np.minimum(adj, 1)
    return out


def run_voom(sub: pd.DataFrame, meta: pd.DataFrame, s, rename: dict) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """limma-voom for :class:`labseq.analysis.deseq.DESettings` (two groups or interaction)."""
    from labseq.analysis.qc import normalized_counts

    if s.test == "lrt":
        raise ValueError("The likelihood ratio test is only available with DESeq2.")
    terms = [rename[c] for c in dict.fromkeys(s.terms)]
    design = design_matrix(meta, terms)
    fac = rename[s.factor]
    if s.test == "interaction":
        f2 = rename[s.factor2]
        a = (meta[fac].astype(str) == s.target).astype(float).values
        b = (meta[f2].astype(str) == s.target2).astype(float).values
        design["interaction"] = a * b
        col = "interaction"
    else:
        col = f"{fac}[T.{s.target}]"
    if np.linalg.matrix_rank(design.values) < design.shape[1]:
        raise ValueError("The design cannot be estimated (some factors are confounded).")
    vec = np.array([1.0 if c == col else 0.0 for c in design.columns])
    res = voom_fit(sub, design, vec)
    norm = normalized_counts(sub)
    res.insert(0, "baseMean", norm.mean(axis=1))
    res["padj"] = bh(res["pvalue"])
    if s.lfc_threshold and s.lfc_test:
        # treat-like test against |log2FC| = threshold
        t1 = (res["log2FoldChange"].abs() - s.lfc_threshold) / res["lfcSE"]
        res["pvalue"] = np.clip(stats.norm.sf(t1) * 2, 0, 1)
        res["padj"] = bh(res["pvalue"])
    log = [f"limma-voom: design {' + '.join(design.columns[1:])}; moderated t-test of {col}; "
           "Benjamini-Hochberg adjusted."]
    return res, norm, log
