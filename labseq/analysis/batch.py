"""Batch correction of raw counts: ComBat-seq (negative binomial, Zhang et al. 2020) and RUVg (Risso et al. 2014).

ComBat-seq is re-implemented here following sva's ``ComBat_seq`` with its default ``shrink = FALSE``: a negative
binomial GLM per gene (batch + biological groups) gives each batch's effect and dispersion; every count is then
moved to the same quantile of a batch-free distribution. The result is a count matrix (integers) that can go into
any count-based analysis. RUVg estimates *k* unwanted factors from genes that do not differ between the groups; the
factors are best used as covariates in the differential test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from labseq.analysis import qc as Q


class BatchError(ValueError):
    """The design does not allow a correction (shown to the user as a plain note)."""


@dataclass
class BatchResult:
    method: str
    batch: str
    group: str | None
    counts: pd.DataFrame  # corrected counts (ComBat-seq) or the input counts (RUVg)
    factors: pd.DataFrame | None = None  # RUVg: samples x k unwanted factors
    corrected_log: pd.DataFrame | None = None  # log-scale values with the batch removed (for plots)
    notes: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)


def check_design(samples: pd.DataFrame, batch: str, group: str | None) -> list[str]:
    """Problems that make a correction impossible or unsafe, in plain words (empty: fine)."""
    out = []
    if batch not in samples:
        return [f"There is no column called {batch} in the sample sheet."]
    b = samples[batch].astype(str)
    sizes = b.value_counts()
    if len(sizes) < 2:
        out.append(f"All samples are in one {batch}: there is nothing to correct.")
    small = sizes[sizes < 2]
    if len(small):
        out.append(f"Batch {', '.join(small.index)} has a single sample: each batch needs at least 2 samples.")
    if group and group in samples and group != batch:
        g = samples[group].astype(str)
        tab = pd.crosstab(b, g)
        if (tab.gt(0).sum(axis=1) == 1).all() and (tab.gt(0).sum(axis=0) == 1).all():
            out.append(f"{batch} and {group} are completely confounded (each batch holds one group only): "
                       "removing the batch would remove the biology too. No method can separate them.")
    return out


BATCH_WORDS = re.compile(r"batch|\brun|lane|flow ?cell|donor|patient|litter|prep|library|\bday|date|plate|operator|"
                         r"experiment|pair", re.I)


def forgotten_batch(samples: pd.DataFrame, columns: list[str], group: str) -> list[tuple[str, bool]]:
    """Columns of the sample sheet that look like a batch (or donor, litter ...), with whether a model with the
    groups can hold them: at least two levels, not one per sample, and not the same split as the groups."""
    out = []
    for c in columns:
        v = samples[c].astype(str)
        if not BATCH_WORDS.search(c.replace("_", " ")) or v.nunique() < 2 or v.nunique() == len(v):
            continue
        x = np.column_stack([np.ones(len(v)), pd.get_dummies(samples[group].astype(str)).iloc[:, 1:].to_numpy(float),
                             pd.get_dummies(v).iloc[:, 1:].to_numpy(float)])
        out.append((c, bool(np.linalg.matrix_rank(x) == x.shape[1] < len(v))))
    return out


def _design(samples: pd.DataFrame, batch: str, group: str | None) -> tuple[np.ndarray, int]:
    b = pd.get_dummies(samples[batch].astype(str), dtype=float)
    parts = [b]
    if group and group in samples and group != batch:
        g = pd.get_dummies(samples[group].astype(str), drop_first=True, dtype=float)
        parts.append(g)
    X = pd.concat(parts, axis=1).to_numpy()
    # drop columns that make the design singular (a group nested in one batch)
    keep = []
    for j in range(X.shape[1]):
        trial = X[:, [*keep, j]]
        if np.linalg.matrix_rank(trial) == len(keep) + 1:
            keep.append(j)
    return X[:, keep], b.shape[1]


def _nb_glm(y: np.ndarray, X: np.ndarray, offset: np.ndarray, phi: np.ndarray, n_iter: int = 30) -> np.ndarray:
    """Coefficients of a negative binomial GLM (log link) for every gene at once (IRLS, fixed dispersion)."""
    G, n = y.shape
    p = X.shape[1]
    beta = np.zeros((G, p))
    lm = np.log(np.maximum(y, 0.5)) - offset
    beta = np.linalg.lstsq(X, lm.T, rcond=None)[0].T
    for _ in range(n_iter):
        eta = beta @ X.T + offset
        mu = np.exp(np.clip(eta, -30, 30))
        w = mu / (1 + phi[:, None] * mu)
        z = eta - offset + (y - mu) / mu
        A = np.einsum("ni,gn,nj->gij", X, w, X) + 1e-8 * np.eye(p)
        rhs = np.einsum("ni,gn->gi", X, w * z)
        new = np.linalg.solve(A, rhs[..., None])[..., 0]
        if np.nanmax(np.abs(new - beta)) < 1e-6:
            beta = new
            break
        beta = new
    return beta


def _moment_disp(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    num = ((y - mu) ** 2 - mu).sum(axis=1)
    den = (mu ** 2).sum(axis=1)
    return np.clip(np.where(den > 0, num / np.maximum(den, 1e-12), 0.0), 1e-4, 10.0)


def combat_seq(counts: pd.DataFrame, samples: pd.DataFrame, batch: str, group: str | None = None,
               progress=None) -> BatchResult:
    """ComBat-seq on raw counts (genes x samples). ``group`` keeps the biological difference out of the batch
    estimate. Genes with zero counts in a whole batch are left as they are."""
    problems = check_design(samples, batch, group)
    if problems:
        raise BatchError(" ".join(problems))
    samples = samples.loc[counts.columns]
    y_all = counts.to_numpy(dtype=float)
    keep = (y_all > 0).sum(axis=1) >= 2
    bvals = samples[batch].astype(str).to_numpy()
    for lv in np.unique(bvals):  # all-zero in a batch: not adjustable (sva does the same)
        keep &= y_all[:, bvals == lv].sum(axis=1) > 0
    y = y_all[keep]
    X, n_batch = _design(samples, batch, group)
    lib = y_all.sum(axis=0)
    offset = np.broadcast_to(np.log(lib / np.exp(np.log(lib).mean())), y.shape)
    if progress:
        progress(0.1, "Fitting the count model")
    phi0 = np.full(len(y), 0.1)
    beta = _nb_glm(y, X, offset, phi0)
    mu = np.exp(beta @ X.T + offset)
    phi = _moment_disp(y, mu)
    beta = _nb_glm(y, X, offset, phi)
    mu = np.exp(beta @ X.T + offset)
    levels = list(pd.get_dummies(samples[batch].astype(str)).columns)
    n_k = np.array([(bvals == lv).sum() for lv in levels], dtype=float)
    gamma = beta[:, :n_batch]
    gamma = gamma - (gamma @ (n_k / n_k.sum()))[:, None]  # batch effects around their weighted mean
    phi_b = np.column_stack([_moment_disp(y[:, bvals == lv], mu[:, bvals == lv]) for lv in levels])
    phi_star = phi_b.mean(axis=1)
    if progress:
        progress(0.6, "Moving counts to the batch-free distribution")
    new = y.copy()
    for k, lv in enumerate(levels):
        idx = np.where(bvals == lv)[0]
        yo, mo = y[:, idx], mu[:, idx]
        ms = np.exp(np.log(mo) - gamma[:, [k]])
        r_old, r_new = 1 / phi_b[:, [k]], 1 / phi_star[:, None]
        p = stats.nbinom.cdf(yo - 1, r_old, r_old / (r_old + mo))
        q = 1 + stats.nbinom.ppf(np.clip(p, 0, 1 - 1e-12), r_new, r_new / (r_new + ms))
        out = np.where((yo <= 1) | (np.abs(p - 1) < 1e-4) | ~np.isfinite(q), yo, q)
        new[:, idx] = out
    res = y_all.copy()
    res[keep] = new
    corrected = pd.DataFrame(np.round(res).astype(np.int64), index=counts.index, columns=counts.columns)
    notes = [f"{int((~keep).sum()):,} genes with no reads in a whole batch (or in fewer than 2 samples) were left "
             "unchanged."] if (~keep).any() else []
    return BatchResult("ComBat-seq", batch, group, corrected, corrected_log=Q.vst(corrected), notes=notes,
                       settings={"batch": batch, "group": group, "shrink": False})


def ruvg(counts: pd.DataFrame, samples: pd.DataFrame, k: int = 1, group: str | None = None,
         n_controls: int = 1000, batch: str = "", controls: list[str] | None = None) -> BatchResult:
    """RUVg: unwanted factors from control genes. Without a list, the controls are the expressed genes that
    differ least between the groups (smallest F statistic on log counts)."""
    samples = samples.loc[counts.columns]
    filt = Q.filter_low_counts(counts)
    if len(filt) < 50:
        raise BatchError("Too few expressed genes for RUV (fewer than 50 pass the count filter).")
    logc = np.log1p(Q.normalized_counts(filt))
    if controls:
        ctrl = [g for g in controls if g in logc.index]
        if len(ctrl) < 20:
            raise BatchError(f"Only {len(ctrl)} of the control genes are expressed: RUV needs at least 20.")
    else:
        if group and group in samples and samples[group].nunique() > 1:
            groups = samples[group].astype(str)
            f = stats.f_oneway(*[logc.loc[:, groups == g].to_numpy() for g in groups.unique()], axis=1).statistic
            f = pd.Series(np.nan_to_num(f, nan=0.0), index=logc.index)
            ctrl = list(f.sort_values().index[: min(n_controls, len(f) // 2)])
        else:
            ctrl = list(logc.var(axis=1).sort_values().index[: min(n_controls, len(logc) // 2)])
    k = max(1, min(int(k), len(samples) - 2))
    Yc = logc.loc[ctrl].T.to_numpy()
    Yc = Yc - Yc.mean(axis=0)
    U, d, _ = np.linalg.svd(Yc, full_matrices=False)
    W = U[:, :k] * d[:k]
    W = W / W.std(axis=0, ddof=1)
    factors = pd.DataFrame(W, index=counts.columns, columns=[f"RUV_W{i + 1}" for i in range(k)])
    Y = logc.T.to_numpy()
    Yc_all = Y - Y.mean(axis=0)
    alpha = np.linalg.lstsq(W, Yc_all, rcond=None)[0]
    corr = pd.DataFrame((Y - W @ alpha).T, index=logc.index, columns=logc.columns)
    return BatchResult("RUVg", batch, group, counts, factors=factors, corrected_log=corr,
                       notes=[f"{len(ctrl):,} control genes; {k} unwanted factor(s)."],
                       settings={"k": k, "group": group, "n_controls": len(ctrl)})


def batch_strength(values: pd.DataFrame, samples: pd.DataFrame, batch: str, n_pcs: int = 5) -> float:
    """How much of the first PCs is explained by the batch (mean R² over PCs 1-n weighted by their variance)."""
    r = Q.pca(values, n_components=n_pcs)
    b = pd.get_dummies(samples.loc[r.scores.index, batch].astype(str), dtype=float).to_numpy()
    tot, acc = 0.0, 0.0
    for j, pc in enumerate(r.scores.columns[:n_pcs]):
        s = r.scores[pc].to_numpy()
        beta = np.linalg.lstsq(b, s, rcond=None)[0]
        ss = ((s - s.mean()) ** 2).sum()
        r2 = 1 - ((s - b @ beta) ** 2).sum() / ss if ss > 0 else 0.0
        w = float(r.variance_ratio.iloc[j])
        acc += w * r2
        tot += w
    return acc / tot if tot else 0.0


# ---------------------------------------------------------------- batch-effect check
@dataclass
class BatchCheck:
    """How strong a batch effect is and what to do about it."""

    batch: str
    group: str | None
    shares: pd.DataFrame          # per PC: batch, group, shared, residual (fractions) + weight
    summary: dict                 # weighted shares over the PCs
    silhouette: float             # mean silhouette of samples by batch on the main PCs (-1..1)
    confounding: float            # Cramér's V between batch and group (0 = balanced, 1 = fully confounded)
    verdict: str                  # "not needed" | "covariate" | "combat" | "confounded"
    title: str
    reason: str
    notes: list[str] = field(default_factory=list)


def _r2(X: np.ndarray, y: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(y)), X]) if X.size else np.ones((len(y), 1))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - X @ beta) ** 2).sum() / ss) if ss > 0 else 0.0


def _dummies(s: pd.Series) -> np.ndarray:
    return pd.get_dummies(s.astype(str), drop_first=True, dtype=float).to_numpy()


def silhouette(points: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette width (Euclidean). Positive = samples sit with their own label."""
    labels = np.asarray(labels).astype(str)
    if len(set(labels)) < 2:
        return 0.0
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    out = []
    for i, li in enumerate(labels):
        same = (labels == li)
        same[i] = False
        if not same.any():
            continue
        a = d[i, same].mean()
        b = min(d[i, labels == lj].mean() for lj in set(labels) if lj != li)
        out.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(out)) if out else 0.0


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    tab = pd.crosstab(a.astype(str), b.astype(str)).to_numpy(float)
    if min(tab.shape) < 2:
        return 0.0
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    return float(np.sqrt(chi2 / (tab.sum() * (min(tab.shape) - 1))))


def check_batch(values: pd.DataFrame, samples: pd.DataFrame, batch: str, group: str | None = None,
                n_pcs: int = 5) -> BatchCheck:
    """PVCA-style split of the main PCs into batch / group / shared / residual, plus a silhouette score by
    batch and a confounding check, turned into a recommendation."""
    r = Q.pca(values, n_components=min(n_pcs, values.shape[1] - 1))
    sm = samples.loc[r.scores.index]
    b = _dummies(sm[batch])
    g = _dummies(sm[group]) if group else np.empty((len(sm), 0))
    rows = []
    for j, pc in enumerate(r.scores.columns):
        y = r.scores[pc].to_numpy()
        rb, rg = _r2(b, y), (_r2(g, y) if group else 0.0)
        rbg = _r2(np.column_stack([b, g]) if group else b, y)
        ub = max(rbg - rg, 0.0) if group else rb
        ug = max(rbg - rb, 0.0) if group else 0.0
        shared = max(rbg - ub - ug, 0.0)
        rows.append({"PC": pc, "weight": float(r.variance_ratio.iloc[j]), batch: ub,
                     **({group: ug} if group else {}), "shared": shared, "residual": max(1 - rbg, 0.0)})
    shares = pd.DataFrame(rows).set_index("PC")
    w = shares["weight"] / shares["weight"].sum()
    summary = {c: float((shares[c] * w).sum()) for c in shares.columns if c != "weight"}
    sil = silhouette(r.scores.to_numpy()[:, :min(3, r.scores.shape[1])], sm[batch].to_numpy())
    conf = cramers_v(sm[batch], sm[group]) if group else 0.0
    notes = []
    fb = summary[batch]
    fg = summary.get(group, 0.0) if group else 0.0
    if group:
        per_batch = sm.groupby(sm[batch].astype(str))[group].nunique()
        only_one = bool((per_batch <= 1).all())
    else:
        only_one = False
    if group and (only_one or conf > 0.9):
        verdict, title = "confounded", "Cannot separate batch from groups"
        reason = (f"Every {batch} holds only one {group} (or nearly so: Cramér's V {conf:.2f}). Any correction "
                  f"would also remove your biology. Interpret results with care and balance the design next time.")
    elif fb < 0.1 and sil < 0.15:
        verdict, title = "not needed", "Correction not needed"
        reason = (f"{batch} explains {fb:.0%} of the main PCs and samples do not cluster by it "
                  f"(silhouette {sil:.2f}).")
    elif fb < 0.3 and sil < 0.4:
        verdict, title = "covariate", f"Add {batch} as a covariate in Differential expression"
        reason = (f"{batch} explains {fb:.0%} of the main PCs (silhouette {sil:.2f}). That is moderate: modelling it "
                  f"in DE (under 'Account for') handles it without changing the counts.")
    else:
        verdict, title = "combat", f"Correct with ComBat-seq (and keep {batch} as a DE covariate)"
        reason = (f"{batch} explains {fb:.0%} of the main PCs" + (f", more than {group} ({fg:.0%})" if group and
                  fb > fg else "") + f", and samples cluster by it (silhouette {sil:.2f}). Correct the counts for "
                  f"PCA, clustering, heatmaps and WGCNA; for DE, modelling {batch} as a covariate is still the "
                  f"statistically safer choice.")
    if group and 0.5 < conf <= 0.9:
        notes.append(f"{batch} and {group} are partly confounded (Cramér's V {conf:.2f}): some of the group "
                     f"difference may be removed by a correction. A DE covariate is safer than ComBat-seq here.")
    if sm[batch].astype(str).value_counts().min() < 2:
        notes.append(f"At least one {batch} has a single sample; its batch effect cannot be estimated well.")
    return BatchCheck(batch, group, shares, summary, sil, conf, verdict, title, reason, notes)
