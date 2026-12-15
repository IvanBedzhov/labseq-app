"""Gene-set scores per sample (GSVA, ssGSEA or mean z-score) and marker-based cell-type estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd

METHODS = {"gsva": "GSVA (Hänzelmann et al. 2013)", "ssgsea": "ssGSEA (Barbie et al. 2009)",
           "zscore": "Mean z-score of the genes (fast, simple)"}


def _symbols(expr: pd.DataFrame, gene_names: pd.Series) -> pd.DataFrame:
    """Expression indexed by upper-case symbol (duplicates averaged)."""
    e = expr.copy()
    e.index = gene_names.reindex(e.index).fillna(pd.Series(e.index, index=e.index)).astype(str).str.upper()
    return e.groupby(level=0).mean()


def score_sets(log_expr: pd.DataFrame, gene_names: pd.Series, sets: dict[str, list[str]],
               method: str = "gsva", min_size: int = 5, max_size: int = 1000, threads: int = 2) -> pd.DataFrame:
    """Scores (gene sets x samples) from log-scale expression (e.g. VST or log2 normalised counts)."""
    e = _symbols(log_expr, gene_names)
    up = {k: sorted({str(g).upper() for g in v} & set(e.index)) for k, v in sets.items()}
    up = {k: v for k, v in up.items() if min_size <= len(v) <= max_size}
    if not up:
        raise ValueError(f"No gene set has between {min_size} and {max_size} genes in the data.")
    if method == "zscore":
        sd = e.std(axis=1).replace(0, np.nan)
        z = e.sub(e.mean(axis=1), axis=0).div(sd, axis=0)
        return pd.DataFrame({k: z.loc[v].mean(axis=0) for k, v in up.items()}).T
    import gseapy

    if method == "ssgsea":
        r = gseapy.ssgsea(data=e, gene_sets=up, outdir=None, min_size=min_size, max_size=max_size,
                          threads=threads, verbose=False, no_plot=True)
        col = "NES"
    else:
        r = gseapy.gsva(data=e, gene_sets=up, outdir=None, kcdf="Gaussian", min_size=min_size,
                        max_size=max_size, threads=threads, verbose=False)
        col = "ES"
    d = r.res2d
    out = d.pivot(index="Term", columns="Name", values=col).astype(float)
    return out[[c for c in log_expr.columns if c in out.columns]]


def group_test(scores: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Per gene set: mean score per group and a test across groups (t-test for 2 groups, else ANOVA)."""
    from scipy import stats

    from labseq.analysis.limma import bh

    g = groups.reindex(scores.columns).astype(str)
    levels = [lv for lv in dict.fromkeys(g) if lv not in ("", "nan")]
    rows = []
    for term, v in scores.iterrows():
        parts = [v[g == lv].dropna().values for lv in levels]
        parts_ok = [p for p in parts if len(p) >= 2]
        if len(parts_ok) >= 2:
            p = stats.ttest_ind(*parts_ok[:2]).pvalue if len(parts_ok) == 2 else stats.f_oneway(*parts_ok).pvalue
        else:
            p = np.nan
        row = {"gene_set": term, "pvalue": p}
        row.update({f"mean {lv}": float(np.mean(x)) if len(x) else np.nan for lv, x in zip(levels, parts,
                                                                                            strict=True)})
        rows.append(row)
    out = pd.DataFrame(rows)
    out["padj"] = bh(out["pvalue"]).values
    return out.sort_values("pvalue").reset_index(drop=True)
