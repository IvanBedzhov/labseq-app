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


# --------------------------------------------------------------------------- cell types

# Canonical markers (human symbols; mouse genes match the same symbols case-insensitively).
CELL_MARKERS: dict[str, list[str]] = {
    "T cells": ["CD3E", "CD3D", "CD3G", "CD2", "CD5", "CD6", "TRAT1", "LCK"],
    "CD8 T cells": ["CD8A", "CD8B", "GZMK", "CD3E"],
    "B cells": ["CD79A", "CD79B", "CD19", "MS4A1", "CR2", "PAX5", "BLK"],
    "Plasma cells": ["JCHAIN", "MZB1", "XBP1", "SDC1", "IGHG1"],
    "NK cells": ["NKG7", "KLRD1", "NCR1", "KLRB1", "PRF1", "GZMA"],
    "Monocytes / macrophages": ["CD14", "CD68", "CSF1R", "LYZ", "C1QA", "C1QB", "C1QC", "ADGRE1", "FCGR1A",
                                "MRC1"],
    "Dendritic cells": ["ITGAX", "FLT3", "CD1C", "CLEC9A", "XCR1", "CCR7"],
    "Neutrophils": ["S100A8", "S100A9", "CSF3R", "CXCR2", "MPO", "ELANE", "LY6G"],
    "Mast cells": ["CPA3", "MS4A2", "KIT", "TPSAB1", "MCPT4"],
    "Endothelial cells": ["PECAM1", "CDH5", "KDR", "VWF", "TEK", "EMCN", "CLDN5"],
    "Fibroblasts": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA", "FBLN1"],
    "Smooth muscle": ["ACTA2", "MYH11", "TAGLN", "CNN1", "DES"],
    "Epithelial cells": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4"],
    "Keratinocytes": ["KRT5", "KRT14", "KRT1", "KRT10"],
    "Hepatocytes": ["ALB", "APOA1", "TTR", "SERPINA1", "CYP3A4", "TF"],
    "Neurons": ["RBFOX3", "SNAP25", "SYT1", "STMN2", "TUBB3"],
    "Astrocytes": ["GFAP", "AQP4", "ALDH1L1", "SLC1A3"],
    "Erythroid cells": ["HBB", "HBA1", "HBA2", "ALAS2", "GYPA", "HBB-BS", "HBA-A1"],
    "Adipocytes": ["ADIPOQ", "LEP", "PLIN1", "CIDEA", "FABP4"],
}


def marker_scores(log_expr: pd.DataFrame, gene_names: pd.Series, markers: dict[str, list[str]] | None = None,
                  min_genes: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell-type scores (cell types x samples): mean z-score of each cell type's markers (MCP-counter-like).

    Scores compare samples with each other; they are not proportions. Returns (scores, markers found).
    """
    e = _symbols(log_expr, gene_names)
    sd = e.std(axis=1).replace(0, np.nan)
    z = e.sub(e.mean(axis=1), axis=0).div(sd, axis=0)
    rows, found = {}, []
    for ct, genes in (markers or CELL_MARKERS).items():
        g = [x.upper() for x in genes if x.upper() in z.index and z.loc[x.upper()].notna().all()]
        found.append({"cell_type": ct, "markers_found": len(g), "markers": ", ".join(g)})
        if len(g) >= min_genes:
            rows[ct] = z.loc[g].mean(axis=0)
    return pd.DataFrame(rows).T, pd.DataFrame(found)


def read_signature(data: bytes, name: str = "") -> pd.DataFrame:
    """A signature matrix (genes x cell types; e.g. LM22 or one made from single-cell data)."""
    import io

    if name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data), index_col=0)
    else:
        text = data.decode("utf-8", errors="replace")
        sep = "\t" if text.count("\t") > text.count(",") else ","
        df = pd.read_csv(io.StringIO(text), sep=sep, index_col=0)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    if df.shape[1] < 2:
        raise ValueError("A signature matrix needs one column per cell type (at least two).")
    df.index = df.index.astype(str)
    return df.fillna(0)


def nnls_deconvolution(normalized: pd.DataFrame, gene_names: pd.Series, signature: pd.DataFrame
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell-type proportions per sample by non-negative least squares on linear-scale expression.

    Returns (proportions: cell types x samples, fit: per-sample genes used, RMSE and correlation).
    """
    from scipy.optimize import nnls

    e = _symbols(normalized, gene_names)
    sig = signature.copy()
    sig.index = sig.index.str.upper()
    sig = sig.groupby(level=0).mean()
    common = sig.index.intersection(e.index)
    if len(common) < 10:
        raise ValueError(f"Only {len(common)} genes of the signature matrix are in the data.")
    a = sig.loc[common].values
    scale = a.max() or 1.0
    a = a / scale
    props, fit = {}, []
    for s in e.columns:
        b = e.loc[common, s].values
        b = b / (b.max() or 1.0)
        w, rnorm = nnls(a, b)
        tot = w.sum() or 1.0
        props[s] = w / tot
        pred = a @ w
        r = float(np.corrcoef(pred, b)[0, 1]) if np.std(pred) > 0 else float("nan")
        fit.append({"sample": s, "genes_used": len(common), "rmse": float(rnorm / np.sqrt(len(b))), "r": r})
    return pd.DataFrame(props, index=sig.columns), pd.DataFrame(fit)
