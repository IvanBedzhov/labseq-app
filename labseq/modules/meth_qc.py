"""Methylation QC: conversion (spike-ins, CHH), coverage per CpG, M-bias, methylation levels, correlation, PCA."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import meth_plots as MP
from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import methylation as MA
from labseq.core import methylation as ME
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules import meth_import as MI

SECTION = "Methylation QC"
CONVERSION_OK = 99.0


def _sampled_long(md: ME.MethData, min_cov: int, n: int = 20_000) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(0)
    rows = []
    for j, smp in enumerate(md.samples.index):
        ok = np.flatnonzero(md.cov[:, j] >= min_cov)
        if len(ok) > n:
            ok = rng.choice(ok, n, replace=False)
        v = md.meth[ok, j] / md.cov[ok, j] * 100
        rows.append(pd.DataFrame({"sample": smp, "group": str(md.samples.loc[smp, "group"]), "value": v}))
    return pd.concat(rows, ignore_index=True)


def _mds(mat: pd.DataFrame):
    import inspect

    import numpy as np
    from sklearn.manifold import MDS

    d = 1 - mat.corr().to_numpy()
    d = np.clip((d + d.T) / 2, 0, 2)
    np.fill_diagonal(d, 0)
    # scikit-learn renamed dissimilarity= to metric= (the old metric= became metric_mds=)
    pre = {"metric": "precomputed"} if "metric_mds" in inspect.signature(MDS).parameters else \
        {"dissimilarity": "precomputed"}
    xy = MDS(n_components=2, random_state=0, n_init=4, **pre).fit_transform(d)
    scores = pd.DataFrame(xy, index=mat.columns, columns=["MDS1", "MDS2"])
    return scores, pd.Series([np.nan, np.nan], index=scores.columns)


def _pca(mat: pd.DataFrame):
    from sklearn.decomposition import PCA

    x = mat.T.to_numpy()
    x = x - x.mean(axis=0)
    n = min(5, x.shape[0], x.shape[1])
    p = PCA(n_components=n).fit(x)
    scores = pd.DataFrame(p.transform(x), index=mat.columns, columns=[f"PC{i + 1}" for i in range(n)])
    return scores, pd.Series(p.explained_variance_ratio_, index=scores.columns)


class MethQC(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Quality control: methylation")
        md = MI.needs(ws)
        if md is None:
            return
        if md.qc is None:
            md.qc = ME.qc_from_counts(md)
        names = ["Conversion", "Coverage", "Methylation levels", "M-bias", "Sample similarity"]
        tabs = dict(zip(names, ui.tabs(names, key="mqc_tabs"), strict=True))
        for n, fn in (("Conversion", self._conversion), ("Coverage", self._coverage),
                      ("Methylation levels", self._levels), ("M-bias", self._mbias),
                      ("Sample similarity", self._similarity)):
            with tabs[n], ui.guarded(n):
                fn(ws, md)

    def _conversion(self, ws, md: ME.MethData) -> None:
        qc = md.qc
        conv = qc["conversion (%)"].astype(float)
        if conv.isna().all():
            ui.problem("These files have no spike-in contigs (lambda, pUC19) and no CHH calls, so the conversion "
                       "rate can't be measured here. Check it in your pipeline report (Bismark, nf-core/methylseq "
                       "MultiQC), or load Bismark cytosine reports (CX_report) or files that include the lambda "
                       "contig.", what="No conversion control in these files")
        else:
            low = conv[conv < CONVERSION_OK]
            if len(low):
                st.warning(f"**Conversion below {CONVERSION_OK:g} % in {', '.join(low.index)}.** Unconverted "
                           "cytosines are read as methylated, so these samples look more methylated than they are "
                           "(about 1 percentage point per point of missing conversion at unmethylated sites). "
                           "Interpret small differences with care.", icon=":material/warning:")
            else:
                st.success(f"Conversion is at least {CONVERSION_OK:g} % in every sample with a control.",
                           icon=":material/check_circle:")
            q = qc.copy()
            q["conversion (%)"] = conv
            ui.figure(ws, "mqc_conv", MP.qc_bars(q.dropna(subset=["conversion (%)"]), "conversion (%)",
                                                   "Conversion rate", CONVERSION_OK, "% converted"),
                      lambda: MP.s_qc_bars(q.dropna(subset=["conversion (%)"]), "conversion (%)", "Conversion rate",
                                           CONVERSION_OK, "% converted"),
                      section=SECTION, title="Conversion rate",
                      caption="From the unmethylated lambda spike-in when present, else from CHH methylation "
                              "(nearly zero in most mammalian cells; neurons and stem cells have some CH "
                              "methylation, which makes this estimate a little low).")
        if qc["pUC19 methylation (%)"].notna().any():
            st.caption("pUC19 (CpG-methylated control): methylation should be high (≥ 95 %); lower values mean "
                       "5mC was lost or over-converted.")
        show = qc.drop(columns=[c for c in ("mark",) if c in qc])
        st.dataframe(show, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                           for c in show.columns if show[c].dtype.kind == "f"})
        ui.table_download(show, "methylation QC", "mqc_tbl")

    def _coverage(self, ws, md: ME.MethData) -> None:
        h = MA.coverage_hist(md)
        groups = md.samples["group"].astype(str)
        ui.figure(ws, "mqc_cov", MP.lines_by_sample(h, "CpGs by coverage", "Reads per CpG (60 = 60 or more)",
                                                   "CpGs", groups),
                  lambda: MP.s_lines_by_sample(h, "CpGs by coverage", "Reads per CpG", "CpGs", groups),
                  section=SECTION, title="CpGs by coverage")
        cum = h.iloc[::-1].cumsum().iloc[::-1]
        pct = cum.div(cum.iloc[0]) * 100
        rows = {s: {f"≥ {k}x": float(pct.loc[k, s]) for k in (1, 5, 10, 20) if k in pct.index} for s in pct.columns}
        st.markdown("**Share of covered CpGs with at least N reads (%)**")
        st.dataframe(pd.DataFrame(rows).T.round(1), width="stretch")
        st.caption("Differential methylation uses CpGs with at least 5 reads per sample by default (change it on "
                   "that page). Regions with too little coverage are left out and the pages say how many.")

    def _levels(self, ws, md: ME.MethData) -> None:
        mc = st.number_input("Reads per CpG at least", 1, 50, 5, key="mqc_lev_cov")
        hb = MA.beta_hist(md, int(mc))
        groups = md.samples["group"].astype(str)
        marks = md.samples["mark"].astype(str).map(lambda m: ME.MARK_SHORT.get(m, m))
        ui.figure(ws, "mqc_beta", MP.lines_by_sample(hb, "Distribution of CpG methylation", "% methylation",
                                                    "% of CpGs", groups, marks=marks),
                  lambda: MP.s_lines_by_sample(hb, "Distribution of CpG methylation", "% methylation", "% of CpGs",
                                               groups, marks=marks),
                  section=SECTION, title="Distribution of CpG methylation",
                  caption="Total (5mC + 5hmC) samples are usually bimodal: most CpGs near 100 %, CpG islands near "
                          "0 %. 5hmC samples are mostly low (a few %), with tissue-specific high sites.")
        kind = st.radio("Per sample", ["Violin", "Density"], horizontal=True, key="mqc_vkind")
        long = _sampled_long(md, int(mc))
        ui.figure(ws, "mqc_violin", MP.violins(long, "CpG methylation per sample", kind=kind.lower()),
                  lambda: MP.s_violins(long, "CpG methylation per sample", kind=kind.lower()), section=SECTION,
                  title="CpG methylation per sample",
                  caption="Up to 20,000 random CpGs per sample (with enough reads).")
        q = md.qc.copy()
        ui.figure(ws, "mqc_global", MP.qc_bars(q, "global methylation (%)", "Global CpG methylation", None,
                                                 "% methylated"),
                  lambda: MP.s_qc_bars(q, "global methylation (%)", "Global CpG methylation", None, "% methylated"),
                  section=SECTION, title="Global CpG methylation")

    def _mbias(self, ws, md: ME.MethData) -> None:
        if not md.mbias:
            ui.problem("No Bismark M-bias reports were loaded. They show whether the read ends are biased (from "
                       "end repair or adapters) and should be trimmed before calling methylation; they are in the "
                       "Bismark / nf-core/methylseq output as *.M-bias.txt.", what="No M-bias reports")
            return
        ui.figure(ws, "mqc_mbias", MP.mbias(md.mbias), lambda: MP.s_mbias(md.mbias), section=SECTION,
                  title="M-bias", caption="Flat lines are good. A rise or drop at the first or last bases of a read "
                  "means those bases should be ignored (Bismark --ignore / MethylDackel --OT / --OB).")

    def _similarity(self, ws, md: ME.MethData) -> None:
        marks = md.marks()
        mark = st.radio("Mark", marks, format_func=ME.MARK_SHORT.get, horizontal=True, key="mqc_sim_mark") \
            if len(marks) > 1 else marks[0]
        ck = f"chrom_{ws.dataset_id()}_simmat_{mark}"
        if ck not in ws.cache:
            ws.cache[ck] = ui.long_task("Methylation of 1 kb windows", MA.sample_matrix, md, mark, estimate=6)
        mat = ws.cache[ck]
        if mat is None or mat.shape[0] < 10 or mat.shape[1] < 2:
            ui.problem("Too few windows are covered in every sample to compare them (or only one sample).",
                       what="Not enough shared coverage")
            return
        smp = md.samples.loc[mat.columns]
        corr = mat.corr()
        c = st.columns(2)
        with c[0]:
            ui.figure(ws, f"mqc_corr_{mark}", P.correlation_heatmap(corr, smp, ["group"]),
                      lambda: S.correlation_heatmap(corr, smp, ["group"]), section=SECTION,
                      title=f"Sample correlation ({ME.MARK_SHORT[mark]})")
        v = mat.var(axis=1)
        with c[1], ui.guarded("the sample map"):  # a failing map leaves its note here, not below the page
            how = st.radio("Map", ["PCA", "MDS"], horizontal=True, key="mqc_map",
                           help="MDS places samples by 1 − correlation (like limma's plotMDS).")
            top = mat.loc[v.sort_values(ascending=False).index[:min(5000, len(v))]]
            scores, var = _pca(top) if how == "PCA" else _mds(top)
            x, y = scores.columns[:2]
            ui.figure(ws, f"mqc_pca_{mark}", P.pca(scores, var, smp, "group", None, x=x, y=y, label=True,
                                                    title=f"Sample similarity ({how})"),
                      lambda: S.pca(scores, var, smp, "group", None, x=x, y=y, label=True,
                                    title=f"Sample similarity ({how})"), section=SECTION,
                      title=f"{how} ({ME.MARK_SHORT[mark]})")
        st.caption(f"{len(mat):,} windows of 1 kb with ≥ 3 CpGs and ≥ 5 reads in every sample; maps use the "
                   f"{len(top):,} most variable. Replicates should sit together.")
        n_top = st.slider("Most variable windows in the heatmap", 50, 2000, 500, 50, key="mqc_var_n")
        hv = mat.loc[v.sort_values(ascending=False).index[:n_top]]
        grp = smp["group"].astype(str)
        ui.figure(ws, f"mqc_varheat_{mark}", MP.meth_heatmap(hv, grp, f"Most variable windows ({ME.MARK_SHORT[mark]})"),
                  lambda: MP.s_meth_heatmap(hv, grp, f"Most variable windows ({ME.MARK_SHORT[mark]})"),
                  section=SECTION, title=f"Most variable windows ({ME.MARK_SHORT[mark]})",
                  caption="% methylation of the 1 kb windows that differ most between samples, clustered.")


MODULE = MethQC(
    id="meth_qc",
    name="Quality control",
    category="Quality control",
    description="Methylation QC: conversion rate from lambda / pUC19 spike-ins or CHH (warning below 99 %), CpG "
                "coverage, M-bias, methylation distributions, sample correlation and PCA.",
    icon=":material/fact_check:",
    requires=("meth",),
    order=10,
    assays=("meth",),
)
