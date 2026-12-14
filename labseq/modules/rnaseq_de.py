"""Differential expression (PyDESeq2): set up comparisons, view volcano/MA/heatmap, look up genes."""

from __future__ import annotations

import numpy as np
import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis.deseq import DEResult, DESettings, run_de
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "Differential expression"
CONTROL_WORDS = ("wt", "wildtype", "wild_type", "wild-type", "control", "ctrl", "ctl", "untreated", "vehicle",
                 "veh", "dmso", "pbs", "mock", "naive", "baseline", "sham", "scr", "scramble", "sgnt", "shctrl", "day0")


def guess_reference(levels: list[str]) -> int:
    """Index of the level that looks like a control group (WT, control, DMSO…), else 0."""
    for i, lvl in enumerate(levels):
        if lvl.lower().replace(" ", "") in CONTROL_WORDS:
            return i
    for i, lvl in enumerate(levels):
        if any(w in lvl.lower() for w in ("control", "ctrl", "wt", "untreated", "vehicle", "dmso")):
            return i
    return 0


class RnaseqDE(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Differential expression")
        if not ui.needs(ws, self):
            return
        factors = ws.factor_columns()
        if not factors:
            st.info("Fill in the sample sheet with at least one column of groups (Import data).",
                    icon=":material/info:")
            return
        self._setup(ws, factors)
        res = ui.pick_result(ws, "de", "Comparison", "de_pick")
        if res is not None:
            st.divider()
            self._results(ws, res, factors)

    # ------------------------------------------------------------------ setup
    def _setup(self, ws: Workspace, factors: list[str]) -> None:
        with st.expander("New comparison", expanded=not ws.has("de"), icon=":material/add:"):
            c = st.columns(3)
            factor = c[0].selectbox("Compare groups in", factors, key="de_factor")
            levels = sorted(v for v in ws.samples[factor].astype(str).unique() if v not in ("", "nan"))
            ref = c[1].selectbox("Reference (baseline)", levels, index=guess_reference(levels), key=f"de_ref_{factor}")
            tgt_opts = [lv for lv in levels if lv != ref]
            tgt = c[2].selectbox("Test group", tgt_opts, key=f"de_tgt_{factor}")
            covs = st.multiselect("Account for (e.g. batch, other factors)", [f for f in factors if f != factor],
                                  key="de_covs",
                                  help="Added to the model before the tested factor, like ~ batch + condition.")
            c = st.columns(4)
            alpha = c[0].number_input("Adjusted p-value cut-off", 0.0001, 0.5, 0.05, step=0.01, format="%.4f",
                                      key="de_alpha")
            lfc = c[1].number_input("|log2 fold change| at least", 0.0, 10.0, 1.0, step=0.25, key="de_lfc",
                                    help="Used to call genes up/down in plots and lists. The test itself is log2FC ≠ 0.")
            minc = c[2].number_input("Min. reads per gene", 0, 1000, 10, key="de_minc")
            shrink = c[3].toggle("Shrink fold changes", True, key="de_shrink",
                                 help="Adds a log2FoldChange_shrunk column: more reliable for ranking low-count genes.")
            st.caption(f"Model: ~ {' + '.join([*covs, factor])}. Positive log2FC = higher in **{tgt}** than **{ref}**.")
            if st.button("Run DESeq2", type="primary", icon=":material/play_arrow:", key="de_run", disabled=not tgt):
                s = DESettings(factor, ref, tgt, list(covs), int(minc), None, float(alpha), float(lfc), shrink)
                try:
                    with st.spinner(f"Running DESeq2: {s.name}… (about a minute)"):
                        res = run_de(ws.counts.counts, ws.samples, s, ws.counts.gene_names)
                    name = s.name if not covs else f"{s.name} (+{', '.join(covs)})"
                    res.label = name
                    ws.put("de", name, res)
                    st.session_state["de_pick"] = name
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

    # ---------------------------------------------------------------- results
    def _results(self, ws: Workspace, res: DEResult, factors: list[str]) -> None:
        s = res.settings
        key = ui.slug(res.name)
        summ = res.summary()
        c = st.columns(3)
        c[0].metric("Genes tested", f"{summ['tested']:,}")
        c[1].metric(f"Up in {s.target}", f"{summ['up']:,}")
        c[2].metric(f"Down in {s.target}", f"{summ['down']:,}")
        st.caption(f"Significant: adjusted p < {s.alpha:g} and |log2 fold change| ≥ {s.lfc_threshold:g}. "
                   f"Model {s.design}.")
        with st.expander("Details", icon=":material/notes:"):
            for line in res.log:
                st.write("- " + line)

        tab_v, tab_ma, tab_hm, tab_tbl, tab_gene = st.tabs(
            ["Volcano", "MA plot", "Heatmap", "Gene table", "Gene lookup"])
        with tab_v:
            c = st.columns([1, 3])
            n_lab = c[0].number_input("Label top genes", 0, 100, 10, key=f"de_nlab_{key}")
            hl = c[1].text_input("Also label (comma-separated symbols)", key=f"de_hl_{key}")
            highlight = [g.strip() for g in hl.split(",") if g.strip()]
            title = f"{s.target} vs {s.reference}"
            ui.figure(ws, f"de_volcano_{key}",
                      P.volcano(res.table, s.alpha, s.lfc_threshold, title, int(n_lab), highlight),
                      lambda: S.volcano(res.table, s.alpha, s.lfc_threshold, title, int(n_lab), highlight),
                      section=SECTION, title=f"Volcano: {title}")
        with tab_ma:
            ui.figure(ws, f"de_ma_{key}", P.ma_plot(res.table, s.alpha, s.lfc_threshold, res.name),
                      lambda: S.ma_plot(res.table, s.alpha, s.lfc_threshold, res.name),
                      section=SECTION, title=f"MA plot: {res.name}")
        with tab_hm:
            c = st.columns(3)
            n = c[0].number_input("Top genes", 5, 500, 50, key=f"de_hm_n_{key}")
            group_by = c[1].selectbox("Group samples by", factors, index=factors.index(s.factor), key=f"de_hm_g_{key}")
            only = c[2].toggle("Only the two compared groups", True, key=f"de_hm_only_{key}")
            sig = res.significant().sort_values("pvalue").head(int(n))
            if sig.empty:
                st.info("No significant genes at these cut-offs.")
            else:
                cols = res.normalized.columns
                if only:
                    g = res.samples[s.factor].astype(str)
                    cols = [c_ for c_ in cols if g.get(c_) in (s.reference, s.target)]
                values = np.log2(res.normalized.loc[sig.index, cols] + 1)
                names = res.table["gene_name"]
                ui.figure(ws, f"de_hm_{key}", P.expression_heatmap(values, names, res.samples, group_by, res.name),
                          lambda: S.expression_heatmap(values, names, res.samples, group_by, res.name),
                          section=SECTION, title=f"Top {len(sig)} genes: {res.name}",
                          caption="Row z-scores of log2 normalised counts.")
        with tab_tbl:
            c = st.columns([2, 1])
            q = c[0].text_input("Search gene", key=f"de_q_{key}")
            only_sig = c[1].toggle("Significant only", True, key=f"de_sig_{key}")
            t = res.significant() if only_sig else res.table
            if q:
                t = t[t["gene_name"].str.contains(q, case=False, regex=False) | t.index.str.contains(q, case=False, regex=False)]
            st.dataframe(t, width="stretch", height=420, column_config={
                "pvalue": st.column_config.NumberColumn(format="%.2e"),
                "padj": st.column_config.NumberColumn(format="%.2e"),
                "baseMean": st.column_config.NumberColumn(format="%.1f"),
                "log2FoldChange": st.column_config.NumberColumn(format="%.2f"),
                "log2FoldChange_shrunk": st.column_config.NumberColumn(format="%.2f"),
                "lfcSE": st.column_config.NumberColumn(format="%.3f"),
                "stat": st.column_config.NumberColumn(format="%.2f"),
            })
            st.caption(f"{len(t):,} genes shown. Downloads contain all tested genes.")
            ui.table_download(res.table, f"DE {res.name}", f"de_tbl_{key}")
        with tab_gene:
            names = res.table["gene_name"]
            options = list(res.table.index)
            gid = st.selectbox("Gene", options, format_func=lambda i: f"{names[i]} ({i})" if names[i] != i else i,
                               key=f"de_gene_{key}")
            if gid:
                g_by = st.selectbox("Group by", factors, index=factors.index(s.factor), key=f"de_gene_by_{key}")
                r = res.table.loc[gid]
                st.write(f"log2FC **{r['log2FoldChange']:.2f}**, padj **{r['padj']:.2e}**"
                         if np.isfinite(r["padj"]) else f"log2FC **{r['log2FoldChange']:.2f}**, padj not computed "
                         "(filtered as low count or outlier)")
                ui.figure(ws, f"de_gene_{key}_{gid}",
                          P.gene_expression(res.normalized, gid, names[gid], res.samples, g_by),
                          lambda: S.gene_expression(res.normalized, gid, names[gid], res.samples, g_by),
                          section=SECTION, title=f"{names[gid]} expression")


MODULE = RnaseqDE(
    id="rnaseq_de",
    name="Differential expression",
    category="Bulk RNA-seq",
    description="DESeq2 (PyDESeq2) with covariates, volcano, MA plot, heatmap, gene table and gene lookup.",
    icon=":material/compare_arrows:",
    requires=("counts", "samples"),
    provides=("de",),
    order=20,
)
