"""Differential expression: design builder (covariates, interactions, time course), DESeq2 or limma-voom,
volcano / MA / heatmap / gene plots with clickable tables, diagnostics and trend clusters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import codegen, trust, ui
from labseq import plots as P
from labseq import resources as RS
from labseq import static_plots as S
from labseq.analysis.deseq import ENGINES, SHRINK_METHODS, TESTS, DEResult, DESettings, all_pairs, run_de
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "Differential expression"
CONTROL_WORDS = ("wt", "wildtype", "wild_type", "wild-type", "control", "ctrl", "ctl", "untreated", "vehicle",
                 "veh", "dmso", "pbs", "mock", "naive", "baseline", "sham", "scr", "scramble", "sgnt", "shctrl", "day0")
TABLE_COLS = ["gene_name", "baseMean", "log2FoldChange", "log2FoldChange_shrunk", "lfcSE", "stat", "pvalue", "padj"]
NUM = {
    "pvalue": st.column_config.NumberColumn(format="%.2e", help=ui.HELP["pvalue"]),
    "padj": st.column_config.NumberColumn(format="%.2e", help=ui.HELP["padj"]),
    "baseMean": st.column_config.NumberColumn("mean count", format="%.1f", help=ui.HELP["baseMean"]),
    "log2FoldChange": st.column_config.NumberColumn("log2FC", format="%.2f", help=ui.HELP["log2FC"]),
    "log2FoldChange_shrunk": st.column_config.NumberColumn("log2FC shrunk", format="%.2f",
                                                           help=ui.HELP["shrinkage"]),
    "lfcSE": st.column_config.NumberColumn(format="%.3f", help=ui.HELP["lfcSE"]),
    "note": st.column_config.TextColumn("note", help="What to know about this row: few reads, signal in one group "
                                        "only, or a single sample that makes the difference."),
    "stat": st.column_config.NumberColumn(format="%.2f", help=ui.HELP["stat"]),
}


DE_KEYS = ("de_test", "de_engine", "de_factor", "de_ref", "de_tgt", "de_f2", "de_ref2", "de_tgt2", "de_covs",
           "de_alpha", "de_lfc", "de_minc", "de_shrink_m", "de_lfctest", "de_indep", "de_pairs_ref")


def guess_reference(levels: list[str]) -> int:
    """Index of the level that looks like a control group (WT, control, DMSO…), else 0."""
    for i, lvl in enumerate(levels):
        if lvl.lower().replace(" ", "") in CONTROL_WORDS:
            return i
    for i, lvl in enumerate(levels):
        if any(w in lvl.lower() for w in ("control", "ctrl", "wt", "untreated", "vehicle", "dmso")):
            return i
    return 0


def de_table(res: DEResult, notes: bool = False) -> pd.DataFrame:
    t = res.table[[c for c in TABLE_COLS if c in res.table.columns]]
    return t.assign(note=trust.row_notes(res)) if notes else t


def run_and_store(ws: Workspace, s: DESettings) -> str:
    """Run one comparison with a progress bar and store it. Returns its name."""
    counts = ws.test_counts()
    samples = ws.active_samples()
    res = ui.long_task(f"{ENGINES.get(s.engine, s.engine)}: {s.name}", run_de, counts, samples, s,
                       ws.counts.gene_names, estimate=60,
                       memory_gb=RS.estimate_deseq2(*counts.shape))
    name = s.name if not s.covariates else f"{s.name} (+{', '.join(s.covariates)})"
    if s.engine == "limma":
        name += " [limma]"
    if ws.excluded:
        res.log.append("Samples left out: " + ", ".join(sorted(ws.excluded)) + ".")
    if ws.raw_counts is not None:
        res.log.append("Tested on the original counts, not the batch-corrected ones"
                       + (f"; {', '.join(s.covariates)} is in the model." if s.covariates else
                          ". The batch is not in the model: pick it under 'Account for'."))
    res.label = name
    ws.put("de", name, res)
    return name


class RnaseqDE(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Differential expression")
        if not ui.needs(ws, self):
            return
        factors = ws.factor_columns()
        if not factors:
            ui.note("Fill in the sample sheet with at least one column of groups (Import data).")
            return
        if ws.excluded:
            st.caption(f":material/block: Left out of new comparisons: {', '.join(sorted(ws.excluded))} "
                       "(change this on the Quality control page).")
        self._setup(ws, factors)
        store = ws.store("de")
        if len(store) >= 2:
            self._overview(ws)
        res = ui.pick_result(ws, "de", "Comparison", "de_pick")
        if res is not None:
            st.divider()
            self._results(ws, res, factors)
            ui.end_analysis_code()

    # ------------------------------------------------------------------ setup
    def _setup(self, ws: Workspace, factors: list[str]) -> None:
        samples = ws.active_samples()
        with st.expander("New comparison", expanded=not ws.has("de"), icon=":material/add:"):
            ui.undo_reset("de_", st.columns([1, 2])[0], keys=DE_KEYS)
            c = st.columns([3, 2])
            test = c[0].radio("What do you want to test?", list(TESTS), format_func=TESTS.get, key="de_test",
                              help="Two groups: e.g. KO vs WT. Interaction: is the KO effect different in treated "
                                   "and untreated cells? Any change: e.g. genes that change over a time course.")
            engine = c[1].radio("Method", list(ENGINES), format_func=ENGINES.get, key="de_engine",
                                disabled=test == "lrt",
                                help="limma-voom is a second, independent method to compare with DESeq2.")
            if test == "lrt":
                engine = "deseq2"
            st.markdown("**Design**")
            c = st.columns(3)
            label = {"wald": "Compare groups in", "interaction": "Main factor (e.g. genotype)",
                     "lrt": "Groups or time points in"}[test]
            factor = c[0].selectbox(label, factors, key="de_factor")
            levels = [v for v in dict.fromkeys(samples[factor].astype(str)) if v not in ("", "nan")]
            levels_sorted = sorted(levels)
            ref = c[1].selectbox("Reference (baseline)", levels_sorted, index=guess_reference(levels_sorted),
                                 key=f"de_ref_{factor}")
            tgt_opts = [lv for lv in levels_sorted if lv != ref]
            tgt = c[2].selectbox("Test group" if test != "lrt" else "Fold changes shown for", tgt_opts,
                                 key=f"de_tgt_{factor}",
                                 help="With the likelihood ratio test, p-values are for any change; fold changes "
                                      "are shown for this group vs the reference." if test == "lrt" else None)
            f2 = r2 = t2 = ""
            if test == "interaction":
                others = [f for f in factors if f != factor]
                if not others:
                    st.warning("An interaction needs a second column of groups in the sample sheet (e.g. treatment).")
                    return
                c = st.columns(3)
                f2 = c[0].selectbox("Second factor (e.g. treatment)", others, key="de_f2")
                lv2 = sorted(v for v in samples[f2].astype(str).unique() if v not in ("", "nan"))
                r2 = c[1].selectbox("Its reference", lv2, index=guess_reference(lv2), key=f"de_r2_{f2}")
                t2 = c[2].selectbox("Its other level", [x for x in lv2 if x != r2], key=f"de_t2_{f2}")
            cov_opts = [f for f in factors if f not in (factor, f2)]
            fixed = ws.ui.get("corrected_batch") if ws.raw_counts is not None else None
            covs = st.multiselect("Account for (batch, donor, other factors)", cov_opts,
                                  default=[fixed] if fixed in cov_opts else None,
                                  key="de_covs" + (f"_{fixed}" if fixed else ""),
                                  help="Added to the model before the tested factor, like ~ batch + condition. "
                                       "Use it for batches, sequencing runs, donors or litters.")
            self._batch_hint(samples, factor, [c_ for c_ in cov_opts if c_ not in covs and c_ != fixed],
                             "de_covs" + (f"_{fixed}" if fixed else ""), covs)
            if ws.raw_counts is not None:
                st.caption(":material/info: The batch-corrected counts are for PCA, heatmaps and co-expression. The "
                           "test uses the original counts" + (f" with **{fixed}** in the model" if fixed in covs else "")
                           + ": testing corrected counts gives p-values that are too small.")
                if fixed in cov_opts and fixed not in covs:
                    st.warning(f"**{fixed}** is not in the model, so its effect stays in this comparison. Add it above "
                               "unless you left it out on purpose.", icon=":material/warning:")
            c = st.columns(4)
            alpha = c[0].number_input("Adjusted p-value cut-off", 0.0001, 0.5, 0.05, step=0.01, format="%.4f",
                                      key="de_alpha", help=ui.HELP["padj"])
            lfc = c[1].number_input("|log2 fold change| at least", 0.0, 10.0, 1.0, step=0.25, key="de_lfc",
                                    help="Used to call genes up/down in plots and lists.")
            minc = c[2].number_input("Min. reads per gene", 0, 1000, 10, key="de_minc",
                                     help="Genes with fewer reads in all but the smallest group's number of samples "
                                          "are removed before testing.")
            shrink = c[3].selectbox("Fold-change shrinkage", list(SHRINK_METHODS), format_func=SHRINK_METHODS.get,
                                    key="de_shrink_m", disabled=test == "lrt" or engine == "limma",
                                    help=ui.HELP["shrinkage"] + " Adds a log2FoldChange_shrunk column. (ashr is not "
                                         "available in Python.)")
            c = st.columns(2)
            lfc_test = c[0].toggle("Test against the fold-change cut-off (lfcThreshold)", False, key="de_lfctest",
                                   disabled=test != "wald" or lfc <= 0,
                                   help="p-values for |log2FC| > the cut-off, instead of log2FC ≠ 0. Stricter, and "
                                        "the right test when you only care about large changes.")
            indep = c[1].toggle("Independent filtering", True, key="de_indep", disabled=engine == "limma",
                                help="DESeq2 skips p-value adjustment for low-count genes that cannot reach "
                                     "significance, which gains power for the rest. Turn off to adjust all genes.")
            s = DESettings(factor, ref, tgt, list(covs), int(minc), None, float(alpha), float(lfc),
                           shrink != "none", shrink, bool(lfc_test and test == "wald"), bool(indep), engine, test,
                           f2, r2, t2)
            st.info(self._describe(s), icon=":material/functions:")
            c = st.columns([1, 2, 2])
            go = c[0].button("Run", type="primary", icon=":material/play_arrow:", key="de_run", disabled=not tgt)
            pairs_ok = test == "wald" and len(levels) > 2
            only_ref = c[2].toggle(f"Only against {ref}", True, key="de_pairs_ref", disabled=not pairs_ok)
            go_all = c[1].button(f"Run all pairwise comparisons of {factor}", key="de_run_pairs",
                                 icon=":material/grid_view:", disabled=not pairs_ok,
                                 help="Every group against the reference, or every pair of groups.")
            if go or go_all:
                try:
                    jobs = [s] if go else [DESettings(**{**s.__dict__, "reference": a, "target": b})
                                           for a, b in all_pairs(levels_sorted, ref if only_ref else None)]
                    name = ""
                    for j in jobs:
                        name = run_and_store(ws, j)
                    st.session_state["de_pick"] = name
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

    @staticmethod
    def _batch_hint(samples: pd.DataFrame, factor: str, left: list[str], key: str, covs: list[str]) -> None:
        """A batch-like column that the model leaves out: say so, with a button that adds it."""
        from labseq.analysis.batch import forgotten_batch

        def add(col: str) -> None:
            st.session_state[key] = [*covs, col]

        for col, ok in forgotten_batch(samples, left, factor):
            if ok:
                c = st.columns([4, 1], vertical_alignment="center")
                c[0].info(f"The sample sheet has a column **{col}**, but the model leaves it out. If it is a batch, "
                          "donor or litter, adding it removes its effect from the comparison.",
                          icon=":material/lightbulb:")
                c[1].button(f"Add {col} to the model", key=f"de_addcov_{col}", on_click=add, args=(col,),
                            icon=":material/add:", width="stretch")
            else:
                st.warning(f"**{col}** cannot be separated from **{factor}** in your samples (or leaves no "
                           "replicates), so a difference between the groups may come from it.",
                           icon=":material/warning:")

    @staticmethod
    def _describe(s: DESettings) -> str:
        adj = f" accounting for {', '.join(s.covariates)}" if s.covariates else ""
        model = f"Model `{s.design}`"
        if s.test == "interaction":
            return (f"{model}. Tests whether the **{s.target} vs {s.reference}** difference is different in "
                    f"**{s.target2}** than in **{s.reference2}**{adj} (difference of differences). Positive log2FC: "
                    f"the {s.target} effect is larger in {s.target2}.")
        if s.test == "lrt":
            return (f"{model}, reduced `{s.reduced}`. Finds genes that change anywhere across "
                    f"**{s.factor}**{adj}; then cluster them by their trend (Trends tab).")
        thr = f"|log2FC| > {s.lfc_threshold:g}" if s.lfc_test else "log2FC ≠ 0"
        return (f"{model}. Tests {thr} for **{s.target}** vs **{s.reference}**{adj}. Positive log2FC = higher in "
                f"{s.target}.")

    # --------------------------------------------------------------- overview
    def _overview(self, ws: Workspace) -> None:
        store = ws.store("de")
        with st.expander(f"All comparisons ({len(store)})", icon=":material/bar_chart:"):
            summ = pd.DataFrame({n: r.summary() for n, r in store.items()}).T[["up", "down", "tested"]]
            ui.figure(ws, "de_summary", P.de_summary(summ), lambda: S.de_summary(summ), section=SECTION,
                      title="Significant genes per comparison")
            c = st.columns([2, 1])
            c[0].caption("Re-run every comparison with its own settings, for example after leaving out a sample.")
            if c[1].button("Re-run all", key="de_rerun_all", icon=":material/refresh:", width="stretch"):
                try:
                    for name, r in list(store.items()):
                        del store[name]
                        run_and_store(ws, r.settings)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

    # ---------------------------------------------------------------- results
    def _results(self, ws: Workspace, res: DEResult, factors: list[str]) -> None:
        s = res.settings
        key = ui.slug(res.name)
        summ = res.summary()
        c = st.columns([1, 1, 1, 1])
        c[0].metric("Genes tested", f"{summ['tested']:,}")
        c[1].metric("Up" if s.test == "lrt" else f"Up in {s.target}", f"{summ['up']:,}")
        c[2].metric("Down" if s.test == "lrt" else f"Down in {s.target}", f"{summ['down']:,}")
        if c[3].button("Delete comparison", key=f"de_del_{key}", icon=":material/delete:"):
            del ws.store("de")[res.name]
            st.rerun()
        st.caption(f"{ENGINES.get(s.engine, s.engine)} · {TESTS.get(s.test, s.test).split(' (')[0]} · model "
                   f"`{s.design}` · significant: adjusted p < {s.alpha:g} and |log2FC| ≥ {s.lfc_threshold:g}.")
        trust.badge(res, "genes", key=f"de_{key}")
        with st.expander("Details", icon=":material/notes:"):
            for line in res.log:
                st.write("- " + line)
        ui.analysis_code(f"de_{key}", lambda: codegen.deseq(res, ws.test_counts()
                                                               if set(res.samples.index).isdisjoint(ws.excluded)
                                                               else (ws.raw_counts or ws.counts).counts))

        names = ["Volcano", "MA plot", "Heatmap", "Gene table", "Gene plots", "Diagnostics"]
        if s.test == "lrt":
            names.insert(0, "Trends")
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        if "Trends" in tabs:
            with tabs["Trends"]:
                self._trends(ws, res, key)
        with tabs["Volcano"]:
            self._scatter(ws, res, "volcano", key)
        with tabs["MA plot"]:
            self._scatter(ws, res, "ma", key)
        with tabs["Heatmap"]:
            self._heatmap(ws, res, factors, key)
        with tabs["Gene table"]:
            self._table(ws, res, key)
        with tabs["Gene plots"]:
            self._genes(ws, res, factors, key)
        with tabs["Diagnostics"]:
            self._diagnostics(ws, res, key)

    # ------------------------------------------------------- volcano / MA
    def _scatter(self, ws: Workspace, res: DEResult, kind: str, key: str) -> None:
        s = res.settings
        k = f"de_{kind}_{key}"
        names = res.table["gene_name"]
        tk = f"{k}_tbl"
        picks = ui.table_picks(tk)
        plot_area, box, side = ui.plot_with_settings(k)
        with box:
            c = ui.opt_cols([1, 3, 1], side)
            n_lab = c[0].number_input("Label top genes", 0, 200, 10 if kind == "volcano" else 0, key=f"{k}_nlab",
                                      help="The most significant genes (by p-value).")
            lab_key = f"{k}_labels"
            ui.label_box(lab_key, "Also label (symbols)", c[1])
            shrunk = "log2FoldChange_shrunk" in res.table
            col = c[2].selectbox("Fold change", ["log2FoldChange", "log2FoldChange_shrunk"] if shrunk
                                 else ["log2FoldChange"], key=f"{k}_col",
                                 format_func=lambda x: "Shrunk" if x.endswith("shrunk") else "Raw (MLE)")
            highlight = ui.gene_list_input(ws, f"{k}_hl", names, "Highlight")
            c = ui.opt_cols(3, side)
            lab_hl = c[0].toggle("Label highlighted genes", True, key=f"{k}_labhl",
                                 help="Up to 200 genes are labelled. First pick genes to highlight.",
                                 disabled=not (highlight or picks))
            dim = c[1].toggle("Fade other genes", False, key=f"{k}_dim", disabled=not (highlight or picks))
        if picks:
            highlight = {**(highlight or {}), "Picked in table": picks}
        labels = ui.parse_list(st.session_state.get(lab_key, "")) + picks
        title = f"{s.target} vs {s.reference}" if s.test != "interaction" else res.name
        args = dict(alpha=s.alpha, lfc=s.lfc_threshold, title=title if kind == "volcano" else f"MA plot: {title}",
                    n_labels=int(n_lab), labels=labels, highlight=highlight or None, label_highlight=lab_hl,
                    dim_others=dim, column=col)
        fn_i, fn_s = (P.volcano, S.volcano) if kind == "volcano" else (P.ma_plot, S.ma_plot)
        with plot_area:
            event = ui.figure(ws, k, fn_i(res.table, **args), lambda: fn_s(res.table, **args), section=SECTION,
                              title=f"{'Volcano' if kind == 'volcano' else 'MA plot'}: {title}", select=True)
        ui.selection_actions(ws, P.selected_gene_ids(event), k, names, lab_key)
        ui.gene_table(de_table(res), tk, title="Genes", column_config=NUM,
                      download_name=f"DE {res.name}")
        if picks:
            from labseq.modules.rna_browser import gene_buttons

            gene_buttons(ws, [str(names.get(i, i)) for i in picks], f"{tk}_rb")

    # ------------------------------------------------------------ heatmap
    def _heatmap(self, ws: Workspace, res: DEResult, factors: list[str], key: str) -> None:
        from labseq.analysis import heatmap as H
        from labseq.analysis.qc import normalized_counts

        s = res.settings
        k = f"de_hm_{key}"
        names = res.table["gene_name"]
        tk = f"{k}_tbl"
        picks = ui.table_picks(tk)
        plot_area, box, side = ui.plot_with_settings(k)
        with box:
            mine = ui.paste_genes(ws, f"{k}_gl", names, note=ui.ONLY_YOURS)
            src = st.radio("Genes", ["Top DE genes", "Saved list / pathway"], horizontal=True, key=f"{k}_src",
                           disabled=bool(mine))
            ids: list[str] = []
            if mine:
                ids = mine
            elif src == "Top DE genes":
                c = ui.opt_cols(3, side)
                n = c[0].number_input("Number of genes", 5, 2000, 50, key=f"{k}_n")
                direction = c[1].selectbox("Direction", ["Up and down", "Up only", "Down only"], key=f"{k}_dir")
                rank = c[2].selectbox("Rank by", ["p-value", "|log2 fold change|"], key=f"{k}_rank")
                sig = res.significant()
                if direction == "Up only":
                    sig = sig[sig["log2FoldChange"] > 0]
                elif direction == "Down only":
                    sig = sig[sig["log2FoldChange"] < 0]
                sig = sig.sort_values("pvalue") if rank == "p-value" else \
                    sig.reindex(sig["log2FoldChange"].abs().sort_values(ascending=False).index)
                ids = list(sig.head(int(n)).index)
            else:
                lists = ui.gene_list_input(ws, f"{k}_gl", names, "Genes", paste=False)
                ids = list(dict.fromkeys(g for v in lists.values() for g in v))
            c = ui.opt_cols(4, side)
            scale = c[0].selectbox("Values", list(H.SCALES), format_func=H.SCALES.get, key=f"{k}_scale",
                                   help="Normalised counts are DESeq2 median-of-ratios normalised.")
            which = c[1].selectbox("Samples", ["The two compared groups", "All samples in this comparison",
                                               "All samples"], key=f"{k}_samples")
            annotate = c[2].multiselect("Annotation bars", factors, default=[s.factor], key=f"{k}_ann")
            order_by = c[3].multiselect("Order samples by", factors, default=[s.factor], key=f"{k}_order",
                                        help="Used when samples are not clustered.")
            c = ui.opt_cols(5, side)
            crow = c[0].toggle("Cluster genes", True, key=f"{k}_crow")
            ccol = c[1].toggle("Cluster samples", False, key=f"{k}_ccol")
            method = c[2].selectbox("Linkage", H.LINKAGES, key=f"{k}_method", disabled=not (crow or ccol),
                                    help="Ward makes compact, similar-sized clusters; average is the default "
                                         "in most heatmap tools.")
            metric = c[3].selectbox("Distance", list(H.METRICS), format_func=H.METRICS.get, key=f"{k}_metric",
                                    disabled=not (crow or ccol),
                                    help="Correlation groups genes with the same pattern regardless of level.")
            kcut = c[4].number_input("Gene clusters", 0, 20, 0, key=f"{k}_k", disabled=not crow,
                                     help="Cut the gene tree into this many clusters (0 = no cut).")
            c = ui.opt_cols(3, side)
            clip = c[0].slider("Colour limit (z)", 1.0, 4.0, 2.5, 0.5, key=f"{k}_clip",
                               disabled=scale != "zscore")
            names_opt = c[1].selectbox("Gene names", ["Auto (≤ 100 genes)", "Show", "Hide"], key=f"{k}_names")
            dend = c[2].toggle("Dendrograms in export", True, key=f"{k}_dend")
        ids = list(dict.fromkeys([*ids, *picks]))
        if not ids:
            plot_area.info("No genes to show: pick a gene list, paste genes, click genes in the table below or lower "
                           "the cut-offs.")
        else:
            if which == "All samples":
                ck = f"norm_all_{len(ws.excluded)}_{hash(frozenset(ws.excluded))}"
                if ck not in ws.cache:
                    ws.cache[ck] = normalized_counts(ws.active_counts())
                normalized = ws.cache[ck]
                samples = ws.active_samples()
            else:
                normalized = res.normalized
                samples = res.samples
                if which.startswith("The two") and s.test == "wald":
                    g = res.samples[s.factor].astype(str)
                    normalized = normalized[[c_ for c_ in normalized.columns
                                             if g.get(c_) in (s.reference, s.target)]]
            show_names = None if names_opt.startswith("Auto") else names_opt == "Show"
            try:
                hm = H.prepare(normalized, ids, names, samples=samples, scale=scale, cluster_rows=crow,
                               cluster_cols=ccol, method=method, metric=metric, k=int(kcut) if crow else 0,
                               order_by=order_by)
                title = f"{res.name}: {len(hm.values)} genes" if src == "Top DE genes" else f"{len(hm.values)} genes"
                with plot_area:
                    ui.figure(ws, f"{k}_fig", P.heatmap(hm, samples, annotate, title, clip, show_names, picks),
                              lambda: S.heatmap(hm, samples, annotate, title, clip, show_names, dend, picks),
                              section=SECTION, title=f"Heatmap: {title}", caption=H.SCALES[scale] + ".")
                if hm.clusters is not None:
                    self._heat_clusters(ws, res, hm, k)
            except ValueError as e:
                st.warning(str(e))
        ui.gene_table(de_table(res), tk, title="Genes (click to add them to the heatmap)", column_config=NUM,
                      show_label="Add the genes I click to the heatmap")

    def _heat_clusters(self, ws, res, hm, k) -> None:
        from labseq.analysis import heatmap as H

        tbl = H.cluster_table(hm)
        with st.container(border=True):
            st.write("**Gene clusters**: " + ", ".join(f"{c_}: {n_} genes" for c_, n_ in
                                                       tbl["cluster"].value_counts().sort_index().items()))
            c = st.columns([2, 1])
            prefix = c[0].text_input("Save clusters as gene lists named", f"{res.name} cluster", key=f"{k}_clname")
            if c[1].button("Save clusters", key=f"{k}_clsave", icon=":material/bookmark_add:", width="stretch",
                           help="Then test them for GO terms on the GO & pathway page (Saved gene lists)."):
                for cl, sub in tbl.groupby("cluster"):
                    ui.save_gene_list(ws, f"{prefix} {cl}", list(sub["gene_id"]), "heatmap cluster")
                st.toast(f"Saved {tbl['cluster'].nunique()} cluster lists. Test them on the GO & pathway page.")
            ui.table_download(tbl, f"heatmap clusters {res.name}", f"{k}_cltbl", index=False)

    # -------------------------------------------------------------- table
    def _table(self, ws: Workspace, res: DEResult, key: str) -> None:
        s = res.settings
        t = de_table(res, notes=True)
        with st.container(border=True):
            c = st.columns(4)
            pmax = c[0].number_input("Adjusted p below", 0.0, 1.0, float(s.alpha), 0.01, format="%.3f",
                                     key=f"de_f_p_{key}")
            lmin = c[1].number_input("|log2FC| at least", 0.0, 20.0, float(s.lfc_threshold), 0.25,
                                     key=f"de_f_l_{key}")
            direction = c[2].selectbox("Direction", ["Up and down", "Up", "Down"], key=f"de_f_d_{key}")
            bmin = c[3].number_input("Mean count at least", 0.0, 1e7, 0.0, 10.0, key=f"de_f_b_{key}")
            only = st.toggle("Apply these filters", True, key=f"de_sig_{key}")
        if only:
            t = t[(t["padj"] < pmax) & (t["log2FoldChange"].abs() >= lmin) & (t["baseMean"] >= bmin)]
            if direction == "Up":
                t = t[t["log2FoldChange"] > 0]
            elif direction == "Down":
                t = t[t["log2FoldChange"] < 0]
        picked = ui.gene_table(t, f"de_tbl_{key}", title=f"{len(t):,} genes", column_config=NUM, height=420,
                               show_label="Open a gene card for the genes I click")
        st.caption("Downloads below contain all tested genes.")
        c = st.columns([1, 1, 1, 2])
        c[0].download_button("CSV", data=lambda: res.table.to_csv().encode(), file_name=f"{ui.slug('DE ' + res.name)}.csv",
                             mime="text/csv", key=f"csv_de_tbl_{key}", icon=":material/download:", width="stretch")

        def _xlsx() -> bytes:
            import io

            buf = io.BytesIO()
            res.table.to_excel(buf, sheet_name="DE")
            return buf.getvalue()

        c[1].download_button("Excel", data=_xlsx, file_name=f"{ui.slug('DE ' + res.name)}.xlsx",
                             mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             key=f"xlsx_de_tbl_{key}", icon=":material/download:", width="stretch")
        if c[2].button("Save up/down as gene lists", key=f"de_savelists_{key}", icon=":material/bookmark_add:"):
            sig = res.significant()
            ui.save_gene_list(ws, f"Up in {s.target} ({res.name})", list(sig[sig.log2FoldChange > 0].index), "DE")
            ui.save_gene_list(ws, f"Down in {s.target} ({res.name})", list(sig[sig.log2FoldChange < 0].index), "DE")
            st.toast("Saved the up and down genes as gene lists.")
        if len(t) < len(res.table) and c[3].button(f"Save these {len(t):,} genes as a list",
                                                    key=f"de_saveshown_{key}", icon=":material/bookmark_add:"):
            used = ui.save_gene_list(ws, f"{res.name} filtered", list(t.index), "DE table")
            st.toast(f"Saved '{used}'")
        if picked:
            from labseq.modules.rna_browser import gene_buttons

            gene_buttons(ws, [str(res.table["gene_name"].get(i, i)) for i in picked], f"de_tbl_{key}_rb")
        if picked and st.session_state.get(f"de_tbl_{key}_show", True):
            for gid in picked[:5]:
                self._gene_card(ws, res, gid)

    # -------------------------------------------------------------- genes
    def _genes(self, ws: Workspace, res: DEResult, factors: list[str], key: str) -> None:
        s = res.settings
        names = res.table["gene_name"]
        tk = f"de_gtbl_{key}"
        picks = ui.table_picks(tk)
        mode = st.radio("Show", ["One gene (gene card)", "Several genes (panel)"], horizontal=True,
                        key=f"de_gmode_{key}")
        c = st.columns(4)
        g_by = c[0].selectbox("Group by", factors, index=factors.index(s.factor) if s.factor in factors else 0,
                              key=f"de_gene_by_{key}")
        kind = c[1].selectbox("Plot", P.GENE_PLOT_KINDS, key=f"de_gkind_{key}")
        log = c[2].toggle("Log scale", True, key=f"de_glog_{key}")
        stats = c[3].toggle("Show DE p-value", s.test == "wald", key=f"de_gstat_{key}",
                            help=f"Adjusted p-value of {s.target} vs {s.reference} from the test.")
        levels = [lv for lv in dict.fromkeys(res.samples[g_by].astype(str)) if lv not in ("", "nan")]
        order = st.multiselect("Groups and order", levels, default=levels, key=f"de_gorder_{key}_{g_by}")
        pair = (s.reference, s.target) if (stats and g_by == s.factor) else None
        padj_map = res.table["padj"].to_dict() if pair else None
        if mode.startswith("One"):
            options = list(res.table.index)
            gid = st.selectbox("Gene", options, format_func=lambda i: f"{names[i]} ({i})" if names[i] != i else i,
                               key=f"de_gene_{key}")
            if gid:
                self._gene_card(ws, res, gid)
                ui.figure(ws, f"de_gene_{key}_{gid}",
                          P.gene_expression(res.normalized, gid, names[gid], res.samples, g_by, kind, log,
                                            padj_map.get(gid) if padj_map else None, pair, order),
                          lambda: S.gene_expression(res.normalized, gid, names[gid], res.samples, g_by, kind, log,
                                                    padj_map.get(gid) if padj_map else None, pair, order),
                          section=SECTION, title=f"{names[gid]} expression")
            ids = list(picks)
        else:
            lists = ui.gene_list_input(ws, f"de_gpanel_{key}", names, "Genes", allow_sets=False)
            ids = list(dict.fromkeys([*(g for v in lists.values() for g in v), *picks]))
        ids = ids[:48]
        if ids:
            ncols = st.slider("Plots per row", 1, 8, 4, key=f"de_gcols_{key}")
            ui.figure(ws, f"de_gpanel_{key}_{ui.slug('_'.join(ids))[:40]}",
                      P.gene_panel(res.normalized, ids, names, res.samples, g_by, kind, log, padj_map, pair, ncols,
                                   order),
                      lambda: S.gene_panel(res.normalized, ids, names, res.samples, g_by, kind, log, padj_map, pair,
                                           ncols, order),
                      section=SECTION, title=f"Gene panel: {', '.join(names[i] for i in ids[:6])}"
                                             + ("…" if len(ids) > 6 else ""))
        elif not mode.startswith("One"):
            st.info("Paste genes, pick a saved list or click genes in the table below (up to 48 genes).")
        ui.gene_table(de_table(res), tk, title="Genes (click to plot them)", column_config=NUM,
                      show_label="Plot the genes I click")

    def _gene_card(self, ws: Workspace, res: DEResult, gid: str) -> None:
        with st.container(border=True):
            ui.gene_card(ws, gid, plot=False)
            if not np.isfinite(res.table.loc[gid, "padj"]):
                st.caption("padj not computed in this comparison (filtered as low count or outlier).")

    # -------------------------------------------------------- diagnostics
    def _diagnostics(self, ws: Workspace, res: DEResult, key: str) -> None:
        d = res.diagnostics or {}
        t = res.table
        c = st.columns(4)
        c[0].metric("Genes in the model", f"{len(t):,}")
        c[1].metric("Tested (padj computed)", f"{int(t['padj'].notna().sum()):,}")
        c[2].metric("Skipped by independent filtering", f"{d.get('n_independent_filtered', 0):,}",
                    help="Low-count genes DESeq2 leaves out of the p-value adjustment because they cannot reach "
                         "significance.")
        c[3].metric("Count outliers (Cook's distance)", f"{d.get('n_cooks_outliers', 0):,}",
                    help="Genes with a single extreme count; DESeq2 replaces those counts and refits.")
        st.caption("A healthy p-value histogram is flat with a peak near 0. A peak near 1 or a hill in the middle "
                   "suggests a missing covariate (e.g. batch) or an outlier sample.")
        ui.figure(ws, f"de_phist_{key}", P.pvalue_hist(t, f"p-values: {res.name}"),
                  lambda: S.pvalue_hist(t, f"p-values: {res.name}"), section=SECTION,
                  title=f"p-value histogram: {res.name}")
        if "dispersions" in d:
            disp = d["dispersions"]
            ui.figure(ws, f"de_disp_{key}", P.dispersion_plot(disp), lambda: S.dispersion_plot(disp),
                      section=SECTION, title=f"Dispersions: {res.name}",
                      caption="Gene-wise estimates (grey) are shrunk towards the fitted trend (final values).")
        if "cooks_per_sample" in d:
            cs = pd.DataFrame({"median Cook's distance": d["cooks_per_sample"]})
            grp = res.samples[res.settings.factor].astype(str)
            ui.figure(ws, f"de_cooks_{key}", P.qc_metric(cs, "median Cook's distance", grp, "Median Cook's distance"),
                      lambda: S.qc_metric(cs, "median Cook's distance", grp, "Median Cook's distance"),
                      section=SECTION, title=f"Cook's distance per sample: {res.name}",
                      caption="A sample well above the others pulls many genes on its own: check it on the "
                              "Quality control page.")

    # -------------------------------------------------------------- trends
    def _trends(self, ws: Workspace, res: DEResult, key: str) -> None:
        from labseq.analysis import compare as C

        s = res.settings
        sig = res.table[res.table["padj"] < s.alpha].sort_values("padj")
        c = st.columns(4)
        n = c[0].number_input("Genes (most significant)", 10, 5000, min(1000, max(10, len(sig))), key=f"de_tr_n_{key}")
        k = c[1].number_input("Clusters", 2, 12, 4, key=f"de_tr_k_{key}")
        by = c[2].selectbox("Along", [s.factor], key=f"de_tr_by_{key}")
        scaled = c[3].toggle("z-score each gene", True, key=f"de_tr_z_{key}")
        if len(sig) < 3:
            st.info(f"Fewer than 3 genes with adjusted p < {s.alpha:g}.")
            return
        ids = list(sig.index[: int(n)])
        g = res.samples[by].astype(str)
        levels = [lv for lv in dict.fromkeys(g) if lv not in ("", "nan")]
        if s.reference in levels:  # reference (e.g. time 0) first, then the sample-sheet order
            levels = [s.reference, *[x for x in levels if x != s.reference]]
        order = st.multiselect("Order of groups / time points", levels, default=levels, key=f"de_tr_order_{key}")
        lg = np.log2(res.normalized.loc[ids] + 1)
        mat = pd.DataFrame({lv: lg.loc[:, g.reindex(lg.columns) == lv].mean(axis=1) for lv in order})
        cl = C.trend_clusters(mat, int(k), scale=scaled)
        ui.figure(ws, f"de_trends_{key}", P.trend_lines(mat, cl, f"Trends: {res.name}", scaled, "log2 expression"
                                                        if not scaled else ""),
                  lambda: S.trend_lines(mat, cl, f"Trends: {res.name}", scaled), section=SECTION,
                  title=f"Trends: {res.name}",
                  caption="Mean log2 expression per group; thin lines are genes, thick lines the cluster mean.")
        tbl = pd.DataFrame({"gene_id": cl.index, "gene_name": res.table["gene_name"].reindex(cl.index).values,
                            "cluster": cl.values})
        c = st.columns([2, 1])
        prefix = c[0].text_input("Save clusters as gene lists named", f"{res.name} trend", key=f"de_tr_name_{key}")
        if c[1].button("Save clusters", key=f"de_tr_save_{key}", icon=":material/bookmark_add:", width="stretch"):
            for cn, sub in tbl.groupby("cluster"):
                ui.save_gene_list(ws, f"{prefix} {cn}", list(sub["gene_id"]), "trend cluster")
            st.toast("Saved. Test them on the GO & pathway page.")
        ui.table_download(tbl, f"trend clusters {res.name}", f"de_tr_tbl_{key}", index=False)


MODULE = RnaseqDE(
    id="rnaseq_de",
    name="Differential expression",
    category="Bulk RNA-seq",
    description="DESeq2 or limma-voom; batch and other covariates, interactions, time course (LRT) and all pairwise "
                "comparisons; volcano and MA plots, clustered heatmaps, gene table, gene cards, multi-gene panels, "
                "diagnostics and trend clusters.",
    icon=":material/compare_arrows:",
    requires=("counts", "samples"),
    provides=("de",),
    order=20,
)
