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
            ["Volcano", "MA plot", "Heatmap", "Gene table", "Gene plots"])
        with tab_v:
            self._scatter(ws, res, "volcano", key)
        with tab_ma:
            self._scatter(ws, res, "ma", key)
        with tab_hm:
            self._heatmap(ws, res, factors, key)
        with tab_tbl:
            self._table(ws, res, key)
        with tab_gene:
            self._genes(ws, res, factors, key)

    # ------------------------------------------------------- volcano / MA
    def _scatter(self, ws: Workspace, res: DEResult, kind: str, key: str) -> None:
        s = res.settings
        k = f"de_{kind}_{key}"
        names = res.table["gene_name"]
        with st.container(border=True):
            c = st.columns([1, 3, 1])
            n_lab = c[0].number_input("Label top genes", 0, 200, 10 if kind == "volcano" else 0, key=f"{k}_nlab",
                                      help="The most significant genes (by p-value).")
            lab_key = f"{k}_labels"
            c[1].text_input("Also label (symbols, comma-separated)", key=lab_key,
                            help="Or pick points in the plot and press 'Label these'.")
            shrunk = "log2FoldChange_shrunk" in res.table
            col = c[2].selectbox("Fold change", ["log2FoldChange", "log2FoldChange_shrunk"] if shrunk
                                 else ["log2FoldChange"], key=f"{k}_col",
                                 format_func=lambda x: "Shrunk" if x.endswith("shrunk") else "Raw (MLE)")
            highlight = ui.gene_list_input(ws, f"{k}_hl", names, "Highlight")
            c = st.columns(3)
            lab_hl = c[0].toggle("Label highlighted genes", True, key=f"{k}_labhl",
                                 help="Up to 200 genes are labelled.")
            dim = c[1].toggle("Fade other genes", False, key=f"{k}_dim")
        labels = ui.parse_list(st.session_state.get(lab_key, ""))
        title = f"{s.target} vs {s.reference}"
        args = dict(alpha=s.alpha, lfc=s.lfc_threshold, title=title if kind == "volcano" else f"MA plot: {title}",
                    n_labels=int(n_lab), labels=labels, highlight=highlight or None, label_highlight=lab_hl,
                    dim_others=dim, column=col)
        fn_i, fn_s = (P.volcano, S.volcano) if kind == "volcano" else (P.ma_plot, S.ma_plot)
        event = ui.figure(ws, k, fn_i(res.table, **args), lambda: fn_s(res.table, **args), section=SECTION,
                          title=f"{'Volcano' if kind == 'volcano' else 'MA plot'}: {title}", select=True)
        ui.selection_actions(ws, P.selected_gene_ids(event), k, names, lab_key)

    # ------------------------------------------------------------ heatmap
    def _heatmap(self, ws: Workspace, res: DEResult, factors: list[str], key: str) -> None:
        from labseq.analysis import heatmap as H
        from labseq.analysis.qc import normalized_counts

        s = res.settings
        k = f"de_hm_{key}"
        names = res.table["gene_name"]
        with st.container(border=True):
            src = st.radio("Genes", ["Top DE genes", "My gene list / pathway"], horizontal=True, key=f"{k}_src")
            ids: list[str] = []
            if src == "Top DE genes":
                c = st.columns(3)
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
                lists = ui.gene_list_input(ws, f"{k}_gl", names, "Genes")
                ids = list(dict.fromkeys(g for v in lists.values() for g in v))
            c = st.columns(4)
            scale = c[0].selectbox("Values", list(H.SCALES), format_func=H.SCALES.get, key=f"{k}_scale",
                                   help="Normalised counts are DESeq2 median-of-ratios normalised.")
            which = c[1].selectbox("Samples", ["The two compared groups", "All samples in this comparison",
                                               "All samples"], key=f"{k}_samples")
            annotate = c[2].multiselect("Annotation bars", factors, default=[s.factor], key=f"{k}_ann")
            order_by = c[3].multiselect("Order samples by", factors, default=[s.factor], key=f"{k}_order",
                                        help="Used when samples are not clustered.")
            c = st.columns(5)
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
            c = st.columns(3)
            clip = c[0].slider("Colour limit (z)", 1.0, 4.0, 2.5, 0.5, key=f"{k}_clip",
                               disabled=scale != "zscore")
            names_opt = c[1].selectbox("Gene names", ["Auto (≤ 100 genes)", "Show", "Hide"], key=f"{k}_names")
            dend = c[2].toggle("Dendrograms in export", True, key=f"{k}_dend")
        if not ids:
            st.info("No genes to show: pick a gene list, paste genes or lower the cut-offs.")
            return
        if which == "All samples":
            ck = "norm_all"
            if ck not in ws.cache:
                ws.cache[ck] = normalized_counts(ws.counts.counts)
            normalized = ws.cache[ck]
            samples = ws.samples
        else:
            normalized = res.normalized
            samples = res.samples
            if which.startswith("The two"):
                g = res.samples[s.factor].astype(str)
                normalized = normalized[[c_ for c_ in normalized.columns if g.get(c_) in (s.reference, s.target)]]
        show_names = None if names_opt.startswith("Auto") else names_opt == "Show"
        try:
            hm = H.prepare(normalized, ids, names, samples=samples, scale=scale, cluster_rows=crow,
                           cluster_cols=ccol, method=method, metric=metric, k=int(kcut) if crow else 0,
                           order_by=order_by)
        except ValueError as e:
            st.warning(str(e))
            return
        title = f"{res.name}: {len(hm.values)} genes" if src == "Top DE genes" else f"{len(hm.values)} genes"
        ui.figure(ws, f"{k}_fig", P.heatmap(hm, samples, annotate, title, clip, show_names),
                  lambda: S.heatmap(hm, samples, annotate, title, clip, show_names, dend), section=SECTION,
                  title=f"Heatmap: {title}", caption=H.SCALES[scale] + ".")
        if hm.clusters is not None:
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
        if len(t) < len(res.table) and (q or only_sig) and c[3].button(
                f"Save these {len(t):,} genes as a list", key=f"de_saveshown_{key}", icon=":material/bookmark_add:"):
            used = ui.save_gene_list(ws, f"{res.name} {q or 'significant'}", list(t.index), "DE table")
            st.toast(f"Saved '{used}'")

    # -------------------------------------------------------------- genes
    def _genes(self, ws: Workspace, res: DEResult, factors: list[str], key: str) -> None:
        s = res.settings
        names = res.table["gene_name"]
        mode = st.radio("Show", ["One gene (gene card)", "Several genes (panel)"], horizontal=True,
                        key=f"de_gmode_{key}")
        c = st.columns(4)
        g_by = c[0].selectbox("Group by", factors, index=factors.index(s.factor), key=f"de_gene_by_{key}")
        kind = c[1].selectbox("Plot", P.GENE_PLOT_KINDS, key=f"de_gkind_{key}")
        log = c[2].toggle("Log scale", True, key=f"de_glog_{key}")
        stats = c[3].toggle("Show DE p-value", True, key=f"de_gstat_{key}",
                            help=f"Adjusted p-value of {s.target} vs {s.reference} from DESeq2.")
        levels = [lv for lv in dict.fromkeys(res.samples[g_by].astype(str)) if lv not in ("", "nan")]
        order = st.multiselect("Groups and order", levels, default=levels, key=f"de_gorder_{key}_{g_by}")
        pair = (s.reference, s.target) if (stats and g_by == s.factor) else None
        padj_map = res.table["padj"].to_dict() if pair else None
        if mode.startswith("One"):
            options = list(res.table.index)
            gid = st.selectbox("Gene", options, format_func=lambda i: f"{names[i]} ({i})" if names[i] != i else i,
                               key=f"de_gene_{key}")
            if not gid:
                return
            self._gene_card(ws, res, gid)
            ui.figure(ws, f"de_gene_{key}_{gid}",
                      P.gene_expression(res.normalized, gid, names[gid], res.samples, g_by, kind, log,
                                        padj_map.get(gid) if padj_map else None, pair),
                      lambda: S.gene_expression(res.normalized, gid, names[gid], res.samples, g_by, kind, log,
                                                padj_map.get(gid) if padj_map else None, pair),
                      section=SECTION, title=f"{names[gid]} expression")
            return
        lists = ui.gene_list_input(ws, f"de_gpanel_{key}", names, "Genes", allow_sets=False)
        ids = list(dict.fromkeys(g for v in lists.values() for g in v))[:48]
        ncols = st.slider("Plots per row", 1, 8, 4, key=f"de_gcols_{key}")
        if not ids:
            st.info("Paste genes or pick a saved list (up to 48 genes).")
            return
        ui.figure(ws, f"de_gpanel_{key}_{ui.slug('_'.join(ids))[:40]}",
                  P.gene_panel(res.normalized, ids, names, res.samples, g_by, kind, log, padj_map, pair, ncols, order),
                  lambda: S.gene_panel(res.normalized, ids, names, res.samples, g_by, kind, log, padj_map, pair,
                                       ncols, order),
                  section=SECTION, title=f"Gene panel: {', '.join(names[i] for i in ids[:6])}"
                                         + ("…" if len(ids) > 6 else ""))

    def _gene_card(self, ws: Workspace, res: DEResult, gid: str) -> None:
        r = res.table.loc[gid]
        sym = r["gene_name"]
        with st.container(border=True):
            c = st.columns([2, 3])
            c[0].markdown(f"### *{sym}*")
            c[0].caption(gid if gid != sym else "")
            links = [f"[NCBI Gene](https://www.ncbi.nlm.nih.gov/gene/?term={sym})",
                     f"[GeneCards](https://www.genecards.org/cgi-bin/carddisp.pl?gene={sym})",
                     f"[UniProt](https://www.uniprot.org/uniprotkb?query=gene:{sym})"]
            if str(gid).upper().startswith("ENS"):
                links.insert(1, f"[Ensembl](https://www.ensembl.org/id/{str(gid).split('.')[0]})")
            else:
                links.insert(1, f"[Ensembl](https://www.ensembl.org/Multi/Search/Results?q={sym})")
            c[0].markdown(" · ".join(links))
            rows = []
            for name, other in ws.store("de").items():
                if gid not in other.table.index:
                    continue
                o = other.table.loc[gid]
                rows.append({"Comparison": name, "log2FC": o["log2FoldChange"], "padj": o["padj"],
                             "Mean count": o["baseMean"],
                             "Call": "Up" if gid in other.significant().index and o["log2FoldChange"] > 0
                             else "Down" if gid in other.significant().index else "n.s."})
            if rows:
                import pandas as pd

                c[1].dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                    "log2FC": st.column_config.NumberColumn(format="%.2f"),
                    "padj": st.column_config.NumberColumn(format="%.2e"),
                    "Mean count": st.column_config.NumberColumn(format="%.0f")})
            if not np.isfinite(r["padj"]):
                st.caption("padj not computed in this comparison (filtered as low count or outlier).")


MODULE = RnaseqDE(
    id="rnaseq_de",
    name="Differential expression",
    category="Bulk RNA-seq",
    description="DESeq2 (PyDESeq2) with covariates; volcano and MA plots with labels and highlighting, clustered "
                "heatmaps, gene table, gene cards and multi-gene panels.",
    icon=":material/compare_arrows:",
    requires=("counts", "samples"),
    provides=("de",),
    order=20,
)
