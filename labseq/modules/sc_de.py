"""WT vs KO in every cell type: is the gene lost, and which genes change? Tested on replicates (pseudobulk)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import codegen, trust, ui
from labseq import plots as P
from labseq import sc_plots as SP
from labseq import scui as SU
from labseq import static_plots as S
from labseq.analysis import singlecell as A
from labseq.analysis.deseq import DESettings
from labseq.core import singlecell as C
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.sc_import import show_checks

SECTION = "Single cell: WT vs KO"


def run_and_store(ws: Workspace, sd, s: DESettings, types: list[str], min_cells: int) -> str:
    pb = SU.pseudobulk(ws, sd)
    per = 4 if s.shrink else 2
    res, skipped = ui.long_task(f"{s.name} in {len(types)} cell types", A.run_pseudobulk, sd, pb, s, types, min_cells,
                                estimate=per * len(types) * max(len(sd.gene_names) / 8000, 0.5))
    name = s.name + (f" (+{', '.join(s.covariates)})" if s.covariates else "") + (" [limma]" if s.engine == "limma" else "")
    r = A.PseudobulkResult(s, res, skipped, min_cells, name,
                           [f"Raw counts were added up per cell type and replicate; at least {min_cells} cells per replicate.",
                            f"{len(res)} cell types tested, {len(skipped)} left out."])
    ws.put(ws.chrom_kind("scde", SU.dsid(ws)), name, r, settings={"min_cells": min_cells, "celltypes": types})
    return name


class ScDE(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"Genes: {SU.versus(SU.data(ws))}")
        sd = SU.needs(ws)
        if sd is None or not SU.can_compare(sd):
            return
        if sd.target != "KO" or sd.reference != "WT":
            st.caption(f"Compared here: **{sd.target}** against **{sd.reference}** (change this on the Open .h5ad page).")
        ko, test = ui.tabs(["Is the gene lost?", "Which genes change?"], key="scd_tabs")
        with ko, ui.guarded("Is the gene lost?"):
            self._ko(ws, sd)
        with test, ui.guarded("Which genes change?"):
            self._test(ws, sd)

    # ------------------------------------------------------------------ KO check
    def _ko(self, ws: Workspace, sd) -> None:
        g = SU.gene_box(ws, sd, "Knocked-out gene, or any other gene", default=sd.ko_gene, box=st.columns([1, 2])[0])
        if g is None:
            return
        name = str(sd.gene_names[g])
        pb, m = SU.pseudobulk(ws, sd), SU.means(ws, sd)
        cpm = pb is not None and g in next(iter(pb.counts.values())).index
        d, v = A.ko_check(sd, pb, m, g)
        lost = v[v["Verdict"].isin(["lost", "reduced", "still there", "higher"])]
        if len(lost):
            words = "; ".join(f"**{k}** in {', '.join(x['Cell type'])}" for k, x in lost.groupby("Verdict", sort=False))
            st.markdown(f"{name} RNA in {sd.target}: {words}.")
        else:
            st.markdown(f"{name} is hardly on in {sd.reference} in any cell type with enough cells, so nothing can be said about its loss.")
        types = sd.levels("celltype")
        notes = dict(zip(v["Cell type"], v["Verdict"].str.replace("hardly on in", "hardly on<br>in").replace("too few cells", "too few<br>cells"), strict=True))
        c = st.columns([3, 1])
        what = c[0].segmented_control("Show", ["value", "pct"], default="value", key="scd_ko_what", format_func=lambda x: "Expression" if x == "value"
                                      else "Percent of cells with it") or "value"
        d = d[d["cells"] >= A.MIN_CELLS].rename(columns={"celltype": "group"}).assign(value=lambda t: t[what])
        a = (d, types, [sd.reference, sd.target], SU.colors(ws, sd, "condition"))
        kw = dict(title=name, notes=notes, ylab="% of cells with it" if what == "pct" else "Counts per million" if cpm else "Mean expression")
        SU.figure(ws, "ko_check", SP.replicate_dots(*a, **kw), lambda: SP.s_replicate_dots(*a, **kw), section=SECTION, title=f"Is {name} lost?",
                  caption=(f"One dot per replicate. Lost: at most 10 % of {sd.reference} left; reduced: at most half. A knockout often still makes RNA "
                           "(for example when only one exon is missing), so RNA that is 'still there' does not prove that the protein is. Only the "
                           "protein, or reads over the deleted exon, can show that."))
        st.dataframe(v, hide_index=True, width="stretch", column_config={x: st.column_config.NumberColumn(format="%.2f") for x in (sd.reference, sd.target)}
                     | {"left %": st.column_config.NumberColumn(f"% of {sd.reference} left", format="%.0f")})

    # ------------------------------------------------------------------ all genes
    def _test(self, ws: Workspace, sd) -> None:
        if sd.counts_key is None:
            ui.note("This file has no raw counts (whole numbers), and a fair test of single genes needs them. Ask the facility for a file with raw "
                    "counts (a layer called 'counts', or 'raw'). Plots, cell type shares and scores work without them.")
            return
        checks = [c for c in A.check_design(sd) if c.level != "good"]
        poor = [c for c in checks if c.level == "poor"]
        show_checks(checks, link=True)
        if any("cannot be tested" in c.text or "nothing can be tested" in c.text for c in poor):
            return
        if C.decimals(sd.slots, sd.counts_key):
            st.warning(C.decimals(sd.slots, sd.counts_key), icon=":material/warning:")
        pb = SU.pseudobulk(ws, sd)
        kind = ws.chrom_kind("scde", SU.dsid(ws))
        with st.expander("Test settings", expanded=not ws.store(kind), icon=":material/tune:"):
            st.caption("The cells of each type are added up per replicate, and the replicates are compared with DESeq2, like bulk RNA-seq of sorted "
                       "cells. Testing single cells against each other would call thousands of genes by chance.")
            types = sd.levels("celltype")
            pick = st.multiselect("Cell types", types, key="scd_types", placeholder="All") or types
            c = st.columns(4)
            alpha = c[0].number_input("Adjusted p-value below", 0.001, 0.5, 0.05, 0.01, key="scd_alpha", format="%.3f", help=ui.HELP["padj"])
            lfc = c[1].number_input("|log2 fold change| at least", 0.0, 5.0, 0.5, 0.25, key="scd_lfc", help="0.5 is a change of 1.4 times.")
            minc = c[2].number_input("Cells per replicate at least", 5, 500, A.MIN_CELLS, 5, key="scd_min",
                                     help="Replicates with fewer cells of a type are left out for that type.")
            shrink = c[3].selectbox("Fold-change shrinkage", ["none", "apeglm", "normal"], key="scd_shrink", help=ui.HELP["shrinkage"] + " Slower.")
            cov = [x for x in sd.samples if x not in ("group", "cells") and 1 < sd.samples[x].astype(str).nunique() < len(sd.samples)]
            covs = st.multiselect("Account for", cov, key="scd_cov", help="For example the litter: WT and KO are then compared within litters. Each one "
                                  "costs replicates, so with 3 against 3 only add what matters.") if cov else []
            if st.button("Run", type="primary", key="scd_run", icon=":material/play_arrow:"):
                s = DESettings("condition", sd.reference, sd.target, list(covs), alpha=float(alpha), lfc_threshold=float(lfc), shrink=shrink != "none",
                               shrink_method=shrink)
                st.session_state["scd_pick"] = run_and_store(ws, sd, s, pick, int(minc))
                st.rerun()
        r = ui.pick_result(ws, kind, "Comparison", "scd_pick")
        if r is not None:
            self._results(ws, sd, pb, r)

    def _results(self, ws, sd, pb, r: A.PseudobulkResult) -> None:
        s = r.settings
        if r.skipped:
            st.info("Not tested: " + "; ".join(f"**{t}** ({w})" for t, w in r.skipped.items()) + ".", icon=":material/info:")
        if not r.results:
            return
        n = r.per_type()
        SU.figure(ws, "de_n", P.de_summary(n[["up", "down"]][::-1], title="Significant genes per cell type"), lambda: S.de_summary(n[["up", "down"]][::-1], title="Significant genes per cell type"), section=SECTION,
                  title="Changed genes per cell type", caption=f"Adjusted p < {s.alpha:g} and |log2 fold change| at least {s.lfc_threshold:g}. A type "
                  "with more cells has more power, so more changed genes does not mean a stronger effect.")
        names = ["One cell type", "Across cell types", "All tables"]
        one, across, tab = ui.tabs(names, key="scd_res")
        with one, ui.guarded(names[0]):
            self._one(ws, sd, pb, r)
        with across, ui.guarded(names[1]):
            self._across(ws, sd, r)
        with tab:
            t = r.long()
            st.dataframe(t[(t["padj"] < s.alpha) & (t["log2FoldChange"].abs() >= s.lfc_threshold)].sort_values(["celltype", "pvalue"]), hide_index=True,
                         width="stretch")
            st.caption("The significant genes of all cell types; the download has every tested gene.")
            ui.table_download(t, f"{r.name} all cell types", "scd_all", index=False)

    def _one(self, ws, sd, pb, r) -> None:
        from labseq.modules.rnaseq_de import NUM, de_table

        types = list(r.results)
        best = int(np.argmax([sum(x.summary()[k] for k in ("up", "down")) for x in r.results.values()]))
        t = st.selectbox("Cell type", types, index=best, key="scd_type")
        res = r.results[t]
        s, key = res.settings, ui.slug(f"{r.name}_{t}")
        cells = res.diagnostics.get("cells", {})
        st.caption(f"{t}: cells per replicate " + ", ".join(f"{a} {b:,}" for a, b in cells.items()) + ".")
        trust.badge(res, "genes", key=f"scd_{key}")
        ui.analysis_code(f"scd_{key}", lambda: codegen.deseq(res, pb.counts[t]))
        gn = res.table["gene_name"]
        tk = f"scd_tbl_{key}"
        picks = ui.table_picks(tk)
        c = st.columns(3)
        kind = c[0].segmented_control("Plot", ["Volcano", "MA plot"], default="Volcano", key="scd_plot") or "Volcano"
        nlab = c[1].number_input("Label top genes", 0, 100, 12, key="scd_nlab")
        shrunk = "log2FoldChange_shrunk" in res.table
        col = "log2FoldChange_shrunk" if shrunk and c[2].toggle("Shrunken fold changes", False, key="scd_useshrunk") else "log2FoldChange"
        title = f"{t}: {s.target} vs {s.reference}"
        kw = dict(alpha=s.alpha, lfc=s.lfc_threshold, title=title, n_labels=int(nlab), labels=picks, column=col)
        fi, fs = (P.volcano, S.volcano) if kind == "Volcano" else (P.ma_plot, S.ma_plot)
        ev = SU.figure(ws, "de_scatter", fi(res.table, **kw), lambda: fs(res.table, **kw), section=SECTION, title=f"{kind}: {title}", select=True)
        ui.selection_actions(ws, P.selected_gene_ids(ev), "scd_sel", gn)
        tb = de_table(res, notes=True).assign(agree=A.agree(res))
        ui.gene_table(tb, tk, title="Genes", column_config=NUM | {"pvalue": SU.p_col("p-value", help=ui.HELP["pvalue"]), "padj": SU.p_col("adjusted p", help=ui.HELP["padj"]), "agree": st.column_config.CheckboxColumn(
            "replicates apart", help="Every replicate of one condition lies above every replicate of the other. A gene that is significant without this "
            "rests on some of the replicates.")}, download_name=title)
        show = picks or list(res.significant().sort_values("pvalue").index[:4])
        if show:
            a = (res.normalized, show[:8], gn, res.samples, s.factor)
            kw2 = dict(kind="Mean + points", order=[s.reference, s.target], padj=res.table["padj"].to_dict(), pair=(s.reference, s.target), log=False,
                       ylab="Normalised count")
            SU.figure(ws, "de_genes", P.gene_panel(*a, **kw2), lambda: S.gene_panel(*a, **kw2), section=SECTION, title=f"Genes in {t}",
                      caption=f"Added-up counts of the {t} cells of each replicate." + ("" if picks else " The four clearest genes; click others in the table."))
        sig = res.significant()
        if len(sig):
            c = st.columns(2)
            for box, up in zip(c, (True, False), strict=True):
                x = sig[(sig["log2FoldChange"] > 0) == up]
                w = "higher" if up else "lower"
                if box.button(f"Save the {len(x)} {w} genes as a list", key=f"scd_save_{up}", disabled=not len(x), icon=":material/bookmark_add:", width="stretch"):
                    st.toast(f"Saved '{ui.save_gene_list(ws, f'{t}: {w} in {s.target}', list(x['gene_name'].astype(str)), r.name)}'")

    def _across(self, ws, sd, r) -> None:
        types = list(r.results)
        if len(types) < 2:
            ui.note("Only one cell type was tested, so there is nothing to compare across cell types.")
            return
        s = r.settings
        sig = {t: x.significant() for t, x in r.results.items()}
        n = pd.Series({t: len(x) for t, x in sig.items()})
        c = st.columns(2)
        top = c[0].slider("Genes per cell type", 1, 20, 6, key="scd_ax_n")
        lists = None
        if c[1].toggle("Choose my own genes", False, key="scd_ax_own"):
            lists = ui.gene_list_input(ws, "scd_ax", next(iter(r.results.values())).table["gene_name"], "Genes")
            ids = list(dict.fromkeys(g for v in lists.values() for g in v))[:80]
        else:
            ids = list(dict.fromkeys(g for x in sig.values() for g in x.sort_values("pvalue").index[:top]))
        if not ids:
            ui.note("No genes to show: none is significant with these settings." if lists is None else "Paste or pick some genes.")
            return
        m = r.matrix(ids)
        q = r.matrix(ids, "padj")
        names = pd.concat([x.table["gene_name"] for x in r.results.values()])
        names = names[~names.index.duplicated()]
        m.index = q.index = [str(names.get(i, i)) for i in ids]
        m = m[m.notna().any(axis=1)]
        star = q.reindex(m.index).map(lambda v: "*" if v < s.alpha else "")
        kw = dict(title=f"{s.target} vs {s.reference}", cbar="log2FC", text=star, cluster_rows=bool(m.notna().all().all()) and len(m) > 2)
        SU.figure(ws, "de_across", P.matrix_heatmap(m, **kw), lambda: S.matrix_heatmap(m, **kw), section=SECTION, title="Fold changes across cell types",
                  caption=f"Star: adjusted p < {s.alpha:g}. Empty: too few reads in that type to test the gene. No star does not mean 'no change': rare types "
                          "have little power.")
        only = [t for t in types if n[t] == 1 and sd.ko_gene and str(sig[t]["gene_name"].iloc[0]).upper() == sd.ko_gene.upper()]
        if only:
            st.caption(f"Only the knocked-out gene itself changes in {', '.join(only)}.")


MODULE = ScDE(id="sc_de", name="WT vs KO genes", category="Compare conditions", description="Is the knocked-out gene lost, and which genes change in "
              "each cell type (pseudobulk DESeq2).", icon=":material/compare_arrows:", requires=("sc",), provides=("scde",), order=60, assays=("scrna",))
