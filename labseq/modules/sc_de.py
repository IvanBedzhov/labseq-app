"""Any two groups of cells compared: which genes differ? Tested on replicates (pseudobulk). For knockouts also: is the gene lost?"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import streamlit as st

from labseq import codegen, trust, ui
from labseq import plots as P
from labseq import sc_compare_plots as CP
from labseq import sc_plots as SP
from labseq import scui as SU
from labseq import static_plots as S
from labseq.analysis import singlecell as A
from labseq.analysis.deseq import DESettings
from labseq.core import singlecell as C
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules import sc_pathways
from labseq.modules.sc_import import saved_comparisons, show_checks

SECTION = "Single cell: groups compared"


def auto_title(s: DESettings, cells: str = "") -> str:
    return (f"{s.target} vs {s.reference}" + (f", in {cells}" if cells else "") + (f" (+{', '.join(s.covariates)})" if s.covariates else "")
            + (" [limma]" if s.engine == "limma" else ""))


def run_and_store(ws: Workspace, sd, s: DESettings, cmp: A.Comparison, title: str = "", replace: bool = False) -> str:
    """Run a comparison and keep it under ``title`` (made unique unless ``replace`` or the settings are the same)."""
    types = [t for t in sd.levels("celltype") if not cmp.celltypes or t in cmp.celltypes] if cmp.per_type else ["all"]
    s = dataclasses.replace(s, factor=cmp.factor, reference=cmp.reference, target=cmp.target)
    text = C.filter_cells(sd, cmp.cells)[1]
    name = title.strip() or auto_title(s, text)
    store, base, i = SU.store(ws, "scde"), name, 2
    while not replace and name in store and (store[name].comparison != cmp or store[name].settings != s):
        name, i = f"{base} ({i})", i + 1
    r = ui.long_task(name, A.compare_groups, sd, cmp, s, estimate=5 + (4 if s.shrink else 2) * len(types) * max(len(sd.gene_names) / 8000, 0.5))
    r.label, r.cells_text = name, text
    what = f"{SU.name_of(cmp.column).lower()} {cmp.target} against {cmp.reference}"
    r.log = [f"Compared: {what}." + (f" Only these cells: {text}." if text else ""),
             f"Raw counts were added up per {'cell type and ' if cmp.per_type else ''}replicate; at least {cmp.min_cells} cells each.",
             f"{len(r.results)} " + ("without a test (one sample in a group)" if r.untested else f"test{'s' * (len(r.results) != 1)} done") + f", {len(r.skipped)} left out."]
    ws.put(ws.chrom_kind("scde", SU.dsid(ws)), name, r, settings={
        "title": title.strip(), "compare_by": cmp.column, "group_1": cmp.group1, "group_2": cmp.group2, "each_cell_type": cmp.per_type,
        "celltypes": cmp.celltypes, "cell_filter": cmp.cells, "min_cells": cmp.min_cells})
    return name


def from_params(p: dict, sd) -> tuple[DESettings, A.Comparison]:
    """The comparison of a history entry; entries of 0.12.0 have no column and compared the conditions in every cell type."""
    names = {f.name for f in dataclasses.fields(DESettings)}
    s = DESettings(**{k: v for k, v in p.items() if k in names})
    known = sd.levels("celltype")
    types = [t for t in p.get("celltypes") or [] if t in known]
    old = "compare_by" not in p
    return s, A.Comparison(p.get("compare_by", "condition"), [s.target] if old else list(p["group_1"]), [s.reference] if old else list(p["group_2"]),
                           bool(p.get("each_cell_type", True)), [] if len(types) == len(known) else types, p.get("cell_filter") or {},
                           int(p.get("min_cells", A.MIN_CELLS)))


def main_comparison(ws: Workspace, sd) -> A.PseudobulkResult | None:
    """The saved comparison that fits the main conditions of the file, all cells before a selection, the newest first."""
    fit = [r for r in SU.store(ws, "scde").values() if r.comparison is None or r.comparison.column == "condition"]
    fit = [r for r in fit if (r.settings.target, r.settings.reference) == (sd.target, sd.reference)]
    return next((r for want in (True, False) for r in fit[::-1] if not r.cells_text or not want), None)


def table_config(r: A.PseudobulkResult) -> dict:
    from labseq.modules.rnaseq_de import NUM

    num, s = st.column_config.NumberColumn, r.settings
    apart = "Every replicate of one group lies above every replicate of the other (pairs: every replicate changes the same way). A gene that is significant without this rests on some of the replicates."
    return NUM | {"gene_name": "gene", "celltype": "cell type", "pvalue": SU.p_col("p-value", help=ui.HELP["pvalue"]), "padj": SU.p_col("adjusted p", help=ui.HELP["padj"]),
                  "pct_target": num(f"% cells, {s.target}", format="%.0f", help="Percent of the cells in which the gene was seen"),
                  "pct_reference": num(f"% cells, {s.reference}", format="%.0f"),
                  "agree": st.column_config.CheckboxColumn("replicates apart", help=apart), "replicates_agree": st.column_config.CheckboxColumn("replicates apart", help=apart)}


UNTESTED_DROP = ("pvalue", "padj", "lfcSE", "stat", "agree", "replicates_agree", "log2FoldChange_shrunk", "note")


def counts_of(ws: Workspace, sd, r: A.PseudobulkResult, t: str) -> pd.DataFrame:
    """The added-up counts a result was made of (for the code window)."""
    c = A.add_up(sd, r.comparison).counts[t] if r.comparison is not None else SU.pseudobulk(ws, sd).counts[t]
    return c[list(r.results[t].samples.index)]


VIEWS = ["Volcano", "MA plot", "Heatmap", "Genes", "Diagnostics"]
VIEWS_ONE = ["Fold changes", "Percent of cells", "Ranked genes", "Genes"]  # one sample in a group


class ScDE(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Compare groups")
        sd = SU.needs(ws)
        if sd is None:
            return
        st.write("Which genes differ between two groups of cells? Any two groups of any column: conditions, cell types, clusters, ages.")
        gene = sd.ko_gene if sd.ko_gene and sd.reference and sd.target and SU.has_samples(sd) else ""
        if not gene:
            self._test(ws, sd)
            return
        names = ["Which genes differ?", f"Is {gene} lost?"]
        test, ko = ui.tabs(names, key="scd_tabs")
        with test, ui.guarded(names[0]):
            self._test(ws, sd)
        with ko, ui.guarded(names[1]):
            self._ko(ws, sd)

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
        SU.figure(ws, "ko_check", SP.replicate_dots(*a, **kw), lambda: SP.s_replicate_dots(*a, **kw), lambda: d, section=SECTION, marks="dot = one replicate, line = mean", title=f"Is {name} lost?",
                  how=(f"One dot per replicate. Lost: at most 10 % of {sd.reference} left; reduced: at most half. A knockout often still makes RNA "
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
        if not SU.has_samples(sd):
            ui.note("The file does not say which animal or embryo each cell comes from. Cells of one animal are not independent, so testing them against "
                    "each other, or splitting them into random groups, would call thousands of genes by chance. Pick or make the replicate column on the "
                    "Open data page. The Cell types & markers page ranks genes without a test.")
            if "sc_import" in ui.PAGES:
                st.page_link(ui.PAGES["sc_import"], label="Samples & conditions", icon=":material/group:")
            c = st.columns([3, 1], vertical_alignment="center")
            one = "each condition" if sd.column("condition") is not None else "the whole file"
            c[0].write(f"Is {one} a single sample? Then groups can be compared by fold changes, without p-values.")
            if c[1].button("Use as one sample", key="scd_whole", width="stretch", icon=":material/group:"):
                C.groups_as_samples(sd)
                st.rerun()
            return
        if C.decimals(sd.slots, sd.counts_key):
            st.warning(C.decimals(sd.slots, sd.counts_key), icon=":material/warning:")
        store = SU.store(ws, "scde")
        with st.expander("New comparison", expanded=not store, icon=":material/add:"):
            self._new(ws, sd)
        if store:
            r = self._saved(ws, sd, store)
            self._results(ws, sd, r)

    def _new(self, ws: Workspace, sd) -> None:
        cols = SU.groupings(sd, 200, 2)
        if not cols:
            ui.note("No column of the file has two groups of cells.")
            return
        start = "condition" if "condition" in cols else cols[0]
        c = st.columns(3)
        by = c[0].selectbox("Compare by", cols, index=cols.index(start), format_func=SU.name_of, key="scd_by", help="Any column of the file with groups.")
        lv, k = sd.levels(by), ui.slug(by)
        main = by == "condition" and sd.reference and sd.target
        ss = st.session_state
        for w, first in (("g1", [sd.target] if main else lv[:1]), ("g2", [sd.reference] if main else [])):
            ss[f"scd_{w}_{k}"] = [x for x in ss.get(f"scd_{w}_{k}", first) if x in lv]  # a level may be gone after the conditions were edited
        g1 = c[1].multiselect("Group 1", lv, key=f"scd_g1_{k}", help="Positive fold changes are higher in this group. "
                              "Several names are put together.")
        rest = [x for x in lv if x not in g1]
        ss[f"scd_g2_{k}"] = [x for x in ss[f"scd_g2_{k}"] if x in rest]
        g2 = c[2].multiselect("Group 2", rest, key=f"scd_g2_{k}", placeholder="All others",
                              help="The group it is compared with. Empty: all other cells.")
        types, each = sd.levels("celltype"), False
        pick: list[str] = []
        if by != "celltype" and len(types) > 1:
            c = st.columns([1, 2])
            each = (c[0].segmented_control("Test", ["types", "together"], default="types", key="scd_each", format_func=lambda x: "In each cell type" if
                                          x == "types" else "All cells together", help="Together: a difference can also come from more or fewer cells of a type.") or "types") == "types"
            pick = c[1].multiselect("Cell types", types, key="scd_types", placeholder="All")
        mask = SU.filter_bar(ws, sd, "The comparison and the plots")
        rules = SU.rules(ws)
        if not g1 or not rest:
            ui.note("Choose at least one name for group 1 and leave something to compare it with.")
            return
        c = st.columns(4)
        alpha = c[0].number_input("Adjusted p-value below", 0.001, 0.5, 0.05, 0.01, key="scd_alpha", format="%.3f", help=ui.HELP["padj"])
        lfc = c[1].number_input("|log2 fold change| at least", 0.0, 5.0, 0.5, 0.25, key="scd_lfc", help="0.5 is a change of 1.4 times.")
        minc = c[2].number_input("Cells per replicate at least", 5, 500, A.MIN_CELLS, 5, key="scd_min", help="Replicates with fewer cells are left out.")
        shrink = c[3].selectbox("Fold-change shrinkage", ["none", "apeglm", "normal"], key="scd_shrink", help=ui.HELP["shrinkage"] + " Slower.")
        cmp = A.Comparison(by, list(g1), list(g2), each, list(pick), rules, int(minc))
        side = np.where(mask, cmp.labels(sd), -1)
        inside = cmp.within(sd)
        covs: list[str] = []
        both = pd.Series(side[side >= 0]).groupby(sd.column("sample").to_numpy()[side >= 0]).nunique().gt(1).sum() if inside else 0
        if inside and both < 2:
            st.warning(f"{cmp.target} and {cmp.reference} are cells of one sample. {A.ONE_SAMPLE}", icon=":material/warning:")
        elif inside:
            st.info(f"{cmp.target} and {cmp.reference} occur in the same animals, so they are compared within each replicate (as pairs).", icon=":material/link:")
            st.caption("If these groups were made from the gene expression itself (cell types, clusters), the genes that define them always differ and their "
                       "p-values are too small. Use them to rank genes, not as proof.")
        else:
            smp = sd.column("sample").to_numpy()
            group = {str(s_): cmp.target if v == 1 else cmp.reference for s_, v in zip(smp[side >= 0], side[side >= 0], strict=True)}
            d = A.regroup(sd, by, group, cmp.reference, cmp.target)
            checks = A.check_design(d)
            show_checks([x for x in checks if x.level != "good"], link=True)
            st.caption(f":material/info: {A.REMINDER}")
            alone = d.samples["group"].astype(str).value_counts().reindex([cmp.target, cmp.reference]).fillna(0).min() < 2
            cov = [] if alone else [x for x in d.samples if x not in ("group", "cells", "condition" if by == "condition" else "") and 1 < d.samples[x].astype(str).nunique() < len(d.samples)]
            covs = st.multiselect("Account for", cov, key="scd_cov", help="For example the litter: the groups are then compared within litters. Each one "
                                  "costs replicates, so with 3 against 3 only add what matters.") if cov else []
        if rules.get("genes"):
            st.warning(f"The cells are chosen by {', '.join(str(sd.gene_names[g]) for g in rules['genes'])}. This gene, and genes that go with it, can differ only because of "
                       "that choice.", icon=":material/warning:")
        s = DESettings(cmp.factor, cmp.reference, cmp.target, list(covs), alpha=float(alpha), lfc_threshold=float(lfc), shrink=shrink != "none", shrink_method=shrink)
        c = st.columns([3, 1], vertical_alignment="bottom")
        title = c[0].text_input("Title (optional)", key="scd_title", placeholder=auto_title(s, C.filter_cells(sd, rules)[1]), help="The name in the list of saved comparisons.")
        if c[1].button("Run", type="primary", key="scd_run", icon=":material/play_arrow:", width="stretch"):
            st.session_state["scd_pick"] = run_and_store(ws, sd, s, cmp, title)
            st.rerun()
        st.caption("The cells of each group are added up per replicate, and the replicates are compared with DESeq2, like bulk RNA-seq of sorted cells. "
                   "Testing single cells against each other would call thousands of genes by chance.")

    def _saved(self, ws, sd, store: dict) -> A.PseudobulkResult:
        names = list(store)
        if st.session_state.get("scd_pick") not in names:
            st.session_state["scd_pick"] = names[-1]

        def drop():
            gone = st.session_state["scd_pick"]
            store.pop(gone, None)
            ws.note(f"deleted the comparison {gone}")
            st.session_state["scd_pick"] = next(reversed(store), None)

        st.subheader("Saved comparisons")
        if len(names) > 1:
            st.dataframe(saved_comparisons(ws), hide_index=True, width="stretch")
        c = st.columns([4, 1], vertical_alignment="bottom")
        name = c[0].selectbox("Show", names, key="scd_pick")
        c[1].button("Delete", key="scd_delete", on_click=drop, icon=":material/delete:", width="stretch", help="Takes this comparison out of the list. The "
                    "History page can run it again.")
        return store[name]

    def _results(self, ws, sd, r: A.PseudobulkResult) -> None:
        s = r.settings
        if r.untested:
            st.warning(f"**Not tested: one sample in a group.** {A.ONE_SAMPLE}", icon=":material/looks_one:")
        text = f"Group 1 (positive fold change): **{s.target}**. Group 2: **{s.reference}**."
        if r.cells_text:
            text += f" Only these cells: {r.cells_text}."
        st.markdown(text)
        if r.skipped:
            st.info("Not tested: " + "; ".join(f"**{t}** ({w})" for t, w in r.skipped.items()) + ".", icon=":material/info:")
        if not r.results:
            return
        if len(r.results) == 1:
            self._one(ws, sd, r)
            return
        n = r.per_type()
        kw = dict(title="Significant genes per cell type")
        if not r.untested:
            SU.figure(ws, "de_n", P.de_summary(n[["up", "down"]][::-1], untested=list(r.skipped), **kw), lambda: S.de_summary(n[["up", "down"]][::-1], untested=list(r.skipped), **kw), lambda: n, section=SECTION,
                  marks=f"bar = number of significant genes; red: higher in {s.target}, blue: lower in {s.target}", title="Changed genes per cell type", how=f"One row per cell type. Bars to the right: genes higher in {s.target}, to the left: lower. Counted are genes with adjusted p < {s.alpha:g} and |log2 fold change| at least {s.lfc_threshold:g}. A type "
                  "with more cells has more power, so more changed genes does not mean a stronger effect: 'All cell types at once' has a fairer measure.")
        names = ["One cell type", "All cell types at once", "All tables"]
        one, across, tab = ui.tabs(names, key="scd_res")
        with one, ui.guarded(names[0]):
            self._one(ws, sd, r)
        with across, ui.guarded(names[1]):
            self._across(ws, sd, r)
        with tab:
            t = r.long()
            if r.untested:
                sig = pd.concat([A.largest(x).assign(celltype=k) for k, x in r.results.items()])[["celltype", "gene_name", "log2FoldChange", "baseMean", "pct_target", "pct_reference"]]
                st.dataframe(sig, hide_index=True, width="stretch", column_config=table_config(r))
                st.caption(f"Not tested. The genes with |log2 fold change| of at least {s.lfc_threshold:g}, seen in at least {A.MIN_PCT:g} % of the cells of one group; the download has every gene, with its ID.")
                t = t.drop(columns=[x for x in UNTESTED_DROP if x in t])
            else:
                sig = t[(t["padj"] < s.alpha) & (t["log2FoldChange"].abs() >= s.lfc_threshold)].sort_values(["celltype", "pvalue"])
                st.dataframe(sig.drop(columns="gene_id"), hide_index=True, width="stretch", column_config=table_config(r))
                st.caption("The significant genes of all cell types; the download has every tested gene, with its ID.")
            ui.table_download(t, f"{r.name} all cell types", "scd_all", index=False)

    def _one(self, ws, sd, r) -> None:
        types = list(r.results)
        if r.untested:
            best = int(np.argmax([sum((x.diagnostics or {}).get("cells", {}).values()) for x in r.results.values()]))
        else:
            best = int(np.argmax([sum(x.summary()[k] for k in ("up", "down")) for x in r.results.values()]))
        t = st.selectbox("Cell type", types, index=best, key=f"scd_type_{ui.slug(r.name)}") if len(types) > 1 else types[0]
        res = r.results[t]
        s, key = res.settings, ui.slug(f"{r.name}_{t}")
        cells = res.diagnostics.get("cells", {})
        pairs = (res.diagnostics or {}).get("paired")
        st.caption(f"{t}: cells added up " + ", ".join(f"{a} {b:,}" for a, b in cells.items()) + "." + (" Compared within each replicate." if pairs else ""))
        trust.badge(res, "genes", key=f"scd_{key}")
        if "sc_pathways" in ui.PAGES:
            c = st.columns(3)
            for box, view, icon in zip(c, sc_pathways.VIEWS, (":material/hub:", ":material/stacked_line_chart:"), strict=False):
                if box.button(view, key=f"scd_go_{ui.slug(view)}", icon=icon, width="stretch", help="Opens the Pathways page with these genes."):
                    sc_pathways.open_for(r.name, t, view)
        ui.analysis_code(f"scd_{key}", lambda: (codegen.fold_changes if r.untested else codegen.deseq)(res, counts_of(ws, sd, r, t)))
        tk = f"scd_tbl_{key}"
        picks = ui.table_picks(tk)
        views = VIEWS_ONE if r.untested else VIEWS
        view = st.segmented_control("Show", views, default=views[0], key="scd_view_one" if r.untested else "scd_view") or views[0]
        title = (f"{t}: " if t != A.ALL else "") + f"{s.target} vs {s.reference}"
        if view in ("Volcano", "MA plot"):
            self._scatter(ws, res, view, title, picks, tk)
        elif view in VIEWS_ONE[:3]:
            self._untested(ws, res, view, title, picks)
        elif view == "Heatmap":
            self._heat(ws, res, t, title, picks)
        elif view == "Diagnostics":
            self._diagnostics(ws, res, title)
        else:
            self._genes(ws, sd, r, t, picks)
        self._table(ws, r, t, title, tk, key)

    @staticmethod
    def _table(ws, r, t, title, tk, key) -> None:
        """The genes of one test: filters, downloads, saving as gene lists."""
        from labseq.modules.rnaseq_de import de_table

        res = r.results[t]
        s = res.settings
        tb = de_table(res, notes=True)
        tb = tb.join(res.table[[x for x in ("pct_target", "pct_reference") if x in res.table]]).assign(agree=A.agree(res))
        if r.untested:
            tb = tb.drop(columns=[x for x in UNTESTED_DROP if x in tb])
        full = tb
        pct = "pct_target" in tb
        with st.container(border=True):
            c = st.columns(5 if pct else 4)
            pmax = None if r.untested else c[0].number_input("Adjusted p below", 0.0, 1.0, float(s.alpha), 0.01, format="%.3f", key=f"scd_f_p_{key}")
            lmin = c[1].number_input("|log2FC| at least", 0.0, 20.0, float(s.lfc_threshold), 0.25, key=f"scd_f_l_{key}")
            way = c[2].selectbox("Direction", ["Up and down", "Up", "Down"], key=f"scd_f_d_{key}", help=f"Up: higher in {s.target}.")
            bmin = c[3].number_input("Mean count at least", 0.0, 1e7, 0.0, 10.0, key=f"scd_f_b_{key}")
            pmin = c[4].number_input("% of cells at least", 0.0, 100.0, A.MIN_PCT if r.untested else 0.0, 5.0, key=f"scd_f_c_{key}",
                                     help="Percent of cells with the gene, in the group that has more of them.") if pct else 0.0
            only = st.toggle("Apply these filters", True, key=f"scd_sig_{key}", help="Off: every gene of this comparison.")
        if only:
            keep = (tb["log2FoldChange"].abs() >= lmin) & (tb["baseMean"] >= bmin)
            if pmax is not None:
                keep &= tb["padj"] < pmax
            if pct:
                keep &= tb[["pct_target", "pct_reference"]].max(axis=1) >= pmin
            if way != "Up and down":
                keep &= (tb["log2FoldChange"] > 0) == (way == "Up")
            tb = tb[keep]
        ui.gene_table(tb, tk, title=f"{len(tb):,} of {len(full):,} genes (click to label, add to the heatmap or plot them)", column_config=table_config(r), download_name=title, hide_index=True)
        c = st.columns([1.2, 3], vertical_alignment="center")
        if c[0].button(f"Save these {len(tb):,} genes as a list", key=f"scd_saveshown_{key}", icon=":material/bookmark_add:", disabled=not len(tb) or len(tb) == len(full), width="stretch"):
            st.toast(f"Saved '{ui.save_gene_list(ws, f'{title} filtered', list(tb['gene_name'].astype(str)), r.name)}'")
        with c[1]:
            st.caption("The buttons in the table download what it shows. Every gene of this comparison:")
            ui.table_download(full, f"{title} all genes", f"scd_full_{key}")
        sig = res.significant()
        if len(sig):
            c = st.columns(2)
            for box, up in zip(c, (True, False), strict=True):
                x = sig[(sig["log2FoldChange"] > 0) == up]
                w = "higher" if up else "lower"
                if box.button(f"Save the {len(x)} {w} genes as a list", key=f"scd_save_{up}", disabled=not len(x), icon=":material/bookmark_add:", width="stretch"):
                    st.toast(f"Saved '{ui.save_gene_list(ws, f'{title}: {w}', list(x['gene_name'].astype(str)), r.name)}'")

    @staticmethod
    def _scatter(ws, res, kind, title, picks, tk) -> None:
        s = res.settings
        gn = res.table["gene_name"]
        c = st.columns([1, 1, 1, 1])
        nlab = c[0].number_input("Label top genes", 0, 100, 12 if kind == "Volcano" else 0, key=f"scd_nlab_{kind}")
        shrunk = "log2FoldChange_shrunk" in res.table
        col = "log2FoldChange_shrunk" if shrunk and c[1].toggle("Shrunken fold changes", False, key="scd_useshrunk") else "log2FoldChange"
        hl = ui.gene_list_input(ws, "scd_hl", gn, "Highlight", allow_sets=False)
        hl = {k_: v for k_, v in hl.items() if v}
        if picks:
            hl["Picked in the table"] = picks
        lab_hl = c[2].toggle("Label highlighted genes", True, key="scd_labhl", disabled=not hl)
        dim = c[3].toggle("Fade other genes", False, key="scd_dim", disabled=not hl)
        kw = dict(alpha=s.alpha, lfc=s.lfc_threshold, title=title, n_labels=int(nlab), labels=picks, column=col, highlight=hl or None,
                  label_highlight=lab_hl, dim_others=dim and bool(hl))
        fi, fs = (P.volcano, S.volcano) if kind == "Volcano" else (P.ma_plot, S.ma_plot)
        ev = SU.figure(ws, "de_scatter", fi(res.table, **kw), lambda: fs(res.table, **kw), lambda: res.table, section=SECTION,
                       marks=f"dot = one gene; red: higher in {s.target}, blue: lower in {s.target}, grey: not significant; dotted lines = cut-offs"
                       + ("; ringed and in the legend: your genes" if hl else ""), title=f"{kind}: {title}", select=True,
                       how=("One dot per gene. The further from the middle, the bigger the change; the higher up, the clearer. " if kind == "Volcano" else
                            "One dot per gene. Above 0: higher, below 0: lower; the further right, the more RNA. ")
                       + f"Red: higher in {s.target}, blue: lower, both with adjusted p < {s.alpha:g} and |log2 fold change| of at least {s.lfc_threshold:g}. "
                       + ("Your genes are marked with their own colour (see the legend). " if hl else "")
                       + "Click a gene to label it.")
        ui.selection_actions(ws, P.selected_gene_ids(ev), "scd_sel", gn)

    @staticmethod
    def _untested(ws, res, view, title, picks) -> None:
        """One sample in a group: what changes most, without calling anything significant."""
        s, gn = res.settings, res.table["gene_name"]
        c = st.columns([1, 1, 1, 1])
        cut = c[0].number_input("|log2FC| at least", 0.0, 10.0, float(s.lfc_threshold) if s.lfc_threshold >= 1 else 1.0, 0.25, key="scd_one_lfc", help="1 = twice as much. Without a test, a cut-off "
                                "of 1 or more keeps small, random differences out.")
        pct = c[1].number_input("% of cells at least", 0.0, 100.0, A.MIN_PCT, 5.0, key="scd_one_pct", help="Seen in at least this percent of the cells of one group. Genes seen "
                                "in few cells get large fold changes by chance.")
        big = A.largest(res, cut, pct)
        words = f"Coloured: |log2 fold change| of at least {cut:g} and seen in at least {pct:g} % of the cells of one group."
        caveat = " Nothing here is tested: with one sample per group, a difference can also come from the animal, the dissection or the batch."
        if view == "Ranked genes":
            n = c[2].number_input("Genes each way", 5, 50, 15, key="scd_one_n")
            if big.empty:
                ui.note("No gene passes these cut-offs. Lower them.")
                return
            a = (big, int(n), s.target, s.reference)
            kw = dict(title=f"Largest changes: {title}")
            SU.figure(ws, "de_ranked", CP.ranked_bars(*a, **kw), lambda: CP.s_ranked_bars(*a, **kw), lambda: big, section=SECTION,
                      marks=f"bar = log2 fold change; numbers = % of cells with the gene, {s.target} / {s.reference}; not tested", title=f"Largest changes: {title}",
                      how=f"The {n} genes with the largest change each way. Right, red: higher in {s.target}; left, blue: lower. The numbers are the percent of cells with the gene in "
                          f"{s.target} / {s.reference}: a change in many cells is easier to believe than one in a few.{caveat}")
            return
        nlab = c[2].number_input("Label the largest", 0, 100, 12, key="scd_one_lab")
        hl = {k_: v for k_, v in ui.gene_list_input(ws, "scd_hl", gn, "Highlight", allow_sets=False).items() if v}
        if picks:
            hl["Picked in the table"] = picks
        kind = "change" if view == "Fold changes" else "pct"
        a = (res.table, kind, big.index, s.target, s.reference)
        kw = dict(title=f"{view}: {title}", n_labels=int(nlab), highlight=hl or None)
        ev = SU.figure(ws, f"de_one_{kind}", CP.fold_scatter(*a, **kw), lambda: CP.s_fold_scatter(*a, **kw), lambda: res.table, section=SECTION, select=True,
                       marks="dot = one gene; not tested" + ("; dotted line = the same share of cells in both groups" if kind == "pct" else ""), title=f"{view}: {title}",
                       how=("One dot per gene. Above 0: higher, below 0: lower; the further right, the more RNA. " if kind == "change" else
                            f"One dot per gene: in how many of the cells it is seen, in {s.reference} (across) and {s.target} (up). On the dotted line: the same in both. The sample with more "
                            "reads per cell sees every gene in more cells, so look for genes that stand apart from the cloud. ") + words + caveat)
        ui.selection_actions(ws, P.selected_gene_ids(ev), "scd_sel", gn)

    @staticmethod
    def _diagnostics(ws, res, title) -> None:
        """Did the test behave? p-values, and replicates that pull many genes on their own."""
        d, t = res.diagnostics or {}, res.table
        c = st.columns(4)
        c[0].metric("Genes in the model", f"{len(t):,}")
        c[1].metric("Tested", f"{int(t['padj'].notna().sum()):,}", help="Genes with an adjusted p-value.")
        c[2].metric("Left out, too few reads", f"{d.get('n_independent_filtered', 0):,}", help="Genes that could not reach significance; leaving them out makes the "
                    "correction for many tests milder (DESeq2's independent filtering).")
        c[3].metric("Genes with an outlier", f"{d.get('n_cooks_outliers', 0):,}", help="One replicate has an extreme count (Cook's distance); DESeq2 replaces it or gives no p-value.")
        SU.figure(ws, "de_phist", P.pvalue_hist(t, f"p-values: {title}"), lambda: S.pvalue_hist(t, f"p-values: {title}"), lambda: t[["gene_name", "pvalue"]], section=SECTION,
                  title=f"p-value histogram: {title}", marks="bar = number of genes with a p-value in that range (before the correction for many tests)",
                  how="Healthy: flat, with a peak at the left (near 0) when genes change. Only flat: no clear change. A hill in the middle or at the right: something else differs "
                      "between the replicates (litter, batch), or one is odd; then the p-values are not reliable.")
        if "cooks_per_sample" in d:
            v = pd.Series(d["cooks_per_sample"], dtype=float)
            a, kw = (v, res.samples[res.settings.factor].astype(str)), dict(ylab="Median Cook's distance", title=f"Influence of each replicate: {title}")
            SU.figure(ws, "de_cooks", CP.sample_bars(*a, **kw), lambda: CP.s_sample_bars(*a, **kw), lambda: v.rename("median Cook's distance").to_frame(), section=SECTION,
                      title=f"Cook's distance per replicate: {title}", marks="bar = median over all genes",
                      how="One bar per replicate: how much it moves the results on its own (median Cook's distance over all genes). A replicate well above the others pulls many genes: "
                          "check its number of cells, its quality and whether it was mixed up. Replicates with few cells are often higher.")
        else:
            st.caption("Cook's distances are only worked out by DESeq2, not by limma.")

    @staticmethod
    def _heat(ws, res, t, title, picks) -> None:
        from labseq.analysis import heatmap as H

        s = res.settings
        gn = res.table["gene_name"]
        c = st.columns([1, 1, 1, 1])
        mine = ui.paste_genes(ws, "scd_hm_gl", gn, "Genes (empty = the top genes)", target=c[0], save=False)
        n = c[1].number_input("Top genes", 5, 500, 40, key="scd_hm_n", disabled=bool(mine))
        direction = c[2].selectbox("Direction", ["Up and down", "Up only", "Down only"], key="scd_hm_dir", disabled=bool(mine))
        scale = c[3].selectbox("Values", ["zscore", "log2"], format_func=H.SCALES.get, key="scd_hm_scale")
        if mine:
            ids = list(mine)
        else:
            sig = res.significant()
            if direction != "Up and down":
                sig = sig[(sig["log2FoldChange"] > 0) == (direction == "Up only")]
            ids = list(sig.sort_values("pvalue").index[: int(n)])
        ids = list(dict.fromkeys([*ids, *picks]))
        if len(ids) < 2:
            ui.note("Fewer than 2 genes to show: paste genes, click them in the table below or lower the cut-offs.")
            return
        keep = [x for x in res.normalized.columns if str(res.samples[s.factor].get(x)) in (s.reference, s.target)]
        try:
            hm = H.prepare(res.normalized[keep], ids, gn, samples=res.samples.loc[keep], scale=scale, cluster_rows=len(ids) > 2,
                           cluster_cols=False, order_by=[s.factor])
        except ValueError as e:
            ui.note(str(e))
            return
        head = f"{title}: {len(hm.values)} genes"
        SU.figure(ws, "de_heat", P.heatmap(hm, res.samples, [s.factor], head, 2.5, None, picks), lambda: S.heatmap(hm, res.samples, [s.factor], head, 2.5, None, True, picks),
                  lambda: hm.values, section=SECTION, marks=H.SCALES[scale] + "; bar on top = group", title=f"Heatmap: {head}",
                  how=f"One row per gene, one column per replicate ({'cells of ' + t + ' ' if t != A.ALL else ''}added up per replicate). "
                      + ("Colour: how far the replicate is above (red) or below (blue) the gene's own average. " if scale == "zscore" else "Colour: log2 of the normalised count. ")
                      + "Genes with a similar pattern are put together; the bar on top shows the group of each replicate.")

    @staticmethod
    def _genes(ws, sd, r, t, picks) -> None:
        s = r.settings
        res = r.results[t]
        gn = res.table["gene_name"]
        every = len(r.results) > 1 and st.toggle("One gene in every cell type", False, key="scd_g_every",
                                                  help="Off: your genes in the cell type chosen above.")
        a2 = dict(kind="Mean + points", order=[s.reference, s.target], pair=(s.reference, s.target), log=False, ylab="Normalised count", zero=r.untested)
        if every:
            g = SU.gene_box(ws, sd, "Gene")
            if g is None:
                return
            gid, name = g, str(sd.gene_names.get(g, g))
            rows, padj, samples = {}, {}, []
            for k_, x in r.results.items():
                if gid in x.normalized.index:
                    rows[k_] = x.normalized.loc[gid]
                    padj[k_] = float(x.table["padj"].get(gid, np.nan))
                    samples.append(x.samples[[s.factor]])
            if not rows:
                ui.note(f"{name} was not tested in any cell type (too few reads).")
                return
            norm = pd.DataFrame(rows).T
            smp = pd.concat(samples)
            smp = smp[~smp.index.duplicated()]
            a = (norm, list(rows), pd.Series({k_: k_ for k_ in rows}), smp, s.factor)
            kw2 = dict(a2, padj={k_: (None if np.isnan(v) else v) for k_, v in padj.items()}, ncols=4)
            SU.figure(ws, "de_gene_every", P.gene_panel(*a, **kw2), lambda: S.gene_panel(*a, **kw2), lambda: norm.T, section=SECTION,
                      marks=f"{name} in each cell type: " + ("dot = one sample; not tested" if r.untested else "dot = one replicate, line = mean, whiskers = standard error; p = adjusted p-value of the comparison in that cell type"),
                      title=f"{name} in every cell type",
                      how=f"One panel per cell type: {name}, counts of that type's cells added up per replicate and normalised. " + ("Not tested: one sample in a group. " if r.untested else "The p-value is the one "
                          "of this comparison in that cell type. ") + "Types left out: too few reads of the gene to test it."
                      + (f" Not tested at all: {', '.join(r.skipped)}." if r.skipped else ""))
            return
        lists = ui.gene_list_input(ws, "scd_gl", gn, "Genes", allow_sets=False)
        ids = list(dict.fromkeys([*(x for v in lists.values() for x in v), *picks])) or list(A.largest(res, 1.0).index[:4] if r.untested else res.significant().sort_values("pvalue").index[:4])
        ids = [x for x in ids if x in res.normalized.index][:24]
        if not ids:
            ui.note("Paste genes, pick a saved list or click genes in the table below.")
            return
        ncols = st.slider("Plots per row", 1, 8, 4, key="scd_g_cols")
        a = (res.normalized, ids, gn, res.samples, s.factor)
        kw2 = dict(a2, padj=None if r.untested else res.table["padj"].to_dict(), ncols=ncols)
        SU.figure(ws, "de_genes", P.gene_panel(*a, **kw2), lambda: S.gene_panel(*a, **kw2), lambda: res.normalized.loc[ids].T.rename(columns=gn.to_dict()), section=SECTION,
                  marks="dot = one sample; not tested" if r.untested else "dot = one replicate, line = mean, whiskers = standard error; p = adjusted p-value of this comparison", title=f"Genes in {t}" if t != A.ALL else "Genes",
                  how=(f"{t}: added-up counts, one dot per replicate." if t != A.ALL else "Added-up counts of the chosen cells, one dot per replicate.")
                  + (" Not tested: one sample in a group." if r.untested else " The p-value is the adjusted one of this comparison.") + ("" if picks or any(lists.values()) else f" The four {'largest changes' if r.untested else 'clearest genes'}; choose others above or click them in the table."))

    def _strength(self, ws, sd, r) -> None:
        """Which cell types change most, measured so that types with few cells are not at a disadvantage."""
        d, n = SU.calc(ws, f"change_{ui.slug(r.name)}", "Measuring how strongly each cell type changes", A.typical_change, r, sig=(r.name, id(r)))
        st.markdown("##### Which cell types change most?")
        if d.empty:
            ui.note(f"This needs at least {A.MIN_REPS} replicates per group and genes that are on in every cell type. The number of significant genes above "
                    "depends on how many cells a type has, so don't rank the types by it.")
            return
        why = {t: f"tested, but fewer than {A.MIN_REPS} replicates per group" for t in r.results if t not in d.index} | dict.fromkeys(r.skipped, "not tested: too few cells or replicates")
        kw = dict(title="How strongly each cell type changes", missing=why)
        col = SU.colors(ws, sd, "celltype")
        table = d.assign(changed_genes=[len(r.results[t].significant()) for t in d.index]).sort_values("change", ascending=False)
        SU.figure(ws, "de_strength", SP.type_change(d, col, **kw), lambda: SP.s_type_change(d, col, **kw), lambda: table, section=SECTION, marks="dot = typical change of the cell type, grey line = range when one replicate is left out", title="How strongly each cell type changes",
                  how=f"The further right, the more this cell type changes. Typical log2 fold change over the same {n:,} genes in every type, after subtracting what the spread between replicates makes by chance. Unlike "
                          "the number of significant genes it does not grow with the number of cells. 0: no more than chance. Lines: the range when one replicate is left "
                          "out; types whose lines overlap should not be ranked. A measure made for this app, for ordering, not a test.")

    @staticmethod
    def _gene_table(r) -> None:
        t = A.changed_genes(r)
        if t.empty:
            return
        types = list(r.results)
        st.markdown("##### Where does each gene change?")
        p = r.matrix(list(t.index), "padj")
        show = t[["gene_name", "up", "down", "tested"]].copy()
        for k in types:
            show[k] = [("not tested" if np.isnan(q) else f"{v:+.1f}" + (" *" if q < r.settings.alpha and abs(v) >= r.settings.lfc_threshold else ""))
                       for v, q in zip(t[k], p[k], strict=True)]
        cfg = {"gene_name": "gene", "up": st.column_config.NumberColumn("up in", help="Cell types in which the gene is significantly higher."),
               "down": st.column_config.NumberColumn("down in", help="Cell types in which the gene is significantly lower."),
               "tested": st.column_config.NumberColumn("tested in", help="Cell types with enough reads of the gene to test it.")}
        st.dataframe(show, hide_index=True, width="stretch", height=380, column_config=cfg)
        st.caption("log2 fold change per cell type; star: significant. Not tested: too few reads of the gene in that type."
                   + (f" Whole types not tested: {', '.join(r.skipped)}." if r.skipped else "")
                   + " A gene that changes the same way in nearly every type can also be RNA leaked from broken cells, or a change of the whole animal.")
        ui.table_download(t.join(p.add_suffix(" adjusted p")).rename_axis("gene_id").reset_index(), f"{r.name} genes by cell type", "scd_where", index=False)

    def _across(self, ws, sd, r) -> None:
        types = list(r.results)
        if len(types) < 2:
            ui.note("Only one cell type was compared, so there is nothing to compare across cell types.")
            return
        s, one = r.settings, r.untested
        if not one:
            self._strength(ws, sd, r)
        sig = {t: A.largest(x, max(s.lfc_threshold, 1.0)) if one else x.significant() for t, x in r.results.items()}
        n = pd.Series({t: len(x) for t, x in sig.items()})
        c = st.columns(2)
        top = c[0].slider("Genes per cell type", 1, 20, 6, key="scd_ax_n")
        lists = None
        if c[1].toggle("Choose my own genes", False, key="scd_ax_own"):
            lists = ui.gene_list_input(ws, "scd_ax", next(iter(r.results.values())).table["gene_name"], "Genes")
            ids = list(dict.fromkeys(g for v in lists.values() for g in v))[:80]
        else:
            ids = list(dict.fromkeys(g for x in sig.values() for g in (x if one else x.sort_values("pvalue")).index[:top]))
        if not ids:
            ui.note(("No genes to show: none " + ("changes enough." if one else "is significant with these settings.")) if lists is None else "Paste or pick some genes.")
            return
        m = r.matrix(ids)
        q = r.matrix(ids, "padj")
        names = pd.concat([x.table["gene_name"] for x in r.results.values()])
        names = names[~names.index.duplicated()]
        m.index = q.index = [str(names.get(i, i)) for i in ids]
        m = m[m.notna().any(axis=1)]
        m = m.assign(**{f"{t} ({'too few cells' if one else 'not tested'})": np.nan for t in r.skipped})
        star = q.reindex(index=m.index, columns=m.columns).map(lambda v: "*" if v < s.alpha else "")
        kw = dict(title=f"{s.target} vs {s.reference}", cbar="log2FC", text=star, cluster_rows=bool(m[types].notna().all().all()) and not r.skipped and len(m) > 2)
        SU.figure(ws, "de_across", P.matrix_heatmap(m, **kw), lambda: S.matrix_heatmap(m, **kw), lambda: m, section=SECTION, marks=f"red: higher in {s.target}, blue: lower; " + ("not tested" if one else f"* adjusted p < {s.alpha:g}") + "; empty = too few reads", title="Fold changes across cell types",
                  how=f"One row per gene, one column per cell type. Red: higher in {s.target}, blue: lower. " + (f"The genes with the largest change in each type, seen in at least {A.MIN_PCT:g} % of the cells of one group. Not tested: "
                      "one sample per group. Empty: too few reads of the gene in that type." if one else f"Star: adjusted p < {s.alpha:g}. Empty: too few reads in that type to test the gene. No star does not mean 'no change': rare types "
                          "have little power."))
        if one:
            ui.table_download(r.matrix(list(names.index)).set_axis([str(x) for x in names], axis=0).rename_axis("gene_name"), f"{r.name} fold changes by cell type", "scd_where")
            return
        self._gene_table(r)
        only = [t for t in types if n[t] == 1 and sd.ko_gene and str(sig[t]["gene_name"].iloc[0]).upper() == sd.ko_gene.upper()]
        if only:
            st.caption(f"Only the knocked-out gene itself changes in {', '.join(only)}.")


MODULE = ScDE(id="sc_de", name="Compare groups", category="Compare", description="Any two groups of cells compared on replicates (pseudobulk "
              "DESeq2): conditions, cell types, clusters. Saved with a title.", icon=":material/compare_arrows:", requires=("sc",), provides=("scde",), order=60,
              assays=("scrna",))
