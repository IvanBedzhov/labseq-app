"""Marker genes of the cell types, or of the groups of any other column: do the names fit the genes?"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import sc_plots as SP
from labseq import scui as SU
from labseq import ui
from labseq.analysis import singlecell as A
from labseq.analysis.heatmap import zscore_rows
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

FEW = 50  # cells: fewer make markers uncertain
TWO = "With two groups a z-score only says which one is higher, never by how much (it is always 0.7 and -0.7). Switch off 'Compare within each gene' to see the size."


def dot_values(m: A.TypeMeans, ids: list[str], names: pd.Series, types: list[str], scaled: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell types x genes: mean (or z-score per gene, over the types shown) and percent of cells."""
    mean, pct = m.per_type("mean").loc[ids], 100 * m.per_type("frac").loc[ids]
    mean, pct = mean[[t for t in types if t in mean]], pct[[t for t in types if t in pct]]
    if scaled:
        mean = zscore_rows(mean)
    out = []
    for d in (mean, pct):
        d = d.T
        d.columns = [str(names[i]) for i in ids]
        out.append(d)
    return out[0], out[1]


class ScCelltypes(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Cell types & markers")
        sd = SU.needs(ws)
        if sd is None:
            return
        cols = SU.groupings(sd, 60, 2)
        if not cols:
            ui.note("No column of the file has two or more groups of cells, so there is nothing to compare.")
            return
        st.write("The genes that tell each group of cells from the others. With the cell types of your file this shows whether their names fit.")
        mask = SU.filter_bar(ws, sd)
        by = st.columns([1, 2])[0].selectbox("Markers for the groups of", cols, format_func=SU.name_of, key="scm_by", help="Cell types, or any other column of the "
                                             "file: clusters, conditions, phases.")
        n = sd.column(by)[mask].value_counts()
        groups = [t for t in sd.levels(by) if n.get(t, 0) >= 3]
        if len(groups) < 2:
            ui.note(f"Fewer than two groups of '{SU.name_of(by)}' are left with this choice of cells.")
            return
        sig = (by, hash(mask.tobytes()))
        m = SU.filtered_means(ws, sd, mask, by)
        mk = SU.calc(ws, f"markers_{ui.slug(by)}", "Finding the marker genes of every group", A.markers, sd, m, mask=mask, by=by, sig=sig)
        mk = mk[mk["celltype"].isin(groups)]
        few = [t for t in groups if n.get(t, 0) < FEW]
        if by in ("condition", "sample") and len(sd.levels("celltype")) > 1 and not SU.rules(ws).get("columns", {}).get("celltype"):
            st.info("All cell types are mixed here, so a gene can come out only because one group has more cells of a type. Pick one cell type under 'Choose cells', or "
                    "use the Compare groups page, which tests each cell type.", icon=":material/info:")
        if few:
            st.info(f"Few cells (below {FEW}): {', '.join(few)}. Their markers are uncertain.", icon=":material/info:")
        k = "scm_dot"
        plot, box, _side = ui.plot_with_settings(k)
        with box:
            kind = st.segmented_control("Plot", ["Dot plot", "Heatmap"], default="Dot plot", key=f"{k}_kind") or "Dot plot"
            top = st.slider("Markers per group", 1, 20, 4, key=f"{k}_n")
            lfc = st.number_input("log2 fold change at least", 0.0, 10.0, 0.0, 0.5, key=f"{k}_lfc", help="Mean of the group against the mean of the other "
                                  "groups. 1 = twice as much.")
            pct = st.number_input("% of the group's cells with it at least", 0, 100, 0, 10, key=f"{k}_pct", help="70 keeps only genes seen in most cells of the "
                                  "group. Rarely detected genes, such as many transcription factors, then drop out.")
            show = st.multiselect("Groups", groups, key=f"{k}_types_{ui.slug(by)}", placeholder="All")
            scaled = st.toggle("Compare within each gene", kind == "Heatmap" and len(show or groups) > 2, key=f"{k}_z_{ui.slug(kind)}_{len(show or groups) > 2}", help="Colours show how far a group is above or below the average of "
                               "that gene (z-score). Off: the mean expression itself, on one scale for all genes.")
        use = show or groups
        ids = list(dict.fromkeys(g for t in use for g in A.top_markers(mk, t, top, lfc, pct)))
        none = [t for t in use if not A.top_markers(mk, t, 1, lfc, pct)]
        with plot:
            if not ids:
                ui.note("No gene passes these cut-offs. Lower the fold change or the percentage.")
            else:
                a = dot_values(m, ids, sd.gene_names, use, scaled)
                bar = "z-score" if scaled else "Mean expression"
                numbers = lambda: a[0].T.add_prefix(f"{bar}, ").join(a[1].T.add_prefix("% cells, "))  # noqa: E731
                cap = ("Colour: " + ("above or below the gene's own average over the groups (z-score). " if scaled else "mean of all cells of the group (log, normalised). ")
                       + "Genes that are on in most other cells too come last."
                       + (f" Only genes with log2 fold change of at least {lfc:g} and seen in at least {pct} % of the group's cells." if lfc or pct else ""))
                if kind == "Dot plot":
                    kw = dict(title="Top markers", bar=bar, center=scaled)
                    SU.figure(ws, "markers", SP.dotplot(*a, **kw), lambda: SP.s_dotplot(*a, **kw), numbers, marks="z-score: 0 = the gene's own average, 1 = one standard deviation above it" if scaled else "", title=f"Marker genes: {SU.name_of(by).lower()}",
                              how=f"One dot per gene and group. Dot size: percent of cells in which the gene was seen. {cap}")
                else:
                    h = (a[0].T, list(a[0].index), SU.colors(ws, sd, by))
                    kw = dict(title="Top markers", bar=bar, center=scaled, cells=False)
                    SU.figure(ws, "markers_heat", SP.heat(*h, **kw), lambda: SP.s_heat(*h, **kw), numbers, marks="z-score: 0 = the gene's own average, 1 = one standard deviation above it" if scaled else "", title=f"Marker genes, heatmap: {SU.name_of(by).lower()}", how=f"One row per gene, one column per group. {cap}")
                if scaled and len(use) == 2:
                    st.caption(TWO)
                if none:
                    st.caption(f"No marker passes the cut-offs in {', '.join(none)}.")
        t = st.selectbox("Markers of", groups, key=f"scm_type_{ui.slug(by)}")
        d = mk[mk["celltype"] == t]
        every = st.toggle("Show every tested gene", False, key="scm_every", help="Off: the genes that are higher in this group and pass the cut-offs. On: all genes seen "
                          "in at least 10 % of the cells of some group, the ones lower in this group at the end.")
        if not every:
            d = d.loc[A.top_markers(mk, t, None, lfc, pct)]  # the same order as in the plot
        others = [x for x in groups if x != t and x not in few]
        near = d.index[:30] if not every else A.top_markers(mk, t, 30, lfc, pct)
        if len(near) and len(others) > 1:  # rare groups are left out: their averages jump by chance
            near = m.per_type("mean").loc[near, others].idxmax(axis=1).value_counts()
            st.caption(f"Most of the top genes of **{t}** are next highest in **{near.index[0]}**, its closest relative in this file"
                       + (" (groups with few cells not counted)" if few else "") + ".")
        num = st.column_config.NumberColumn
        cfg = {"gene_name": "gene",
               "auc": num("AUC", format="%.2f", help="Chance that a cell of this group has more of the gene than a cell of another group. 1 = perfect marker, 0.5 = no difference."),
               "log2fc": num("log2 fold change", format="%.2f", help="Mean of this group against the mean of the other groups."),
               "mean": num("mean", format="%.2f"), "mean_rest": num("mean, others", format="%.2f"),
               "pct": num("% cells", format="%.0f"), "pct_rest": num("% cells, others", format="%.0f"), "next_best": st.column_config.TextColumn("next highest in"),
               "ahead": num("ahead by", format="%.2f", help="Mean minus the mean of the next highest group. Below 0: another group has even more of it.")}
        picked = ui.gene_table(d.drop(columns="celltype"), "scm_tbl", title=f"Markers of {t}", column_config=cfg, download_name=f"markers {t}",
                               show_label="Pick genes", hide_index=True)
        st.markdown(f"**The ranked genes of all {len(groups)} groups in one file**")
        ui.table_download(mk.rename(columns={"celltype": "group"}), f"markers of all groups, {SU.name_of(by).lower()}", "scm_all")
        if picked:
            c = st.columns([3, 1])
            nm = c[0].text_input("List name", f"{t} markers", key="scm_name", label_visibility="collapsed")
            if c[1].button("Save as gene list", key="scm_save", icon=":material/bookmark_add:", width="stretch"):
                st.toast(f"Saved '{ui.save_gene_list(ws, nm, [str(sd.gene_names[i]) for i in picked], 'markers')}'")
        st.caption("There are no p-values here on purpose. Cell types and clusters were defined with these same genes, and thousands of cells make every p-value "
                   "tiny. The Compare groups page tests two groups on replicates.")


MODULE = ScCelltypes(id="sc_celltypes", name="Cell types & markers", category="Explore", description="Marker genes of the cell types, or of any other groups of "
                     "cells, as dot plot, heatmap and table.", icon=":material/category:", requires=("sc",), order=30, assays=("scrna",))
