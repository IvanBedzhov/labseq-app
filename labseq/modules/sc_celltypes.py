"""Marker genes of the file's cell types: do the names fit the genes?"""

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


def dot_values(m: A.TypeMeans, ids: list[str], names: pd.Series, types: list[str], scaled: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell types x genes: mean (or z-score per gene) and percent of cells."""
    mean, pct = m.per_type("mean").loc[ids], 100 * m.per_type("frac").loc[ids]
    if scaled:
        mean = zscore_rows(mean)
    out = []
    for d in (mean, pct):
        d = d[[t for t in types if t in d]].T
        d.columns = [str(names[i]) for i in ids]
        out.append(d)
    return out[0], out[1]


class ScCelltypes(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Cell types & markers")
        sd = SU.needs(ws)
        if sd is None:
            return
        types = sd.levels("celltype")
        if len(types) < 2:
            ui.note("The file has only one cell type (or no cell type column), so there is nothing to compare.")
            return
        st.write("The cell types are the ones in your file. This page shows the genes that tell each of them from the others, to check whether the "
                 "names fit.")
        m = SU.means(ws, sd)
        mk = SU.calc(ws, "markers", "Finding the marker genes of every cell type", A.markers, sd, m)
        n = SU.calc(ws, "typecount", "Counting cells", lambda: sd.column("celltype").value_counts())
        few = [t for t in types if n.get(t, 0) < 50]
        if few:
            st.info(f"Few cells (below 50): {', '.join(few)}. Their markers are uncertain.", icon=":material/info:")
        k = "scm_dot"
        plot, box, _side = ui.plot_with_settings(k)
        with box:
            top = st.slider("Markers per cell type", 1, 10, 4, key=f"{k}_n")
            show = st.multiselect("Cell types", types, key=f"{k}_types", placeholder="All")
            scaled = st.toggle("Compare within each gene", False, key=f"{k}_z", help="Colours show how far a type is above or below the average of "
                               "that gene (z-score). Off: the mean expression itself, on one scale for all genes.")
        use = show or types
        ids = list(dict.fromkeys(g for t in use for g in A.top_markers(mk, t, top)))
        with plot:
            if ids:
                a = dot_values(m, ids, sd.gene_names, use, scaled)
                kw = dict(title="Top markers", bar="z-score" if scaled else "Mean expression", center=scaled)
                SU.figure(ws, "markers", SP.dotplot(*a, **kw), lambda: SP.s_dotplot(*a, **kw), title="Marker genes per cell type",
                          caption="Dot size: percent of cells in which the gene was seen. Colour: mean of all cells of the type (log, normalised). "
                          "Genes that are on in most other cells too come last.")
        t = st.selectbox("Markers of", types, key="scm_type")
        d = mk[mk["celltype"] == t]
        d = d.loc[A.top_markers(mk, t, len(d))]  # the same order as in the plot
        others = [x for x in types if x != t and x not in few]
        if len(d) and others:  # rare types are left out: their averages jump by chance
            near = m.per_type("mean").loc[d.index[:30], others].idxmax(axis=1).value_counts()
            st.caption(f"Most of the top genes of **{t}** are next highest in **{near.index[0]}**, its closest relative in this file"
                       + (" (types with few cells not counted)" if few else "") + ".")
        cfg = {"auc": st.column_config.NumberColumn("AUC", format="%.2f", help="Chance that a cell of this type has more of the gene than a cell of "
                                                    "another type. 1 = perfect marker, 0.5 = no difference."),
               "mean": st.column_config.NumberColumn("mean", format="%.2f"), "mean_rest": st.column_config.NumberColumn("mean, other types", format="%.2f"),
               "pct": st.column_config.NumberColumn("% cells", format="%.0f"), "pct_rest": st.column_config.NumberColumn("% cells, other types", format="%.0f"),
               "next_best": st.column_config.TextColumn("next highest in"),
               "ahead": st.column_config.NumberColumn("ahead by", format="%.2f", help="Mean minus the mean of the next highest type. Below 0: another "
                                                      "type has even more of it.")}
        picked = ui.gene_table(d.drop(columns="celltype"), "scm_tbl", title=f"Markers of {t}", column_config=cfg, download_name=f"markers {t}",
                               show_label="Pick genes")
        if picked:
            c = st.columns([3, 1])
            nm = c[0].text_input("List name", f"{t} markers", key="scm_name", label_visibility="collapsed")
            if c[1].button("Save as gene list", key="scm_save", icon=":material/bookmark_add:", width="stretch"):
                st.toast(f"Saved '{ui.save_gene_list(ws, nm, [str(sd.gene_names[i]) for i in picked], 'markers')}'")
        st.caption("There are no p-values here on purpose. The types were defined with these same genes, and thousands of cells make every p-value tiny.")


MODULE = ScCelltypes(id="sc_celltypes", name="Cell types & markers", category="Explore", description="Marker genes of the file's cell types as a dot "
                     "plot and table.", icon=":material/category:", requires=("sc",), order=30, assays=("scrna",))
