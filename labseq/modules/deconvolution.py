"""Cell-type composition: marker-gene scores (built-in or your own markers) or NNLS with a signature matrix."""

from __future__ import annotations

import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import scoring as SC
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.rnaseq_qc import transformed

SECTION = "Cell-type composition"
METHODS = {"markers": "Marker scores (compare samples)", "nnls": "Proportions from a signature matrix (NNLS)"}


class Deconvolution(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Cell-type composition")
        st.write("Did the mix of cell types change between groups? Marker scores rank samples by how strongly each "
                 "cell type's markers are expressed (not proportions). With a signature matrix (for example one "
                 "made from single-cell data of the same tissue) you get estimated proportions.")
        if not ui.needs(ws, self):
            return
        method = st.radio("Method", list(METHODS), format_func=METHODS.get, horizontal=True, key="dc_method")
        samples = ws.active_samples()
        factors = ws.factor_columns()
        g_by = st.selectbox("Compare groups in", factors, key="dc_by") if factors else None
        if method == "markers":
            src = st.radio("Markers", ["builtin", "lists", "upload"], horizontal=True, key="dc_src",
                           format_func={"builtin": "Built-in immune & stromal markers (human/mouse symbols)",
                                        "lists": "My saved gene lists", "upload": "Gene-set file (GMT)"}.get)
            markers = None
            if src == "lists":
                store = ws.store("genelists")
                if not store:
                    st.info("Save one gene list per cell type first (Gene lists page).")
                    return
                pick = st.multiselect("One list per cell type", list(store), key="dc_lists")
                if not pick:
                    return
                names = ws.counts.gene_names
                markers = {n: [str(names.get(g, g)) for g in store[n].genes] for n in pick}
            elif src == "upload":
                sel = ui.gene_set_picker("dc", ws)
                if sel is None:
                    return
                markers = sel[1]
                if len(markers) > 60:
                    st.warning(f"{len(markers)} sets: pick a cell-type marker collection (a few dozen sets at most).")
                    return
            else:
                with st.expander("Built-in markers"):
                    st.dataframe({k: ", ".join(v) for k, v in SC.CELL_MARKERS.items()}, width="stretch")
            values = transformed(ws, 10, "vst")
            scores, found = SC.marker_scores(values, ws.counts.gene_names, markers)
            if scores.empty:
                st.warning("Too few marker genes were found in the data (gene symbols must match).")
                st.dataframe(found, hide_index=True)
                return
            title = "Cell-type marker scores"
            ui.figure(ws, "dc_heat", P.matrix_heatmap(scores, title, True, "z-score", samples=samples,
                                                      annotate=[g_by] if g_by else []),
                      lambda: S.matrix_heatmap(scores, title, True, "z-score", samples=samples,
                                               annotate=[g_by] if g_by else []),
                      section=SECTION, title=title,
                      caption="Mean z-score of each cell type's markers. Compare samples within a row; values are "
                              "not proportions and rows are not comparable with each other.")
            mat, ylab, kind = scores, "marker score", "scores"
            with st.expander(f"Markers found ({int(found['markers_found'].sum())})"):
                st.dataframe(found, hide_index=True, width="stretch")
        else:
            up = st.file_uploader("Signature matrix (genes x cell types; CSV, TSV or Excel)",
                                  type=["csv", "tsv", "txt", "xlsx"], key="dc_sig")
            if up is None:
                st.caption("Rows are gene symbols, one column per cell type, values are average linear-scale "
                           "expression (e.g. mean counts per cell type from single-cell data, or LM22).")
                return
            try:
                sig = SC.read_signature(up.getvalue(), up.name)
                norm = ws.active_counts()
                norm = norm / norm.sum(axis=0) * 1e6
                props, fit = SC.nnls_deconvolution(norm, ws.counts.gene_names, sig)
            except ValueError as e:
                st.error(str(e))
                return
            ui.figure(ws, "dc_bar", P.stacked_props(props), lambda: S.stacked_props(props), section=SECTION,
                      title="Estimated cell-type proportions",
                      caption="Non-negative least squares on CPM of the signature genes; proportions sum to 100%.")
            st.caption(f"{int(fit['genes_used'].iloc[0])} signature genes in the data; median fit r "
                       f"{fit['r'].median():.2f}.")
            mat, ylab, kind = props * 100, "% of sample", "proportions"
        ws.store("composition")[METHODS[method]] = mat
        if g_by:
            test = SC.group_test(mat, samples[g_by].reindex(mat.columns))
            tk = "dc_tbl"
            picks = ui.table_picks(tk)
            show = list(dict.fromkeys([*picks, *test["gene_set"].head(8)]))[:16]
            names = {t: t for t in mat.index}
            ui.figure(ws, f"dc_box_{ui.slug('_'.join(show))[:30]}",
                      P.gene_panel(mat, show, names, samples, g_by, log=False, ncols=4, ylab=ylab),
                      lambda: S.gene_panel(mat, show, names, samples, g_by, log=False, ncols=4, ylab=ylab),
                      section=SECTION, title=f"Cell-type {kind} by {g_by}")
            ui.gene_table(test.rename(columns={"gene_set": "cell_type"}).set_index("cell_type"), tk,
                          title="Group differences (click a cell type to plot it)", search_cols=(),
                          what="cell types", show_label="Plot the cell types I click",
                          download_name=f"cell type {kind} tests",
                          column_config={"pvalue": st.column_config.NumberColumn(format="%.2e"),
                                         "padj": st.column_config.NumberColumn(format="%.2e")})
        ui.table_download(mat, f"cell type {kind}", "dc_dl")


MODULE = Deconvolution(
    id="deconvolution",
    name="Cell-type composition",
    category="Gene sets & pathways",
    description="Immune and stromal marker scores, or cell-type proportions from a signature matrix (NNLS), compared "
                "between groups.",
    icon=":material/donut_small:",
    requires=("counts",),
    provides=("composition",),
    order=50,
)
