"""Import counts and the sample sheet."""

from __future__ import annotations

import streamlit as st

from labseq import ui
from labseq.core import io as lio
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


class DataImport(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Add processed data")
        st.write("Load a gene count table and describe your samples. Everything stays on this computer.")

        with st.expander("What the app reads", icon=":material/help:"):
            st.markdown(
                "- **nf-core/rnaseq results folder**: finds `salmon.merged.gene_counts.tsv` or the featureCounts matrix\n"
                "- **featureCounts** output (`counts.txt`), raw or merged\n"
                "- **Salmon** `quant.sf` / `quant.genes.sf` files, one per sample (uses NumReads)\n"
                "- Any **CSV, TSV or Excel** table: gene IDs in the first column, one column of raw counts per sample\n\n"
                "Counts must be raw (not TPM/FPKM). The sample sheet is a table with one row per sample "
                "and columns such as *condition*, *genotype*, *batch*."
            )

        tab_files, tab_folder, tab_example = ui.tabs(["Upload files", "Folder on this computer", "Example data"])
        with tab_files:
            ups = st.file_uploader("Count table (or several Salmon quant files)", accept_multiple_files=True,
                                   type=["tsv", "txt", "csv", "xlsx", "xls", "sf", "gz"], key="imp_counts")
            if ups and st.button("Load counts", type="primary", key="imp_load_files"):
                try:
                    if len(ups) > 1:
                        cd = lio.read_salmon_quants({lio._sample_from_quant_name(u.name): u.getvalue() for u in ups})
                    else:
                        cd = lio.read_counts(ups[0].getvalue(), ups[0].name)
                    self._set_counts(ws, cd)
                except lio.InputError as e:
                    st.error(str(e))
        with tab_folder:
            path = ui.path_input("Path to an nf-core results folder, a Salmon folder or a count file", "imp_path",
                                 kind="any", drop=False, placeholder="/data/project/results  or  C:\\data\\results",
                                 prompt="Results folder or count file")
            if path and st.button("Load from folder", type="primary", key="imp_load_path"):
                try:
                    self._set_counts(ws, lio.read_path(path.strip().strip('"')))
                except lio.InputError as e:
                    st.error(str(e))
        with tab_example:
            st.write("Mouse bulk RNA-seq, 24 samples: WT vs KO, Control vs Treated, 1 h and 16 h. "
                     "Public data from the nf-core test datasets.")
            if st.button("Load example data", key="imp_example", icon=":material/play_arrow:"):
                cd, samples = lio.example_dataset()
                ws.set_data(cd, samples)
                st.rerun()

        if ws.counts is None:
            return
        cd = ws.counts
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Genes", f"{cd.counts.shape[0]:,}")
        c2.metric("Samples", cd.counts.shape[1])
        c3.metric("Gene symbols", "yes" if cd.has_symbols else "IDs only")
        st.caption(f"Source: {cd.source}")

        if not cd.has_symbols:
            with st.expander("Add gene symbols (needed for GO / GSEA with Enrichr libraries)", expanded=True,
                             icon=":material/label:"):
                st.write("Upload the GTF used for quantification, or a two-column table (gene ID, symbol).")
                gm = st.file_uploader("GTF or gene table", type=["gtf", "gff", "gff3", "gz", "tsv", "csv", "txt"],
                                      key="imp_genemap")
                if gm is not None and st.button("Apply", key="imp_apply_map"):
                    try:
                        new, n = lio.apply_gene_map(cd, lio.read_gene_map(gm.getvalue(), gm.name))
                        ws.counts = new
                        st.success(f"Symbols found for {n:,} of {len(cd.counts):,} genes.")
                        st.rerun()
                    except lio.InputError as e:
                        st.error(str(e))

        self._sample_sheet(ws)

    # ------------------------------------------------------------------
    def _set_counts(self, ws: Workspace, cd: lio.CountData) -> None:
        samples = None
        if ws.samples is not None and set(cd.samples) <= set(ws.samples.index):
            samples = ws.samples.loc[cd.samples]
        ws.set_data(cd, samples)
        st.rerun()

    def _sample_sheet(self, ws: Workspace) -> None:
        st.subheader("Sample information")
        sheet = st.file_uploader("Sample sheet (CSV, TSV or Excel), optional: you can also type it below",
                                 type=["csv", "tsv", "txt", "xlsx", "xls"], key="imp_sheet")
        if sheet is not None and st.button("Use this sample sheet", key="imp_sheet_load"):
            try:
                df = lio.read_samples(sheet.getvalue(), sheet.name, ws.counts.samples)
                counts, df, warnings = lio.match_samples(ws.counts, df)
                for w in warnings:
                    st.warning(w)
                ws.set_data(counts, df)
                st.rerun()
            except lio.InputError as e:
                st.error(str(e))

        current = ws.samples if ws.samples is not None else lio.blank_sample_sheet(ws.counts)
        c1, c2 = st.columns([3, 1])
        new_col = c1.text_input("Add a column", placeholder="e.g. genotype, treatment, batch",
                                key="imp_newcol", label_visibility="collapsed")
        if c2.button("Add column", key="imp_addcol", icon=":material/add:") and new_col.strip():
            current = current.copy()
            current[new_col.strip()] = ""
            ws.set_samples(current)
            st.rerun()
        edited = st.data_editor(current, key=f"imp_editor_{hash(tuple(current.columns))}", width="stretch",
                                num_rows="fixed")
        st.caption("Click a cell to edit. Samples with the same value form a group; "
                   "use one column per factor (e.g. genotype and treatment).")
        if st.button("Save sample information", type="primary", key="imp_save_sheet", icon=":material/save:"):
            edited = edited.astype(str).apply(lambda s: s.str.strip())
            ws.set_samples(edited)
            st.success("Saved.")
        if ws.samples is not None:
            groups = ws.factor_columns()
            if groups:
                st.write("Groups found: " + "; ".join(
                    f"**{c}**: " + ", ".join(f"{k} ({v})" for k, v in ws.samples[c].value_counts().items())
                    for c in groups))
            else:
                st.warning("No column has two or more groups yet. Fill in at least one, e.g. *condition*.")
            if groups:
                ui.sheet_check(edited, ws.counts.samples)


MODULE = DataImport(
    id="import",
    name="Import data",
    category="Data",
    description="Load count tables (nf-core, featureCounts, Salmon, CSV/Excel) and a sample sheet.",
    icon=":material/upload_file:",
    provides=("counts", "samples"),
    order=0,
)
