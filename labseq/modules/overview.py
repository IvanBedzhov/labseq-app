"""Project dashboard: what is loaded, what has been run, and what to do next."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import autosave, trust, ui
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

NEXT = {
    "import": ("Load your counts and sample sheet", "import"),
    "rnaseq_qc": ("Check sample quality (PCA, correlation, outliers)", "rnaseq_qc"),
    "rnaseq_de": ("Run a differential expression comparison", "rnaseq_de"),
    "enrich_ora": ("Find GO terms and pathways in your gene lists", "enrich_ora"),
}


CHROM_NEXT = {
    "chrom_import": "Load peaks, bigWigs and counts (or the example data)",
    "chrom_qc": "Check sample quality (FRiP, TSS enrichment, PCA)",
    "chrom_diff": "Find differential peaks between your groups",
    "chrom_annot": "Annotate the peaks with genes",
    "chrom_signal": "Plot signal profiles and heatmaps",
    "chrom_motifs": "Look for enriched motifs",
    "integrate": "Combine RNA-seq and chromatin datasets",
}


def chrom_overview(ws: Workspace) -> None:
    from labseq import chromui as CU

    cd = ws.chrom_data()
    st.title(f"{CU.assay_name(ws)} overview")
    done = ui.workflow_done(ws)
    todo = [k for k, v in done.items() if not v and k in ui.PAGES]
    if todo:
        c = st.columns([4, 1])
        c[0].info(f"**Next step:** {CHROM_NEXT[todo[0]]}.", icon=":material/assistant_navigation:")
        c[1].page_link(ui.PAGES[todo[0]], label="Go", icon=":material/arrow_forward:")
    if cd is None:
        autosave.start_panel(ws)
        st.write("Analyse ChIP-seq, CUT&RUN or ATAC-seq results: quality control, consensus peaks and overlaps, "
                 "differential peaks, annotation, profile plots and heatmaps, a genome browser, motifs, GO for "
                 "regions and the link to RNA-seq. Start by importing an nf-core results folder or the example data.")
        return
    c = st.columns(5)
    c[0].metric("Samples", len(cd.samples))
    c[1].metric("Consensus peaks", f"{len(cd.consensus):,}" if cd.consensus is not None else "none")
    c[2].metric("Comparisons", len(CU.store(ws, "cde")))
    c[3].metric("Peak sets", len(CU.store(ws, "peaksets")))
    c[4].metric("Figures in report", len(ws.report))
    st.caption(f"Data: {cd.source}")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Samples")
        st.markdown("**group**: " + ", ".join(f"{k} ({v})" for k, v in cd.groups().value_counts().items()))
        with st.expander("Sample sheet"):
            st.dataframe(cd.samples, width="stretch")
    with right:
        st.subheader("Differential peaks")
        store = CU.store(ws, "cde")
        if not store:
            st.caption("No comparison yet.")
        else:
            rows = [{"Comparison": n, **{k: v for k, v in r.summary().items()},
                     "Can I trust it?": trust.assess(r, "peaks", cd).label} for n, r in store.items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    other = [a for a in ws.chrom if a != ws.assay]
    if other or ws.counts is not None:
        st.subheader("Other data in this project")
        if ws.counts is not None:
            st.markdown(f"- RNA-seq: {ws.counts.counts.shape[1]} samples, {len(ws.store('de'))} comparisons")
        for a, d in ws.chrom.items():
            if a != ws.assay:
                st.markdown(f"- {ws.dataset_label(a)}: {len(d.samples)} samples")


SC_NEXT = {
    "sc_import": "Open the .h5ad of your facility (or the example data)", "sc_umap": "Look at the UMAP",
    "sc_genes": "See where your gene is on", "sc_composition": "Compare how many cells of each type there are",
    "sc_de": "Test which genes change in each cell type", "sc_scores": "Look at the cell cycle and at gene scores",
    "sc_results": "Read the main findings",
}


def sc_overview(ws: Workspace) -> None:
    from labseq import scui as SU
    from labseq.modules.sc_import import show_checks

    sd = SU.data(ws)
    st.title("Single-cell overview")
    st.caption(f":material/new_releases: {SU.NEW}")
    todo = [k for k, v in ui.workflow_done(ws).items() if not v and k in ui.PAGES]
    if todo:
        c = st.columns([4, 1])
        c[0].info(f"**Next step:** {SC_NEXT[todo[0]]}.", icon=":material/assistant_navigation:")
        c[1].page_link(ui.PAGES[todo[0]], label="Go", icon=":material/arrow_forward:")
    if sd is None:
        autosave.start_panel(ws)
        st.write("Start from the processed .h5ad of your facility: see its UMAPs and genes, check that a knocked-out gene is lost, compare cell "
                 "type shares, genes, cell cycle and gene scores between WT and KO on replicates, and export figures.")
        return
    from labseq.analysis.singlecell import check_design

    c = st.columns(5)
    c[0].metric("Cells", f"{sd.n_cells:,}")
    c[1].metric("Cell types", len(sd.levels("celltype")))
    c[2].metric("Replicates", len(sd.samples) or "unknown")
    c[3].metric("Raw counts", "yes" if sd.counts_key else "no")
    c[4].metric("Figures in report", len(ws.report))
    st.caption(f"Data: {sd.source}")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Can the conditions be compared?")
        show_checks(check_design(sd), link=True)
    with right:
        st.subheader("Samples")
        if sd.samples.empty:
            st.caption("The file does not say which cells come from which animal.")
        else:
            st.dataframe(sd.samples.rename(columns={"group": "condition"}), width="stretch")
    rows = [{"Test": n, "Cell types tested": len(r.results), "Up": r.summary()["up"], "Down": r.summary()["down"]} for n, r in SU.store(ws, "scde").items()]
    if rows:
        st.subheader(f"Genes, {SU.versus(sd)}")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


ASSAY_INTRO = {
    "rna": "Bulk RNA-seq: QC, DESeq2 / limma, GO and GSEA, co-expression modules, genome browser",
    "chip": "ChIP-seq: peaks, differential binding, annotation, profiles, motifs, genome browser",
    "cutrun": "CUT&RUN / CUT&Tag: the same peak pages, tuned for low-background data",
    "atac": "ATAC-seq: open chromatin, TSS enrichment, differential accessibility, TF footprints by motif",
    "meth": "DNA methylation (EM-seq, E5hmC-seq, WGBS): QC, DMRs, 5mC + 5hmC, UMR/LMR/PMD, clock, locus view",
    "scrna": "scRNA-seq (under Single cell): your processed .h5ad: UMAPs, genes, cell type shares, WT vs KO per cell type, cell cycle, scores",
}
SHARED_INTRO = ("Transposable elements (RepeatMasker families, TE expression, peaks and methylation over TEs) and "
                "Integrate (RNA + chromatin + methylation) are in the sidebar of every bulk assay.")


def assays_intro() -> None:
    """Every assay of the app, with what it does (switch with the tabs at the top)."""
    from labseq.core.chromatin import ASSAY_SHORT
    from labseq.core.registry import ALL_ASSAYS

    st.markdown("**What you can analyse** (pick the assay in the tabs at the top):")
    st.markdown("\n".join(f"- **{ASSAY_SHORT[a]}**: {ASSAY_INTRO[a].split(': ', 1)[1]}" for a in ALL_ASSAYS))
    st.caption(SHARED_INTRO + " scATAC-seq and multiome are planned.")


class Overview(Module):
    def render(self, ws: Workspace) -> None:
        if ws.assay == "meth":
            from labseq.modules import meth_import

            meth_import.overview(ws)
            return
        if ws.assay == "scrna":
            sc_overview(ws)
            return
        if ws.assay != "rna":
            chrom_overview(ws)
            return
        st.title(ws.project_name if ws.counts is not None else "Welcome to IBlabSeq")
        done = ui.workflow_done(ws)
        todo = [k for k, v in done.items() if not v]
        if todo:
            text, page = NEXT[todo[0]]
            c = st.columns([4, 1])
            c[0].info(f"**Next step:** {text}.", icon=":material/assistant_navigation:")
            if page in ui.PAGES:
                c[1].page_link(ui.PAGES[page], label="Go", icon=":material/arrow_forward:")
        if ws.counts is None:
            autosave.start_panel(ws)
            st.write("Analyse bulk RNA-seq: quality control, differential expression, enrichment, co-expression "
                     "modules and publication figures. Start by importing your counts (or try the example data), "
                     "or open a saved project from **Project** in the sidebar.")
            assays_intro()
            return
        n = ws.counts.counts.shape[1]
        ex = len(ws.excluded)
        de = ws.store("de")
        c = st.columns(5)
        c[0].metric("Samples", n - ex, help=f"{ex} excluded" if ex else None)
        c[1].metric("Genes", f"{ws.counts.counts.shape[0]:,}")
        c[2].metric("Comparisons", len(de))
        c[3].metric("Enrichment results", len(ws.store("ora")) + len(ws.store("gsea")))
        c[4].metric("Figures in report", len(ws.report))
        st.caption(f"Data: {ws.counts.source}")

        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Samples")
            samples = ws.active_samples()
            facs = ws.factor_columns()
            if facs:
                for f in facs[:3]:
                    vc = samples[f].astype(str).value_counts()
                    st.markdown(f"**{f}**: " + ", ".join(f"{k} ({v})" for k, v in vc.items()))
            with st.expander("Sample sheet"):
                st.dataframe(samples, width="stretch")
        with right:
            st.subheader("Comparisons")
            if not de:
                st.caption("No comparison yet.")
            else:
                rows = []
                for name, r in de.items():
                    s = r.summary()
                    rows.append({"Comparison": name, "Engine": getattr(r.settings, "engine", ""),
                                 "Tested": s["tested"], "Up": s["up"], "Down": s["down"],
                                 "Can I trust it?": trust.assess(r).label})
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                    "Up": st.column_config.NumberColumn(help="padj and fold change past the cut-offs, higher in "
                                                             "the target group"),
                    "Down": st.column_config.NumberColumn(help="Lower in the target group")})
                if "rnaseq_de" in ui.PAGES:
                    st.page_link(ui.PAGES["rnaseq_de"], label="Open differential expression",
                                 icon=":material/compare_arrows:")

        other = []
        for kind, label in (("ora", "GO & pathway enrichment"), ("gsea", "GSEA"), ("activity", "TF / pathway "
                            "activity"), ("scores", "Gene-set scores"), ("modules", "Co-expression modules"),
                            ("genelists", "Gene lists")):
            items = ws.store(kind)
            if items:
                other.append(f"**{label}** ({len(items)}): " + ", ".join(list(items)[-4:]))
        if other:
            st.subheader("Other results")
            for o in other:
                st.markdown(o)
        if ws.report:
            st.subheader("Recent figures")
            recent = list(ws.report.items())[-6:][::-1]
            cols = st.columns(3)
            for i, (_k, item) in enumerate(recent):
                with cols[i % 3].container(border=True):
                    st.markdown(f"**{item.title}**")
                    st.caption(item.section)
            if "figure_studio" in ui.PAGES:
                st.page_link(ui.PAGES["figure_studio"], label="Open the Figure studio", icon=":material/palette:")
        if ws.log:
            with st.expander("What happened so far"):
                st.markdown("\n".join(f"- {x}" for x in ws.log[-20:]))


MODULE = Overview(
    id="overview",
    name="Overview",
    category="Home",
    description="Project dashboard: samples, comparisons and their gene counts, results and recent figures.",
    icon=":material/dashboard:",
    order=0,
)
