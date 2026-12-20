"""Genome browser for RNA-seq: coverage per sample and per group, splice junctions per group, reads (BAM) and a
sashimi plot, from an nf-core/rnaseq results folder or single files. Genes picked on the volcano plot or in a
results table open here."""

from __future__ import annotations

import streamlit as st

from labseq import ui
from labseq.core import rnatracks as RT
from labseq.core.workspace import Workspace
from labseq.modules.chrom_browser import ChromBrowser


def open_gene(gene: str) -> None:
    """Open the RNA-seq genome browser at a gene."""
    st.session_state["gb_goto"] = str(gene)
    st.session_state["gb_goto_label"] = str(gene)
    if "rna_browser" in ui.PAGES:
        ui.open_page("rna_browser")
    else:  # on a ChIP / ATAC page: switch the assay first, then open the page
        st.session_state["_assay"] = "rna"
        st.session_state["_open_page"] = "rna_browser"
        st.rerun()


def gene_buttons(ws: Workspace, genes: list[str], key: str) -> None:
    """'Show in the genome browser' for genes picked on a plot or in a table."""
    genes = [str(g) for g in genes if str(g) and str(g) != "nan"][:6]
    if not genes:
        return
    cd = RT.get(ws)
    if cd is None or not (cd.bigwigs or cd.extra_tracks):
        st.caption(":material/genetics: To see the reads of these genes, add the RNA-seq bigWigs / BAMs on "
                   "**Genome browser** (RNA-seq).")
        return
    cols = st.columns(min(len(genes), 6))
    for c, g in zip(cols, genes, strict=False):
        if c.button(f"{g} in the browser", key=f"{key}_gb_{ui.slug(g)}", icon=":material/genetics:",
                    width="stretch"):
            open_gene(g)


class RNABrowser(ChromBrowser):
    rna = True

    def render(self, ws: Workspace) -> None:
        st.title("Genome browser: RNA-seq")
        cd = RT.get(ws)
        empty = cd is None or not (cd.bigwigs or cd.extra_tracks)
        with st.expander("RNA-seq tracks: coverage, reads, splice junctions", expanded=empty,
                         icon=":material/folder_open:"):
            self._import(ws)
        cd = RT.get(ws)
        if cd is None or not (cd.bigwigs or cd.extra_tracks):
            st.info("Pick your nf-core/rnaseq results folder above (or single bigWig / BAM / SJ.out.tab files). "
                    "Coverage is shown per sample and per group, splice junctions per group.",
                    icon=":material/info:")
            return
        if ws.samples is not None and len(ws.factor_columns()) > 1:
            col = st.selectbox("Group the tracks by", ws.factor_columns(), key="rgb_groupby")
            if ws.ui.get("rgb_groupby_last") != col:
                RT.set_groups(cd, ws, col)
                RT.group_junctions(cd)
                ws.ui["rgb_groupby_last"] = col
        self._show(ws, cd)

    def _import(self, ws: Workspace) -> None:
        if ws.samples is None or not len(ws.samples):
            st.info("Load the RNA-seq counts and sample sheet first (Import data): the files are matched to your "
                    "samples by name.", icon=":material/info:")
            if "import" in ui.PAGES:
                st.page_link(ui.PAGES["import"], label="Import data", icon=":material/upload_file:")
            return
        cd = RT.ensure(ws)
        st.caption("The nf-core/rnaseq results folder (or any folder): bigWigs (forward + reverse strands are added "
                   "up), BAM files with their .bai index and STAR `SJ.out.tab` splice junctions are found and "
                   "matched to your samples by name.")
        folder = ui.path_input("Results folder", "rgb_folder", kind="folder", drop=False,
                               placeholder="/data/rnaseq/results/star_salmon", prompt="nf-core/rnaseq results folder")
        c = st.columns(3)
        use_bams = c[0].toggle("Reads (BAM) tracks", True, key="rgb_bams",
                               help="Added hidden; switch them on in the track list (they are heavy).")
        junc = c[1].toggle("Splice junctions", True, key="rgb_junc")
        if c[2].button("Find and add", key="rgb_scan", type="primary", icon=":material/search:", disabled=not folder,
                       width="stretch"):
            found = RT.scan(folder, list(cd.samples.index))
            n = len(found["bigwig"]) + len(found["bam"]) + len(found["junctions"])
            if not n:
                st.warning(f"No bigWig, BAM or SJ.out.tab file in {folder} matches a sample name "
                           f"({', '.join(list(cd.samples.index)[:4])}…).", icon=":material/info:")
            else:
                try:
                    notes = ui.long_task("Adding the RNA-seq tracks", RT.add, cd, found, use_bams=use_bams,
                                         junctions=junc, estimate=10 + 25 * sum(len(v) > 1 for v in
                                                                                found["bigwig"].values()))
                except Exception as e:  # noqa: BLE001
                    ui.problem(e, what="The RNA-seq tracks could not be added")
                    return
                ws.ui["rgb_notes"] = [f"Found {len(found['bigwig'])} coverage, {len(found['bam'])} BAM and "
                                      f"{len(found['junctions'])} junction files."] + notes
                ws.cache.pop(f"chrom_{ws.dataset_id()}_combined", None)
                st.rerun()
        for n in ws.ui.get("rgb_notes", []):
            st.caption(f":material/info: {n}")
        if cd.bigwigs or cd.extra_tracks:
            have = [s for s in cd.samples.index if s in cd.bigwigs]
            miss = [s for s in cd.samples.index if s not in cd.bigwigs]
            st.caption(f"Coverage for {len(have)} of {len(cd.samples)} samples"
                       + (f"; none for {', '.join(miss[:6])}" if miss else "") + ".")
            if st.button("Remove all RNA-seq tracks", key="rgb_clear", icon=":material/delete:"):
                ws.rna_tracks = None
                ws.ui.pop("rgb_notes", None)
                st.rerun()


MODULE = RNABrowser(
    id="rna_browser",
    name="Genome browser",
    category="Bulk RNA-seq",
    description="RNA-seq reads in igv.js: coverage per sample and per group, splice junctions, reads (BAM), "
                "sashimi plots; open any gene from the volcano plot or a results table.",
    icon=":material/genetics:",
    requires=("counts",),
    order=45,
    assays=("rna",),
)
