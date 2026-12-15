"""RNA + chromatin: link differential peaks to differentially expressed genes (quadrant plot, shared genes)."""

from __future__ import annotations

import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import ui
from labseq.analysis import great as GR
from labseq.core.chromatin import ASSAY_SHORT
from labseq.core.registry import ALL_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "RNA + chromatin"


def available(ws: Workspace) -> bool:
    """Shown in the navigation once RNA-seq comparisons and a chromatin comparison both exist."""
    return bool(ws.store("de")) and any(ws.results.get(f"cde@{a}") for a in ws.chrom)


class ChromRNA(Module):
    def render(self, ws: Workspace) -> None:
        st.title("RNA + chromatin")
        rna = ws.store("de")
        chrom_opts = {f"{ASSAY_SHORT[a]}: {n}": (a, r) for a in ws.chrom for n, r in
                      ws.results.get(f"cde@{a}", {}).items()}
        if not rna or not chrom_opts:
            st.info("This page links chromatin changes to expression changes. It needs a differential expression "
                    "comparison (RNA-seq) and a differential peak comparison (ChIP-seq, CUT&RUN or ATAC-seq).",
                    icon=":material/info:")
            return
        k = "chrom_rna"
        with st.container(border=True):
            c = st.columns(2)
            rn = c[0].selectbox("RNA-seq comparison", list(rna), key=f"{k}_rna")
            cn = c[1].selectbox("Chromatin comparison", list(chrom_opts), key=f"{k}_chrom")
            st.caption("Match samples: pick comparisons that ask the same question (e.g. KO vs WT in both). Genes "
                       "are matched by symbol.")
            c = st.columns(3)
            dist = c[0].number_input("Peaks within (kb) of the TSS", 1, 500, 50, 5, key=f"{k}_dist",
                                     help="Each peak is linked to its nearest gene's TSS.")
            how = c[1].selectbox("Per gene, use", ["strongest", "closest", "mean"], key=f"{k}_how",
                                 format_func={"strongest": "the peak with the largest change",
                                              "closest": "the peak closest to the TSS",
                                              "mean": "the mean of its peaks"}.get)
            lfc_c = c[2].number_input("|log2FC| for chromatin", 0.0, 10.0, 0.5, 0.25, key=f"{k}_lfc")
        assay, cres = chrom_opts[cn]
        cd = ws.chrom.get(assay)
        res_rna = rna[rn]
        if cd is None or cd.consensus is None or "nearest_gene" not in cd.consensus.columns:
            st.info("The chromatin peaks are not annotated with genes yet: add a GTF on the Import page of that "
                    "assay.", icon=":material/info:")
            return
        genes = GR.link_peaks(cres.table, cd.consensus, int(dist) * 1000, how)
        m = GR.integrate(res_rna.table, genes, res_rna.settings.alpha, res_rna.settings.lfc_threshold, float(lfc_c))
        if m.empty:
            st.info("No genes in common. Do the RNA-seq table and the GTF use the same gene names (and species)?",
                    icon=":material/info:")
            return
        from labseq.analysis.compare import fc_correlation

        r_all, r_sig = fc_correlation(m)
        c = st.columns(4)
        c[0].metric("Genes in both", f"{len(m):,}")
        c[1].metric("Changed in both", f"{(m['category'] == 'Both').sum():,}")
        c[2].metric("Correlation (all)", f"{r_all:.2f}")
        c[3].metric("Correlation (changed)", f"{r_sig:.2f}" if r_sig == r_sig else "n/a")
        names = ["Quadrant plot", "Genes changed in both", "Table"]
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        with tabs["Quadrant plot"], ui.guarded("Quadrant plot"):
            n_lab = st.number_input("Label genes", 0, 100, 12, key=f"{k}_nlab")
            short_r, short_c = res_rna.name, cres.label
            ui.figure(ws, f"{k}_quad", CP.quadrant_scatter(m, short_r, short_c, int(n_lab)),
                      lambda: CP.s_quadrant_scatter(m, short_r, short_c, int(n_lab)), section=SECTION,
                      title="RNA vs chromatin", caption="Each dot is a gene: its expression change (x) and the change "
                                                        "of its linked peak (y). Numbers count genes changed in both.")
        with tabs["Genes changed in both"], ui.guarded("Genes changed in both"):
            for q in ("RNA up, chromatin up", "RNA down, chromatin down", "RNA up, chromatin down",
                      "RNA down, chromatin up"):
                sub = m[m["quadrant"] == q]
                with st.container(border=True):
                    c = st.columns([3, 1])
                    c[0].markdown(f"**{q}**: {len(sub):,} genes")
                    if len(sub):
                        c[0].caption(", ".join(sub.sort_values("lfc_a", key=abs, ascending=False)["gene_name"]
                                               .astype(str).head(40)))
                        if c[1].button("Save gene list", key=f"{k}_save_{ui.slug(q)}", icon=":material/playlist_add:",
                                       width="stretch"):
                            from labseq.analysis.genelists import GeneList

                            nm = f"{q} ({res_rna.name} / {cres.label})"
                            ws.store("genelists")[nm] = GeneList(nm, list(sub.index), "RNA + chromatin")
                            st.toast("Saved to Gene lists: test it for GO on the GO & pathway page.",
                                     icon=":material/bookmark_added:")
        with tabs["Table"], ui.guarded("Table"):
            cols = ["gene_name", "lfc_a", "padj_a", "lfc_b", "padj_b", "n_peaks", "peak", "category", "quadrant"]
            t = m[[c_ for c_ in cols if c_ in m.columns]].rename(columns={
                "lfc_a": "RNA log2FC", "padj_a": "RNA padj", "lfc_b": "chromatin log2FC", "padj_b": "chromatin padj"})
            picked = ui.gene_table(t, f"{k}_tbl", title=f"{len(t):,} genes", download_name="RNA and chromatin",
                                   show_label="Open the linked peak of the genes I click")
            if picked and cd is not None:
                peaks = [str(m.loc[g, "peak"]).split(",")[0] for g in picked if g in m.index]
                if ws.assay == assay:
                    CU.browser_buttons(cd, peaks, f"{k}_gb")
                else:
                    st.caption(f"Switch the assay to {ASSAY_SHORT[assay]} to open these peaks in the genome browser.")


MODULE = ChromRNA(
    id="chrom_rna",
    name="RNA + chromatin",
    category="Integration",
    description="Link differential peaks to differentially expressed genes: quadrant plot and shared gene lists.",
    icon=":material/merge_type:",
    order=90,
    assays=ALL_ASSAYS,
)
