"""Peak annotation: nearest gene, promoter / intron / distal breakdown and distance to TSS for any peak sets."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import ui
from labseq.analysis import peaks as PK
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Peak annotation"


class ChromAnnot(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"Peak annotation: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        if cd.genes is None:
            st.info("Annotation needs gene models: add the GTF used by the pipeline on the Import page.",
                    icon=":material/info:")
            return
        sets = CU.peak_set_picker(ws, CU.key(ws, "ann_sets"), "Peak sets", multi=True,
                                  default=[CU.ALL_PEAKS, *list(CU.store(ws, "peaksets"))[:3]])
        if not sets:
            st.info("Pick at least one peak set.", icon=":material/info:")
            return
        c = st.columns(3)
        prom = c[0].number_input("Promoter: within this distance of a TSS (bp)", 100, 10000, 1000, 100,
                                 key=CU.key(ws, "ann_prom"))
        ck = (CU.key(ws, "ann"), int(prom))
        cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_ann", {})
        anns = {}
        for n, r in sets.items():
            kk = (n, len(r), int(prom))
            if kk not in cache:
                cache[kk] = PK.annotate(r, cd.genes, promoter=int(prom))
            anns[n] = cache[kk]
        del ck
        feat = pd.DataFrame({n: PK.feature_counts(a) for n, a in anns.items()}).T
        dist = pd.DataFrame({n: PK.distance_bins(a["distance_to_tss"]) for n, a in anns.items()}).T
        names = ["Genomic features", "Distance to TSS", "Annotated table"]
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        with tabs["Genomic features"], ui.guarded("Genomic features"):
            ui.figure(ws, CU.key(ws, "ann_feat"), CP.annotation_bars(feat), lambda: CP.s_annotation_bars(feat),
                      section=SECTION, title="Genomic features of peaks",
                      caption="Each peak is assigned by its centre, in this order: promoter, 5' UTR / first exon, "
                              "other exons, introns, downstream of a gene (≤ 3 kb), distal intergenic.")
            st.dataframe(feat, width="stretch")
        with tabs["Distance to TSS"], ui.guarded("Distance to TSS"):
            ui.figure(ws, CU.key(ws, "ann_dist"), CP.tss_distance_bars(dist), lambda: CP.s_tss_distance_bars(dist),
                      section=SECTION, title="Distance to the nearest TSS")
            st.caption("Promoter-bound factors and H3K4me3 sit at 0-1 kb; enhancers and many TF sites are 5-100 kb "
                       "away. Negative distances are upstream of the gene.")
        with tabs["Annotated table"], ui.guarded("Annotated table"):
            pick = st.selectbox("Peak set", list(anns), key=CU.key(ws, "ann_tbl_pick"))
            r = sets[pick]
            a = anns[pick]
            t = r[["chrom", "start", "end"]].join(a[["nearest_gene", "distance_to_tss", "feature"]])
            k = CU.key(ws, "ann_tbl")
            picked = ui.gene_table(t, k, title=f"{len(t):,} peaks", search_cols=("nearest_gene",), what="peaks",
                                   show_label="Pick peaks", download_name=f"annotated {pick}")
            CU.browser_buttons(cd, picked, k, regions=r)
            c = st.columns(2)
            only_prom = c[0].toggle("Only promoter peaks", False, key=CU.key(ws, "ann_prom_only"))
            sub = t[t["feature"].astype(str).str.startswith("Promoter")] if only_prom else t
            genes = sorted(set(sub["nearest_gene"].dropna().astype(str)) - {""})
            if c[1].button(f"Save {len(genes):,} nearest genes as a gene list", key=CU.key(ws, "ann_gl"),
                           icon=":material/playlist_add:"):
                from labseq.analysis.genelists import GeneList

                nm = f"Genes near {pick}" + (" (promoters)" if only_prom else "")
                ws.store("genelists")[nm] = GeneList(nm, genes, f"{CU.assay_name(ws)} annotation")
                st.toast("Saved to Gene lists.", icon=":material/bookmark_added:")


MODULE = ChromAnnot(
    id="chrom_annot",
    name="Peak annotation",
    category="Annotation & signal",
    description="Nearest gene, promoter / exon / intron / distal breakdown and distance to TSS of peak sets.",
    icon=":material/label:",
    requires=("chrom",),
    order=40,
    assays=CHROM_ASSAYS,
)
