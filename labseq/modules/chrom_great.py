"""GREAT-style GO / pathway enrichment for peak sets (regions linked to nearby genes)."""

from __future__ import annotations

import streamlit as st

from labseq import chromui as CU
from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import great as GR
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace
from labseq.modules.chrom_browser import chrom_sizes

SECTION = "Region GO (GREAT)"
RULES = {"basal_plus_ext": "Basal plus extension (GREAT default)", "two_nearest": "Two nearest genes",
         "one_nearest": "Basal domain only (promoter-proximal)"}


class ChromGreat(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"GO for peaks (GREAT): {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        if cd.genes is None:
            ui.note("Region GO links peaks to genes, so it needs gene models (GTF) from the Import page.")
            return
        st.caption(CU.HELP["great"])
        k = CU.key(ws, "gr")
        saved = list(CU.store(ws, "peaksets"))
        with st.container(border=True):
            c = st.columns([3, 2])
            name, regions = CU.peak_set_picker(ws, f"{k}_set", "Peaks to test", default=saved[0] if saved else None,
                                               target=c[0])
            bgmode = c[1].selectbox("Compared with", ["The whole genome (GREAT)", "All consensus peaks"],
                                    format_func={"The whole genome (GREAT)": "The genome, chromosomes with data (GREAT)",
                                                 "All consensus peaks": "All consensus peaks"}.get,
                                    key=f"{k}_bg", help="All consensus peaks: which terms are special to this "
                                                        "subset of peaks (e.g. gained peaks).")
            c = st.columns(2)
            rule = c[0].selectbox("Link peaks to genes", list(RULES), format_func=RULES.get, key=f"{k}_rule")
            ext = c[1].number_input("Extend up to (kb)", 10, 2000, 1000, 50, key=f"{k}_ext",
                                    disabled=rule == "one_nearest")
            from labseq.modules.chrom_motifs import default_tax

            if f"{k}_gs_org" not in st.session_state:
                st.session_state[f"{k}_gs_org"] = "Yeast" if default_tax(cd) == "fungi" else (
                    "Mouse" if (cd.genome_name or "").lower().startswith("mouse") else "Human")
            picked = ui.gene_set_picker(f"{k}_gs", ws)
            go = st.button("Run", type="primary", key=f"{k}_go", icon=":material/play_arrow:",
                           disabled=picked is None or regions is None)
        if go and picked is not None:
            lib, sets = picked
            if len(regions) < 10:
                st.info(f"'{name}' has only {len(regions)} regions: too few for a region-based test.",
                        icon=":material/info:")
            else:
                covered = set(cd.consensus["chrom"].astype(str)) if cd.consensus is not None else None
                bg = cd.consensus if bgmode.startswith("All") and name != CU.ALL_PEAKS else None
                try:
                    res = ui.long_task("GREAT", GR.great, regions, cd.genes.genes, sets, chrom_sizes(cd), rule,
                                       int(ext) * 1000, 3, 2000, name, lib, bg, covered, estimate=15)
                except Exception as e:  # noqa: BLE001
                    st.info(f"The test could not be run: {e}", icon=":material/info:")
                    res = None
                if res is not None:
                    if res.table.empty:
                        st.info("No gene set had enough genes near these regions. If your genes are not human "
                                "symbols, pick the matching organism or a GMT with the same gene names as the GTF.",
                                icon=":material/info:")
                    else:
                        rn = f"{name}: {lib}"
                        ws.put(ws.chrom_kind("great"), rn, res, settings={
                            "regions": f"{name} ({len(regions):,})", "compared with": bgmode,
                            "link peaks to genes": RULES.get(rule, rule),
                            "extend up to (kb)": None if rule == "one_nearest" else int(ext),
                            "gene set library": lib, "gene sets in library": len(sets),
                            "genome": cd.genome_build})
                        st.session_state[f"{k}_res"] = rn
        store = CU.store(ws, "great")
        if not store:
            return
        rn = st.selectbox("Result", list(store), index=len(store) - 1, key=f"{k}_res")
        res = store[rn]
        t = res.table
        ora = GR.as_ora_table(t)
        c = st.columns(3)
        c[0].metric("Regions", f"{res.n_regions:,}")
        c[1].metric("Linked to a gene", f"{res.links['region'].nunique():,}")
        c[2].metric("Terms with adjusted p < 0.05", int((t["binom_padj"] < 0.05).sum()))
        top = st.slider("Terms shown", 5, 40, 15, key=f"{k}_top")
        kind = st.radio("Plot", ["Dot plot", "Bar plot"], horizontal=True, key=f"{k}_kind")
        title = f"GREAT: {res.name}"
        if kind == "Dot plot":
            ds = st.slider("Dot size", 0.3, 2.0, 1.0, 0.1, key=f"{k}_dotsize",
                           help="Dot area follows the number of regions in the term, relative to the largest.")
            ui.figure(ws, f"{k}_dot", P.ora_dotplot(ora, top, title, x="odds_ratio", dot_scale=ds),
                      lambda: S.ora_dotplot(ora, top, title, x="odds_ratio", dot_scale=ds), section=SECTION,
                      title=title)
        else:
            ui.figure(ws, f"{k}_bar", P.ora_barplot(ora, top, title), lambda: S.ora_barplot(ora, top, title),
                      section=SECTION, title=title)
        st.caption("x of the dot plot: fold enrichment of regions over expectation. Binomial test over regions "
                   "(GREAT); the hypergeometric test over genes is in the table.")
        ui.table_download(t, f"GREAT {rn}", f"{k}_tbl")
        st.dataframe(t, height=320, width="stretch", column_config={
            c_: st.column_config.NumberColumn(format="%.2e") for c_ in ("binom_p", "binom_padj", "hyper_p",
                                                                        "hyper_padj")})
        with st.expander("Region → gene links", icon=":material/link:"):
            ui.table_download(res.links.drop(columns=["sym"], errors="ignore"), f"GREAT links {rn}", f"{k}_links",
                              index=False)


MODULE = ChromGreat(
    id="chrom_great",
    name="GO for peaks (GREAT)",
    category="Motifs & GO",
    description="GREAT-style GO / pathway enrichment of peak sets through their nearby genes.",
    icon=":material/category:",
    requires=("chrom", "chrom_genes"),
    order=80,
    assays=CHROM_ASSAYS,
)
