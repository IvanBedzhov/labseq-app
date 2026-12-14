"""GSEA prerank on a full DE ranking."""

from __future__ import annotations

import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis.enrichment import gsea_prerank
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.enrich_ora import gene_key

SECTION = "Gene sets & pathways"


class EnrichGSEA(Module):
    def render(self, ws: Workspace) -> None:
        st.title("GSEA")
        st.write("Gene set enrichment on all tested genes, ranked by sign(log2FC) × −log10(p). "
                 "No cut-off needed: it finds pathways that shift up or down as a whole.")
        if not ui.needs(ws, self):
            return
        res = ui.pick_result(ws, "de", "Comparison", "gsea_de")
        picked = ui.gene_set_picker("gsea")
        if picked is None:
            return
        lib, sets = picked
        c = st.columns(4)
        perms = c[0].select_slider("Permutations", [100, 250, 500, 1000, 2000], 1000, key="gsea_perm")
        min_size = c[1].number_input("Smallest set", 5, 500, 15, key="gsea_min")
        max_size = c[2].number_input("Largest set", 50, 5000, 500, key="gsea_max")
        top = c[3].number_input("Terms per direction", 3, 30, 10, key="gsea_top")
        name = f"{res.name} · {lib}"
        if st.button("Run GSEA", type="primary", icon=":material/play_arrow:", key="gsea_run"):
            with st.spinner("Running GSEA (about a minute for large libraries)…"):
                ranking = res.ranking(by=gene_key(res, sets))
                ws.put("gsea", name, gsea_prerank(ranking, sets, lib, name, int(perms), int(min_size), int(max_size)))
            st.rerun()

        r = ws.store("gsea").get(name)
        if r is None:
            return
        for line in r.log:
            st.caption(line)
        if r.table.empty:
            return
        t = r.table
        st.write(f"**{int((t['fdr'] < 0.25).sum())}** gene sets with FDR < 0.25 "
                 f"({int(((t['fdr'] < 0.25) & (t['NES'] > 0)).sum())} up, "
                 f"{int(((t['fdr'] < 0.25) & (t['NES'] < 0)).sum())} down in {res.settings.target}).")
        k = ui.slug(name)
        ui.figure(ws, f"gsea_{k}", P.gsea_bar(t, int(top), name), lambda: S.gsea_bar(t, int(top), name),
                  section=SECTION, title=f"GSEA: {name}")
        term = st.selectbox("Enrichment plot for", list(t["term"]), key=f"gsea_term_{k}")
        if term and term in r.curves:
            row = t[t["term"] == term].iloc[0]
            cv = r.curves[term]
            ui.figure(ws, f"gsea_curve_{k}_{ui.slug(term)[:40]}",
                      P.gsea_curve(cv["res"], cv["hits"], len(r.ranking), term, row["NES"], row["fdr"]),
                      lambda: S.gsea_curve(cv["res"], cv["hits"], len(r.ranking), term, row["NES"], row["fdr"]),
                      section=SECTION, title=f"GSEA: {term}")
        with st.expander("Table"):
            st.dataframe(t, width="stretch", height=360)
            ui.table_download(t, f"GSEA {name}", f"gsea_tbl_{k}", index=False)


MODULE = EnrichGSEA(
    id="enrich_gsea",
    name="GSEA",
    category="Gene sets & pathways",
    description="Preranked GSEA on a DE result with Enrichr libraries (GO, Hallmark, KEGG…) or your own GMT.",
    icon=":material/stacked_line_chart:",
    requires=("de",),
    provides=("gsea",),
    order=20,
)
