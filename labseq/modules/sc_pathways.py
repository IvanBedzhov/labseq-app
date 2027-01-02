"""GO, pathways and GSEA for a saved comparison of single cells: the pages of bulk RNA-seq, fed with one cell type's result."""

from __future__ import annotations

import dataclasses

import streamlit as st

from labseq import scui as SU
from labseq import ui
from labseq.analysis import singlecell as A
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

VIEWS = ["GO & pathways", "GSEA"]


def open_for(name: str, celltype: str, view: str) -> None:
    """Open the page on one result (buttons of the Compare groups page)."""
    ui.open_page("sc_pathways", scp_cmp=name, scp_type=celltype, scp_view=view)


class ScPathways(Module):
    def render(self, ws: Workspace) -> None:
        from labseq.modules import enrich_gsea, enrich_ora

        st.title("Pathways")
        sd = SU.needs(ws)
        if sd is None:
            return
        st.write("What do the changed genes have in common? GO terms, pathways or your own gene lists, for one saved comparison. The background is "
                 "every gene tested in that comparison and cell type.")
        store = {n: r for n, r in SU.store(ws, "scde").items() if r.results}
        if not store:
            ui.note("Run a comparison first, on the Compare groups page.")
            if "sc_de" in ui.PAGES:
                st.page_link(ui.PAGES["sc_de"], label="Compare groups", icon=":material/compare_arrows:")
            return
        c = st.columns(2)
        ss = st.session_state
        if ss.get("scp_cmp") not in store:
            ss["scp_cmp"] = list(store)[-1]
        name = c[0].selectbox("Comparison", list(store), key="scp_cmp")
        r = store[name]
        types = list(r.results)
        if ss.get("scp_type") not in types:
            ss["scp_type"] = max(types, key=lambda t: len(r.results[t].significant()))
        t = c[1].selectbox("Cell type", types, key="scp_type", format_func=lambda x: f"{x} (not tested)" if r.untested else f"{x} ({len(r.results[x].significant()):,} changed genes)")
        if r.skipped:
            st.caption("Not tested: " + ", ".join(r.skipped) + ".")
        if r.untested:
            st.warning("This comparison has one sample in a group, so its genes were not tested. GSEA ranks all genes by fold change; its p-values say that the genes of a set move "
                       "together in these samples, not that other animals would show the same. For GO & pathways, save the genes you want as a list on the Compare "
                       "groups page (filters under the table) and choose 'Saved gene lists' here.", icon=":material/looks_one:")
        ss.setdefault("scp_view", VIEWS[1] if r.untested else VIEWS[0])
        view = st.segmented_control("Method", VIEWS, key="scp_view", help="GO & pathways: are the significant genes crowded in a term? Needs enough "
                                    "significant genes. GSEA: does a whole set shift up or down? Uses all tested genes and needs no cut-off.") or VIEWS[0]
        res = r.results[t]
        label = (name if t == A.ALL else f"{name}, {t}").replace(" · ", ", ")
        res = dataclasses.replace(res, label=label)
        n = len(res.significant())
        if view == VIEWS[0] and n < 10 and not r.untested:
            ui.note(f"Only {n} gene{'s' * (n != 1)} changed in this comparison, too few for most terms. GSEA uses all tested genes and fits better here.")
        col = "pvalue" if view == "GSEA" else "padj"  # GSEA also ranks the genes too weak for a multiple-testing correction
        st.caption(f"{len(res.table) if r.untested else int(res.table[col].notna().sum()):,} {'ranked' if view == 'GSEA' else 'tested'} genes. Positive means higher in {r.settings.target} than in {r.settings.reference}.")
        d = SU.dsid(ws)
        organism = str(sd.organism or "").capitalize()
        one, key = (enrich_ora.MODULE, "ora") if view == VIEWS[0] else (enrich_gsea.MODULE, "gsea")
        one.body(ws, res, p=f"chrom_{d}_{key}", kind=ws.chrom_kind(key, d), names=sd.gene_names, organism=organism)


MODULE = ScPathways(id="sc_pathways", name="Pathways", category="Compare", description="GO terms, pathways and GSEA for a saved comparison of single cells, with "
                    "the genes tested there as background.", icon=":material/hub:", requires=("sc",), provides=(), order=65, assays=("scrna",))
