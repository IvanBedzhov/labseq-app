"""The main findings of a single-cell dataset on one page, each marked strong or weak with the reason."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import scui as SU
from labseq import ui
from labseq.analysis import singlecell as A
from labseq.core.registry import Module
from labseq.core.workspace import ReportItem, Workspace
from labseq.modules import sc_composition, sc_import, sc_scores

TOPICS = {"KO check": "Is the gene lost?", "Genes": "Genes", "Cell types": "Cell type shares", "Cell cycle": "Cell cycle", "Score": "Scores"}


def collect(ws: Workspace, sd) -> list[A.Finding]:
    """Everything that is quick to work out, plus the results that were run."""
    if not (SU.has_samples(sd) and sd.reference and sd.target):
        return []
    n = sd.groups().value_counts()
    enough = min(n.get(sd.reference, 0), n.get(sd.target, 0)) >= 2
    cells, _, share = sc_composition.run(ws, sd)
    share = share if enough and len(sd.levels("celltype")) > 1 else None
    try:
        cc, own = sc_scores.cycle(ws, sd)
        phase = sd.column(own).str.replace("/", "").to_numpy() if own else cc["phase"].to_numpy()
        cyc = sc_scores.shares(ws, sd, phase)[1] if enough else None
    except ValueError:
        cyc = None
    de = ws.results.get(ws.chrom_kind("scde", SU.dsid(ws)), {})
    scores = {k: v for k, v in sc_scores.every_score(ws, sd).items() if k != A.CONTROL} if enough else {}
    scores |= ws.results.get(ws.chrom_kind("scscore", SU.dsid(ws)), {})
    ko = None
    if sd.ko_gene:
        ids, _ = A.find_genes(sd.gene_names, [sd.ko_gene])
        if ids:
            ko = (sd.ko_gene, A.ko_check(sd, SU.pseudobulk(ws, sd), SU.means(ws, sd), ids[0])[1])
    return A.findings(sd, cells, share, cyc, list(de.values())[-1] if de else None, scores, ko)


def table(f: list[A.Finding]) -> pd.DataFrame:
    return pd.DataFrame([{"Finding": x.text, "About": TOPICS[x.topic], "Cell type": x.celltype, "Strength": x.strength, "Why": x.why} for x in f])


class ScResults(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Main findings")
        sd = SU.needs(ws)
        if sd is None:
            return
        checks = [c for c in A.check_design(sd) if c.level != "good"]
        if checks:
            sc_import.show_checks(checks)
        if not SU.can_compare(sd, "This page"):
            return
        f = collect(ws, sd)
        de = ws.results.get(ws.chrom_kind("scde", SU.dsid(ws)), {})
        if not de and sd.counts_key:
            c = st.columns([4, 1])
            c[0].info("The test of all genes has not been run yet, so its findings are missing here.", icon=":material/info:")
            if "sc_de" in ui.PAGES:
                c[1].page_link(ui.PAGES["sc_de"], label="Run it", icon=":material/arrow_forward:")
        strong, weak = ([x for x in f if x.strength == s] for s in ("strong", "weak"))
        c = st.columns(3)
        c[0].metric("Strong", len(strong), help="At least 3 replicates per condition, every replicate of one condition above every one of the other (for "
                    "genes: in at least half of them), at least 50 cells in each replicate, adjusted p below 0.05.")
        c[1].metric("Weak", len(weak), help="Something is missing; the reason is written next to it. Treat as a hint.")
        c[2].metric("Compared", f"{sd.target} / {sd.reference}")
        if not f:
            st.info("Nothing stands out between the conditions with these data. That is a result too, but with few replicates only strong effects can be "
                    "found.", icon=":material/info:")
            return
        for title, items, icon in (("Strong", strong, ":green-badge[strong]"), ("Weak: treat as a hint", weak, ":orange-badge[weak]")):
            if not items:
                continue
            st.subheader(title)
            for i, x in enumerate(items[:40]):
                with st.container(border=True):
                    c = st.columns([6, 1.3], vertical_alignment="center")
                    head = f"**{x.celltype}.** " if x.topic in ("Genes", "Score") else ""
                    c[0].markdown(f"{icon} :gray-badge[{TOPICS[x.topic]}] {head}{x.text}  \n:small[{x.why[:1].upper() + x.why[1:]}.]")
                    if x.page in ui.PAGES:
                        c[1].page_link(ui.PAGES[x.page], label="Look", icon=":material/arrow_forward:", help=f"Finding {i + 1}")
            if len(items) > 40:
                st.caption(f"{len(items) - 40} more are in the table.")
        t = table(f)
        with st.expander("As a table", icon=":material/table_rows:"):
            st.dataframe(t, hide_index=True, width="stretch")
        c = st.columns([1, 1, 3])
        with c[0]:
            ui.table_download(t, "main findings", "scr_dl", index=False)
        k = SU.key(ws, "findings")
        if c[1].button("Update in report" if k in ws.report else "Add to report", key="scr_rep", icon=":material/add:"):
            ws.add_to_report(k, ReportItem("Single cell", f"Main findings, {sd.target} against {sd.reference}", table=t, text="Each finding is marked strong "
                                           "or weak: number of replicates, whether they agree, number of cells, adjusted p-value."))
            st.rerun()
        st.caption("Findings that depend on each other are not independent evidence: a type with fewer cycling cells also changes hundreds of cell-cycle "
                   "genes and several scores. Shares are relative: when one type becomes rarer, others grow in percent without having more cells.")


MODULE = ScResults(id="sc_results", name="Main findings", category="Compare conditions", description="All main findings on one page, each marked strong or "
                   "weak.", icon=":material/summarize:", requires=("sc",), order=80, assays=("scrna",))
