"""Which cell types get more or fewer? Shares per replicate, tested on replicates."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import sc_plots as SP
from labseq import scui as SU
from labseq import ui
from labseq.analysis import singlecell as A
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


def run(ws: Workspace, sd) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cells per replicate and type, shares, and the test."""
    cells = A.cells_table(sd)
    share = A.composition(cells)
    return cells, share, A.share_test(share, sd.groups(), sd.reference, sd.target)


class ScComposition(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Cell type shares")
        sd = SU.needs(ws)
        if sd is None:
            return
        if len(sd.levels("celltype")) < 2:
            ui.note("The file has only one cell type (or no cell type column), so there are no shares to compare.")
            return
        if not SU.has_samples(sd):
            SU.can_compare(sd, "This page")
            return
        g = sd.groups()
        types, conds = sd.levels("celltype"), sd.levels("condition")
        cells, share, test = run(ws, sd) if sd.target else (A.cells_table(sd), A.composition(A.cells_table(sd)), None)
        rows = [s for c in (conds or [""]) for s in share.index if g.get(s, "") == c]
        col = SU.colors(ws, sd, "celltype")
        a = (share.loc[rows], col)
        kw = dict(groups=g if conds and not sd.own_groups else None, title="Cell types per replicate", legend="Cell type")
        SU.figure(ws, "stacked", SP.stacked(*a, **kw), lambda: SP.s_stacked(*a, **kw), lambda: a[0], title="Cell types per replicate",
                  how="One bar per replicate, all its cells = 100 %. The height of a colour is the share of that cell type. Shares always add up to 100 %: if one type grows, the others shrink even when their own number stays the same. How the tissue "
                          "was dissected and dissociated also changes shares.")
        if test is None or not SU.can_compare(sd, "The test"):
            return
        st.subheader(f"{sd.target} against {sd.reference}")
        d = (100 * share).stack().rename("value").rename_axis(["sample", "group"]).reset_index()
        d["condition"] = d["sample"].map(g)
        two = [sd.reference, sd.target]
        d = d[d["condition"].isin(two)]
        c = st.columns([3, 1])
        show = c[0].multiselect("Cell types", types, key="scc_types", placeholder="All") or types
        log = c[1].toggle("Log axis", False, key="scc_log", help="Shows rare and common types together.")
        if log and (d["value"] == 0).any():
            st.caption("Replicates without any cell of a type (0 %) cannot be drawn on a log axis.")
            d = d[d["value"] > 0]
        b = (d, show, two, SU.colors(ws, sd, "condition"))
        kw2 = dict(title="Share of each cell type", ylab="% of all cells", notes=SU.test_notes(test, show, "no test"), log=log)
        SU.figure(ws, "shares", SP.replicate_dots(*b, **kw2), lambda: SP.s_replicate_dots(*b, **kw2), lambda: d, marks="dot = one replicate, line = mean, q = adjusted p-value", title="Share of each cell type",
                  how="One dot per animal or embryo, line = mean. Small q: the share differs between the conditions. q: adjusted p-value of a moderated t-test on the shares of the replicates "
                          "(arcsine square root, as propeller). 'not tested': one sample in a group; a share can then differ only because of how that tissue was dissected.")
        t = test.copy()
        t.insert(0, "cells", cells.loc[[s for s in cells.index if g[s] in two]].sum())
        st.dataframe(t, width="stretch", column_config=SU.TYPE_COL | {
            sd.reference: st.column_config.NumberColumn(f"{sd.reference} %", format="%.2f"), sd.target: st.column_config.NumberColumn(f"{sd.target} %", format="%.2f"),
            "difference": st.column_config.NumberColumn("difference (points)", format="%.2f"), "ratio": st.column_config.NumberColumn(format="%.2f"),
            "pvalue": SU.p_col("p-value"), "padj": SU.p_col("q"),
            "agree": st.column_config.CheckboxColumn("replicates apart", help="Every replicate of one condition lies above every replicate of the other")})
        ui.table_download(t, "cell type shares", "scc_dl")
        rare = [x for x in types if cells.loc[[s for s in cells.index if g[s] in two], x].min() < 10]
        if rare:
            st.info(f"Fewer than 10 cells in a replicate: {', '.join(rare)}. Their shares jump by chance.", icon=":material/info:")


MODULE = ScComposition(id="sc_composition", name="Cell type shares", category="Compare", description="Share of every cell type per replicate, "
                       "compared between two conditions.", icon=":material/stacked_bar_chart:", requires=("sc",), order=50, assays=("scrna",))
