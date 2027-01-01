"""Pseudotime: cells ordered along a path of change from chosen start cells, genes along it, and groups compared on animals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import sc_plots as SP
from labseq import sc_prep_plots as PP
from labseq import scprep_ui as PU
from labseq import scui as SU
from labseq import ui
from labseq.analysis import sc_prepare as P
from labseq.analysis import singlecell as A
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


def _reps(sd) -> list[str]:
    """Where the cells' neighbours are found: a view's PCs, or the file's own (corrected) PCs."""
    made = [v.pcs for v in P.views(sd)]
    own = [k for k in sd.embeddings if "pca" in k.lower() and k not in made and np.isfinite(sd.embeddings[k]).all()]
    return made[::-1] + sorted(own, key=lambda k: ("harmony" not in k.lower(), k))


def _rep_name(sd, k: str) -> str:
    v = next((v for v in P.views(sd) if v.pcs == k), None)
    return f"View '{v.name}'" if v else f"The file's {SU.map_name(k)}"


class ScPseudotime(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Pseudotime")
        sd = SU.needs(ws)
        if sd is None:
            return
        st.caption("Orders cells along a path of change (for example from stem cells to mature cells) by how many small steps through similar "
                   "cells they are from the start cells you choose (diffusion pseudotime, Haghverdi et al. 2016). It is an order, not a clock: "
                   "it says which cells are further along, not how many hours apart they are.")
        reps = _reps(sd)
        if not reps:
            ui.note("Pseudotime needs principal components: make a view on Clusters & UMAP first (the file has none that can be used).")
            return
        keep = PU.kept(sd).setdefault("pseudotime", {})
        mask = SU.filter_bar(ws, sd, "The path")
        with st.container(border=True):
            c = st.columns(3)
            rep = c[0].selectbox("Cells and their neighbours from", reps, format_func=lambda k: _rep_name(sd, k), key="scpt_rep")
            cols = PU.group_choices(sd, 80)
            col = c[1].selectbox("Groups", cols, index=0, key="scpt_col",
                                 format_func=SU.name_of)
            lv = [x for x in sd.levels(col) if (sd.column(col).to_numpy()[mask] == x).any()]
            groups = c[2].multiselect("Groups on the path", lv, [], placeholder="Pick 2 or more", key=f"scpt_groups_{ui.slug(col)}",
                                      help="Only the cell types of one path, e.g. stem → progenitor → mature. For a branch, make one path per branch.")
            c = st.columns([2, 2, 1], vertical_alignment="bottom")
            start = c[0].selectbox("Start cells", groups or lv, key=f"scpt_start_{ui.slug(col)}", help="The group where the path begins.")
            name = c[1].text_input("Name", " → ".join(groups[:1] + groups[-1:]) if len(groups) > 1 else "Path", key="scpt_name")
            ready = PU.needs_scanpy("Pseudotime")
            if c[2].button("Order the cells", type="primary", icon=":material/timeline:", key="scpt_go", disabled=not (ready and len(groups) >= 2)):
                out = PU.run("Ordering the cells along the path", P.pseudotime, sd, rep, col, groups, start, name, mask=mask, estimate=10 + mask.sum() / 3000)
                if out is not None:
                    keep[out.column] = out
                    st.session_state["scpt_show"] = out.column
        if not keep:
            return
        show = st.selectbox("Path shown", list(keep), index=list(keep).index(st.session_state.get("scpt_show")) if st.session_state.get("scpt_show") in keep else len(keep) - 1,
                            key="scpt_pick")
        pt: P.Pseudotime = keep[show]
        gap = P.largest_gap(pt.values)
        if gap > 0.25:
            st.warning(f"The cells jump over {gap:.0%} of the path with almost no cells in between. The chosen groups may not lie on one path of "
                       "change (for example separate cell types); check on the map that they touch.", icon=":material/warning:")
        if pt.note:
            st.warning(pt.note + " They may belong to another path: pick only the groups of one path.", icon=":material/link_off:")
        tabs = st.tabs(["On the map", "Genes along the path", "Compare groups"])
        with tabs[0]:
            self.on_map(ws, sd, pt, rep)
        with tabs[1]:
            self.genes(ws, sd, pt)
        with tabs[2]:
            self.compare(ws, sd, pt)

    def on_map(self, ws, sd, pt, rep) -> None:
        vw = next((v for v in P.views(sd) if v.pcs == rep), None)
        m = PU.map_args(vw) if vw is not None else SU.map_controls(ws, sd, "scpt_map", split=False)
        if m is None:
            st.caption("No map to show the path on.")
        else:
            ok = np.isfinite(pt.values)
            ix, xy, _ = SU.map_cells(sd, m, ok)
            v = pt.values[ix]
            kw = dict(title=f"Pseudotime: {pt.column}", bar="Pseudotime", limits=(0.0, 1.0), scale="purple", on_top=True, **m["args"])
            SU.figure(ws, "pt_map", SP.umap_values(xy, v, **kw), lambda: SP.s_umap_values(xy, v, **kw),
                      lambda: pd.DataFrame({"cell": sd.obs.index[ix], "pseudotime": v}), title="Pseudotime on the map",
                      how=PU.view_how(vw, "its place along the path, from the start cells (0, light) to the furthest cells (1, dark). Cells not on "
                                      "the path are left out") if vw is not None else SU.map_how(m, sd, "its place along the path (0 = start, light; 1 = furthest, dark). Cells not on the path are left out"))
            st.caption(f"{int(ok.sum()):,} cells on the path, starting in {pt.start}. Saved as the column '{pt.column}'.")
        by = "condition" if sd.column("condition") is not None and len(sd.levels("condition")) > 1 else None
        order = sd.levels("condition") if by else ["All cells"]
        labels = sd.column("condition").to_numpy() if by else np.full(sd.n_cells, "All cells", dtype=object)
        colors = SU.colors(ws, sd, "condition") if by else {"All cells": "#0072B2"}
        SU.figure(ws, "pt_along", PP.along_path(pt.values, labels, order, colors, legend="Condition" if by else ""),
                  lambda: PP.s_along_path(pt.values, labels, order, colors, legend="Condition" if by else ""),
                  lambda: pd.DataFrame({"pseudotime": pt.values, "group": labels}).dropna(), title="Where the cells sit along the path",
                  how="One line per condition: high where many of its cells sit (each line's area is 1, so conditions with different cell numbers "
                      "can be compared). A condition with fewer cells at the end may be delayed or blocked; test it on animals in Compare groups.")

    def genes(self, ws, sd, pt) -> None:
        plot, box, _ = ui.plot_with_settings("scpt_g")
        with box:
            typed = SU.typed_gene(st, "Genes", "scpt_genes", st.session_state.get("_kept_widgets", {}).get("scpt_genes", ""), sd.gene_names, many=True,
                                  placeholder="e.g. Sox2, Pou5f1")
            names = ui.parse_list(typed)[:9]
            ids, missing = A.find_genes(sd.gene_names, names) if names else ([], [])
            if missing:
                st.caption(":material/search_off: Not in this file: " + ", ".join(missing))
            split = st.toggle("One line per condition", sd.column("condition") is not None, key="scpt_gsplit", disabled=sd.column("condition") is None)
            bins = st.slider("Steps along the path", 8, 40, 20, key="scpt_bins")
        with plot:
            if not ids:
                st.caption("Type one or more genes.")
                return
            by = sd.column("condition") if split else None
            t = P.trends(sd, pt.values, ids, by, bins=bins)
            groups = sd.levels("condition") if split else ["All cells"]
            groups = [g for g in groups if (t["group"] == g).any()]
            nm = {g: str(sd.gene_names[g]) for g in ids}
            SU.figure(ws, "pt_genes", PP.trend_lines(t, ids, nm, groups), lambda: PP.s_trend_lines(t, ids, nm, groups),
                      lambda: t.assign(gene=t["gene"].map(nm)), title="Genes along the path",
                      how="Each panel is one gene: the line is its mean expression in the cells at each step of the path (left = start), the band ± 1 "
                          "standard error of that mean." + (" Solid, dashed and dotted lines are the conditions, in the order of the legend." if split else "")
                          + " Steps with fewer than 10 cells are left out.")

    def compare(self, ws, sd, pt) -> None:
        if not SU.has_samples(sd):
            ui.note("Comparing groups needs to know which animal each cell comes from. Set the replicates on the Open page.")
            return
        cols = [c for c in SU.groupings(sd, 20, 2) if c != sd.roles.get("sample")]
        c = st.columns(3)
        gc = c[0].selectbox("Compare the groups of", cols, index=cols.index("condition") if "condition" in cols else 0, key="scpt_cc", format_func=SU.name_of)
        lv = sd.levels(gc)
        a = c[1].selectbox("Group A", lv, index=min(1, len(lv) - 1), key=f"scpt_a_{ui.slug(gc)}")
        b = c[2].selectbox("Group B", [x for x in lv if x != a], key=f"scpt_b_{ui.slug(gc)}")
        try:
            per, test = P.compare_pseudotime(sd, pt.values, gc, a, b)
        except ValueError as e:
            ui.note(str(e))
            return
        d = per.rename(columns={"group": "condition"}).melt(id_vars=["sample", "condition", "cells"], value_vars=["median", "late"], var_name="group", value_name="value")
        d["group"] = d["group"].map({"median": "Median pseudotime", "late": "Share of cells in the later half"})
        colors = {x: ws.style.color_for(x) for x in (a, b)}
        gr = ["Median pseudotime", "Share of cells in the later half"]
        notes = {gr[0]: f"p = {test.loc['median', 'pvalue']:.3g}", gr[1]: f"p = {test.loc['late', 'pvalue']:.3g}"}
        SU.figure(ws, "pt_cmp", SP.replicate_dots(d, gr, [b, a], colors, ylab="Value (0 to 1)", notes=notes),
                  lambda: SP.s_replicate_dots(d.assign(group=d["group"].map(TWO_LINES)), list(TWO_LINES.values()), [b, a], colors,
                                              ylab="Value (0 to 1)", notes={TWO_LINES[k]: v for k, v in notes.items()}), lambda: per, title=f"Along the path: {a} vs {b}",
                  how="Each dot is one animal (replicate), the line the mean of its group. Left: the middle position of the animal's cells on the path; "
                      "right: the share of its cells past the middle. The p-value compares the animals of the two groups (moderated t-test), not the cells.")
        shown = test.rename(index={"median": "Median pseudotime", "late": "Share of cells in the later half"},
                            columns={f"animals {a}": f"Animals {a}", f"animals {b}": f"Animals {b}"})
        st.dataframe(shown, width="stretch", column_config={"pvalue": SU.p_col("p-value")})
        few = per.groupby("group").size()
        if (few < 3).any():
            st.caption(":material/info: With fewer than 3 animals in a group, a difference can't be told from chance reliably.")


TWO_LINES = {"Median pseudotime": "Median\npseudotime", "Share of cells in the later half": "Share of cells\nin the later half"}

MODULE = ScPseudotime(id="sc_pseudotime", name="Pseudotime", category="Paths & signals", description="Cells ordered along a path of change from the "
                      "start cells you choose; genes along the path; groups compared on animals.", icon=":material/timeline:", requires=("sc",), order=74,
                      assays=("scrna",))
