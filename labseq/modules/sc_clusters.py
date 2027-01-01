"""Clusters and UMAP made here, saved as views next to the file's own; batch correction; the cluster stability check."""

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
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


class ScClusters(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Clusters & UMAP")
        sd = SU.needs(ws)
        if sd is None:
            return
        if PU.analysed(sd):
            st.info("**Your file's clusters, cell types and UMAP are never changed.** Anything you run here is saved as a new view next to "
                    "them (its own map and cluster columns), and every page can still show the file's own.", icon=":material/lock:")
        else:
            st.info("Run this once after Quality control. About half a minute for 10,000 cells on a lab computer.", icon=":material/info:")
        tabs = st.tabs(["Make a view", "Clusters", "Stability check", "Views"])
        with tabs[0]:
            self.make(ws, sd)
        with tabs[1]:
            self.clusters(ws, sd)
        with tabs[2]:
            self.stability(ws, sd)
        with tabs[3]:
            self.views(sd)

    # ------------------------------------------------------------------- make
    def make(self, ws, sd) -> None:
        keep = PU.kept(sd)
        mask = SU.filter_bar(ws, sd, "The new view")
        if "cells" in keep:
            mask = mask & keep["cells"]
            st.caption(f":material/fact_check: Only the {int(keep['cells'].sum()):,} cells that passed Quality control are used.")
        left, right = st.columns([3, 2], gap="medium")
        with left.container(border=True):
            st.markdown("**Steps**")
            st.markdown("1. **Normalise**: counts scaled to 10,000 per cell, then log(1 + x). This is for the map and clusters only; every plot of "
                        "expression keeps using the values it always used, never batch-corrected.")
            c = st.columns(3)
            n_hvg = c[0].number_input("2. Variable genes", 500, 5000, 2000, 250, key="sccl_hvg", help="The genes that vary most between cells "
                                      "(Seurat method, per sample when samples are known). They decide the map and clusters.")
            n_pcs = c[1].number_input("3. PCs used", 5, 50, 30, 1, key="sccl_pcs", help="Principal components: see the plot on the right and "
                                      "use about where it flattens.")
            nn = c[2].number_input("4. Neighbours per cell", 5, 50, 15, 1, key="sccl_nn", help="More neighbours = smoother map, fewer small groups.")
            made = {c for v in P.views(sd) for c in v.clusters.values()} | {keep.get("column"), "celltype"}
            cols = [x for x in SU.groupings(sd, 60, 2) if x not in made]
            batchy = [x for x in cols if x == "sample" or "batch" in str(x).lower() or "lane" in str(x).lower()]
            c = st.columns(2)
            method = c[0].selectbox("5. Batch correction", ["Harmony", "None"], index=0 if batchy else 1, key="sccl_corr", help="Harmony (Korsunsky et al. "
                                    "2019) moves the principal components so that the same cell type from different samples sits together. Only the "
                                    "map and clusters change. Without several samples there is nothing to correct.")
            default = cols.index(batchy[0]) if batchy else 0
            by = c[1].selectbox("Correct for", cols, index=default, key="sccl_by", format_func=SU.name_of, disabled=method == "None" or not cols) if cols else None
            if method == "Harmony" and by and by in ("condition", sd.roles.get("condition")):
                st.warning("Correcting for the condition would also remove the difference you want to study. Use the sample or the batch.",
                           icon=":material/warning:")
            res = st.multiselect("6. Cluster resolutions (Leiden)", [0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0], [0.5, 1.0], key="sccl_res",
                                 help="Higher = more, smaller clusters. Each becomes its own column, so you can compare them.")
            name = st.text_input("Name of the view", "All cells" if not st.session_state.get(f"_rules_{SU.dsid(ws)}") else "Chosen cells", key="sccl_name")
            st.caption(f"{int(mask.sum()):,} cells. The view gets its own UMAP and cluster columns; the file's stay as they are.")
            ready = PU.needs_scanpy("Making a map and clusters")
            if st.button("Make the view", type="primary", icon=":material/play_arrow:", key="sccl_go", disabled=not (res and ready)):
                s = P.PrepSettings(n_hvg=int(n_hvg), n_pcs=int(n_pcs), n_neighbors=int(nn), resolutions=tuple(sorted(res)),
                                   batch=by if method == "Harmony" else None, correct="harmony" if method == "Harmony" else "none")
                vw = PU.run("Making the map and clusters", P.prepare, sd, mask, s, name.strip() or "View", estimate=10 + mask.sum() / 800)
                if vw is not None:
                    st.rerun()
        with right:
            vw = P.views(sd)[-1] if P.views(sd) else None
            if vw is None:
                st.caption("The plots of the variation per principal component and of the batch correction appear here after the first view.")
                return
            st.caption(f"Last view: **{vw.name}**")
            if vw.variance is not None:
                v = np.asarray(vw.variance)
                SU.figure(ws, "cl_elbow", PP.pc_elbow(v, len(v)), lambda: PP.s_pc_elbow(v, len(v)), lambda: pd.DataFrame({"PC": np.arange(1, len(v) + 1), "share": v}),
                          title="Variation per principal component", narrow=True,
                          how="Each dot is one principal component and the share of the variation it explains. The red dashed line is how many were used; "
                              "use about where the line flattens.")
            mx = vw.settings.get("mixing") or {}
            if mx:
                st.markdown("**Batch correction check**")
                st.markdown(f"- **{100 * mx['after']:.0f}%** of each cell's 15 nearest cells come from another sample (before correction "
                            f"{100 * mx['before']:.0f}%; if the samples were fully mixed, {100 * mx['expected']:.0f}%).")
                if "types_after" in mx:
                    st.markdown(f"- **{100 * mx['types_after']:.0f}%** are of the same cell type, by the file's labels (before {100 * mx['types_before']:.0f}%). "
                                "This should stay high: correction must not blur cell types.")

    # ------------------------------------------------------------------- clusters
    def clusters(self, ws, sd) -> None:
        if not P.views(sd):
            ui.note("Make a view first (tab Make a view).")
            return
        plot, box, _ = ui.plot_with_settings("sccl_c")
        with box:
            vw = PU.pick_view(sd, "sccl_cview", own=False)
            r = st.selectbox("Resolution", list(vw.clusters), format_func=lambda x: f"{x:g}", key="sccl_cres")
            col = vw.clusters[r]
            size = st.slider("Cell size", 0.4, 3.0, 1.0, 0.1, key="sccl_csize")
            names_on = st.toggle("Numbers on the map", True, key="sccl_cnames")
            st.caption(f"{len(sd.levels(col))} clusters. Saved as the column '{col}', usable on every page (colour by, choose cells, compare groups).")
        m = PU.map_args(vw, size)
        ix, xy, extra = SU.map_cells(sd, m, vw.cells)
        lab = sd.column(col).to_numpy()[ix]
        colors = SU.colors(ws, sd, col)
        kw = dict(title=f"Clusters at resolution {r:g}", legend="Cluster", names_on=names_on, **m["args"])
        with plot:
            SU.figure(ws, "cl_umap", SP.umap_groups(xy, lab, colors, **kw), lambda: SP.s_umap_groups(xy, lab, colors, **kw),
                      lambda: SU.map_data(sd, ix, xy, m, lab, "cluster", {}), title=f"{vw.name}: clusters r{r:g}",
                      how=PU.view_how(vw, "its cluster (numbered by size, 1 = biggest)"))
            ct = sd.roles.get("celltype")
            if ct and ct != "all_cells":
                with st.expander("Clusters and the file's cell types", icon=":material/table_rows:"):
                    t = pd.crosstab(sd.column(col)[vw.cells], sd.column("celltype")[vw.cells])
                    t = t.reindex(index=[x for x in sd.levels(col) if x in t.index])
                    st.dataframe(t, width="stretch")
                    ui.table_download(t, f"clusters {vw.name} r{r:g} vs cell types", "sccl_ct")

    # ------------------------------------------------------------------- stability
    def stability(self, ws, sd) -> None:
        st.caption("Are the clusters real? The cells are clustered again on random subsets many times, and the check counts how often each "
                   "cluster comes back with the same cells. A cluster that falls apart is probably not a separate cell type: merge it, or "
                   "don't name it yet.")
        if not P.views(sd):
            ui.note("Make a view first (tab Make a view). Clusters from the file itself can be checked once they are in a view.")
            return
        plot, box, _ = ui.plot_with_settings("sccl_s")
        with box:
            vw = PU.pick_view(sd, "sccl_sview", own=False)
            r = st.selectbox("Clusters to check", list(vw.clusters), format_func=lambda x: f"resolution {x:g}", key="sccl_sres")
            runs = st.slider("Runs", 5, 100, 20, 5, key="sccl_runs")
            share = st.slider("Cells in each run", 50, 95, 80, 5, key="sccl_share", format="%d%%")
            cut = st.slider("Flag clusters below", 0.3, 0.9, 0.7, 0.05, key="sccl_cut")
            st.caption(f"About {max(1, round(runs * (1 + vw.cells.sum() / 8000) / 60))} minute(s). The file is not changed.")
            ready = PU.needs_scanpy("The stability check")
            go = st.button("Run the check", type="primary", icon=":material/verified:", key="sccl_sgo", disabled=not ready)
        if go:
            out = PU.run("Checking the clusters on random subsets", P.stability, sd, vw, r, runs, share / 100, cut, estimate=runs * (1 + vw.cells.sum() / 8000))
            if out is not None:
                st.rerun()
        res = vw.stability.get(float(r))
        with plot:
            if res is None:
                st.caption("Press **Run the check**.")
                return
            t = res.table.assign(stable=res.table["jaccard"] >= cut)
            c = st.columns(4)
            for b, (k, v) in zip(c, (("Clusters checked", len(t)), ("Stable", int(t["stable"].sum())), ("Flagged", int((~t["stable"]).sum())), ("Runs", res.runs)), strict=True):
                b.metric(k, v)
            SU.figure(ws, "cl_stab", PP.stability_bars(t, cut), lambda: PP.s_stability_bars(t, cut), lambda: t, title="How often each cluster comes back",
                      how=f"Bar length = how similar the cluster is to its closest cluster in each run (Jaccard: cells in both / cells in either; 1 = always "
                          f"exactly the same cells), median of {res.runs} runs on {res.share:.0%} of the cells; the thin line spans 10 to 90 % of the runs. "
                          "Dashed line = your cut-off; red = flagged.")
            m = PU.map_args(vw)
            ix, xy, _ = SU.map_cells(sd, m, vw.cells)
            j = sd.column(vw.clusters[r]).map(t["jaccard"].to_dict()).astype(float).to_numpy()[ix]
            kw = dict(title="Stability of each cell's cluster", bar="Jaccard", limits=(0.3, 1.0), scale="purple", **m["args"])
            SU.figure(ws, "cl_stab_map", SP.umap_values(xy, j, **kw), lambda: SP.s_umap_values(xy, j, **kw), None, title="Stability on the map",
                      how=PU.view_how(vw, "how often its cluster comes back (darker = more stable, grey = falls apart)"))
            mv = res.moves.copy()
            mv.index = [f"cluster {i}" for i in mv.index]
            mv.columns = [f"cluster {i}" for i in mv.columns]
            SU.figure(ws, "cl_moves", PP.square_heat(mv, bar="Share of the cells", ylab="Cells of", xlab="end up with"), lambda: PP.s_square_heat(mv, bar="Share of the cells",
                      ylab="Cells of", xlab="end up with"), lambda: res.moves, title="Which clusters swap cells",
                      how="Row = the cluster's cells; column = the cluster they end up with in the runs (averaged). A bright diagonal means the cluster "
                          "keeps its cells; a bright square off the diagonal means those two clusters keep swapping cells.")
            flagged = [c for c in t.index if not t.loc[c, "stable"]]
            if flagged:
                partners = []
                for c in flagged:
                    row = res.moves.loc[c].drop(c)
                    if len(row) and row.max() > 0.15:
                        partners.append(f"cluster {c} often goes with cluster {row.idxmax()} ({row.max():.0%} of its cells)")
                st.warning("Flagged: " + ", ".join(f"cluster {c}" for c in flagged) + ". " + ("; ".join(partners).capitalize() + ". Consider a lower resolution, "
                           "or merging them." if partners else "Consider a lower resolution."), icon=":material/warning:")

    # ------------------------------------------------------------------- views
    def views(self, sd) -> None:
        st.caption("A view is one version of the cells with its own UMAP and clusters. Every page can show it: pick its map under Map, and its "
                   "clusters under Colour by or in Choose cells. Expression values are the same in every view.")
        rows = [{"View": PU.FILE_VIEW, "Made from": sd.source or "the file, as it is", "Cells": sd.n_cells, "Clusters": ", ".join(x for x in (sd.roles.get("celltype"),) if x and x != "all_cells") or "none",
                 "Batch correction": "as in the file", "Made": "from the file"}]
        for v in P.views(sd):
            rows.append({"View": v.name, "Made from": "cells chosen here", "Cells": int(v.cells.sum()), "Clusters": ", ".join(v.clusters.values()),
                         "Batch correction": f"Harmony by {v.settings['batch_used']}" if v.settings.get("batch_used") else "none", "Made": v.made})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        mine = [v.name for v in P.views(sd)]
        if mine:
            c = st.columns([2, 1], vertical_alignment="bottom")
            gone = c[0].selectbox("Delete a view", mine, key="sccl_del", help="Removes its map and cluster columns. The file's own can't be deleted.")
            if c[1].button("Delete", icon=":material/delete:", key="sccl_delgo"):
                P.drop_view(sd, gone)
                st.rerun()


MODULE = ScClusters(id="sc_clusters", name="Clusters & UMAP", category="Prepare raw files", description="A map and clusters made here, with batch "
                    "correction (Harmony) and a check of how stable each cluster is; saved as views next to the file's own.", icon=":material/hub:",
                    requires=("sc",), order=14, assays=("scrna",))
