"""Where is my gene on? One gene in detail, several genes, two genes together."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import sc_plots as SP
from labseq import scui as SU
from labseq import ui
from labseq.analysis import singlecell as A
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.sc_celltypes import dot_values

FEW = A.MIN_CELLS


class ScGenes(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Genes")
        sd = SU.needs(ws)
        if sd is None:
            return
        mask = SU.filter_bar(ws, sd)
        one, many, two = ui.tabs(["One gene", "Several genes", "Two genes together"], key="scg_tabs")
        with one, ui.guarded("One gene"):
            self._one(ws, sd, mask)
        with many, ui.guarded("Several genes"):
            self._many(ws, sd, mask)
        with two, ui.guarded("Two genes together"):
            self._two(ws, sd, mask)

    # ------------------------------------------------------------------ one gene
    def _one(self, ws: Workspace, sd, mask: np.ndarray) -> None:
        c = st.columns([1, 2])
        g = SU.gene_box(ws, sd, box=c[0])
        if g is None:
            return
        name = str(sd.gene_names[g])
        x = sd.expr(g)
        on = float((x[mask] > 0).mean())
        c[1].markdown(f"**{name}** was seen in **{100 * on:.1f} %** of the {int(mask.sum()):,} cells shown. A cell without it may still make it: "
                      "single-cell data misses much of the RNA, most of all of weakly expressed genes.")
        if on == 0:
            ui.note(f"{name} was not seen in any of these cells.")
        k = "scg_map"
        if sd.embeddings:
            plot, box, _side = ui.plot_with_settings(k)
            with box:
                m = SU.map_controls(ws, sd, k)
                same = not m["by"] or st.toggle(
                    "Same colour scale in every panel", True, key=f"{k}_same", help="On: colours can be compared between the panels. Off: each panel uses its own range.")
                top = st.toggle("Cells with most on top", False, key=f"{k}_top", help="Makes rare positive cells visible, but the gene then looks "
                                "more widespread than it is. Off: mixed order.")
                scale = st.selectbox("Colours", [*SP.SCALES, "style"], format_func=lambda v: "From the Figure studio" if v == "style" else
                                     f"Grey to {v}", key=f"{k}_scale")
            ix, xy, extra = SU.map_cells(sd, m, mask)
            kw = dict(title=name, same_scale=same, on_top=top, scale=scale, **extra, **m["args"])
            with plot:
                SU.figure(ws, "gene_umap", SP.umap_values(xy, x[ix], **kw), lambda: SP.s_umap_values(xy, x[ix], **kw),
                          title=f"{name} on the {m['name']}", caption=SU.map_caption(m, sd, "Values: log, normalised; the brightest 0.5 % of positive "
                          "cells share the top colour." + (" The highest cells are drawn on top." if top else "")))
        self._violin(ws, sd, mask, g, name, x)

    def _violin(self, ws, sd, mask, g, name, x) -> None:
        conds = [c for c in sd.levels("condition")]
        types = [t for t in sd.levels("celltype") if (sd.column("celltype")[mask] == t).any()]
        cond = sd.column("condition").to_numpy()[mask] if conds else np.full(int(mask.sum()), "all cells", dtype=object)
        conds = [c for c in conds if (cond == c).any()] or ["all cells"]
        smp = sd.column("sample")
        smp = smp.to_numpy()[mask] if smp is not None else np.full(int(mask.sum()), "", dtype=object)
        cells, reps = SP.sample_violin(x[mask], sd.column("celltype").to_numpy()[mask], cond, smp)
        cells = cells[cells["condition"].isin(conds)]
        col = SU.colors(ws, sd, "condition") if conds != ["all cells"] else {"all cells": "#4c72b0"}
        show = st.multiselect("Cell types in this plot", types, key="scg_vtypes", placeholder="All")
        a = (cells, reps, show or types, conds, col)
        kw = dict(title=f"{name} per cell type", few=FEW)
        SU.figure(ws, "gene_violin", SP.violin(*a, **kw), lambda: SP.s_violin(*a, **kw), title=f"{name} per cell type",
                  caption="Violins: single cells. Dots: the mean of all cells of one replicate. Compare the dots, not the violins: cells of one animal "
                          "are not independent. The test is on the WT vs KO genes page.")
        with st.expander("Numbers", icon=":material/table_rows:"):
            t = reps.rename(columns={"group": "cell type", "size": "cells"})
            seen = pd.DataFrame({"group": sd.column("celltype").to_numpy()[mask], "sample": smp, "on": x[mask] > 0}).groupby(["group", "sample"])["on"].mean()
            if len(t):
                t["% cells with it"] = [100 * seen.get((a_, b_), np.nan) for a_, b_ in zip(t["cell type"], t["sample"], strict=True)]
            st.dataframe(t, hide_index=True, width="stretch", column_config={"mean": st.column_config.NumberColumn(format="%.3f"),
                                                                             "% cells with it": st.column_config.NumberColumn(format="%.1f")})
            ui.table_download(t, f"{name} per replicate", "scg_vtbl", index=False)

    # ------------------------------------------------------------------ several genes
    def _many(self, ws, sd, mask) -> None:
        types = sd.levels("celltype")
        lists = ui.gene_list_input(ws, "scg_many", sd.gene_names, "Genes")
        ids = list(dict.fromkeys(g for v in lists.values() for g in v))
        if not ids:
            ui.note("Paste some genes, or pick a saved list or a pathway, to see them in every cell type.")
            return
        if len(ids) > 60:
            st.caption(f"The first 60 of {len(ids)} genes are shown. For a whole gene set, use the Cell cycle & scores page.")
            ids = ids[:60]
        c = st.columns(3)
        scaled = c[0].toggle("Compare within each gene", False, key="scg_many_z")
        split = c[1].toggle("Split by condition", False, key="scg_many_split", disabled=len(sd.levels("condition")) < 2)
        all_cells = bool(mask.all())
        m = SU.means(ws, sd) if all_cells else SU.calc(ws, "means_filter", "Averaging the genes in these cells", A.type_means, sd, mask,
                                                       sig=hash(mask.tobytes()))
        if split:
            g = sd.groups()
            conds = sd.levels("condition")
            cond = m.n.index.get_level_values(1).map(g)
            order = [f"{t} · {v}" for t in types for v in conds]
            ix = pd.MultiIndex.from_arrays([[f"{t} · {v}" for t, v in zip(m.n.index.get_level_values(0), cond, strict=True)],
                                            m.n.index.get_level_values(1)])
            m = A.TypeMeans(m.mean.set_axis(ix, axis=1), m.frac.set_axis(ix, axis=1), m.n.set_axis(ix))
            types = order
        a = dot_values(m, ids, sd.gene_names, types, scaled)
        kw = dict(title="", bar="z-score" if scaled else "Mean expression", center=scaled)
        SU.figure(ws, "genes_dot", SP.dotplot(*a, **kw), lambda: SP.s_dotplot(*a, **kw), title="Genes per cell type",
                  caption="Dot size: percent of cells in which the gene was seen. Colour: " + ("above or below the gene's own average (z-score)." if
                          scaled else "mean of all cells (log, normalised)."))

    # ------------------------------------------------------------------ two genes
    def _two(self, ws, sd, mask) -> None:
        c = st.columns(3)
        first = SU.first_gene(sd)
        have = [g for g in ("T", "Sox2", "Mesp1", "Foxa2", "Epcam", "Vim") if g in set(sd.gene_names)]
        names = []
        for i, box in enumerate(c[:2]):
            d = have[i] if i < len(have) else first
            v = box.text_input(["First gene", "Second gene"][i], d, key=f"scg_two_{i}").strip()
            ids, _ = A.find_genes(sd.gene_names, [v]) if v else ([], [])
            if not ids:
                near = SU.close_names(sd, v)
                ui.note(f"'{v}' is not in this file." + (f" Did you mean {', '.join(near)}?" if near else ""))
                return
            names.append(ids[0])
        cut = c[2].number_input("Counts as on above", 0.0, 10.0, 0.0, 0.25, key="scg_two_cut", help="0: the gene was seen at all in the cell.")
        if names[0] == names[1]:
            ui.note("Choose two different genes.")
            return
        a, b = (sd.expr(i) > cut for i in names)
        na, nb = (str(sd.gene_names[i]) for i in names)
        lab = np.select([a & b, a, b], [f"{na} + {nb}", f"only {na}", f"only {nb}"], "neither").astype(object)
        col = {"neither": SP.OFF, f"only {na}": "#0072B2", f"only {nb}": "#E69F00", f"{na} + {nb}": "#111111"}
        if sd.embeddings:
            k = "scg_two_map"
            plot, box, _side = ui.plot_with_settings(k)
            with box:
                m = SU.map_controls(ws, sd, k)
            ix, xy, extra = SU.map_cells(sd, m, mask)
            kw = dict(title=f"{na} and {nb}", names_on=False, highlight=[v for v in col if v != "neither"], **extra, **m["args"])
            with plot:
                SU.figure(ws, "two_genes", SP.umap_groups(xy, lab[ix], col, **kw), lambda: SP.s_umap_groups(xy, lab[ix], col, **kw),
                          title=f"{na} and {nb}", caption=SU.map_caption(m, sd, "Cells with neither gene lie underneath."))
        d = pd.DataFrame({"type": sd.column("celltype").to_numpy()[mask], "a": a[mask], "b": b[mask]})
        d = d[d["type"] != ""]
        t = d.groupby("type").agg(cells=("a", "size"), a=("a", "mean"), b=("b", "mean"))
        t["both"] = (d["a"] & d["b"]).groupby(d["type"]).mean()
        t["by chance"] = t["a"] * t["b"]
        t = t.reindex([x for x in sd.levels("celltype") if x in t.index])
        t[["a", "b", "both", "by chance"]] *= 100
        t = t.rename(columns={"a": f"% {na}", "b": f"% {nb}", "both": "% both", "by chance": "% both by chance"})
        st.dataframe(t, width="stretch", column_config=SU.TYPE_COL | {c_: st.column_config.NumberColumn(format="%.1f") for c_ in t if c_ != "cells"})
        st.caption("'By chance': how many cells would have both genes if they were on independently of each other within the cell type. Cells with "
                   "both can also be two cells stuck together (doublets).")


MODULE = ScGenes(id="sc_genes", name="Genes", category="Explore", description="Where a gene is on: UMAP, violins with replicate dots, dot plots, two "
                 "genes together.", icon=":material/genetics:", requires=("sc",), order=40, assays=("scrna",))
