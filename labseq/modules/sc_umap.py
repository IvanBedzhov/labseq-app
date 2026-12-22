"""The maps of the file (UMAP, t-SNE, PCA), coloured by any column."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import sc_plots as SP
from labseq import scui as SU
from labseq import ui
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

NAMES = {"celltype": "Cell type", "condition": "Condition", "sample": "Replicate"}


class ScUmap(Module):
    def render(self, ws: Workspace) -> None:
        st.title("UMAP")
        sd = SU.needs(ws)
        if sd is None:
            return
        if not sd.embeddings:
            SU.no_map()
            return
        mask = SU.filter_bar(ws, sd)
        k = "scu_main"
        plot, box, _side = ui.plot_with_settings(k)
        used = set(sd.roles.values())
        roles = [r for r in NAMES if sd.column(r) is not None]
        groups = [c for c in SU.group_columns(sd) if c not in used and len(sd.levels(c)) <= 60]
        numbers = [c for c in sd.obs if sd.holds(c) == "number per cell"]
        with box:
            by = st.selectbox("Colour by", roles + groups + numbers, format_func=lambda x: NAMES.get(x, x), key=f"{k}_by",
                              help="Cell type, condition, replicate, or any other column of the file (also its own scores and QC values).")
            m = SU.map_controls(ws, sd, k)
            pick, names_on = [], False
            if by not in numbers:
                pick = st.multiselect("Highlight", sd.levels(by), key=f"{k}_hl_{ui.slug(by)}", placeholder="All in colour",
                                      help="The others turn grey.")
                names_on = st.toggle("Names on the map", by == "celltype" and not m["by"], key=f"{k}_names_{ui.slug(by)}{'_split' if m['by'] else ''}")
        ix, xy, extra = SU.map_cells(sd, m, mask)
        title = NAMES.get(by, by)
        with plot:
            if by in numbers:
                v = pd.to_numeric(sd.obs[by], errors="coerce").to_numpy(dtype=float)[ix]
                ok = np.isfinite(v)
                if "panel" in extra:
                    extra["panel"] = extra["panel"][ok]
                a = (xy[ok], v[ok])
                kw = dict(title=title, bar=by, center=bool((v[ok] < 0).any()), **extra, **m["args"])
                SU.figure(ws, "umap", SP.umap_values(*a, **kw), lambda: SP.s_umap_values(*a, **kw), title=f"{m['name']}: {title}",
                          caption=SU.map_caption(m, sd))
            else:
                a = (xy, sd.column(by).to_numpy()[ix], SU.colors(ws, sd, by))
                kw = dict(title=title, legend=title, highlight=pick, names_on=names_on, **extra, **m["args"])
                SU.figure(ws, "umap", SP.umap_groups(*a, **kw), lambda: SP.s_umap_groups(*a, **kw), title=f"{m['name']}: {title}",
                          caption=SU.map_caption(m, sd, "Cells are drawn in mixed order, so no group hides another."))
        if by not in numbers:
            with st.expander("Cells per group", icon=":material/table_rows:"):
                col = sd.column(by)[mask]
                t = col[col != ""].value_counts().reindex(sd.levels(by)).fillna(0).astype(int).rename("cells").to_frame()
                if sd.column("condition") is not None and by != "condition":
                    t = t.join(pd.crosstab(col, sd.column("condition")[mask])[[c for c in sd.levels("condition")
                                                                              if (sd.column("condition")[mask] == c).any()]])
                st.dataframe(t, width="stretch")
                ui.table_download(t, f"cells per {title}", "scu_cells")


MODULE = ScUmap(id="sc_umap", name="UMAP", category="Explore", description="The file's own UMAP (or t-SNE, PCA), coloured by cell type, condition "
                "or any column, side by side per condition.", icon=":material/scatter_plot:", requires=("sc",), order=20, assays=("scrna",))
