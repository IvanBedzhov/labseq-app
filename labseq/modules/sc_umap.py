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
        numbers = SU.number_columns(sd)
        with box:
            by = st.selectbox("Colour by", SU.groupings(sd) + numbers, format_func=SU.name_of, key=f"{k}_by",
                              help="Cell type, condition, replicate, or any other column of the file (also its own scores and QC values).")
            m = SU.map_controls(ws, sd, k)
            pick, names_on, sc = [], False, {}
            if by in numbers:
                sc = SU.scale_controls(k, bool(m["by"]))
            if by not in numbers:
                pick = st.multiselect("Highlight", sd.levels(by), key=f"{k}_hl_{ui.slug(by)}", placeholder="All in colour",
                                      help="The others turn grey.")
                names_on = st.toggle("Names on the map", by == "celltype" and not m["by"], key=f"{k}_names_{ui.slug(by)}{'_split' if m['by'] else ''}")
                with st.expander("Colours", icon=":material/palette:"):
                    SU.color_editor(ws, sd, by, k)
        ix, xy, extra = SU.map_cells(sd, m, mask)
        title = SU.name_of(by)
        data = lambda: SU.map_data(sd, ix, xy, m, pd.to_numeric(sd.obs[by], errors="coerce").to_numpy()[ix] if by in numbers else sd.column(by).to_numpy()[ix], title, shown)  # noqa: E731
        shown = dict(extra)
        with plot:
            if by in numbers:
                v = pd.to_numeric(sd.obs[by], errors="coerce").to_numpy(dtype=float)[ix]
                ok = np.isfinite(v)
                if "panel" in extra:
                    extra["panel"] = extra["panel"][ok]
                a = (xy[ok], v[ok])
                kw = dict(title=title, bar=by, center=bool((v[ok] < 0).any()), **extra, **sc, **m["args"])
                SU.figure(ws, "umap", SP.umap_values(*a, **kw), lambda: SP.s_umap_values(*a, **kw), data, title=f"{m['name']}: {title}",
                          how=SU.map_how(m, sd, f"the value of {title}"))
            else:
                a = (xy, sd.column(by).to_numpy()[ix], SU.colors(ws, sd, by))
                kw = dict(title=title, legend=title, highlight=pick, names_on=names_on, **extra, **m["args"])
                SU.figure(ws, "umap", SP.umap_groups(*a, **kw), lambda: SP.s_umap_groups(*a, **kw), data, title=f"{m['name']}: {title}",
                          how=SU.map_how(m, sd, f"its {title[:1].lower() + title[1:]}", "Cells are drawn in mixed order, so no group hides another."))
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
