"""Figure style: one place for palettes, fonts, text size, journal widths and colours per group."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import style as ST
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


def _swatches(colors: list[str]) -> str:
    return "".join(f"<span style='display:inline-block;width:22px;height:14px;background:{c};"
                   f"margin-right:2px;border-radius:2px'></span>" for c in colors)


def preview_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A small made-up DE table and expression matrix to preview the style without data."""
    rng = np.random.default_rng(7)
    n = 1500
    lfc = rng.normal(0, 1.2, n)
    p = np.clip(np.exp(-np.abs(lfc) * rng.uniform(1, 6, n)), 1e-30, 1)
    t = pd.DataFrame({"gene_name": [f"Gene{i}" for i in range(n)], "baseMean": rng.lognormal(5, 1.5, n),
                      "log2FoldChange": lfc, "pvalue": p, "padj": np.clip(p * 15, 0, 1)},
                     index=[f"g{i}" for i in range(n)])
    samples = pd.DataFrame({"condition": ["Control"] * 3 + ["Treated"] * 3}, index=[f"S{i}" for i in range(1, 7)])
    expr = pd.DataFrame(rng.lognormal(5, 0.6, (n, 6)), index=t.index, columns=samples.index)
    return t, samples, expr


class FigureStylePage(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Figure style")
        st.write("These settings apply to every plot in the app and to all SVG / PDF / PNG / TIFF exports, "
                 "including figures already in the report.")
        s = ws.style
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Colours")
            s.palette = st.selectbox("Group colours (palette)", list(ST.PALETTES),
                                     index=list(ST.PALETTES).index(s.palette), key="sty_palette")
            st.markdown(_swatches(s.colors), unsafe_allow_html=True)
            s.up_down = st.selectbox("Up / down colours", list(ST.UP_DOWN), index=list(ST.UP_DOWN).index(s.up_down),
                                     key="sty_updown")
            st.markdown(_swatches([s.up, s.down]), unsafe_allow_html=True)
            cc = st.columns(2)
            s.diverging = cc[0].selectbox("Heatmap colours (z-scores, fold change)", ST.DIVERGING,
                                          index=ST.DIVERGING.index(s.diverging), key="sty_div")
            s.sequential = cc[1].selectbox("Colour scale (counts, p-values)", ST.SEQUENTIAL,
                                           index=ST.SEQUENTIAL.index(s.sequential), key="sty_seq")
        with c2:
            st.subheader("Text and size")
            journal = st.selectbox("Journal / output width", list(ST.JOURNALS), index=list(ST.JOURNALS).index(s.journal),
                                   key="sty_journal",
                                   help="Exports are made exactly this wide; height follows each plot's shape.")
            if journal != s.journal:
                s.journal = journal
                s.apply_journal()
            cc = st.columns(2)
            s.font = cc[0].selectbox("Font", ST.FONTS, index=ST.FONTS.index(s.font) if s.font in ST.FONTS else 0,
                                     key="sty_font", help="Arial or Helvetica for most journals. If the font is not "
                                                          "installed, exports fall back to a similar one.")
            s.custom_width_mm = cc[1].number_input("Custom width (mm, 0 = preset)", 0.0, 400.0,
                                                   float(s.custom_width_mm), 1.0, key="sty_width")
            cc = st.columns(2)
            s.export_font_size = cc[0].slider("Export text size (pt)", 5.0, 20.0, float(s.export_font_size), 0.5,
                                              key="sty_efs", help="Most journals want 5–8 pt at final size.")
            s.font_size = cc[1].slider("Screen text size (px)", 9.0, 24.0, float(s.font_size), 1.0, key="sty_fs")
            cc = st.columns(3)
            s.title_scale = cc[0].slider("Titles", 0.8, 2.0, float(s.title_scale), 0.05, key="sty_title")
            s.label_size = cc[1].slider("Gene labels", 0.5, 1.5, float(s.label_size), 0.05, key="sty_label")
            s.point_size = cc[2].slider("Points", 0.3, 3.0, float(s.point_size), 0.1, key="sty_points")
            s.dpi = st.select_slider("PNG / TIFF resolution (dpi)", [150, 300, 600, 1200], value=s.dpi, key="sty_dpi")
            w = s.width_mm
            st.caption(f"Exports: {'width ' + format(w, 'g') + ' mm' if w else 'natural size'}, "
                       f"{s.export_font_size:g} pt {s.font}, {s.dpi} dpi for PNG/TIFF. SVG and PDF keep text editable.")

        st.subheader("Colour per group")
        levels = ws.factor_levels() if ws.samples is not None else []
        if not levels:
            st.caption("Load data with a sample sheet to fix a colour for each group (e.g. WT always grey).")
        else:
            st.caption("Each group keeps its colour in every plot. Change any of them here.")
            cols = st.columns(6)
            for i, lvl in enumerate(levels):
                new = cols[i % 6].color_picker(lvl, s.color_for(lvl), key=f"sty_grp_{lvl}")
                s.group_colors[lvl] = new
            if st.button("Reset group colours to the palette", key="sty_reset", icon=":material/restart_alt:"):
                s.reset_group_colors(levels)
                for lvl in levels:
                    st.session_state.pop(f"sty_grp_{lvl}", None)
                st.rerun()

        st.subheader("Preview")
        t, samples, expr = preview_data()
        pc = st.columns(2)
        with pc[0]:
            st.plotly_chart(P.volcano(t, title="Treated vs Control", n_labels=8), key="sty_prev_volcano")
        with pc[1]:
            st.plotly_chart(P.gene_expression(expr, "g1", "Gene1", samples, "condition"), key="sty_prev_gene")
        with st.expander("Preview the export (PNG of the SVG/PDF layout)", icon=":material/image:"):
            st.image(S.to_bytes(S.volcano(t, title="Treated vs Control", n_labels=8), "png", dpi=150))


MODULE = FigureStylePage(
    id="figure_style",
    name="Figure style",
    category="Output",
    description="Colour-blind safe palettes, up/down colours, fonts and text size, journal widths (Nature, Cell, "
                "Science), export resolution and a fixed colour for each group.",
    icon=":material/palette:",
    order=1,
)
