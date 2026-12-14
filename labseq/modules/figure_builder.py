"""Figure builder: arrange report figures as panels A, B, C… of one publication figure."""

from __future__ import annotations

import streamlit as st

from labseq import static_plots as S
from labseq import ui
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


class FigureBuilder(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Figure builder")
        st.write("Combine figures into one multi-panel figure, labelled A, B, C…, at a journal width. "
                 "SVG and PDF stay fully editable (text and shapes).")
        items = {k: it for k, it in ws.report.items() if it.static is not None}
        if not items:
            st.info("Press **Add to report** under any figure first; those figures appear here.",
                    icon=":material/info:")
            return
        picked = st.multiselect("Panels, in order", list(items), format_func=lambda k: items[k].title,
                                default=list(items)[: min(4, len(items))], key="fb_items")
        s = ws.style
        c = st.columns(5)
        ncols = c[0].number_input("Columns", 1, 4, 2, key="fb_cols")
        width = c[1].number_input("Width (mm)", 40.0, 400.0, float(s.width_mm or 183), 1.0, key="fb_width",
                                  help="Nature 183 mm, Cell 174 mm for a full page width.")
        row_h = c[2].number_input("Row height (mm)", 20.0, 300.0, float(round(float(width) / max(int(ncols), 1) * 0.85)),
                                  1.0, key="fb_rowh")
        letters = c[3].selectbox("Panel letters", ["A, B, C", "a, b, c", "None"], key="fb_letters")
        fmt = c[4].selectbox("Format", ["svg", "pdf", "png", "tiff"], key="fb_fmt")
        if not picked:
            return

        def build():
            return S.compose([items[k].static for k in picked], int(ncols), float(width), float(row_h),
                             letters != "None", "a" if letters.startswith("a") else "A")

        with st.spinner("Drawing…"):
            st.image(S.to_bytes(build(), "png", dpi=110), caption="Preview")
        st.download_button(f"Download {fmt.upper()}", data=lambda: S.to_bytes(build(), fmt),
                           file_name=f"{ui.slug(ws.project_name)}_figure.{fmt}", icon=":material/download:",
                           type="primary", key="fb_download")
        st.caption(f"Text size {s.export_font_size:g} pt ({s.font}); change it on the Figure style page.")


MODULE = FigureBuilder(
    id="figure_builder",
    name="Figure builder",
    category="Output",
    description="Arrange figures from the report into panels A–D of one figure at a journal width; editable "
                "SVG / PDF, or PNG / TIFF.",
    icon=":material/dashboard:",
    order=2,
)
