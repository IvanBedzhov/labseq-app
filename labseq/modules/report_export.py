"""Report and export: one HTML report plus a zip of all tables and figures."""

from __future__ import annotations

import streamlit as st

from labseq import report, ui
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


class ReportExport(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Reports and export")
        ws.project_name = st.text_input("Report title", ws.project_name, key="rep_title")

        if not ws.report and not ws.has("de"):
            st.info("Use **Add to report** under any figure to collect it here.", icon=":material/info:")
        if ws.report:
            st.subheader(f"In the report ({len(ws.report)})")
            for key, item in list(ws.report.items()):
                c1, c2 = st.columns([6, 1])
                c1.write(f"**{item.title}**  \n<span style='color:#6f7782'>{item.section}</span>",
                         unsafe_allow_html=True)
                if c2.button("Remove", key=f"rep_rm_{key}", icon=":material/close:"):
                    del ws.report[key]
                    st.rerun()

        st.subheader("Export")
        c1, c2 = st.columns(2)
        c1.download_button("HTML report", data=lambda: report.build_html(ws).encode(),
                           file_name=f"{ui.slug(ws.project_name)}_report.html", mime="text/html",
                           icon=":material/description:", type="primary", width="stretch",
                           help="One file with interactive figures; opens in any browser, works offline.")
        c2.download_button("Everything (zip)", data=lambda: report.build_zip(ws),
                           file_name=f"{ui.slug(ws.project_name)}_results.zip", mime="application/zip",
                           icon=":material/folder_zip:", width="stretch",
                           help="Report, all tables (CSV + Excel), report figures as SVG and PDF, methods text.")

        st.subheader("Methods text")
        st.caption("Written from the analyses you ran in this project, with references. Copy it into your "
                   "manuscript and edit as needed.")
        md = report.methods_text(ws)
        with st.container(border=True):
            st.markdown(md)
        c1, c2, _ = st.columns([1, 1, 3])
        c1.download_button("Methods (Word-friendly text)", data=report.methods_plain(ws).encode(),
                           file_name="methods.txt", mime="text/plain", icon=":material/download:", key="rep_mtxt")
        c2.download_button("Methods (Markdown)", data=md.encode(), file_name="methods.md", mime="text/markdown",
                           icon=":material/download:", key="rep_mmd")
        with st.expander("Plain text to copy"):
            st.code(report.methods_plain(ws), language=None, wrap_lines=True)


MODULE = ReportExport(
    id="report",
    name="Report & export",
    category="Output",
    description="HTML report, tables (CSV/Excel), figures (SVG/PDF) and a ready-made methods paragraph.",
    icon=":material/description:",
    order=0,
)
