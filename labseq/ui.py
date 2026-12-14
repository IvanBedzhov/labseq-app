"""Shared Streamlit widgets used by modules."""

from __future__ import annotations

import io
import re
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from labseq.core.registry import DATA_KINDS, Module
from labseq.core.workspace import ReportItem, Workspace


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "figure"


def needs(ws: Workspace, module: Module) -> bool:
    """Show what is missing before a module can run. Returns True when ready."""
    missing = module.missing(ws)
    if not missing:
        return True
    st.info("This step needs " + " and ".join(DATA_KINDS.get(k, k) for k in missing) + " first.",
            icon=":material/info:")
    return False


def figure(ws: Workspace, key: str, fig: Any, static: Callable[[], Any] | None = None,
           section: str = "", title: str = "", caption: str = "") -> None:
    """Show an interactive figure with download (SVG/PDF/PNG) and 'add to report' controls."""
    st.plotly_chart(fig, key=f"plot_{key}", config={"displaylogo": False,
                                                    "toImageButtonOptions": {"format": "svg", "filename": slug(title or key)}})
    if caption:
        st.caption(caption)
    cols = st.columns([1, 1, 1, 2, 3])
    name = slug(title or key)
    if static is not None:
        from labseq.static_plots import to_bytes

        for col, fmt, mime in ((cols[0], "svg", "image/svg+xml"), (cols[1], "pdf", "application/pdf"),
                               (cols[2], "png", "image/png")):
            col.download_button(fmt.upper(), data=lambda f=fmt: to_bytes(static(), f), file_name=f"{name}.{fmt}",
                                mime=mime, key=f"dl_{fmt}_{key}", icon=":material/download:", width="stretch")
    in_report = key in ws.report
    if cols[3].button("In report" if in_report else "Add to report", key=f"rep_{key}", disabled=in_report,
                      icon=":material/check:" if in_report else ":material/add:", width="stretch"):
        ws.add_to_report(key, ReportItem(section=section, title=title or key, figure=fig, static=static,
                                         text=caption))
        st.rerun()


def table_download(df: pd.DataFrame, name: str, key: str, index: bool = True) -> None:
    c1, c2, _ = st.columns([1, 1, 5])
    c1.download_button("CSV", data=lambda: df.to_csv(index=index).encode(), file_name=f"{slug(name)}.csv",
                       mime="text/csv", key=f"csv_{key}", icon=":material/download:", width="stretch")

    def _xlsx() -> bytes:
        buf = io.BytesIO()
        df.to_excel(buf, index=index, sheet_name=slug(name)[:31])
        return buf.getvalue()

    c2.download_button("Excel", data=_xlsx, file_name=f"{slug(name)}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key=f"xlsx_{key}", icon=":material/download:", width="stretch")


def gene_set_picker(key: str) -> tuple[str, dict[str, list[str]]] | None:
    """Pick gene sets: an Enrichr library (downloaded once, then cached) or a GMT file."""
    from labseq.analysis import enrichment as E
    from labseq.core.io import InputError, read_gmt

    src = st.radio("Gene sets", ["Enrichr library (GO, KEGG, Reactome, Hallmark…)", "My own GMT file"],
                   key=f"{key}_src", horizontal=True)
    if src.startswith("My own"):
        up = st.file_uploader("GMT file", type=["gmt", "txt", "gz"], key=f"{key}_gmt")
        if up is None:
            return None
        try:
            return up.name, read_gmt(up.getvalue())
        except InputError as e:
            st.error(str(e))
            return None
    c1, c2 = st.columns([1, 3])
    organism = c1.selectbox("Organism", E.ORGANISMS, key=f"{key}_org",
                            help="Mouse genes are matched to the (upper-case) symbols Enrichr uses.")
    libs = E.available_libraries("Human" if organism == "Mouse" else organism)
    default = next((x for x in libs if x.startswith("GO_Biological_Process")), libs[0])
    lib = c2.selectbox("Library", libs, index=libs.index(default), key=f"{key}_lib",
                       help="Downloaded from Enrichr the first time, then kept on this computer.")
    if not st.session_state.get(f"{key}_loaded") == (organism, lib):
        if st.button("Load gene sets", key=f"{key}_load", icon=":material/cloud_download:"):
            try:
                with st.spinner(f"Getting {lib}…"):
                    E.load_library(lib, "Human" if organism == "Mouse" else organism)
                st.session_state[f"{key}_loaded"] = (organism, lib)
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))
        return None
    return lib, E.load_library(lib, "Human" if organism == "Mouse" else organism)


def pick_result(ws: Workspace, kind: str, label: str, key: str) -> Any:
    store = ws.store(kind)
    names = list(store)
    if not names:
        return None
    name = st.selectbox(label, names, index=len(names) - 1, key=key)
    return store[name]
