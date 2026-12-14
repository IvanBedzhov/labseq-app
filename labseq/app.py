"""The Streamlit app. Started by ``labseq`` via ``labseq/gui/streamlit_app.py``."""

from __future__ import annotations

import streamlit as st

from labseq import __version__, views
from labseq import style as figure_style
from labseq.core.registry import CATEGORIES, Module, discover_modules
from labseq.core.workspace import Workspace


@st.cache_resource
def workspace() -> Workspace:
    """One workspace per app process: survives page reloads (the app is single-user and local)."""
    return Workspace()


@st.cache_resource
def modules() -> list[Module]:
    return discover_modules()


def library_page(mods: list[Module], ws: Workspace) -> None:
    st.title("Module library")
    st.write("Each analysis is a module. New ones can be added without changing the rest of the app.")
    for cat in [*CATEGORIES, *sorted({m.category for m in mods} - set(CATEGORIES))]:
        items = [m for m in mods if m.category == cat]
        if not items:
            continue
        st.subheader(cat)
        for m in items:
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"{m.icon} **{m.name}**" + ("" if m.builtin else "  ·  _plugin_"))
                c1.caption(m.description)
                missing = m.missing(ws)
                c2.write(":green[Ready]" if not missing else ":gray[Needs " + ", ".join(missing) + "]")
    with st.container(border=True):
        st.markdown("**Need something else?** Coming next: ChIP / CUT&RUN and ATAC peaks, single cell, "
                    "TF and pathway activity (decoupler), GREAT.")


def main() -> None:
    st.set_page_config(page_title="LabSeq", page_icon=":material/biotech:", layout="wide")
    ws = workspace()
    mods = modules()
    figure_style.use(ws.style)
    if ws.samples is not None:
        ws.style.assign_levels(ws.factor_levels())  # same colour per group in every plot

    def page_for(m: Module):
        return st.Page(lambda m=m: m.render(ws), title=m.name, icon=m.icon, url_path=m.id,
                       default=m.id == "import")

    sections: dict[str, list] = {}
    for m in mods:
        sections.setdefault(m.category, []).append(page_for(m))
    sections.setdefault("Output", []).append(
        st.Page(lambda: library_page(mods, ws), title="Module library", icon=":material/extension:",
                url_path="modules"))
    nav = st.navigation(sections)

    with st.sidebar:
        if ws.counts is not None:
            st.caption(f"**Data:** {ws.counts.counts.shape[1]} samples · {ws.counts.counts.shape[0]:,} genes")
            n_de = len(ws.store("de"))
            if n_de:
                st.caption(f"**Comparisons:** {n_de}")
        views.sidebar(ws)
        st.caption(f"LabSeq {__version__}")
    nav.run()

