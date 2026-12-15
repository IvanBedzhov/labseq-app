"""The Streamlit app. Started by ``iblabseq`` (or ``labseq``) via ``labseq/gui/streamlit_app.py``."""

from __future__ import annotations

import streamlit as st

from labseq import __version__, settings, ui, views
from labseq import style as figure_style
from labseq.core.registry import CATEGORIES, Module, discover_modules
from labseq.core.workspace import Workspace
from labseq.settings import APP_NAME

PRIMARY = "#2f6fb0"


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
        st.markdown("**Coming next:** ChIP / CUT&RUN and ATAC peaks, single cell, GREAT, and splicing / isoform "
                    "analysis once salmon transcript or rMATS outputs are part of your runs.")


def apply_theme(name: str) -> bool:
    """Set Streamlit's colours for the chosen theme. Returns True if they changed (the page must reload)."""
    from streamlit import config

    figure_style.set_theme(name)
    base = "light" if name == "light" else "dark"
    if config.get_option("theme.base") != base:
        config.set_option("theme.base", base)
        config.set_option("theme.primaryColor", PRIMARY if base == "light" else "#6aa5e6")
        return True
    return False


def theme_picker() -> None:
    cur = figure_style.theme()
    pick = st.segmented_control("Theme", list(figure_style.THEMES), default=cur, key="app_theme",
                                format_func=lambda t: {"light": "Light", "dark_white_plots": "Dark · white plots",
                                                       "dark": "Dark"}[t],
                                help="Dark · white plots keeps plots and heatmaps on white, as they will be "
                                     "published. Exports are always on white.")
    if pick and pick != cur:
        settings.save(theme=pick)
        apply_theme(pick)
        st.rerun()


def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon=":material/biotech:", layout="wide")
    if "app_theme_loaded" not in st.session_state:
        st.session_state["app_theme_loaded"] = True
        if apply_theme(settings.load().get("theme", "light")):
            st.rerun()
    else:
        # the picker's new value is already in session_state when this run starts
        name = st.session_state.get("app_theme") or figure_style.theme()
        if apply_theme(name):
            settings.save(theme=name)
            st.rerun()
    ws = workspace()
    mods = modules()
    figure_style.use(ws.style)
    if ws.samples is not None:
        ws.style.assign_levels(ws.factor_levels())  # same colour per group in every plot

    def page_for(m: Module):
        page = st.Page(lambda m=m: m.render(ws), title=m.name, icon=m.icon, url_path=m.id,
                       default=m.id == "import")
        ui.PAGES[m.id] = page
        return page

    sections: dict[str, list] = {}
    for m in mods:
        sections.setdefault(m.category, []).append(page_for(m))
    sections.setdefault("Output", []).append(
        st.Page(lambda: library_page(mods, ws), title="Module library", icon=":material/extension:",
                url_path="modules"))
    nav = st.navigation(sections)

    with st.sidebar:
        st.markdown(f"### :material/biotech: {APP_NAME}")
        if ws.counts is not None:
            n = ws.counts.counts.shape[1]
            ex = len(ws.excluded)
            st.caption(f"**Data:** {n - ex} samples" + (f" ({ex} excluded)" if ex else "")
                       + f" · {ws.counts.counts.shape[0]:,} genes")
            n_de = len(ws.store("de"))
            if n_de:
                st.caption(f"**Comparisons:** {n_de}")
        views.sidebar(ws)
        theme_picker()
        st.caption(f"{APP_NAME} {__version__}")
    ui.remember_widgets(restore=True)
    nav.run()
    ui.remember_widgets(restore=False)
