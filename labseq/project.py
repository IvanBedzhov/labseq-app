"""Save the whole analysis (data, results, gene lists, figures, style, page settings) to one file and open it again."""

from __future__ import annotations

import io
import zlib
from typing import Any

from labseq import __version__
from labseq.core.workspace import Workspace

MAGIC = b"IBLABSEQ-PROJECT\n"
EXT = ".iblabseq"


def _pickler():
    # cloudpickle keeps the figure-export functions (closures) of report items
    try:
        import cloudpickle
    except ImportError:  # shipped inside joblib
        from joblib.externals import cloudpickle
    return cloudpickle


def dump(ws: Workspace, widgets: dict[str, Any] | None = None) -> bytes:
    """The project as bytes (compressed). ``widgets``: page settings to restore with it."""
    cp = _pickler()
    state = {"version": __version__, "workspace": {k: v for k, v in ws.__dict__.items() if k != "cache"},
             "widgets": widgets or {}}
    return MAGIC + zlib.compress(cp.dumps(state), 6)


def load(ws: Workspace, data: bytes) -> dict[str, Any]:
    """Replace the current analysis with a saved one. Returns the saved page settings."""
    import pickle

    if not data.startswith(MAGIC):
        raise ValueError("This is not an IBlabSeq project file.")
    _pickler()  # make sure cloudpickle's reducers are importable
    try:
        state = pickle.load(io.BytesIO(zlib.decompress(data[len(MAGIC):])))
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"The project file could not be read ({e}).") from e
    saved = state["workspace"]
    for k, v in saved.items():
        setattr(ws, k, v)
    ws.cache = {}
    ws.note(f"project opened (saved with IBlabSeq {state.get('version', '?')})")
    return state.get("widgets", {})


def sidebar(ws: Workspace) -> None:  # pragma: no cover - UI
    import streamlit as st

    from labseq import ui

    with st.popover("Project", icon=":material/folder_open:", width="stretch"):
        st.caption("Everything in one file: data, sample sheet, comparisons, enrichment, gene lists, report "
                   "figures, figure style and page settings. Open it later to continue where you left off.")
        name = ui.slug(ws.project_name) or "analysis"
        st.download_button("Save project", data=lambda: dump(ws, ui.widget_values()),
                           file_name=f"{name}{EXT}", mime="application/octet-stream",
                           icon=":material/save:", key="proj_save_btn", width="stretch",
                           disabled=ws.counts is None)
        up = st.file_uploader("Open a project", type=[EXT.lstrip(".")], key="proj_file",
                              help="Only open project files that you or your colleagues saved.")
        if up is not None and st.button("Open project", key="proj_open_btn", icon=":material/upload:",
                                        width="stretch", type="primary"):
            try:
                widgets = load(ws, up.getvalue())
            except ValueError as e:
                st.error(str(e))
                return
            kept = st.session_state.setdefault("_kept_widgets", {})
            kept.clear()
            kept.update(widgets)
            st.toast(f"Opened '{ws.project_name}'", icon=":material/folder_open:")
            ui.open_page("overview")
