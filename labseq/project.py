"""Save the whole analysis (data, results, gene lists, figures, style, page settings) to one file and open it again."""

from __future__ import annotations

import io
import zlib
from pathlib import Path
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
    saved.setdefault("chrom", {})  # projects saved before chromatin support
    saved.setdefault("assay", "rna")
    for k, v in saved.items():
        setattr(ws, k, v)
    ws.cache = {}
    ws.note(f"project opened (saved with IBlabSeq {state.get('version', '?')})")
    return state.get("widgets", {})


def default_folder() -> Path:
    """Where projects are saved unless the user picks another folder (remembered in the user settings)."""
    from labseq import settings

    saved = settings.load().get("project_folder")
    return Path(saved).expanduser() if saved else Path.home() / "IBlabSeq projects"


def save_to(ws: Workspace, folder: str | Path, name: str, widgets: dict[str, Any] | None = None) -> Path:
    """Write the project into ``folder`` (created if needed) as ``name.iblabseq``. Returns the file's path."""
    folder = Path(str(folder).strip().strip('"').strip("'")).expanduser()
    if not str(folder):
        raise ValueError("Enter a folder.")
    name = (name or "analysis").strip()
    if name.endswith(EXT):
        name = name[: -len(EXT)]
    if not name or any(c in name for c in '/\\:*?"<>|'):
        raise ValueError("Use a file name without / \\ : * ? \" < > |.")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}{EXT}"
        path.write_bytes(dump(ws, widgets))
    except OSError as e:
        raise ValueError(f"Could not save in {folder} ({e.strerror or e}).") from e
    return path


def projects_in(folder: str | Path) -> list[Path]:
    """Project files in a folder, newest first."""
    try:
        f = Path(str(folder).strip()).expanduser()
        return sorted(f.glob(f"*{EXT}"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []


def _open(ws: Workspace, data: bytes) -> None:  # pragma: no cover - UI
    import streamlit as st

    from labseq import ui

    try:
        widgets = load(ws, data)
    except ValueError as e:
        st.error(str(e))
        return
    kept = st.session_state.setdefault("_kept_widgets", {})
    kept.clear()
    kept.update({k: v for k, v in widgets.items() if ui._settable(v) and not ui._READ_ONLY.search(k)})
    st.toast(f"Opened '{ws.project_name}'", icon=":material/folder_open:")
    ui.open_page("overview")


def sidebar(ws: Workspace) -> None:  # pragma: no cover - UI
    import streamlit as st

    from labseq import ui

    with st.popover("Project", icon=":material/folder_open:", width="stretch"):
        st.caption("Everything in one file: data, sample sheet, comparisons, enrichment, gene lists, report "
                   "figures, figure style and page settings. Open it later to continue where you left off.")
        from labseq import settings

        ss = st.session_state
        if "proj_folder" not in ss:
            ss["proj_folder"] = str(default_folder())
        if "proj_name" not in ss or not ss["proj_name"]:
            ss["proj_name"] = ui.slug(ws.project_name) or "analysis"
        folder = st.text_input("Folder", key="proj_folder",
                               help="Paste the path of any folder on this computer or a network drive, e.g. "
                                    "/Users/you/Documents/RNA-seq or C:\\Users\\you\\Documents. It is created if it "
                                    "does not exist, and remembered for next time.")
        name = st.text_input("File name", key="proj_name")
        if st.button("Save project", key="proj_save_btn", icon=":material/save:", width="stretch",
                     type="primary", disabled=ws.counts is None and not ws.chrom):
            try:
                path = save_to(ws, folder, name, ui.widget_values())
            except ValueError as e:
                st.error(str(e))
            else:
                settings.save(project_folder=str(path.parent))
                st.success(f"Saved to {path}", icon=":material/check:")
        st.download_button("Download a copy instead", data=lambda: dump(ws, ui.widget_values()),
                           file_name=f"{ui.slug(name) or 'analysis'}{EXT}", mime="application/octet-stream",
                           icon=":material/download:", key="proj_dl_btn", width="stretch",
                           disabled=ws.counts is None and not ws.chrom, help="Saves through the browser, into your Downloads folder.")
        st.divider()
        found = projects_in(folder)
        if found:
            pick = st.selectbox("Open a project from this folder", found, key="proj_pick",
                                format_func=lambda p: p.name)
            if st.button("Open", key="proj_open_folder", icon=":material/folder_open:", width="stretch"):
                try:
                    data = Path(pick).read_bytes()
                except OSError as e:
                    st.error(f"Could not read {pick} ({e.strerror or e}).")
                else:
                    _open(ws, data)
        up = st.file_uploader("Or open a project file", type=[EXT.lstrip(".")], key="proj_file",
                              help="Only open project files that you or your colleagues saved.")
        if up is not None and st.button("Open project", key="proj_open_btn", icon=":material/upload:",
                                        width="stretch", type="primary"):
            _open(ws, up.getvalue())
