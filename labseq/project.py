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


class _Deflate:
    """A file to pickle into that compresses on the way, so that a large project is not held in memory twice."""

    def __init__(self, out, level: int):
        self.out, self.z = out, zlib.compressobj(level)

    def write(self, data) -> int:
        raw = data.raw() if hasattr(data, "raw") else memoryview(data)  # large arrays come as a PickleBuffer
        self.out.write(self.z.compress(raw))
        return raw.nbytes

    def close(self) -> None:
        self.out.write(self.z.flush())


class _Inflate(io.RawIOBase):
    """The reverse: a file to unpickle from."""

    def __init__(self, src):
        self.src, self.z, self.left = src, zlib.decompressobj(), b""

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while not self.left:
            raw = self.z.unconsumed_tail or self.src.read(1 << 20)
            if not raw:
                if not self.z.eof:
                    raise ValueError("the file is incomplete")
                return 0
            self.left = self.z.decompress(raw, 1 << 22)
        n = min(len(b), len(self.left))
        b[:n], self.left = self.left[:n], self.left[n:]
        return n


def dump(ws: Workspace, widgets: dict[str, Any] | None = None) -> bytes:
    """The project as bytes (compressed). ``widgets``: page settings to restore with it."""
    buf = io.BytesIO()
    dump_to(buf, ws, widgets)
    return buf.getvalue()


def dump_to(out, ws: Workspace, widgets: dict[str, Any] | None = None, level: int = 6) -> None:
    """Write the project to an open file."""
    cp = _pickler()
    wsd = {k: v for k, v in ws.__dict__.items() if k != "cache"}
    rep = (ws.te or {}).get("rep")
    if rep is not None and str(rep.source).endswith(", UCSC)"):  # built-in RepeatMasker: kept by name, not copied
        wsd["te"] = {**ws.te, "rep": {"builtin": rep.build}}
    state = {"version": __version__, "workspace": wsd, "widgets": widgets or {}}
    out.write(MAGIC)
    z = _Deflate(out, level)
    cp.dump(state, z)
    z.close()


def load(ws: Workspace, data: bytes | Path) -> dict[str, Any]:
    """Replace the current analysis with a saved one. Returns the saved page settings."""
    import pickle

    _pickler()  # make sure cloudpickle's reducers are importable
    try:
        with (open(data, "rb") if isinstance(data, Path) else io.BytesIO(data)) as f:
            if f.read(len(MAGIC)) != MAGIC:
                raise ValueError("this is not an IBlabSeq project file")
            state = pickle.load(io.BufferedReader(_Inflate(f), 1 << 20))
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"The project file could not be read ({e}).") from e
    saved = state["workspace"]
    saved.setdefault("chrom", {})  # projects saved before chromatin support
    saved.setdefault("assay", "rna")
    saved.setdefault("active", {})
    saved.setdefault("te", {})
    rep = saved["te"].get("rep")
    if isinstance(rep, dict):  # built-in RepeatMasker: from the local cache when there
        from labseq.core import repeats as RP

        saved["te"] = dict(saved["te"])
        saved["te"]["rep"] = RP.builtin(rep["builtin"]) if RP.have(rep.get("builtin", "")) else None
        if saved["te"]["rep"] is None:
            saved["te"].pop("rep")
    for k, v in saved.items():
        setattr(ws, k, v)
    ws.cache = {}
    old = [k for k, v in ws.chrom.items() if Path(str(getattr(v, "path", ""))).name.startswith("made_up_embryo")]  # the example of 0.12.0
    for k in old:
        ws.drop_chrom(k)
        ws.active = {a: d for a, d in ws.active.items() if d != k}
    ws.ui = {**ws.ui, "old_example": bool(old)}
    ws.note(f"project opened (saved with IBlabSeq {state.get('version', '?')})")
    return state.get("widgets", {})


def default_folder() -> Path:
    """Where projects are saved unless the user picks another folder (remembered in the user settings)."""
    from labseq import settings

    saved = str(settings.load().get("project_folder") or "").strip()
    if saved and Path(saved).expanduser().is_absolute():
        return Path(saved).expanduser()
    docs = Path.home() / "Documents"
    return (docs if docs.is_dir() else Path.home()) / "IBlabSeq"


def clean_folder(folder: str | Path) -> Path:
    """The folder the user typed: quotes and spaces removed, ~ expanded; empty means the default folder.

    A relative path is refused: inside the app it would point into the app itself, which is read-only."""
    text = str(folder or "").strip().strip('"').strip("'").strip()
    if not text:
        return default_folder()
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError(f"'{text}' is not a full folder path. Use a path that starts with / on a Mac "
                         r"(for example /Users/you/Documents) or with a drive letter on Windows (C:\Users\you"
                         r"\Documents), or press Browse to pick a folder.")
    return path


def pick_folder(start: str | Path | None = None, prompt: str = "Folder for IBlabSeq projects") -> str | None:
    """Open the computer's own folder picker (macOS, Windows, or Linux with zenity). Returns the chosen path,
    or None when it was cancelled or no picker is available."""
    import shutil
    import subprocess
    import sys

    start = str(start or default_folder())
    try:
        if sys.platform == "darwin":
            script = (f'set p to POSIX path of (choose folder with prompt "{prompt}"'
                      + (f' default location (POSIX file "{start}")' if Path(start).is_dir() else "") + ")")
            out = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=600)
        elif sys.platform == "win32":
            ps = ("Add-Type -AssemblyName System.Windows.Forms;$d=New-Object System.Windows.Forms.FolderBrowserDialog;"
                  f"$d.Description='{prompt}';$d.ShowNewFolderButton=$true;"
                  "if($d.ShowDialog() -eq 'OK'){Write-Output $d.SelectedPath}")
            out = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, text=True,
                                 timeout=600, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        elif shutil.which("zenity"):
            out = subprocess.run(["zenity", "--file-selection", "--directory", f"--title={prompt}",
                                  f"--filename={start}/"], capture_output=True, text=True, timeout=600)
        elif shutil.which("kdialog"):
            out = subprocess.run(["kdialog", "--getexistingdirectory", start, "--title", prompt],
                                 capture_output=True, text=True, timeout=600)
        else:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    path = out.stdout.strip()
    return path.rstrip("/\\") or path if out.returncode == 0 and path else None


def pick_file(start: str | Path | None = None, prompt: str = "File to add") -> str | None:
    """Open the computer's own file picker. Returns the chosen file's path, or None."""
    import shutil
    import subprocess
    import sys

    start = str(start or Path.home())
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["osascript", "-e", f'set p to POSIX path of (choose file with prompt "{prompt}")'],
                                 capture_output=True, text=True, timeout=600)
        elif sys.platform == "win32":
            ps = ("Add-Type -AssemblyName System.Windows.Forms;$d=New-Object System.Windows.Forms.OpenFileDialog;"
                  f"$d.Title='{prompt}';if($d.ShowDialog() -eq 'OK'){{Write-Output $d.FileName}}")
            out = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, text=True,
                                 timeout=600, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        elif shutil.which("zenity"):
            out = subprocess.run(["zenity", "--file-selection", f"--title={prompt}", f"--filename={start}/"],
                                 capture_output=True, text=True, timeout=600)
        elif shutil.which("kdialog"):
            out = subprocess.run(["kdialog", "--getopenfilename", start, "--title", prompt],
                                 capture_output=True, text=True, timeout=600)
        else:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    path = out.stdout.strip()
    return path if out.returncode == 0 and path else None


def can_pick_folder() -> bool:
    import shutil
    import sys

    return sys.platform in ("darwin", "win32") or bool(shutil.which("zenity") or shutil.which("kdialog"))


def save_to(ws: Workspace, folder: str | Path, name: str, widgets: dict[str, Any] | None = None) -> Path:
    """Write the project into ``folder`` (created if needed) as ``name.iblabseq``. Returns the file's path."""
    folder = clean_folder(folder)
    name = (name or "analysis").strip()
    if name.endswith(EXT):
        name = name[: -len(EXT)]
    if not name or any(c in name for c in '/\\:*?"<>|'):
        raise ValueError("Use a file name without / \\ : * ? \" < > |.")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}{EXT}"
        tmp = folder / f".{name}.part"  # an interrupted save must not destroy the earlier file
        try:
            with open(tmp, "wb") as f:
                dump_to(f, ws, widgets)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError as e:
        raise ValueError(f"Could not save in {folder} ({e.strerror or e}).") from e
    return path


def projects_in(folder: str | Path) -> list[Path]:
    """Project files in a folder, newest first."""
    try:
        f = clean_folder(folder)
        return sorted(f.glob(f"*{EXT}"), key=lambda p: p.stat().st_mtime, reverse=True)
    except (OSError, ValueError):
        return []


def plain(text: str) -> str:
    """Text shown as it is (no Markdown, links or colours): names come from project files."""
    import re

    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>:$~])", r"\\\1", str(text))


def open_path(ws: Workspace, path: str | Path, remember: bool = True) -> None:  # pragma: no cover - UI
    """Open a project file from this computer and list it under the recent projects."""
    import streamlit as st

    from labseq import autosave

    if not Path(path).is_file():
        st.error(f"{path} is no longer there.")
        return
    _open(ws, Path(path), after=(lambda: autosave.remember(path, ws)) if remember else None)


def _open(ws: Workspace, data: bytes | Path, after=None) -> None:  # pragma: no cover - UI
    import streamlit as st

    from labseq import ui

    try:
        widgets = load(ws, data)
    except ValueError as e:
        st.error(str(e))
        return
    if after is not None:
        after()
    kept = st.session_state.setdefault("_kept_widgets", {})
    kept.clear()
    kept.update({k: v for k, v in widgets.items() if ui._settable(v) and not ui._READ_ONLY.search(k)})
    st.toast(f"Opened '{ws.project_name}'", icon=":material/folder_open:")
    home = "sc_import" if ws.assay == "scrna" else "overview"
    if home not in ui.PAGES:  # the project belongs to another assay than the one shown now
        st.session_state["_open_page"] = home
        st.rerun()
    ui.open_page(home)


def sidebar(ws: Workspace) -> None:  # pragma: no cover - UI
    import streamlit as st

    from labseq import ui

    with st.popover("Project", icon=":material/folder_open:", width="stretch"):
        st.caption("Everything in one file: data, sample sheet, comparisons, enrichment, gene lists, report "
                   "figures, figure style and page settings. Open it later to continue where you left off.")
        from labseq import autosave, settings

        on = st.toggle("Save my work automatically", autosave.enabled(), key="proj_autosave",
                       help="A copy on this computer shortly after every change. The start page offers it when "
                            "IBlabSeq was closed or stopped before you saved.")
        if on != autosave.enabled():
            settings.save(autosave=on)
        st.caption(autosave.status())
        ss = st.session_state
        if not str(ss.get("proj_folder") or "").strip():
            ss["proj_folder"] = str(default_folder())

        def _browse() -> None:
            chosen = pick_folder(ss.get("proj_folder"))
            if chosen:
                ss["proj_folder"] = chosen
        if "proj_name" not in ss or not ss["proj_name"]:
            ss["proj_name"] = ui.slug(ws.project_name) or "analysis"
        fc = st.columns([3, 1], vertical_alignment="bottom")
        folder = fc[0].text_input("Folder", key="proj_folder",
                                  help="A full folder path on this computer or a network drive, e.g. "
                                       "/Users/you/Documents/RNA-seq or C:\\Users\\you\\Documents. It is created "
                                       "if it does not exist, and remembered for next time.")
        fc[1].button("Browse…", key="proj_browse", on_click=_browse, width="stretch", disabled=not can_pick_folder(),
                     help="Pick the folder with your computer's own folder window.")
        name = st.text_input("File name", key="proj_name")
        if st.button("Save project", key="proj_save_btn", icon=":material/save:", width="stretch",
                     type="primary", disabled=ws.counts is None and not ws.chrom):
            try:
                path = save_to(ws, folder, name, ui.widget_values())
            except ValueError as e:
                st.error(str(e))
            else:
                settings.save(project_folder=str(path.parent))
                autosave.remember(path, ws)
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
                open_path(ws, pick)
        recent = [e for e in autosave.entries() if e.path not in found]
        if recent:
            e = st.selectbox("Recent work", recent, key="proj_recent",
                             format_func=lambda e: f"{e.name}, {autosave.ago(e.when)}"
                             + (" (automatic copy)" if e.auto else ""))
            if st.button("Open this one", key="proj_open_recent", icon=":material/history:", width="stretch"):
                open_path(ws, e.path, remember=not e.auto)
        up = st.file_uploader("Or open a project file", type=[EXT.lstrip(".")], key="proj_file",
                              help="Only open project files that you or your colleagues saved.")
        if up is not None and st.button("Open project", key="proj_open_btn", icon=":material/upload:",
                                        width="stretch", type="primary"):
            _open(ws, up.getvalue())
