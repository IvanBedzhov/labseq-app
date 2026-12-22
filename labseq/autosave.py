"""Automatic saving: the analysis is written to a recovery file on this computer shortly after something changed, so
a crash, Quit or closed window loses nothing. The start page lists these files and the projects saved lately.

One recovery file per analysis in ``~/.labseq/autosave`` (the newest :data:`KEEP` stay), next to a small .json that
says what is in it. The user's own project files are never touched.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from labseq import settings
from labseq.core.workspace import Workspace
from labseq.paths import user_dir

KEEP = 5  # recovery files kept
RECENT = 8  # projects remembered
PAUSE = 20.0  # seconds from a change to the save, so that a series of clicks is saved once
_state: dict[str, Any] = {"seen": {}, "job": None, "due": 0.0, "took": 0.0, "last": None, "error": ""}
_lock = threading.Lock()  # guards _state
_writing = threading.Lock()  # one save at a time
_wake = threading.Event()


@dataclass
class Entry:
    path: Path
    name: str
    about: str
    when: float
    auto: bool


def folder() -> Path:
    p = user_dir() / "autosave"
    p.mkdir(parents=True, exist_ok=True)
    return p


def enabled() -> bool:
    return bool(settings.load().get("autosave", True))


def about(ws: Workspace) -> str:
    """What an analysis holds, in one line."""
    out = []
    if ws.counts is not None:
        out.append(f"RNA-seq ({ws.counts.counts.shape[1]} samples)")
    for d, cd in ws.chrom.items():
        n = f"{cd.n_cells:,} cells" if getattr(cd, "assay", "") == "scrna" else f"{len(cd.samples)} samples"
        out.append(f"{ws.dataset_label(d)} ({n})")
    n = sum(len(v) for k, v in ws.results.items() if k.split("@")[0] in ("de", "cde", "scde"))
    if n:
        out.append(f"{n} comparison{'s' if n > 1 else ''}")
    return ", ".join(out)


def _signature(ws: Workspace) -> tuple:
    return (len(ws.log), ws.log[-1] if ws.log else "", tuple((k, tuple(v)) for k, v in ws.results.items() if v),
            tuple(ws.report), tuple(sorted(ws.excluded)), tuple(ws.chrom), ws.project_name)


def snapshot(ws: Workspace) -> Workspace:
    """A copy that later clicks don't change while it is being written (tables are shared, not copied)."""
    s = Workspace()
    for k, v in ws.__dict__.items():
        if k == "cache":
            continue
        if k == "results":
            v = {a: dict(b) for a, b in v.items()}
        elif isinstance(v, (dict, list, set)):
            v = v.copy()
        setattr(s, k, v)
    return s


def watch(ws: Workspace, widgets: dict[str, Any] | None = None) -> bool:
    """After every page: plan a save when the analysis changed. Returns whether one was planned."""
    if (ws.counts is None and not ws.chrom) or not enabled():
        return False
    ws.ui.setdefault("autosave_id", uuid.uuid4().hex[:12])
    sig, aid = _signature(ws), ws.ui["autosave_id"]
    with _lock:
        if _state["seen"].get(aid) == sig:
            return False
        _state["seen"][aid] = sig
        # a large analysis takes long to write: then save less often
        _state["due"] = time.time() + max(PAUSE, 10 * _state["took"])
        _state["job"] = (aid, snapshot(ws), dict(widgets or {}))
        if _state.get("thread") is None or not _state["thread"].is_alive():
            _state["thread"] = threading.Thread(target=_loop, daemon=True, name="autosave")
            _state["thread"].start()
    _wake.set()
    return True


def _loop() -> None:
    while True:
        _wake.wait()
        with _lock:
            left = _state["due"] - time.time() if _state["job"] else None
            if left is None:
                _wake.clear()
                continue
        if left > 0:
            time.sleep(min(left, 1.0))
            continue
        flush()


def flush() -> bool:
    """Write the planned save now (also called before the app ends). Returns whether something was written."""
    with _writing:
        with _lock:
            job, _state["job"] = _state["job"], None
        if job is None:
            return False
        aid, ws, widgets = job
        t0 = time.time()
        try:
            _write(aid, ws, widgets)
        except Exception as e:  # noqa: BLE001 - saving in the background must never disturb the analysis
            with _lock:
                _state["error"] = f"{type(e).__name__}: {e}"
                _state["seen"].pop(aid, None)
            return False
        with _lock:
            _state.update(took=time.time() - t0, last=time.time(), error="")
        return True


def _write(aid: str, ws: Workspace, widgets: dict[str, Any]) -> Path:
    from labseq import project

    d = folder()
    path = d / f"{aid}{project.EXT}"
    old = path.stat().st_size if path.exists() else 0
    if shutil.disk_usage(d).free < 2 * old + 500_000_000:
        raise OSError("less than 0.5 GB of disk space left")
    tmp = path.with_suffix(".part")
    try:
        with open(tmp, "wb") as f:
            project.dump_to(f, ws, widgets, level=1)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    path.with_suffix(".json").write_text(json.dumps(
        {"name": ws.project_name, "about": about(ws), "when": time.time()}), encoding="utf-8")
    for p in sorted(d.glob(f"*{project.EXT}"), key=lambda p: p.stat().st_mtime, reverse=True)[KEEP:]:
        forget(p)
    return path


def forget(path: Path) -> None:
    """Delete one recovery file (only ever a file of the autosave folder)."""
    if Path(path).parent == folder():
        for p in (Path(path), Path(path).with_suffix(".json")):
            p.unlink(missing_ok=True)


def status() -> str:
    """One line for the Project panel."""
    if not enabled():
        return "Automatic saving is off."
    with _lock:
        err, last, job = _state["error"], _state["last"], _state["job"]
    if err:
        return f":orange[Automatic saving did not work ({err}).] Save the project yourself."
    if job is not None:
        return "Changes are saved automatically in a moment."
    return f"Saved automatically at {datetime.fromtimestamp(last):%H:%M}." if last else \
        "Your work is saved automatically on this computer."


def quit_note() -> str:
    return "Your work is saved automatically: open it again from the start page." if enabled() else \
        "Results that are not saved in a project are lost."


# ------------------------------------------------------------------ recent projects
def remember(path: str | Path, ws: Workspace) -> None:
    """A project file was saved or opened: list it on the start page. It holds everything, so the recovery file goes
    and the next one is written after the next change."""
    from labseq.project import EXT

    path = str(Path(path).resolve())
    aid = ws.ui.setdefault("autosave_id", uuid.uuid4().hex[:12])
    with _writing, _lock:
        _state["seen"][aid] = _signature(ws)
        if _state["job"] and _state["job"][0] == aid:
            _state["job"] = None
        forget(folder() / f"{aid}{EXT}")
    old = [r for r in settings.load().get("recent_projects", []) if isinstance(r, dict) and r.get("path") != path]
    settings.save(recent_projects=[{"path": path, "name": ws.project_name, "about": about(ws), "when": time.time()},
                                   *old][:RECENT])


def entries() -> list[Entry]:
    """What can be opened again, newest first: work not saved as a project (recovery files) and the projects saved or
    opened lately that still exist."""
    from labseq import project

    out = []
    for p in folder().glob(f"*{project.EXT}"):
        try:
            m = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            out.append(Entry(p, str(m["name"]), str(m["about"]), float(m["when"]), True))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for r in settings.load().get("recent_projects", []):
        try:
            if Path(r["path"]).is_file():
                out.append(Entry(Path(r["path"]), Path(r["path"]).stem, str(r.get("about", "")), float(r["when"]), False))
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return sorted(out, key=lambda e: e.when, reverse=True)


def ago(when: float) -> str:
    t, now = datetime.fromtimestamp(when), datetime.now()
    days = (now.date() - t.date()).days
    day = "today" if days == 0 else "yesterday" if days == 1 else f"{t:%d %b %Y}"
    return f"{day}, {t:%H:%M}"


def start_panel(ws: Workspace, key: str = "start") -> None:
    """"Continue where you left off": one row per entry with Open."""
    import streamlit as st

    from labseq import project

    items = entries() if ws.counts is None and not ws.chrom else []
    if not items:
        return
    st.subheader("Continue where you left off")
    for i, e in enumerate(items[:6]):
        with st.container(border=True):
            c = st.columns([6, 1, 1] if e.auto else [6, 2], vertical_alignment="center")
            c[0].markdown(f"**{project.plain(e.name)}** · {ago(e.when)}  \n:gray[{project.plain(e.about)}]")
            c[0].caption("Saved automatically; not in a project file" if e.auto else str(e.path))
            if c[1].button("Open", key=f"{key}_open_{i}", icon=":material/folder_open:", width="stretch",
                           type="primary" if i == 0 else "secondary"):
                project.open_path(ws, e.path, remember=not e.auto)
            if e.auto and c[2].button("Delete", key=f"{key}_del_{i}", icon=":material/delete:", width="stretch",
                                      help="Deletes this automatic copy from this computer."):
                forget(e.path)
                st.rerun()
