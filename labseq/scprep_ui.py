"""Shared parts of the general single-cell pages: the Scanpy add-on, views, and the results kept with the dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from labseq import addons, ui
from labseq import scui as SU
from labseq.analysis import sc_prepare as P
from labseq.core import singlecell as C

FILE_VIEW = "The file's own"


def kept(sd: C.SCData) -> dict:
    """Results of these pages, saved with the dataset (and the project)."""
    return sd.__dict__.setdefault("prep", {})


def analysed(sd: C.SCData) -> bool:
    """The file comes with its own map or cell types (a facility file), not raw counts only. Maps made here don't count."""
    made = {k for v in P.views(sd) for k in (v.umap, v.pcs)}
    return any(k not in made for k in sd.embeddings) or sd.roles.get("celltype") not in (None, "all_cells")


def group_choices(sd: C.SCData, most: int = 60) -> list[str]:
    """Columns that hold cell types or clusters, the most useful first: names given here, the file's cell types, then clusters made
    here (lowest resolution first), then the rest. The QC column is left out."""
    qc = kept(sd).get("column")
    have = [c for c in SU.groupings(sd, most, 2) if c != qc]
    named = [c for c in have if str(c).endswith(" named")][::-1]
    made = [c for v in P.views(sd)[::-1] for c in v.clusters.values() if c in have]
    first = named + (["celltype"] if "celltype" in have else []) + made
    return list(dict.fromkeys(first + have))


def needs_scanpy(what: str = "This step") -> bool:
    """True when Scanpy can be used; otherwise a box to install it (once), with progress, and False."""
    if addons.available("scanpy"):
        return True
    a = addons.ADDONS["scanpy"]
    s = addons.status("scanpy")
    with st.container(border=True):
        st.markdown(f"**{what} uses Scanpy**, an add-on that is installed once (about {a.download_mb} MB to download, {a.disk_mb} MB on disk). "
                    "Bulk RNA-seq and the other pages never need it, so it is not part of every copy of IBlabSeq.")
        st.caption("After installing, IBlabSeq prepares the clustering code once (about 3 minutes). Only this first time, the first "
                   "clustering therefore takes a few minutes longer; after that a map of 20,000 cells takes about a quarter of a minute.")
        ok, why = addons.can_install()
        if not ok:
            st.warning(why, icon=":material/block:")
            return False
        if s["state"] == "running":
            _install_progress()
        elif s["state"] == "done":
            st.rerun()
        else:
            if s["state"] == "failed":
                st.error(s["text"], icon=":material/wifi_off:" if "internet" in s["text"].lower() else ":material/error:")
            if st.button("Install Scanpy", type="primary", icon=":material/download:", key="install_scanpy"):
                addons.install("scanpy")
                st.rerun()
    return False


@st.fragment(run_every=1.0)
def _install_progress() -> None:
    s = addons.status("scanpy")
    st.progress(float(s["progress"]), text=s["text"].capitalize() + "…")
    if s["state"] != "running":
        st.rerun(scope="app")


def pick_view(sd: C.SCData, k: str, label: str = "View", box=st, own: bool = True) -> P.View | None:
    """A select box of the views made here (and the file's own). Returns the view, or None for the file's own."""
    names = ([FILE_VIEW] if own else []) + [v.name for v in P.views(sd)]
    if not names:
        return None
    pick = box.selectbox(label, names, index=len(names) - 1, key=k, help="A view is one version of the cells with its own map and clusters, "
                         "made on Clusters & UMAP. The file's own map and labels are never changed.")
    return P.view(sd, pick) if pick != FILE_VIEW else None


def view_how(vw: P.View | None, color: str, extra: str = "") -> str:
    """How to read a map of a view."""
    if vw is None:
        return f"Each dot is one cell, its colour shows {color}. Neighbours on the map have similar RNA; the distance between far groups means little. {extra}".strip()
    corr = f", corrected for {vw.settings['batch_used']} with Harmony" if vw.settings.get("batch_used") and vw.settings.get("correct") == "harmony" else ""
    return (f"Each dot is one cell, its colour shows {color}. Neighbours on the map have similar RNA; the distance between far groups means little. "
            f"Map of the view '{vw.name}' made here ({int(vw.cells.sum()):,} cells{corr}); the file's own map is unchanged. {extra}").strip()


def map_args(vw: P.View, size: float = 1.0) -> dict[str, Any]:
    return {"emb": vw.umap, "by": None, "equal": False, "name": f"UMAP ({vw.name})", "dims": (0, 1),
            "args": {"axes": ("UMAP 1", "UMAP 2"), "numbers": False, "size": size}}


def cells_of(sd: C.SCData, mask: np.ndarray, vw: P.View | None) -> np.ndarray:
    return mask & vw.cells if vw is not None else mask


def run(label: str, fn, *args, estimate: float = 30, **kw):
    """A calculation in the background with progress and Stop; a plain note instead of a crash."""
    try:
        return ui.long_task(label, fn, *args, estimate=estimate, **kw)
    except ui.Stopped:
        st.info("Stopped. Nothing was saved.", icon=":material/stop_circle:")
    except ValueError as e:
        ui.problem(str(e), what=f"{label} could not be done")
    except Exception as e:  # noqa: BLE001 - shown as a note, not a crash
        ui.problem(e, what=f"{label} could not be done")
    return None


def group_colors(ws, sd: C.SCData, column: str) -> dict[str, str]:
    return SU.colors(ws, sd, column)
