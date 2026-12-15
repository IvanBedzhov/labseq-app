"""Saved views: figure style, gene lists and plot settings in one small JSON file.

A labmate who loads the same data and then this file sees the same plots: the same genes
highlighted and labelled, the same heatmap settings, colours and fonts. Data and results
are not in the file (they can be large and private); the file is safe to e-mail.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, fields
from datetime import datetime
from typing import Any

from labseq import __version__
from labseq.analysis.genelists import GeneList
from labseq.core.workspace import Workspace
from labseq.style import FigureStyle

# Widget keys that are buttons or transient: never saved or restored (Streamlit forbids setting buttons).
_SKIP = re.compile(r"^(rep|dl|csv|xlsx|plot|FormSubmitter|studio_dl|app_theme|claude|ai|gemini|ollama|gene_search|gene_card|ui_)[_:]?|_(run|load|save|clsave|selsave|"
                   r"sellab|paste_save|savelists|saveshown|rm|upload|apply|delete|combine|build|go|clear|reset|"
                   r"rerun_all|run_pairs|del|csv|dl|download)(_|$)|^rep_rm_|^view_|^de_del_|_df\d+$|_tbl$")


def _plain(v: Any) -> bool:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return True
    if isinstance(v, (list, tuple)):
        return all(isinstance(x, (str, int, float, bool)) or x is None for x in v)
    return False


def dump(ws: Workspace, state: dict[str, Any], name: str = "") -> str:
    settings = {k: (list(v) if isinstance(v, tuple) else v) for k, v in state.items()
                if isinstance(k, str) and not _SKIP.search(k) and _plain(v)}
    data = {
        "labseq_view": 1,
        "name": name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "labseq_version": __version__,
        "data": ws.counts.source if ws.counts is not None else "",
        "style": asdict(ws.style),
        "gene_lists": {n: {"genes": g.genes, "source": g.source} for n, g in ws.store("genelists").items()},
        "settings": settings,
    }
    return json.dumps(data, indent=1)


def load(ws: Workspace, text: str | bytes, state: Any) -> dict[str, int]:
    """Apply a saved view. Returns counts of what was restored."""
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("labseq_view") != 1:
        raise ValueError("This is not an IBlabSeq view file.")
    known = {f.name for f in fields(FigureStyle)}
    st_ = {k: v for k, v in (data.get("style") or {}).items() if k in known}
    for k, v in st_.items():
        setattr(ws.style, k, v)
    n_lists = 0
    for n, g in (data.get("gene_lists") or {}).items():
        ws.store("genelists")[n] = GeneList(n, list(g.get("genes", [])), g.get("source", "view"))
        n_lists += 1
    n_set = 0
    for k, v in (data.get("settings") or {}).items():
        if _SKIP.search(k) or not _plain(v):
            continue
        state[k] = v
        n_set += 1
    return {"style": len(st_), "gene_lists": n_lists, "settings": n_set}


def sidebar(ws: Workspace) -> None:  # pragma: no cover - UI
    import streamlit as st

    with st.popover("Views", icon=":material/bookmark:", width="stretch"):
        st.caption("Save the figure style, gene lists and plot settings to share with labmates. "
                   "They load the same data, then this file.")
        name = st.text_input("View name", "my view", key="view_name")
        from labseq.ui import widget_values

        st.download_button("Save view", data=lambda: dump(ws, widget_values(), name).encode(),
                           file_name=f"{re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_') or 'view'}.labseq-view.json",
                           mime="application/json", icon=":material/download:", key="view_save_btn",
                           width="stretch")
        up = st.file_uploader("Open a view", type=["json"], key="view_file")
        if up is not None and st.button("Apply view", key="view_apply_btn", icon=":material/upload:", width="stretch"):
            try:
                n = load(ws, up.getvalue(), st.session_state)
                st.toast(f"View applied: {n['gene_lists']} gene lists, {n['settings']} settings.")
                st.rerun()
            except (ValueError, json.JSONDecodeError) as e:
                st.error(str(e))
