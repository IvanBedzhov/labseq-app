"""Analysis history: every analysis run in this project, with its settings; re-run or reopen any of them."""

from __future__ import annotations

import streamlit as st

from labseq import history as H
from labseq import ui
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


class History(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Analysis history")
        st.write("Every analysis you ran in this project, with the settings it used. **Re-run** repeats it on the "
                 "data as it is now (for example after leaving out a sample or correcting a batch); **Open with "
                 "these settings** takes you to its page with the settings filled in.")
        items = H.entries(ws)
        if not items:
            st.info("Nothing has been run yet. Results you compute appear here.", icon=":material/history:")
        else:
            df = H.table(ws)
            df.index = range(1, len(df) + 1)
            st.dataframe(df.iloc[::-1], width="stretch", height=min(420, 38 + 35 * len(df)))
            labels = {i: f"{i}. {e['name']} ({e['kind'].split('@')[0]}, {e['time']:%H:%M})"
                      for i, e in enumerate(items, 1)}
            pick = st.selectbox("Entry", list(labels)[::-1], format_func=labels.get, key="hist_pick")
            e = items[pick - 1]
            with st.container(border=True):
                if e.get("params"):
                    st.markdown("**Settings**")
                    st.json({k: v for k, v in e["params"].items() if v not in (None, [], "")}, expanded=False)
                c = st.columns(3)
                can = H.can_rerun(e)
                if c[0].button("Re-run on the current data", type="primary", icon=":material/replay:",
                               disabled=not can, key="hist_rerun",
                               help=None if can else "This kind of analysis is reopened with its settings instead."):
                    try:
                        name = H.rerun(ws, e)
                        st.toast(f"Re-run: {name}")
                        st.rerun()
                    except Exception as err:  # noqa: BLE001 - explained, not raised
                        ui.problem(err, what="The analysis could not be re-run")
                page = ui.PAGES.get(e.get("page", ""))
                if c[1].button("Open with these settings", icon=":material/open_in_new:", disabled=page is None,
                               key="hist_open"):
                    for k, v in e.get("widgets", {}).items():
                        try:
                            st.session_state[k] = v
                        except Exception:  # noqa: BLE001 - widget that cannot be set from code
                            continue
                    st.session_state.setdefault("_kept_widgets", {}).update(e.get("widgets", {}))
                    st.switch_page(page)
                if e.get("excluded"):
                    c[2].caption("Samples left out then: " + ", ".join(e["excluded"]))
        with st.expander("Detailed log", icon=":material/receipt_long:"):
            st.code("\n".join(ws.log) or "(empty)", language=None)
            st.download_button("Download the log", "\n".join(ws.log).encode(), "iblabseq_log.txt", "text/plain",
                               key="hist_dl", icon=":material/download:")


MODULE = History(
    id="history",
    name="Analysis history",
    category="Output",
    description="Every analysis run in this project with its settings; re-run it or reopen it.",
    icon=":material/history:",
    assays=("rna", "chip", "cutrun", "atac"),
    order=5,
)
