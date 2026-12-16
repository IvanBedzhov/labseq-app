"""Guided first-run tour: a few short steps in a dialog, shown once (again from the Overview page)."""

from __future__ import annotations

import os

import streamlit as st

from labseq import settings

STEPS = [
    ("Welcome to IBlabSeq",
     "IBlabSeq analyses sequencing results that were already processed (for example by nf-core): **bulk RNA-seq** "
     "counts, and **ChIP-seq, CUT&RUN and ATAC-seq** peaks and bigWigs. Everything runs on this computer; your "
     "data is not uploaded anywhere."),
    ("1. Pick the assay",
     "The buttons at the top (**RNA-seq · ChIP-seq · CUT&RUN · ATAC-seq**) switch the whole app. The sidebar then "
     "lists that assay's pages, grouped from data to figures."),
    ("2. Load data, or try an example",
     "Start at **Import** (RNA-seq) or **Import peaks & signal** (chromatin). Every import page has **Load "
     "example data**: mouse data sets that show each page. The sample sheet is checked for typos, missing "
     "replicates and unbalanced groups."),
    ("3. Follow the workflow bar",
     "The bar above each page shows the usual order (Import → QC → Differential → …) and ticks what is done. "
     "A **What next** box at the bottom of a page suggests where to go from there."),
    ("4. Plots",
     "Every plot has its settings beside it (**Undo** and **Reset** at the top of the panel), downloads as "
     "SVG / PDF / PNG / TIFF, and **Add to report**. Click or lasso points to label them or save them as a gene "
     "list."),
    ("5. Save and report",
     "**Project** in the sidebar saves everything to one file. **Report & export** writes the HTML or PDF report, "
     "an Excel workbook with one sheet per analysis, and a Methods paragraph with versions and references. "
     "**Analysis history** lists every analysis with its settings and re-runs it."),
]


def due() -> bool:
    """Show the tour on the first start (not in tests or scripted runs)."""
    if os.environ.get("LABSEQ_STRICT") or os.environ.get("LABSEQ_NO_TOUR"):
        return False
    return not settings.load().get("tour_done") and not st.session_state.get("_tour_closed")


def _close() -> None:
    settings.save(tour_done=True)
    st.session_state["_tour_closed"] = True


@st.dialog("Quick tour", width="large", on_dismiss=_close)
def show() -> None:
    i = int(st.session_state.get("_tour_step", 0))
    i = max(0, min(i, len(STEPS) - 1))
    title, text = STEPS[i]
    st.subheader(title)
    st.markdown(text)
    st.progress((i + 1) / len(STEPS), text=f"Step {i + 1} of {len(STEPS)}")
    c = st.columns([1, 1, 2])
    if c[0].button("Back", disabled=i == 0, icon=":material/arrow_back:", key="_tour_back", width="stretch"):
        st.session_state["_tour_step"] = i - 1
        st.rerun(scope="fragment")
    if i < len(STEPS) - 1:
        if c[1].button("Next", type="primary", icon=":material/arrow_forward:", key="_tour_next", width="stretch"):
            st.session_state["_tour_step"] = i + 1
            st.rerun(scope="fragment")
        if c[3 - 1].button("Skip the tour", key="_tour_skip"):
            _close()
            st.rerun()
    elif c[1].button("Start", type="primary", icon=":material/check:", key="_tour_done", width="stretch"):
        _close()
        st.rerun()


def restart() -> None:
    st.session_state["_tour_step"] = 0
    show()
