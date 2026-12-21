"""Shared Streamlit pieces for the chromatin pages (ChIP-seq, CUT&RUN, ATAC-seq)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
import streamlit as st

from labseq import ui
from labseq.core.chromatin import ASSAY_SHORT, ASSAYS, ChromData
from labseq.core.workspace import Workspace

ALL_PEAKS = "All consensus peaks"

HELP = {
    "frip": "Fraction of reads (fragments) in peaks: the share of all fragments that fall inside the sample's "
            "peaks. A measure of signal to noise. ENCODE asks for > 1% in ChIP-seq, > 20% in ATAC-seq; CUT&RUN "
            "is usually > 10%.",
    "tss": "TSS enrichment: signal at transcription start sites relative to 2 kb away. ATAC-seq: > 7 good, 5-7 "
           "acceptable, < 5 poor (ENCODE). Active histone marks (H3K4me3) show high values too.",
    "consensus": "Consensus peaks: peaks of all samples merged into one set of regions, so every sample can be "
                 "counted on the same regions (as nf-core does).",
    "nfr": "Nucleosome-free fragments (< 147 bp) and mono-, di-nucleosome fragments give ATAC-seq its typical "
           "ladder of fragment sizes.",
    "great": "GREAT links each region to nearby genes (a basal domain 5 kb up / 1 kb down of each TSS, extended "
             "up to 1 Mb to the neighbouring genes) and tests whether regions fall near genes of a GO term more "
             "often than the genome area those genes cover predicts.",
}

QC_LIMITS = {  # (green at least, amber at least)
    "frip": {"atac": (0.2, 0.1), "chip": (0.05, 0.01), "cutrun": (0.1, 0.05)},
    "tss": {"atac": (7, 5), "chip": (3, 1.5), "cutrun": (4, 2)},
}


def badge(value: float, metric: str, assay: str) -> str:
    good, ok = QC_LIMITS[metric][assay]
    if value != value:  # NaN
        return ":gray-badge[n/a]"
    if value >= good:
        return ":green-badge[good]"
    if value >= ok:
        return ":orange-badge[acceptable]"
    return ":red-badge[low]"


def assay_name(ws: Workspace) -> str:
    """Page-title name: the assay, plus the dataset's name when the assay has several datasets."""
    name = ASSAY_SHORT.get(ws.assay, ws.assay)
    cd = ws.chrom_data()
    if cd is not None and len(ws.datasets()) > 1:
        name += f" · {cd.label or ws.dataset_id()}"
    return name


def dsid(ws: Workspace) -> str:
    """Id of the dataset the pages show (also the prefix of its cache keys: ``chrom_<id>_...``)."""
    return ws.dataset_id()


def data(ws: Workspace) -> ChromData | None:
    return ws.chrom_data()


def needs(ws: Workspace, module, what: str = "") -> ChromData | None:
    """The current assay's data, or an explanation of what is missing (returns None)."""
    if ws.assay == "rna":
        st.info("This page is for ChIP-seq, CUT&RUN and ATAC-seq. Pick one with **Assay** at the top of the "
                "sidebar.", icon=":material/info:")
        return None
    if not ui.needs(ws, module):
        if "chrom_import" in ui.PAGES:
            st.page_link(ui.PAGES["chrom_import"], label="Import peaks & signal", icon=":material/upload_file:")
        return None
    return ws.chrom_data()


def store(ws: Workspace, kind: str) -> dict:
    return ws.store(ws.chrom_kind(kind))


def key(ws: Workspace, *parts) -> str:
    return "_".join(["chrom", ws.dataset_id(), *[ui.slug(str(p)) for p in parts]])


# --------------------------------------------------------------------------- peak sets


@dataclass
class PeakSet:
    name: str
    regions: pd.DataFrame  # index peak ID: chrom, start, end (+ any columns)
    source: str = ""
    created: datetime = field(default_factory=datetime.now)


def save_peak_set(ws: Workspace, name: str, regions: pd.DataFrame, source: str = "") -> str:
    s = store(ws, "peaksets")
    base, i = name.strip() or "Peak set", 2
    name = base
    while name in s and s[name].source != source:
        name = f"{base} ({i})"
        i += 1
    s[name] = PeakSet(name, regions.copy(), source)
    ws.note(f"peak set: {name} ({len(regions)} regions)")
    return name


def peak_sets(ws: Workspace, include_all: bool = True) -> dict[str, pd.DataFrame]:
    """Named region sets: all consensus peaks, per-group peaks and every saved peak set."""
    cd = data(ws)
    out: dict[str, pd.DataFrame] = {}
    if cd is None:
        return out
    if include_all and cd.consensus is not None:
        out[ALL_PEAKS] = cd.consensus
    for n, p in store(ws, "peaksets").items():
        out[n] = p.regions
    for s, p in cd.peaks.items():
        out.setdefault(f"Peaks of {s}", p.set_index(p["chrom"] + ":" + p["start"].astype(str) + "-"
                                                    + p["end"].astype(str)))
    return out


def peak_set_picker(ws: Workspace, k: str, label: str = "Peak set", multi: bool = False, default=None,
                    include_samples: bool = True, help: str | None = None, target=None):
    sets = peak_sets(ws)
    names = [n for n in sets if include_samples or not n.startswith("Peaks of ")]
    if not names:
        return ({} if multi else (None, None))
    t = target or st
    if multi:
        dflt = [d for d in (default or names[:2]) if d in names]
        pick = t.multiselect(label, names, default=dflt, key=k, help=help)
        return {n: sets[n] for n in pick}
    idx = names.index(default) if default in names else 0
    n = t.selectbox(label, names, index=idx, key=k, help=help or "Saved peak sets come from differential peaks, "
                    "overlaps, clusters and tables (Peak sets page).")
    return n, sets[n]


def save_set_button(ws: Workspace, regions: pd.DataFrame, default_name: str, k: str, source: str = "",
                    target=None) -> None:
    t = target or st
    c = t.columns([3, 1])
    name = c[0].text_input("Save as peak set", default_name, key=f"{k}_psname", label_visibility="collapsed")
    if c[1].button("Save peak set", key=f"{k}_psbtn", icon=":material/bookmark_add:", width="stretch",
                   disabled=regions is None or len(regions) == 0,
                   help="Use it later in profile plots, motifs, GO, overlaps and the genome browser."):
        n = save_peak_set(ws, name, regions, source or default_name)
        st.toast(f"Saved peak set '{n}' ({len(regions):,} regions).", icon=":material/bookmark_added:")


# --------------------------------------------------------------------------- genome browser link


def locus_of(row) -> str:
    return f"{row['chrom']}:{int(row['start'])}-{int(row['end'])}"


def open_in_browser(locus: str, label: str = "") -> None:
    st.session_state["gb_goto"] = locus
    st.session_state["gb_goto_label"] = label
    ui.open_page("chrom_browser")


def open_dataset_browser(ws: Workspace, assay: str, dataset: str, locus: str = "", label: str = "") -> None:
    """Open the genome browser of one chromatin dataset (switching the assay first when needed), optionally at a
    gene or locus."""
    ws.active[assay] = dataset
    st.session_state["_assay"] = assay
    if locus:
        st.session_state["gb_goto"] = locus
        st.session_state["gb_goto_label"] = label or locus
    if ws.assay == assay and "chrom_browser" in ui.PAGES:
        ui.open_page("chrom_browser")
    else:  # the browser page of another assay: built after the switch, opened on the next run
        st.session_state["_open_page"] = "chrom_browser"
        st.rerun()


def browser_buttons(cd: ChromData, ids: list[str], k: str, regions: pd.DataFrame | None = None) -> None:
    """'Open in genome browser' for peaks picked in a table or on a plot."""
    if not ids:
        return
    reg = regions if regions is not None else cd.consensus
    if reg is None:
        return
    ids = [i for i in ids if i in reg.index][:6]
    if not ids:
        return
    cols = st.columns(min(len(ids), 6))
    labels = cd.peak_labels() if reg is cd.consensus else pd.Series(reg.index, index=reg.index)
    for col, i in zip(cols, ids, strict=False):
        r = reg.loc[i]
        pad = max(2000, int((r["end"] - r["start"]) * 2))
        loc = f"{r['chrom']}:{max(0, int(r['start']) - pad)}-{int(r['end']) + pad}"
        col.button(f"{labels.get(i, i)}", key=f"{k}_gb_{i}", icon=":material/genetics:", width="stretch",
                   on_click=open_in_browser, args=(loc, str(labels.get(i, i))),
                   help="Open this region in the genome browser")


# --------------------------------------------------------------------------- sidebar assay switch


def _on_assay() -> None:
    v = st.session_state.get("assay_pick")
    if v:
        st.session_state["_assay"] = v


def assay_switch(ws: Workspace) -> bool:
    """Segmented control at the top of the sidebar. Returns True when the assay changed (page must reload)."""
    opts = ["rna", *ASSAYS, "meth"]
    cur = st.session_state.get("_assay", ws.assay)
    if st.session_state.get("assay_pick") != cur:
        st.session_state["assay_pick"] = cur
    st.segmented_control("Assay", opts, key="assay_pick", format_func=lambda a: ASSAY_SHORT[a],
                         on_change=_on_assay, label_visibility="collapsed",
                         help="Each assay has its own data and pages; switch at any time, nothing is lost.")
    if cur != ws.assay:
        ws.assay = cur
        return True
    return False


def _on_dataset() -> None:
    v = st.session_state.get("dataset_pick")
    ws = st.session_state.get("_ws_for_switch")
    if v and ws is not None:
        ws.active[ws.assay] = v


def dataset_switch(ws: Workspace) -> None:
    """Which dataset of the assay the pages show (when there are several), with rename / remove."""
    dup = st.session_state.pop("_dup_note", None)
    if dup:
        st.toast(f"This data was already loaded ({dup}): the copy was replaced, not added a second time.",
                 icon=":material/content_copy:")
    ids = ws.datasets()
    if not ids:
        return
    cur = ws.dataset_id()
    c = st.columns([5, 1])
    if len(ids) >= 2:
        st.session_state["_ws_for_switch"] = ws
        if st.session_state.get("dataset_pick") != cur:
            st.session_state["dataset_pick"] = cur
        c[0].selectbox("Dataset", ids, key="dataset_pick", format_func=ws.dataset_label, on_change=_on_dataset,
                       label_visibility="collapsed", help="This assay has several datasets loaded; pick the one to "
                       "show. Add more on the Import page.")
    else:
        c[0].caption(ws.dataset_label(cur))
    with c[1].popover("", icon=":material/edit:", help="Rename or remove this dataset"):
        cd = ws.chrom[cur]
        st.caption(f"**{ws.dataset_label(cur)}**  \n{getattr(cd, 'source', '')}")
        name = st.text_input("Name", value=getattr(cd, "label", "") or "", key=f"ds_name_{cur}",
                             placeholder="e.g. H3K27ac KO vs WT")
        b = st.columns(2)
        if b[0].button("Rename", key=f"ds_rename_{cur}", icon=":material/check:", width="stretch"):
            ws.rename_dataset(cur, name)
            st.rerun()
        if b[1].button("Remove", key=f"ds_remove_{cur}", icon=":material/delete:", width="stretch",
                       help="Removes this dataset and its results from the session (your files are not touched)."):
            ws.drop_chrom(cur)
            ws.active.pop(getattr(cd, "assay", ""), None)
            st.rerun()


def summary_line(cd: ChromData) -> str:
    n_p = sum(len(p) for p in cd.peaks.values())
    parts = [f"{len(cd.samples)} samples"]
    if cd.consensus is not None:
        parts.append(f"{len(cd.consensus):,} consensus peaks")
    elif n_p:
        parts.append(f"{n_p:,} peaks")
    if cd.bigwigs:
        parts.append(f"{len(cd.bigwigs)} bigWigs")
    return " · ".join(parts)
