"""Shared Streamlit pieces for the chromatin pages (ChIP-seq, CUT&RUN, ATAC-seq)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
import streamlit as st

from labseq import ui
from labseq.analysis import peaks as PK
from labseq.core.chromatin import ASSAY_SHORT, ASSAYS, ChromData
from labseq.core.workspace import Workspace

ALL_PEAKS = "All consensus peaks"

HELP = {
    "frip": "Fraction of reads (fragments) in peaks: the share of all fragments that fall inside the sample's "
            "peaks. A measure of signal to noise. Guide values: ChIP-seq > 1%; ATAC-seq > 30% good, 20-30% acceptable "
            "(ENCODE); CUT&RUN is usually > 10%.",
    "tss": "TSS enrichment: signal at transcription start sites relative to 2 kb away. ATAC-seq guide values (ENCODE): human > 7 good, "
           "5-7 acceptable; mouse > 15 good, 10-15 acceptable. Values depend on the gene list used, so compare your "
           "own samples first. Active histone marks (H3K4me3) show high values too.",
    "consensus": "Consensus peaks: peaks of all samples merged into one set of regions, so every sample can be "
                 "counted on the same regions (as nf-core does).",
    "nfr": "Nucleosome-free fragments (< 147 bp) and mono-, di-nucleosome fragments give ATAC-seq its typical "
           "ladder of fragment sizes.",
    "great": "GREAT links each region to nearby genes (a basal domain 5 kb up / 1 kb down of each TSS, extended "
             "up to 1 Mb to the neighbouring genes) and tests whether regions fall near genes of a GO term more "
             "often than the genome area those genes cover predicts.",
}

QC_LIMITS = {  # (green at least, amber at least)
    "frip": {"atac": (0.3, 0.2), "chip": (0.05, 0.01), "cutrun": (0.1, 0.05)},
    "tss": {"atac": (7, 5), "atac_mouse": (15, 10), "chip": (3, 1.5), "cutrun": (4, 2)},
}


def is_mouse(cd) -> bool:
    if cd.genome_build:
        return cd.genome_build.startswith("mm")
    g = getattr(cd.genes, "genes", None)
    return g is not None and len(g) > 0 and str(g.index[0]).startswith("ENSMUSG")


def limits(metric: str, assay: str, mouse: bool = False) -> tuple[float, float]:
    """(good, acceptable) guide values; ENCODE's TSS enrichment limits for ATAC-seq differ between species."""
    lim = QC_LIMITS[metric]
    return lim.get(f"{assay}_mouse", lim[assay]) if mouse else lim[assay]


def badge(value: float, metric: str, assay: str, mouse: bool = False) -> str:
    good, ok = limits(metric, assay, mouse)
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
        p = PK.unique_peaks(p)
        if "summit" in p.columns and p["summit"].notna().any():
            p = p.assign(summit_pos=p["start"] + p["summit"])
        out.setdefault(f"Peaks of {s}", p.set_index(p["chrom"] + ":" + p["start"].astype(str) + "-"
                                                    + p["end"].astype(str)))
    return out


def words(ws: Workspace, text: str) -> str:
    """On the methylation pages the tested places are regions (DMRs, promoters…), not peaks."""
    if ws.assay != "meth":
        return text
    for a, b in (("consensus peaks", "regions"), ("Consensus peaks", "Regions"), ("peaks", "regions"), ("Peaks", "Regions"),
                 ("peak set", "region set"), ("Peak set", "Region set"), ("a peak", "a region"), ("peak", "region")):
        text = text.replace(a, b)
    return text


def peak_set_picker(ws: Workspace, k: str, label: str = "Peak set", multi: bool = False, default=None,
                    include_samples: bool = True, help: str | None = None, target=None):
    sets = peak_sets(ws)
    names = [n for n in sets if include_samples or not n.startswith("Peaks of ")]
    if not names:
        return ({} if multi else (None, None))
    t = target or st
    label, help = words(ws, label), words(ws, help) if help else None
    if multi:
        dflt = [d for d in (default or names[:2]) if d in names]
        pick = t.multiselect(label, names, default=dflt, key=k, help=help, format_func=lambda n: words(ws, n))
        return {n: sets[n] for n in pick}
    idx = names.index(default) if default in names else 0
    n = t.selectbox(label, names, index=idx, key=k, format_func=lambda n: words(ws, n),
                    help=help or words(ws, "Saved peak sets come from differential peaks, overlaps, clusters and tables "
                                           "(Peak sets page)."))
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


ASSAY_ICONS = {"rna": "genetics", "chip": "label_important", "cutrun": "content_cut", "atac": "lock_open",
               "meth": "grain", "scrna": "scatter_plot"}
BULK_ASSAYS = ["rna", *ASSAYS, "meth"]  # every bulk assay has a tab (test_todo21c checks against ALL_ASSAYS)
SC_ASSAYS = ["scrna"]  # the Single cell side; scATAC-seq and multiome will join it
IMPORT_PAGE = {"rna": "import", "meth": "meth_import", "scrna": "sc_import"}


def _on_kind() -> None:
    """Bulk / Single cell clicked: go to the assay used last on that side."""
    if st.session_state.get("ib_kind") is None:  # the selected side was clicked again
        st.session_state["ib_kind"] = "sc" if st.session_state.get("_assay") in SC_ASSAYS else "bulk"
        return
    sc = st.session_state["ib_kind"] == "sc"
    cur = st.session_state.get("_assay", "rna")
    if sc != (cur in SC_ASSAYS):
        if not sc:
            st.session_state["_assay"] = st.session_state.get("_last_bulk", "rna")
        else:
            st.session_state["_last_bulk"] = cur
            st.session_state["_assay"] = SC_ASSAYS[0]


def assay_switch(ws: Workspace) -> bool:
    """The assay tabs: full width, one per bulk assay. Returns True when the assay changed (page must reload)."""
    cur = st.session_state.get("_assay", ws.assay)
    if cur in SC_ASSAYS:
        if cur != ws.assay:
            ws.assay = cur
            return True
        return False
    if st.session_state.get("assay_pick") != cur:
        st.session_state["assay_pick"] = cur
    st.segmented_control("Assay", BULK_ASSAYS, key="assay_pick", width="stretch",
                         format_func=lambda a: f":material/{ASSAY_ICONS[a]}: {ASSAY_SHORT[a]}",
                         on_change=_on_assay, label_visibility="collapsed",
                         help="Each assay has its own data and pages; switch at any time, nothing is lost.")
    if cur != ws.assay:
        ws.assay = cur
        return True
    return False


def top_bar(ws: Workspace, appearance) -> bool:
    """Row 0: Bulk / Single cell + the Appearance button; row 1: the assay tabs; row 2: the dataset chip.
    Returns True when the assay changed."""
    st.html("""<style>
div.st-key-ib_kind button, div.st-key-assay_pick button { min-height: 2.5rem; }
div.st-key-assay_pick button p { font-size: 1.02rem; font-weight: 600; white-space: nowrap; }
[data-testid="stButtonGroup"], [data-testid="stButtonGroup"] > div { flex-wrap: wrap; }
div.st-key-assay_pick [data-testid="stButtonGroup"] > div { width: 100%; }
div.st-key-assay_pick button { flex: 1 1 8.5rem; }
.ib-chip { display: inline-flex; align-items: center; gap: .45rem; padding: .28rem .75rem; border-radius: 999px;
  border: 1px solid rgba(128,128,128,.45); font-size: .92rem; line-height: 1.3; max-width: 100%; }
.ib-chip .dot { width: .55rem; height: .55rem; border-radius: 50%; flex: none; }
.ib-chip .name { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ib-chip .lab { opacity: .7; }
.ib-chip .badge { font-size: .72rem; font-weight: 700; padding: .05rem .45rem; border-radius: .35rem;
  background: rgba(245,197,24,.25); border: 1px solid rgba(245,197,24,.8); }
</style>""")
    r0 = st.columns([6, 1.3], vertical_alignment="center")
    if "_assay" not in st.session_state:
        st.session_state["_assay"] = ws.assay
    st.session_state["ib_kind"] = "sc" if st.session_state["_assay"] in SC_ASSAYS else "bulk"
    r0[0].segmented_control("Kind of data", ["bulk", "sc"], key="ib_kind", label_visibility="collapsed",
                            format_func=lambda k: ":material/science: Bulk" if k == "bulk" else
                            ":material/scatter_plot: Single cell",
                            on_change=_on_kind, help="Bulk: RNA-seq, ChIP-seq, CUT&RUN, ATAC-seq, DNA methylation. Single "
                            "cell: scRNA-seq from an analysed .h5ad or Seurat file, or 10x and BD Rhapsody counts (scATAC-seq and multiome are planned).")
    with r0[1]:
        appearance()
    changed = assay_switch(ws)
    dataset_chip(ws)
    return changed


def _chip(name: str, assay: str, example: bool, colour: str = "#2f6fb2") -> str:
    import html as H

    badge = '<span class="badge">example</span>' if example else ""
    return (f'<span class="ib-chip"><span class="dot" style="background:{colour}"></span><span class="lab">Dataset'
            f'</span><span class="name">{H.escape(name)}</span>{badge}</span>')


def dataset_chip(ws: Workspace) -> None:
    """The dataset the pages show, as a chip with a menu: switch, rename, remove, load another."""
    dup = st.session_state.pop("_dup_note", None)
    if dup:
        st.toast(f"This data was already loaded ({dup}): the copy was replaced, not added a second time.",
                 icon=":material/content_copy:")
    c = st.columns([6, 1.3], vertical_alignment="center")
    imp = IMPORT_PAGE.get(ws.assay, "chrom_import")
    if ws.assay == "rna":
        cnt = ws.counts
        if cnt is None:
            c[0].html(_chip("none loaded yet", "rna", False, "#9a9a9a"))
        else:
            smp = ws.samples
            groups = list(dict.fromkeys(smp["group"].astype(str))) if smp is not None and "group" in smp else []
            name = ws.project_name if ws.project_name not in ("", "My analysis", "Untitled project") else \
                " vs ".join(groups[:3]) or "RNA-seq counts"
            src = str(getattr(cnt, "source", "") or ws.ui.get("rna_source", ""))
            c[0].html(_chip(f"{name} · {cnt.counts.shape[1]} samples", "rna", "xample" in src or
                            bool(ws.ui.get("rna_example"))))
        with c[1].popover("Change", icon=":material/dataset:", width="stretch",
                          help="Load other data for this assay"):
            st.button("Load another dataset", key="ds_load_rna", icon=":material/upload_file:", width="stretch",
                      on_click=_open_page, args=(imp,))
        return
    ids = ws.datasets()
    if not ids:
        c[0].html(_chip("none loaded yet", ws.assay, False, "#9a9a9a"))
        with c[1].popover("Change", icon=":material/dataset:", width="stretch"):
            st.button("Load a dataset", key=f"ds_load_{ws.assay}", icon=":material/upload_file:", width="stretch",
                      on_click=_open_page, args=(imp,))
        return
    cur = ws.dataset_id()
    cd = ws.chrom[cur]
    text = ws.describe(cd)
    example = text.endswith(" · example")
    c[0].html(_chip(text.removesuffix(" · example") + (f"  ({ids.index(cur) + 1} of {len(ids)})" if len(ids) > 1
                                                       else ""), ws.assay, example))
    with c[1].popover("Change", icon=":material/dataset:", width="stretch",
                      help="Switch, rename or remove the dataset, or load another"):
        if len(ids) >= 2:
            st.session_state["_ws_for_switch"] = ws
            if st.session_state.get("dataset_pick") != cur:
                st.session_state["dataset_pick"] = cur
            st.selectbox("Show", ids, key="dataset_pick", format_func=ws.dataset_label, on_change=_on_dataset,
                         help="This assay has several datasets loaded; pick the one to show.")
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
        st.button("Load another dataset", key=f"ds_load_{ws.assay}", icon=":material/upload_file:",
                  width="stretch", on_click=_open_page, args=(imp,))


def _open_page(page: str) -> None:
    st.session_state["_open_page"] = page


def _on_dataset() -> None:
    v = st.session_state.get("dataset_pick")
    ws = st.session_state.get("_ws_for_switch")
    if v and ws is not None:
        ws.active[ws.assay] = v


def dataset_switch(ws: Workspace) -> None:
    """Kept for older callers: the dataset chip."""
    dataset_chip(ws)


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
