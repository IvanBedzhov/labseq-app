"""Shared pieces of the single-cell pages: the dataset shown, cell filters, map picker, colours, cached calculations."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from labseq import sc_plots as SP
from labseq import ui
from labseq.analysis import singlecell as A
from labseq.core import singlecell as C
from labseq.core.workspace import Workspace

BIG = 60_000  # cells from which calculations show the busy indicator with a Stop button
MAX_PANELS = 6
# shown until the pages have been tried on real files from a facility
NEW = ("**Single cell is new, please check your results.** So far it was tested on made-up data and on two published mouse datasets. Compare a few genes and cell "
       "numbers with what you already know.")


def data(ws: Workspace) -> C.SCData | None:
    d = ws.chrom_data(ws.dataset_id("scrna"))
    return d if isinstance(d, C.SCData) else None


def needs(ws: Workspace, new: bool = True) -> C.SCData | None:
    """The dataset shown, or a note on how to load one. ``new``: remind that these pages are new."""
    sd = data(ws)
    if sd is None:
        ui.note("Open a single-cell file first (or the example data).")
        if "sc_import" in ui.PAGES:
            st.page_link(ui.PAGES["sc_import"], label="Open a .h5ad file", icon=":material/upload_file:")
        return None
    if not all(sd.slots[k].dir and C.ready(sd.slots[k]) for k in {sd.values, sd.counts_key} if k):
        try:
            ui.long_task("Preparing the single-cell file again", C.restore, sd, estimate=30)
        except C.SingleCellError as e:
            ui.problem(str(e), what="The single-cell file is needed for this page")
            return None
    if new:
        st.caption(f":material/new_releases: {NEW}")
    return sd


def dsid(ws: Workspace) -> str:
    return ws.dataset_id("scrna")


def versus(sd: C.SCData | None) -> str:
    """'KO vs WT' with the names the file uses."""
    return f"{sd.target} vs {sd.reference}" if sd is not None and sd.target and sd.reference else "WT vs KO"


def p_col(label: str | None = None, **kw):
    """A p-value column with three digits that count: 0.728 instead of 7.28e-1."""
    return st.column_config.NumberColumn(label, format="%.3g", **kw)


TYPE_COL = {"_index": st.column_config.Column("Cell type")}


def key(ws: Workspace, *parts) -> str:
    return "_".join(["chrom", dsid(ws), *[ui.slug(str(p)) for p in parts]])


def store(ws: Workspace, kind: str) -> dict:
    return ws.store(ws.chrom_kind(kind, dsid(ws)))


def calc(ws: Workspace, name: str, label: str, fn: Callable, *args, sig: Any = "", **kw) -> Any:
    """A calculation kept until the samples, the settings (``sig``) or the dataset change."""
    sd = data(ws)
    k, now = key(ws, "calc", name), (sd.version, sd.values, sd.reference, sd.target, str(sig))
    hit = ws.cache.get(k)
    if hit is not None and hit[0] == now:
        return hit[1]
    if sd.n_cells >= BIG:
        out = ui.long_task(label, fn, *args, estimate=sd.n_cells / 8000, **kw)
    else:
        with st.spinner(label + "…"):
            out = fn(*args, **kw)
    ws.cache[k] = (now, out)
    return out


def means(ws: Workspace, sd: C.SCData) -> A.TypeMeans:
    return calc(ws, "means", "Averaging every gene per cell type and replicate", A.type_means, sd)


def average(ws: Workspace, sd: C.SCData) -> pd.Series:
    """Mean of each gene over all cells (matches random genes to a score's genes)."""
    m = means(ws, sd)
    w = m.n / m.n.sum()
    return pd.Series(m.mean.to_numpy() @ w.to_numpy(), index=m.mean.index)


def pseudobulk(ws: Workspace, sd: C.SCData) -> A.Pseudobulk | None:
    if sd.counts_key is None or not has_samples(sd):
        return None
    return calc(ws, "pb", "Adding up the reads per cell type and replicate", A.pseudobulk, sd)


def has_samples(sd: C.SCData) -> bool:
    return bool(sd.roles.get("sample")) and not sd.samples.empty


def can_compare(sd: C.SCData, what: str = "This comparison") -> bool:
    """Two conditions with replicates? Otherwise a note that says what is missing."""
    if not has_samples(sd):
        ui.note(f"{what} needs to know which animal or embryo each cell comes from. The file has no such column yet: pick or make one "
                "on the Open .h5ad page.")
    elif not (sd.reference and sd.target):
        ui.note(f"{what} needs two conditions (for example WT and KO). Fill in the condition of each replicate on the Open .h5ad page.")
    else:
        return True
    if "sc_import" in ui.PAGES:
        st.page_link(ui.PAGES["sc_import"], label="Samples & conditions", icon=":material/group:")
    return False


# ------------------------------------------------------------------------- colours


def colors(ws: Workspace, sd: C.SCData, role: str, levels: list[str] | None = None) -> dict[str, str]:
    """The colour of every level, the same on every page: from the file, picked by hand, or the app's palette."""
    lv = levels or sd.levels(role)
    if role == "condition":
        return {v: ws.style.color_for(v) for v in lv}
    col = sd.roles.get(role, role) if role in C.ROLES else role
    if C.PHASE.match(str(col)):
        return {v: SP.PHASE_COLORS.get(v.replace("/", ""), "#999999") for v in lv}
    return SP.cell_colors(sd.levels(role), sd.colors.get(col or "")) if levels is None else {
        v: c for v, c in SP.cell_colors(sd.levels(role), sd.colors.get(col or "")).items() if v in lv}


# ------------------------------------------------------------------------- which cells


def group_columns(sd: C.SCData) -> list[str]:
    return [c for c in sd.obs if sd.holds(c) in ("groups", "yes / no", "cell-cycle phase")]


def filter_bar(ws: Workspace, sd: C.SCData) -> np.ndarray:
    """Which cells the plots show. The same filter holds on every single-cell page; tests always use all cells."""
    base = f"scf_{dsid(ws)}"
    mask = np.ones(sd.n_cells, dtype=bool)
    on = []
    head = st.empty()

    def pick(box, label, k, options, **kw):
        wk = f"{base}_{k}"
        if wk in st.session_state:  # a level may be gone after the conditions were edited
            st.session_state[wk] = [x for x in st.session_state[wk] if x in options]
        return box.multiselect(label, options, key=wk, placeholder="All", **kw)

    with st.expander("Choose cells", icon=":material/filter_alt:"):
        c = st.columns(3)
        roles = [r for r in ("celltype", "condition", "sample") if sd.column(r) is not None and len(sd.levels(r)) > 1]
        for box, r in zip(c, roles, strict=False):
            v = pick(box, {"celltype": "Cell types", "condition": "Conditions", "sample": "Replicates"}[r], r, sd.levels(r))
            if v:
                mask &= sd.column(r).isin(v).to_numpy()
                on.append(", ".join(v[:3]) + (f" +{len(v) - 3}" if len(v) > 3 else ""))
        c = st.columns([2, 1, 1, 2])
        g = c[0].text_input("Only cells by a gene", key=f"{base}_gene", placeholder="e.g. Sox2")
        op = c[1].selectbox("have", ["more than", "at most"], key=f"{base}_op")
        cut = c[2].number_input("expression", 0.0, 20.0, 0.0, 0.25, key=f"{base}_cut", help="On the scale of the plots (log, normalised). "
                                "0 with 'more than' keeps every cell in which the gene was seen.")
        if g.strip():
            ids, _ = A.find_genes(sd.gene_names, [g.strip()])
            if ids:
                x = sd.expr(ids[0])
                mask &= (x > cut) if op == "more than" else (x <= cut)
                on.append(f"{sd.gene_names[ids[0]]} {op} {cut:g}")
            else:
                c[3].caption(f":material/search_off: {g} is not in this file.")

        def clear():
            for box in (st.session_state, st.session_state.get("_kept_widgets", {})):
                for k in [k for k in list(box) if str(k).startswith(base)]:
                    del box[k]

        c[3].button("Show all cells", key=f"clear_{base}", on_click=clear, icon=":material/filter_alt_off:")
    n = int(mask.sum())
    if on:
        head.markdown(f":material/filter_alt: **Showing {n:,} of {sd.n_cells:,} cells** ({'; '.join(on)}). The map itself was made with all "
                      "cells; tests always use all cells.")
    else:
        head.caption(f"Showing all {n:,} cells.")
    if n < 10:
        ui.note("Fewer than 10 cells fit this choice. Showing all cells instead.")
        return np.ones(sd.n_cells, dtype=bool)
    return mask


# ------------------------------------------------------------------------- maps


def map_name(k: str) -> str:
    s = k.removeprefix("X_").replace("_", " ").strip()
    known = {"umap": "UMAP", "tsne": "t-SNE", "pca": "PCA"}
    low = s.lower()
    for a, b in known.items():
        if low == a:
            return b
        if low.startswith(a + " ") or low.endswith(" " + a):
            return f"{b} ({s[len(a):].strip() if low.startswith(a) else s[:-len(a)].strip()})"
    return s


def maps(sd: C.SCData) -> list[str]:
    """The file's embeddings, UMAPs first; corrected principal components last."""
    def rank(k):
        low = k.lower()
        return (0 if "umap" in low else 1 if "tsne" in low else 2 if low in ("x_pca", "pca") else 3, k)
    return sorted(sd.embeddings, key=rank)


def map_controls(ws: Workspace, sd: C.SCData, k: str, side: bool = True, split: bool = True, box=st) -> dict[str, Any] | None:
    """Which map, one panel per condition, axis numbers, cell size. Returns the plot arguments (without the cells)."""
    ms = maps(sd)
    if not ms:
        return None
    emb = box.selectbox("Map", ms, format_func=map_name, key=f"{k}_map", help="The maps stored in the file, exactly as they are. Distances "
                        "between far-apart groups on a UMAP mean little: use it to look, not to measure.") if len(ms) > 1 else ms[0]
    by = None
    opts = ["One map"]
    if split:
        opts += [r for r in ("condition", "sample") if sd.column(r) is not None and 2 <= len(sd.levels(r)) <= MAX_PANELS]
    if len(opts) > 1:
        by = box.segmented_control("Panels", opts, default=opts[0], key=f"{k}_split", format_func=lambda o: {
            "condition": "Per condition", "sample": "Per replicate"}.get(o, o))
        by = None if by in (None, "One map") else by
    equal = bool(by) and box.toggle("Same number of cells in each", True, key=f"{k}_equal", help="Random cells are left out of the bigger panels, "
                                    "so that a panel does not look fuller only because more cells were sequenced.")
    pca = "pca" in emb.lower()
    if pca:
        numbers = True
    else:
        numbers = box.toggle("Show axis numbers", False, key=f"{k}_num", help="The names UMAP 1 and UMAP 2 always stay. The numbers have no "
                             "meaning on a UMAP, so journals usually leave them out.")
    size = box.slider("Cell size", 0.4, 3.0, 1.0, 0.1, key=f"{k}_size")
    name = map_name(emb)
    var = sd.variance if emb.lower() in ("x_pca", "pca") else None
    return {"emb": emb, "by": by, "equal": equal, "name": name, "args": {
        "axes": SP.axis_names("PC" if name == "PCA" else name, var), "numbers": numbers, "size": size}}


def map_cells(sd: C.SCData, m: dict, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Which cells to draw, their positions, and the panel arguments."""
    ix = np.flatnonzero(mask)
    xy = sd.embeddings[m["emb"]][:, :2]
    ok = np.isfinite(xy[ix]).all(axis=1)
    ix = ix[ok]
    extra: dict = {}
    if m["by"]:
        p = sd.column(m["by"]).to_numpy()[ix]
        lv = [v for v in sd.levels(m["by"]) if (p == v).any()]
        if m["by"] == "sample":  # the control's replicates first
            g = sd.groups()
            lv.sort(key=lambda v: (g.get(v) != sd.reference, g.get(v) != sd.target))
        if m["equal"] and lv:
            n = min((p == v).sum() for v in lv)
            rng = np.random.default_rng(0)
            keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(p == v), n, replace=False) for v in lv]))
            ix, p = ix[keep], p[keep]
        extra = {"panel": p, "panel_order": lv}
    return ix, xy[ix], extra


def map_caption(m: dict, sd: C.SCData, extra: str = "") -> str:
    t = f"{m['name']} from the file, unchanged."
    if m["equal"]:
        t += " Each panel shows the same number of randomly chosen cells."
    if sd.n_cells > SP.MAX_SCREEN:
        t += f" On screen at most {SP.MAX_SCREEN:,} random cells are drawn; downloads have all."
    return f"{t} {extra}".strip()


def no_map() -> None:
    ui.note("The file has no UMAP or other map of the cells. Ask the facility for a file that keeps it (obsm X_umap). The other pages work "
            "without it.")


# ------------------------------------------------------------------------- genes


def gene_box(ws: Workspace, sd: C.SCData, label: str = "Gene", default: str = "", box=st) -> str | None:
    """A gene by name; the last gene is kept on every single-cell page."""
    ss = st.session_state
    shared, wk = f"_scgene_{dsid(ws)}", f"scgene_{dsid(ws)}_{ui.slug(label)}"
    now = ss.get(shared) or ss.get(wk) or default or first_gene(sd)
    if wk not in ss or ss.get(f"_seen_{wk}") != now:  # first time here, or the gene was changed on another page
        ss[wk] = now
    g = box.text_input(label, key=wk, help="Symbol or ID. The gene stays selected on the other single-cell pages.").strip()
    ss[shared] = ss[f"_seen_{wk}"] = g
    if not g:
        ui.note("Type the name of a gene.")
        return None
    ids, _ = A.find_genes(sd.gene_names, [g])
    if not ids:
        near = close_names(sd, g)
        ui.note(f"'{g}' is not in this file." + (f" Did you mean {', '.join(near)}?" if near else ""))
        return None
    return ids[0]


def first_gene(sd: C.SCData) -> str:
    if sd.ko_gene:
        return sd.ko_gene
    ids = {str(v): k for k, v in sd.gene_names[::-1].items()}
    own = {"embryo": ("T", "Pou5f1"), "diapause": ("Pou5f1",), "uterus": ("Pgr", "Esr1")}.get(sd.project, ())
    names = [g for g in (*own, "Ptprc", "Col1a1", "Epcam", "Actb") for g in (g, g.upper()) if g in ids]
    seen = (g for g in names if (sd.expr(ids[g]) > 0).mean() > 0.01)  # a gene that is off everywhere is no start
    return next(seen, names[0] if names else str(sd.gene_names.iloc[0]))


def close_names(sd: C.SCData, g: str, n: int = 4) -> list[str]:
    import difflib

    if not g:
        return []
    names = {str(x).upper(): str(x) for x in sd.gene_names}
    u = g.upper()
    start = [v for k, v in names.items() if k.startswith(u)][:n]
    return start or [names[x] for x in difflib.get_close_matches(u, list(names), n, 0.75)]


# ------------------------------------------------------------------------- figures


def figure(ws: Workspace, k: str, fig, static: Callable[[], Any], **kw) -> Any:
    """:func:`labseq.ui.figure`, plus a look at the figure in the size it will be printed."""
    ev = ui.figure(ws, key(ws, k), fig, static, section=kw.pop("section", "Single cell"), **kw)
    if st.toggle("Preview at print size", False, key=f"real_{k}", help="The downloaded figure in millimetres as on paper (width and fonts from "
                 "the Figure studio). If you can read it here at 100 % zoom, you can read it in the journal."):
        real_size(static)
    return ev


def real_size(static: Callable[[], Any]) -> None:
    import io

    import matplotlib.pyplot as plt

    fig = static()
    w = fig.get_size_inches()[0] * 25.4
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, facecolor="white")
    plt.close(fig)
    b = base64.b64encode(buf.getvalue()).decode()
    st.html(f'<div style="background:#fff;display:inline-block;padding:2mm;border:1px solid #bbb"><img alt="Figure at print size" '
            f'src="data:image/png;base64,{b}" style="width:{w:.0f}mm"></div>')
    st.caption(f"{w:.0f} mm wide. One column in most journals is 85 to 90 mm, a full page about 180 mm; set the width in the Figure studio.")


def q_text(q: float) -> str:
    if not np.isfinite(q):
        return ""
    return "q < 0.001" if q < 0.001 else f"q = {q:.3f}" if q < 0.1 else f"q = {q:.2f}"


def test_notes(t: pd.DataFrame, groups: list[str], few: str = "too few<br>cells") -> dict[str, str]:
    """What to write above each group: the adjusted p-value, or that there were too few cells."""
    return {g: (q_text(t.loc[g, "padj"]) or few) if g in t.index else few for g in groups}
