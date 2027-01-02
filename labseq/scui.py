"""Shared pieces of the single-cell pages: the dataset shown, cell filters, map picker, colours, cached calculations."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from labseq import sc_plots as SP
from labseq import suggest, ui
from labseq.analysis import singlecell as A
from labseq.core import singlecell as C
from labseq.core.workspace import Workspace

BIG = 60_000  # cells from which calculations show the busy indicator with a Stop button
MAX_PANELS = 12
# shown on the Open page until the pages have been tried on real files from a facility
NEW = ("**Single cell is new, please check your results.** So far it was tested on two published mouse datasets. Compare a few genes and cell "
       "numbers with what you already know.")


def data(ws: Workspace) -> C.SCData | None:
    d = ws.chrom_data(ws.dataset_id("scrna"))
    return d if isinstance(d, C.SCData) else None


def gone_note(ws: Workspace) -> None:
    """For a session saved with the simulated embryos of version 0.12.0 (taken out in :func:`labseq.project.load`)."""
    if ws.ui.get("old_example"):
        st.info("This session used the simulated embryo example, which is no longer part of IBlabSeq. Everything else in the session is still here. "
                "For single cell, load the new example (a published mouse ovary) or open your own file.", icon=":material/info:")


def needs(ws: Workspace) -> C.SCData | None:
    """The dataset shown, or a note on how to load one."""
    sd = data(ws)
    if sd is None:
        gone_note(ws)
        ui.note("Open a single-cell file first (or the example data).")
        if "sc_import" in ui.PAGES:
            st.page_link(ui.PAGES["sc_import"], label="Open a single-cell file", icon=":material/upload_file:")
        return None
    if not all(sd.slots[k].dir and C.ready(sd.slots[k]) for k in {sd.values, sd.counts_key} if k):
        try:
            ui.long_task("Preparing the single-cell file again", C.restore, sd, estimate=30)
        except C.SingleCellError as e:
            ui.problem(str(e), what="The single-cell file is needed for this page")
            return None
    return sd


def dsid(ws: Workspace) -> str:
    return ws.dataset_id("scrna")


def versus(sd: C.SCData | None) -> str:
    """'KO vs WT' with the names the file uses."""
    return f"{sd.target} vs {sd.reference}" if sd is not None and sd.target and sd.reference else "the conditions"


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
                "on the Open data page.")
    elif not (sd.reference and sd.target):
        ui.note(f"{what} needs two conditions (for example WT and KO, or young and old). Fill in the condition of each sample on the Open data "
                "page, or use each sample as its own group there.")
    else:
        return True
    if "sc_import" in ui.PAGES:
        st.page_link(ui.PAGES["sc_import"], label="Samples & conditions", icon=":material/group:")
    return False


# ------------------------------------------------------------------------- columns and their colours

NAMES = {"celltype": "Cell type", "condition": "Condition", "sample": "Replicate"}


def name_of(column: str) -> str:
    return NAMES.get(column, column)


def group_columns(sd: C.SCData) -> list[str]:
    return [c for c in sd.obs if sd.holds(c) in ("groups", "yes / no", "cell-cycle phase")]


def groupings(sd: C.SCData, most: int = 60, least: int = 1) -> list[str]:
    """What cells can be grouped by: cell type, condition, replicate, then every other column with groups."""
    used = set(sd.roles.values())
    have = [r for r in NAMES if sd.column(r) is not None] + [c for c in group_columns(sd) if c not in used]
    return [c for c in have if least <= len(sd.levels(c)) <= most]


def number_columns(sd: C.SCData) -> list[str]:
    return [c for c in sd.obs if sd.holds(c) == "number per cell"]


def _column(sd: C.SCData, role: str) -> str:
    return str((sd.roles.get(role, role) if role in C.ROLES else role) or "")


def colors(ws: Workspace, sd: C.SCData, role: str, levels: list[str] | None = None) -> dict[str, str]:
    """The colour of every level, the same on every page: picked by hand, from the file, or the app's palette."""
    lv = levels or sd.levels(role)
    if role == "condition":
        return {v: ws.style.color_for(v) for v in lv}
    col = _column(sd, role)
    if C.PHASE.match(col):
        return {v: SP.PHASE_COLORS.get(v.replace("/", ""), "#999999") for v in lv}
    return {v: c for v, c in SP.cell_colors(sd.levels(role), sd.colors.get(col)).items() if v in set(lv)}


def color_editor(ws: Workspace, sd: C.SCData, role: str, k: str, n_cols: int = 2) -> None:
    """Pick the colour of every level of a column; it is kept with the dataset and used on all pages. The key holds the colour, so that
    a picker never brings back an old one."""
    lv, col = sd.levels(role), _column(sd, role)
    if C.PHASE.match(col) and role != "condition":
        st.caption("Cell-cycle phases have fixed colours.")
        return
    now = colors(ws, sd, role)
    box = st.columns(n_cols)
    for i, v in enumerate(lv[:40]):
        new = box[i % n_cols].color_picker(v, now[v], key=f"scol_{k}_{ui.slug(role)}_{i}_{now[v][1:]}_editor")
        if new.lower() != now[v].lower():
            if role == "condition":
                ws.style.set_group_color(v, new)
            else:
                sd.colors[col] = {**now, v: new}
            st.rerun()
    st.caption("Kept for this column on every page.")


# ------------------------------------------------------------------------- which cells


def _base(ws: Workspace) -> str:
    return f"scf_{dsid(ws)}"


def rules(ws: Workspace) -> dict[str, dict]:
    """The cell filter set on the pages, as :func:`labseq.core.singlecell.filter_cells` takes it ({} = all cells)."""
    return st.session_state.get(f"_rules_{dsid(ws)}") or {}


def words(ws: Workspace, sd: C.SCData) -> str:
    return C.filter_cells(sd, rules(ws))[1]


def filter_bar(ws: Workspace, sd: C.SCData, what: str = "Plots and numbers on this page") -> np.ndarray:
    """Which cells the pages use. The same filter holds on every page that shows this box, for plots and for tests (``what`` says which)."""
    base, ss = _base(ws), st.session_state
    out: dict[str, dict] = {"columns": {}, "numbers": {}, "genes": {}}
    head = st.empty()

    now = ss.setdefault(f"_{base}_now", {})
    page = ui.slug(str(ws.ui.get("page_id", "")))

    def kept(k, draw, default=None, tidy=lambda v: v):
        """One box per page with a shared value: Streamlit empties a text box whose key is used on several pages."""
        wk = f"{base}_{k}_at_{page}"
        v = now[k] if k in now else ss.get(wk, default)
        if wk not in ss or ss.get(f"_seen_{wk}") != v or tidy(ss[wk]) != ss[wk]:
            ss[wk] = tidy(v if wk not in ss or ss.get(f"_seen_{wk}") != v else ss[wk])
        now[k] = ss[f"_seen_{wk}"] = draw(wk)
        return now[k]

    def pick(box, label, k, options, **kw):  # a level may be gone after the conditions were edited
        return kept(k, lambda wk: box.multiselect(label, options, key=wk, **{"placeholder": "All"} | kw), [], lambda v: [x for x in v if x in options])

    with st.expander("Choose cells", icon=":material/filter_alt:"):
        roles = [r for r in NAMES if sd.column(r) is not None and len(sd.levels(r)) > 1]
        plural = {"celltype": "Cell types", "condition": "Conditions", "sample": "Replicates"}
        for box, r in zip(st.columns(3), roles, strict=False):
            v = pick(box, plural[r], r, sd.levels(r))
            if v:
                out["columns"][r] = v
        c = st.columns(2)
        numbers = number_columns(sd)
        others = pick(c[0], "Other columns of the file", "others", [x for x in groupings(sd, 200) if x not in NAMES] + numbers, placeholder="None",
                      help="Any column: pick its groups, or set a smallest and largest value.")
        typed = now["genes"] = typed_gene(c[1], "Genes", f"{base}_genes", now.get("genes", ss.get(f"{base}_genes", "")), sd.gene_names, many=True, placeholder="e.g. Sox2, T",
                                          help="Keeps only the cells that have (or lack) these genes. Several genes, with commas between them: a cell must fit all of them.")
        for x in others:
            if x in numbers:
                v = pd.to_numeric(sd.obs[x], errors="coerce")
                c = st.columns([2, 1, 1], vertical_alignment="bottom")
                c[0].markdown(f"**{x}**  \n:small[{v.min():.4g} to {v.max():.4g}]")
                lo = kept(f"min_{ui.slug(x)}", lambda wk, c=c: c[1].number_input("at least", value=None, key=wk, placeholder="no limit"))
                hi = kept(f"max_{ui.slug(x)}", lambda wk, c=c: c[2].number_input("at most", value=None, key=wk, placeholder="no limit"))
                if lo is not None or hi is not None:
                    out["numbers"][x] = (lo, hi)
            else:
                v = pick(st, x, f"col_{ui.slug(x)}", sd.levels(x))
                if v:
                    out["columns"][x] = v
        names = [g for g in ui.parse_list(typed) if g][:8]
        for g in names:
            ids, _ = A.find_genes(sd.gene_names, [g])
            if not ids:
                near = close_names(sd, g)
                st.caption(f":material/search_off: {g} is not in this file." + (f" Did you mean {', '.join(near)}?" if near else ""))
                continue
            name = str(sd.gene_names[ids[0]])
            c = st.columns([2, 1, 1], vertical_alignment="bottom")
            c[0].markdown(f"**{name}**  \n:small[expression as on the plots, 0 to {float(sd.expr(ids[0]).max()):.2g}]")
            lo = kept(f"gmin_{ui.slug(name)}", lambda wk, c=c: c[1].number_input("more than", value=None, min_value=0.0, step=0.25, key=wk, placeholder="no limit",
                      help="0 keeps every cell in which the gene was seen. Empty: no lower limit."), 0.0)
            hi = kept(f"gmax_{ui.slug(name)}", lambda wk, c=c: c[2].number_input("at most", value=None, min_value=0.0, step=0.25, key=wk, placeholder="no limit",
                      help="For cells without the gene: empty the left box and write 0 here."))
            if lo is not None or hi is not None:
                out["genes"][ids[0]] = (lo, hi)

        def clear():
            for box in (ss, ss.get("_kept_widgets", {})):  # the limits; the lists and the gene box are emptied, not deleted
                for k in [k for k in list(box) if str(k).startswith((base, f"_seen_{base}")) and not isinstance(box[k], (list, str))]:
                    del box[k]
            ss[f"_{base}_now"] = {k: type(v)() for k, v in now.items() if isinstance(v, (list, str))}
            ss["_visit"] = ss.get("_visit", 0) + 1  # a new, empty gene box

        st.button("Use all cells", key=f"clear_{base}", on_click=clear, icon=":material/filter_alt_off:")
    out = {k: v for k, v in out.items() if v}
    mask, text = C.filter_cells(sd, out)
    n = int(mask.sum())
    if out and n < 10:
        ui.note(f"Only {n} cells fit this choice, so all cells are used instead.")
        out, mask, n, text = {}, np.ones(sd.n_cells, dtype=bool), sd.n_cells, ""
    ss[f"_rules_{dsid(ws)}"] = out
    if out:
        head.markdown(f":material/filter_alt: **{n:,} of {sd.n_cells:,} cells** ({text}). {what} use only these cells; the map itself was made with all cells.")
    else:
        head.caption(f"All {n:,} cells are used.")
    return mask


def filtered_means(ws: Workspace, sd: C.SCData, mask: np.ndarray, by: str = "celltype") -> A.TypeMeans:
    """Means per group (cell type, or another column) and replicate in the chosen cells."""
    if by == "celltype" and mask.all():
        return means(ws, sd)
    return calc(ws, f"means_{ui.slug(by)}", "Averaging the genes in these cells", A.type_means, sd, mask, by, sig=(by, hash(mask.tobytes())))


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
    emb = box.selectbox("Map", ms, format_func=map_name, key=f"{k}_map", help="The maps stored in the file, exactly as they are, and the maps of views made on Clusters & UMAP. Distances "
                        "between far-apart groups on a UMAP mean little: use it to look, not to measure.") if len(ms) > 1 else ms[0]
    dims = (0, 1)
    have = min(sd.embeddings[emb].shape[1], 20)
    if have > 2:
        short = "PC" if "pca" in emb.lower() else map_name(emb)
        c = box.columns(2)
        ax = [b.selectbox(f"{w} axis", range(have), i, format_func=lambda d: f"{short} {d + 1}", key=f"{k}_dim{i}")
              for i, (b, w) in enumerate(zip(c, ("Horizontal", "Vertical"), strict=True))]
        dims = (ax[0], ax[1])
    by = None
    opts = ["One map"]
    if split:
        opts += [r for r in ("condition", "sample") if sd.column(r) is not None and 2 <= len(sd.levels(r)) <= MAX_PANELS]
    if len(opts) > 1:
        by = box.selectbox("Panels", opts, key=f"{k}_split", format_func=lambda o: {"condition": "One per condition", "sample": "One per replicate"}.get(o, o))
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
    return {"emb": emb, "by": by, "equal": equal, "name": name, "dims": dims, "args": {
        "axes": SP.axis_names("PC" if name == "PCA" else name, var, dims), "numbers": numbers, "size": size}}


def scale_controls(k: str, panels: bool, box=st, default: tuple[float, float] = (0.0, 3.0)) -> dict[str, Any]:
    """The colour scale of a map: one for all panels (default), or fixed numbers that stay the same for every gene."""
    fixed = box.toggle("Fixed colour range", False, key=f"{k}_fix", help="The same numbers for every gene or score, so that different plots can be "
                       "compared. Off: the range fits the cells shown.")
    lim = None
    if fixed:
        c = box.columns(2)
        lo = c[0].number_input("From", value=default[0], step=0.5, key=f"{k}_lo")
        hi = c[1].number_input("To", value=default[1], step=0.5, key=f"{k}_hi")
        if hi > lo:
            lim = (float(lo), float(hi))
        else:
            box.caption("'To' must be larger than 'From'.")
    same = True
    if panels and not fixed:
        same = box.toggle("Same colour scale in every panel", True, key=f"{k}_same", help="On: colours can be compared between the panels. Off: each "
                          "panel has its own range and its own colour bar, so the same colour means different numbers.")
    return {"limits": lim, "same_scale": same}


def map_data(sd: C.SCData, ix: np.ndarray, xy: np.ndarray, m: dict, values, name: str, extra: dict) -> pd.DataFrame:
    """The numbers of a map: one row per cell."""
    d = pd.DataFrame({"cell": np.asarray(sd.barcodes)[ix].astype(str) if sd.barcodes is not None else ix, m["args"]["axes"][0]: xy[:, 0], m["args"]["axes"][1]: xy[:, 1],
                      name: np.asarray(values)})
    if "panel" in extra:
        d["panel"] = extra["panel"]
    return d


def map_cells(sd: C.SCData, m: dict, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Which cells to draw, their positions, and the panel arguments."""
    ix = np.flatnonzero(mask)
    xy = sd.embeddings[m["emb"]][:, list(m["dims"])]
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


def dots_choice(box, key: str, samples: bool = True) -> str:
    """Which dots a violin plot shows: the replicates' means (default), single cells, both or none."""
    opts = list(SP.DOTS) if samples else ["cells", "none"]
    return box.selectbox("Dots", opts, key=key, format_func=SP.DOTS.get, help="Samples: the mean of each replicate (what a test compares). Cells: "
                         f"single cells, at most {SP.CELL_DOTS} random ones per violin; the violin shape uses all cells.")


def map_how(m: dict, sd: C.SCData, color: str, extra: str = "") -> str:
    """How to read a map of cells. ``color``: what the colour stands for."""
    from labseq.analysis import sc_prepare as P  # late: the views module needs this one
    made = next((v for v in P.views(sd) if m.get("emb") in (v.umap, v.pcs)), None)
    where = (f"{m['name']} calculated in the app from the {int(made.cells.sum()):,} cells of the view '{made.name}'; the file's own map is unchanged."
             if made else f"{m['name']} from the file, unchanged.")
    t = f"Each dot is one cell, its colour shows {color}. Neighbours on the map have similar RNA; the distance between far groups means little. {where}"
    if m["equal"]:
        t += " Each panel shows the same number of randomly chosen cells."
    if sd.n_cells > SP.MAX_SCREEN:
        t += f" On screen at most {SP.MAX_SCREEN:,} random cells are drawn; downloads have all."
    return f"{t} {extra}".strip()


def no_map() -> None:
    ui.note("The file has no UMAP or other map of the cells. Ask the facility for a file that keeps it (obsm X_umap). The other pages work "
            "without it.")


# ------------------------------------------------------------------------- genes


def typed_gene(box, label: str, k: str, now: str, names: pd.Series, many: bool = False, **kw) -> str:
    """A text box for genes with suggestions. Each visit of a page or tab gets a new box that starts with ``now``: Streamlit draws a text
    box that was away for a while empty, although it still has its value. The text is remembered under ``k``, also in saved projects."""
    ss = st.session_state
    visit, wk, start = ss.get(f"_box_{k}") or (None, "", "")
    if visit != ss.get("_visit", 0) or wk not in ss:
        n = ss["_boxes"] = ss.get("_boxes", 0) + 1
        visit, wk, start = ss[f"_box_{k}"] = (ss.get("_visit", 0), f"{k}_visit{n}", now)
    g = box.text_input(label, start, key=wk, **kw).strip()
    suggest.genes(wk, names, many, box)
    ss.setdefault("_kept_widgets", {})[k] = g
    return g


def gene_box(ws: Workspace, sd: C.SCData, label: str = "Gene", default: str = "", box=st) -> str | None:
    """A gene by name; the last gene is kept on every single-cell page."""
    ss = st.session_state
    shared, k = f"_scgene_{dsid(ws)}", f"scgene_{dsid(ws)}"
    wk = f"{k}_{ui.slug(label)}"
    now = ss.get(shared) or ss.get(k) or default or first_gene(sd)
    g = ss[shared] = typed_gene(box, label, wk, now, sd.gene_names, help="Type the first letters and pick from the list, or write a full symbol or ID. The gene stays "
                                "selected on the other single-cell pages.")
    ss.setdefault("_kept_widgets", {})[k] = g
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
    names = [g for g in ("T", "Pou5f1", "Pgr", "Ptprc", "Col1a1", "Epcam", "Actb") for g in (g, g.upper()) if g in ids]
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


def figure(ws: Workspace, k: str, fig, static: Callable[[], Any], numbers: Callable[[], pd.DataFrame] | None = None, marks: str = "", **kw) -> Any:
    """:func:`labseq.ui.figure`, with two more switches in the palette menu: the figure in the size it will be printed, and (``numbers``)
    the values behind it as a table. ``marks``: what dots, lines and stars mean, written into the plot, also in the download."""
    on: dict[str, bool] = {}

    def more() -> None:
        on["size"] = st.toggle("Preview at print size", False, key=f"real_{k}", help="The downloaded figure in millimetres as on paper (width and fonts "
                               "from the Figure studio). If you can read it here at 100 % zoom, you can read it in the journal.")
        if numbers is not None:
            on["data"] = st.toggle("Show the plotted numbers", False, key=f"data_{k}", help="A table under the plot, with a download.")

    if marks:
        fig, plain = SP.note(fig, marks, kw.get("narrow", False)), static
        static = lambda: SP.s_note(plain(), marks)  # noqa: E731
    ev = ui.figure(ws, key(ws, k), fig, static, section=kw.pop("section", "Single cell"), more=more, **kw)
    if on.get("size"):
        real_size(static)
    if on.get("data"):
        t = numbers()
        named = not isinstance(t.index, pd.RangeIndex)
        st.dataframe(t.head(2000), width="stretch", height=300, hide_index=not named)
        if len(t) > 2000:
            st.caption(f"The first 2,000 of {len(t):,} rows; the download has all.")
        ui.table_download(t, f"numbers {kw.get('title') or k}", f"data_dl_{k}", index=named)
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
    st.html(f'<div style="overflow-x:auto;max-width:100%"><div style="background:#fff;display:inline-block;padding:2mm;border:1px solid #bbb"><img alt="Figure at print size" '
            f'src="data:image/png;base64,{b}" style="width:{w:.0f}mm;max-width:none"></div></div>')
    st.caption(f"{w:.0f} mm wide. One column in most journals is 85 to 90 mm, a full page about 180 mm; set the width in the Figure studio.")


def q_text(q: float) -> str:
    if not np.isfinite(q):
        return ""
    return "q < 0.001" if q < 0.001 else f"q = {q:.3f}" if q < 0.1 else f"q = {q:.2f}"


def test_notes(t: pd.DataFrame, groups: list[str], few: str = "too few<br>cells") -> dict[str, str]:
    """What to write above each group: the adjusted p-value, that there were too few cells, or "not tested" (one sample per group)."""
    def text(g: str) -> str:
        if g not in t.index:
            return few
        return q_text(t.loc[g, "padj"]) or ("not tested" if np.isfinite(t.loc[g].get("difference", np.nan)) else few)
    return {g: text(g) for g in groups}
