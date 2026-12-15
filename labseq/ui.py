"""Shared Streamlit widgets used by modules."""

from __future__ import annotations

import io
import re
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from labseq.core.registry import DATA_KINDS, Module
from labseq.core.workspace import ReportItem, Workspace


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "figure"


def needs(ws: Workspace, module: Module) -> bool:
    """Show what is missing before a module can run. Returns True when ready."""
    missing = module.missing(ws)
    if not missing:
        return True
    st.info("This step needs " + " and ".join(DATA_KINDS.get(k, k) for k in missing) + " first.",
            icon=":material/info:")
    return False


PAGES: dict[str, Any] = {}  # module id -> st.Page, filled by the app (for "open in…" buttons)


def open_page(module_id: str, **state: Any) -> None:
    """Switch to another page, optionally setting some of its widgets first."""
    for k, v in state.items():
        st.session_state[k] = v
    page = PAGES.get(module_id)
    if page is not None:
        st.switch_page(page)


FIGURE_FORMATS = (("svg", "image/svg+xml"), ("pdf", "application/pdf"), ("png", "image/png"),
                  ("tiff", "image/tiff"))


def figure_kind(fig: Any) -> str | None:
    """The plot kind a figure was drawn as (set by :func:`labseq.style.styled`)."""
    try:
        meta = fig.layout.meta
        return meta.get("kind") if isinstance(meta, dict) else None
    except AttributeError:
        return None


def figure(ws: Workspace, key: str, fig: Any, static: Callable[[], Any] | None = None,
           section: str = "", title: str = "", caption: str = "", select: bool = False,
           kind: str | None = None) -> Any:
    """Show an interactive figure with download (SVG/PDF/PNG/TIFF), appearance and 'add to report' controls.

    With ``select=True`` points can be picked by click, box or lasso; the selection event is returned
    (see :func:`labseq.plots.selected_gene_ids`).
    """
    name = slug(title or key)
    kind = kind or figure_kind(fig)
    config = {"displaylogo": False, "toImageButtonOptions": {"format": "svg", "filename": name}}
    # theme=None: the figure's own colours (set from the app theme in labseq.plots), not Streamlit's
    if select:
        event = st.plotly_chart(fig, key=f"plot_{key}", config=config, on_select="rerun", theme=None,
                                selection_mode=("points", "box", "lasso"))
    else:
        event = None
        st.plotly_chart(fig, key=f"plot_{key}", config=config, theme=None)
    if caption:
        st.caption(caption)
    cols = st.columns([1, 1, 1, 1, 2, 2])
    if static is not None:
        from labseq.static_plots import to_bytes

        for col, (fmt, mime) in zip(cols[:4], FIGURE_FORMATS, strict=True):
            col.download_button(fmt.upper(), data=lambda f=fmt: to_bytes(static(), f), file_name=f"{name}.{fmt}",
                                mime=mime, key=f"dl_{fmt}_{key}", icon=":material/download:", width="stretch",
                                help="Publication export using the settings in the Figure studio"
                                if fmt == "svg" else None)
    in_report = key in ws.report
    if cols[4].button("In report" if in_report else "Add to report", key=f"rep_{key}", disabled=in_report,
                      icon=":material/check:" if in_report else ":material/add:", width="stretch",
                      help="Also makes the figure available in the Figure studio."):
        ws.add_to_report(key, ReportItem(section=section, title=title or key, figure=fig, static=static,
                                         text=caption, kind=kind or ""))
        st.rerun()
    if kind:
        with cols[5].popover("Appearance", icon=":material/tune:", width="stretch"):
            appearance_controls(ws, kind, f"ap_{key}")
    return event


# --------------------------------------------------------------------------- appearance

def _sync(key: str, value: Any) -> None:
    """Show the current setting in a widget (several widgets can edit the same setting).

    Set on every run, not only when it differs: a widget inside a popover is only drawn when the popover
    opens, and without a fresh value it would show (and then send back) its default.
    """
    st.session_state[key] = value


def _set_kind(ws: Workspace, kind: str | None, name: str, key: str, transform: Callable | None = None) -> None:
    v = st.session_state.get(key)
    if transform is not None:
        v = transform(v)
    if kind:
        ws.style.set_kind(kind, name, v)
    else:
        setattr(ws.style, name, v)


SAME = "Same as all figures"


def appearance_controls(ws: Workspace, kind: str | None, key: str) -> None:
    """Colours and look of one plot kind (``kind=None``: of all figures). Changes apply at once."""
    from labseq import style as ST

    eff = ws.style.for_kind(kind) if kind else ws.style
    own = ws.style.kinds.get(kind or "", {})
    scope = "these plots" if kind else "all figures"
    if kind:
        st.caption(f"Settings for **{ST.PLOT_KINDS.get(kind, kind)}** only. Everything else follows the "
                   "Figure studio.")

    def widget(fn, label, name, *args, transform=None, **kw):
        k = f"{key}_{name}"
        _sync(k, kw.pop("value"))
        return fn(label, *args, key=k, on_change=_set_kind, args=(ws, kind, name, k, transform), **kw)

    c = st.columns(2)
    widget(c[0].selectbox, "Group colours (palette)", "palette", list(ST.PALETTES), value=eff.palette)
    widget(c[1].selectbox, "Up / down colours", "up_down", list(ST.UP_DOWN), value=eff.up_down,
           help="Preset pair; the two pickers below override it.")
    c = st.columns(4)
    widget(c[0].color_picker, "Up", "up_color", value=eff.up)
    widget(c[1].color_picker, "Down", "down_color", value=eff.down)
    widget(c[2].color_picker, "Not significant", "ns_color", value=eff.ns_color)
    widget(c[3].color_picker, "Highlight", "highlight_color", value=eff.highlight_color)
    c = st.columns(2)
    widget(c[0].selectbox, "Heatmap colours (z-score, fold change)", "diverging", ST.DIVERGING, value=eff.diverging)
    widget(c[1].selectbox, "Colour scale (counts, p-values)", "sequential", ST.SEQUENTIAL, value=eff.sequential)
    c = st.columns(3)
    widget(c[0].slider, "Point size", "point_size", 0.3, 3.0, step=0.1, value=float(eff.point_size))
    widget(c[1].slider, "Point opacity", "opacity", 0.1, 1.0, step=0.05, value=float(min(eff.opacity, 1.0)))
    widget(c[2].toggle, "Outline points", "outline", value=bool(eff.outline))
    c = st.columns(3)
    widget(c[0].slider, "Text size on screen (px)", "font_size", 9.0, 24.0, step=1.0, value=float(eff.font_size))
    widget(c[1].slider, "Text size in exports (pt)", "export_font_size", 5.0, 20.0, step=0.5,
           value=float(eff.export_font_size))
    widget(c[2].slider, "Gene labels", "label_size", 0.5, 1.5, step=0.05, value=float(eff.label_size))
    c = st.columns(4)
    widget(c[0].slider, "Titles", "title_scale", 0.8, 2.0, step=0.05, value=float(eff.title_scale))
    widget(c[1].selectbox, "Legend", "legend", ST.LEGENDS, value=eff.legend,
           format_func=lambda x: {"auto": "Plot default"}.get(x, x.capitalize()))
    widget(c[2].slider, "Height on screen", "height_scale", 0.5, 2.5, step=0.1, value=float(eff.height_scale))
    widget(c[3].slider, "Height in exports", "export_scale", 0.5, 2.5, step=0.1, value=float(eff.export_scale))
    widget(st.toggle, "Grid lines", "grid", value=bool(eff.grid))
    if kind and own:
        if st.button(f"Use the settings of all figures for {scope}", key=f"{key}_reset", icon=":material/restart_alt:"):
            ws.style.reset_kind(kind)
            st.rerun()


def table_download(df: pd.DataFrame, name: str, key: str, index: bool = True) -> None:
    c1, c2, _ = st.columns([1, 1, 5])
    c1.download_button("CSV", data=lambda: df.to_csv(index=index).encode(), file_name=f"{slug(name)}.csv",
                       mime="text/csv", key=f"csv_{key}", icon=":material/download:", width="stretch")

    def _xlsx() -> bytes:
        buf = io.BytesIO()
        df.to_excel(buf, index=index, sheet_name=slug(name)[:31])
        return buf.getvalue()

    c2.download_button("Excel", data=_xlsx, file_name=f"{slug(name)}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key=f"xlsx_{key}", icon=":material/download:", width="stretch")


def gene_set_picker(key: str, ws: Workspace | None = None) -> tuple[str, dict[str, list[str]]] | None:
    """Pick gene sets: an Enrichr library (downloaded once, then cached), a GMT file, or my saved gene lists."""
    from labseq.analysis import enrichment as E
    from labseq.core.io import InputError, read_gmt

    opts = ["Enrichr library (GO, KEGG, Reactome, Hallmark, WikiPathways…)", "My own GMT file"]
    if ws is not None and ws.has("genelists"):
        opts.append("My saved gene lists")
    src = st.radio("Gene sets", opts, key=f"{key}_src", horizontal=True)
    if src.startswith("My saved"):
        from labseq.analysis.genelists import to_symbols

        names = ws.counts.gene_names if ws.counts is not None else pd.Series(dtype=str)
        store = ws.store("genelists")
        pick = st.multiselect("Saved lists to use as gene sets", list(store), default=list(store), key=f"{key}_my")
        if not pick:
            return None
        sets = {n: to_symbols(store[n].genes, names) if len(names) else list(store[n].genes) for n in pick}
        return "My gene lists", sets
    if src.startswith("My own"):
        up = st.file_uploader("GMT file", type=["gmt", "txt", "gz"], key=f"{key}_gmt")
        if up is None:
            return None
        try:
            return up.name, read_gmt(up.getvalue())
        except InputError as e:
            st.error(str(e))
            return None
    c1, c2 = st.columns([1, 3])
    organism = c1.selectbox("Organism", E.ORGANISMS, key=f"{key}_org",
                            help="Mouse genes are matched to the (upper-case) symbols Enrichr uses.")
    libs = E.available_libraries("Human" if organism == "Mouse" else organism)
    default = next((x for x in libs if x.startswith("GO_Biological_Process")), libs[0])
    lib = c2.selectbox("Library", libs, index=libs.index(default), key=f"{key}_lib",
                       help="Downloaded from Enrichr the first time, then kept on this computer. MSigDB Hallmark, "
                            "Reactome and WikiPathways are in the list too.")
    if not st.session_state.get(f"{key}_loaded") == (organism, lib) and not E.is_cached(
            lib, "Human" if organism == "Mouse" else organism):
        if st.button("Load gene sets", key=f"{key}_load", icon=":material/cloud_download:"):
            try:
                with st.spinner(f"Getting {lib}…"):
                    E.load_library(lib, "Human" if organism == "Mouse" else organism)
                st.session_state[f"{key}_loaded"] = (organism, lib)
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))
        return None
    return lib, E.load_library(lib, "Human" if organism == "Mouse" else organism)


def pick_result(ws: Workspace, kind: str, label: str, key: str) -> Any:
    store = ws.store(kind)
    names = list(store)
    if not names:
        return None
    name = st.selectbox(label, names, index=len(names) - 1, key=key)
    return store[name]


# --------------------------------------------------------------------------- gene lists

def save_gene_list(ws: Workspace, name: str, genes: list[str], source: str = "") -> str:
    """Store a gene list (gene IDs) under ``name`` (made unique) and return the name used."""
    from labseq.analysis.genelists import GeneList

    store = ws.store("genelists")
    base = name.strip() or "Gene list"
    final = base
    i = 2
    while final in store and list(store[final].genes) != list(genes):
        final = f"{base} ({i})"
        i += 1
    ws.put("genelists", final, GeneList(final, list(genes), source))
    return final


def gene_list_input(ws: Workspace, key: str, gene_names: pd.Series, label: str = "Gene lists",
                    allow_sets: bool = True, help: str | None = None) -> dict[str, list[str]]:
    """Pick saved gene lists and/or paste genes. Returns name -> gene IDs (matched to ``gene_names``).

    ``gene_names`` is indexed by gene ID with symbols as values (e.g. a DE table's ``gene_name``).
    """
    from labseq.analysis.genelists import match_genes, parse_genes

    out: dict[str, list[str]] = {}
    saved = ws.store("genelists")
    c1, c2 = st.columns([1, 1])
    picked = c1.multiselect(f"{label}: saved lists", list(saved), key=f"{key}_saved",
                            help="Lists you saved from a plot selection, heatmap clusters, overlaps or the "
                                 "Gene lists page.", placeholder="Choose saved lists")
    text = c2.text_area(f"{label}: paste genes", key=f"{key}_paste", height=68,
                        help=help or "Symbols or IDs, one per line or separated by commas/spaces "
                                     "(e.g. paste a column from Excel).",
                        placeholder="Ezh2\nSuz12\nEed")
    for name in picked:
        ids, _ = match_genes(saved[name].genes, gene_names)
        out[name] = ids
    typed = parse_genes(text)
    if typed:
        ids, missing = match_genes(typed, gene_names)
        out["Pasted genes"] = ids
        msg = f"{len(ids)} of {len(typed)} pasted genes found."
        if missing:
            msg += " Not found: " + ", ".join(missing[:15]) + ("…" if len(missing) > 15 else "")
        c2.caption(msg)
        if ids:
            sc1, sc2 = c2.columns([2, 1])
            nm = sc1.text_input("Save as", "My genes", key=f"{key}_paste_name", label_visibility="collapsed")
            if sc2.button("Save list", key=f"{key}_paste_save", icon=":material/bookmark_add:"):
                used = save_gene_list(ws, nm, ids, "pasted")
                st.toast(f"Saved gene list '{used}' ({len(ids)} genes)")
    if allow_sets:
        with st.expander("Add a pathway or GO term", icon=":material/hub:"):
            picked_sets = gene_set_picker(f"{key}_gs", ws)
            if picked_sets is not None:
                lib, sets = picked_sets
                terms = st.multiselect("Terms", sorted(sets), key=f"{key}_terms",
                                       placeholder="Type to search, e.g. Polycomb, hypoxia, cell cycle")
                for t in terms:
                    ids, _ = match_genes(sets[t], gene_names)
                    out[t[:60]] = ids
                if terms:
                    edited = term_genes_editor(ws, f"{key}_te", terms, sets, gene_names)
                    for t, ids in edited.items():
                        out[t[:60]] = ids
    return {k: v for k, v in out.items() if v}


def term_genes_editor(ws: Workspace, key: str, terms: list[str], sets: dict[str, list[str]],
                      gene_names: pd.Series) -> dict[str, list[str]]:
    """Click a term to see its genes (A to Z), edit them, save them as a gene list or download a CSV.

    Returns term -> edited gene IDs for terms whose list was edited and is used in the plot.
    """
    from labseq.analysis.genelists import match_genes, parse_genes, to_symbols

    out: dict[str, list[str]] = {}
    term = st.pills("Click a term to see and edit its genes", terms, key=f"{key}_open",
                    format_func=lambda t: t if len(t) < 50 else t[:49] + "…")
    if not term:
        return out
    ids, missing = match_genes(sets[term], gene_names)
    in_data = sorted(dict.fromkeys(to_symbols(ids, gene_names)), key=str.upper)
    tk = f"{key}_txt_{slug(term)[:40]}"
    with st.container(border=True):
        st.markdown(f"**{term}**")
        st.caption(f"{len(sets[term])} genes in the term, {len(in_data)} of them in your data (shown A to Z). "
                   "Edit the list (one gene per line), then save or download it."
                   + (f" Not in your data: {', '.join(sorted(missing, key=str.upper)[:25])}"
                      + ("…" if len(missing) > 25 else "") if missing else ""))
        text = st.text_area("Genes", "\n".join(in_data), key=tk, height=220, label_visibility="collapsed")
        genes = parse_genes(text)
        new_ids, not_found = match_genes(genes, gene_names)
        edited = sorted(genes, key=str.upper) != in_data
        if not_found:
            st.caption("Not in your data: " + ", ".join(not_found[:20]))
        c = st.columns([2, 1, 1])
        nm = c[0].text_input("Name", term[:60], key=f"{tk}_name", label_visibility="collapsed")
        if c[1].button("Save as my gene list", key=f"{tk}_save", icon=":material/bookmark_add:", width="stretch",
                       disabled=not new_ids):
            used = save_gene_list(ws, nm, new_ids, f"term: {term[:40]}" + (" (edited)" if edited else ""))
            st.toast(f"Saved gene list '{used}' ({len(new_ids)} genes)")
        csv = pd.DataFrame({"gene_name": to_symbols(new_ids, gene_names), "gene_id": new_ids})
        c[2].download_button("Download CSV", data=csv.to_csv(index=False).encode(), file_name=f"{slug(nm)}.csv",
                             mime="text/csv", key=f"{tk}_csv", icon=":material/download:", width="stretch",
                             help="Load it again later on the Gene lists page (Upload a list).")
        if edited and st.toggle("Use my edited list in this plot", True, key=f"{tk}_use"):
            out[term] = new_ids
    return out


def selection_actions(ws: Workspace, ids: list[str], key: str, gene_names: pd.Series,
                      label_key: str | None = None) -> None:
    """Under a plot: what to do with the points picked by click / box / lasso."""
    if not ids:
        st.caption("Tip: click a point, or use the box / lasso tool in the plot's toolbar, to pick genes. "
                   "You can label them or save them as a gene list.")
        return
    names = [str(gene_names.get(i, i)) for i in ids]
    with st.container(border=True):
        st.write(f"**{len(ids)} genes selected:** " + ", ".join(names[:30]) + ("…" if len(names) > 30 else ""))
        c = st.columns([2, 1, 1])
        nm = c[0].text_input("List name", f"Selection {len(ws.store('genelists')) + 1}", key=f"{key}_selname",
                             label_visibility="collapsed")
        if c[1].button("Save as gene list", key=f"{key}_selsave", icon=":material/bookmark_add:", width="stretch"):
            used = save_gene_list(ws, nm, ids, "plot selection")
            st.toast(f"Saved '{used}' ({len(ids)} genes)")
        if label_key:
            c[2].button("Label these", key=f"{key}_sellab", icon=":material/label:", width="stretch",
                        on_click=_add_labels, args=(label_key, names))


def _add_labels(label_key: str, names: list[str]) -> None:
    cur = st.session_state.get(label_key, "")
    st.session_state[label_key] = ", ".join(dict.fromkeys([*parse_list(cur), *names]))


def parse_list(text: str) -> list[str]:
    from labseq.analysis.genelists import parse_genes

    return parse_genes(text or "")


# --------------------------------------------------------------------------- tables you can click

def table_picks(key: str) -> list[str]:
    """Row IDs (index values) the user clicked in :func:`gene_table` ``key`` (read before drawing the plot)."""
    if not st.session_state.get(f"{key}_show", True):
        return []
    ver = st.session_state.get(f"{key}_ver", 0)
    ev = st.session_state.get(f"{key}_df{ver}")
    idx = st.session_state.get(f"{key}__idx", [])
    try:
        rows = ev["selection"]["rows"] if isinstance(ev, dict) else ev.selection.rows
    except (AttributeError, KeyError, TypeError):
        return []
    return [idx[r] for r in rows if 0 <= r < len(idx)]


def _clear_picks(key: str) -> None:
    st.session_state[f"{key}_ver"] = st.session_state.get(f"{key}_ver", 0) + 1


def gene_table(df: pd.DataFrame, key: str, *, title: str = "Table", search_cols: tuple[str, ...] = ("gene_name",),
               column_config: dict | None = None, height: int = 320, show_label: str = "Show the genes I click "
               "on the plot", download_name: str | None = None, what: str = "genes") -> list[str]:
    """A searchable table under a plot. Clicking rows picks them (returned as index values).

    Use :func:`table_picks` with the same ``key`` before drawing the plot to show the picked rows on it.
    """
    with st.container(border=True):
        c = st.columns([3, 2, 1])
        c[0].markdown(f"**{title}**")
        q = c[0].text_input("Search", key=f"{key}_q", placeholder=f"Search {what}…", label_visibility="collapsed",
                            help="Part of a name or ID; several separated by commas or spaces.")
        c[1].toggle(show_label, True, key=f"{key}_show",
                    help=f"Click rows (tick the box on the left) to pick {what}; they are labelled on the plot.")
        c[2].button("Clear", key=f"{key}_clear", icon=":material/close:", on_click=_clear_picks, args=(key,),
                    width="stretch")
        t = df
        terms = [x for x in parse_list(q)] if q else []
        if terms:
            mask = pd.Series(False, index=t.index)
            hay = [t.index.astype(str).to_series(index=t.index)] + [t[c_].astype(str) for c_ in search_cols
                                                                     if c_ in t.columns]
            for term in terms:
                for h in hay:
                    mask |= h.str.contains(term, case=False, regex=False)
            t = t[mask]
        st.session_state[f"{key}__idx"] = list(t.index)
        ver = st.session_state.get(f"{key}_ver", 0)
        ev = st.dataframe(t, key=f"{key}_df{ver}", on_select="rerun", selection_mode="multi-row", height=height,
                          width="stretch", column_config=column_config)
        try:
            rows = ev.selection.rows
        except AttributeError:
            rows = []
        picked = [t.index[r] for r in rows if 0 <= r < len(t)]
        st.caption(f"{len(t):,} of {len(df):,} rows" + (f" · {len(picked)} picked" if picked else ""))
        if download_name:
            table_download(t, download_name, f"{key}_dl")
    return [str(x) for x in picked]


# --------------------------------------------------------------------------- long tasks

class Progress:
    """Shared progress of a background task: set ``frac`` (0-1) and ``text`` from the worker."""

    def __init__(self) -> None:
        self.frac: float | None = None
        self.text = ""

    def __call__(self, frac: float, text: str = "") -> None:
        self.frac = float(max(0.0, min(1.0, frac)))
        if text:
            self.text = text


def long_task(label: str, fn: Callable[..., Any], *args, estimate: float = 30.0, **kw) -> Any:
    """Run ``fn`` with a progress bar. ``fn`` may accept ``progress=`` (a :class:`Progress`) to report its
    steps; otherwise the bar follows the expected duration (``estimate`` seconds)."""
    import inspect
    import threading
    import time

    prog = Progress()
    if "progress" in inspect.signature(fn).parameters:
        kw["progress"] = prog
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["result"] = fn(*args, **kw)
        except BaseException as e:  # noqa: BLE001 - re-raised in the script thread
            box["error"] = e

    t = threading.Thread(target=work, daemon=True)
    bar = st.progress(0.0, text=label)
    start = time.time()
    t.start()
    while t.is_alive():
        t.join(0.25)
        el = time.time() - start
        frac = prog.frac if prog.frac is not None else min(0.95, 1 - pow(2.718, -el / max(estimate, 1)))
        bar.progress(frac, text=f"{label} {prog.text and '· ' + prog.text}  ({el:.0f} s)")
    bar.empty()
    if "error" in box:
        raise box["error"]
    return box.get("result")


# --------------------------------------------------------------------------- widget memory

_KEEP_TYPES = {"bool_value", "string_value", "double_value", "int_value", "string_array_value",
               "double_array_value", "int_array_value"}


def widget_values() -> dict[str, Any]:
    """Settings of all widgets that hold a value (not buttons or uploads), including remembered ones from
    pages not shown right now."""
    ss = st.session_state
    out = dict(ss.get("_kept_widgets", {}))
    try:
        from streamlit.runtime.state import get_session_state

        state = get_session_state()._state
        meta = state._new_widget_state.widget_metadata
        for k in list(ss.keys()):
            if not isinstance(k, str) or k.startswith("_"):
                continue
            wid = state._key_id_mapper.get_id_from_key(k)
            md = meta.get(wid) if wid else None
            if md is not None and md.value_type in _KEEP_TYPES:
                out[k] = ss[k]
    except Exception:  # noqa: BLE001
        pass
    return out


def remember_widgets(restore: bool) -> None:
    """Keep widget settings when the user switches page (Streamlit forgets widgets that are not shown).

    Call with ``restore=True`` before the page is drawn and ``restore=False`` after it.
    """
    ss = st.session_state
    kept = ss.setdefault("_kept_widgets", {})
    if restore:
        for k, v in kept.items():
            if k not in ss:
                try:
                    ss[k] = v
                except Exception:  # noqa: BLE001 - e.g. a widget that cannot be set
                    pass
        return
    try:
        from streamlit.runtime.state import get_session_state

        state = get_session_state()._state
        meta = state._new_widget_state.widget_metadata
        for k in list(ss.keys()):
            if not isinstance(k, str) or k.startswith("_"):
                continue
            wid = state._key_id_mapper.get_id_from_key(k)
            md = meta.get(wid) if wid else None
            if md is not None and md.value_type in _KEEP_TYPES:
                kept[k] = ss[k]
    except Exception:  # noqa: BLE001 - Streamlit internals changed: just don't remember
        pass
