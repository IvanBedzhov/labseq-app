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


FIGURE_FORMATS = (("svg", "image/svg+xml"), ("pdf", "application/pdf"), ("png", "image/png"),
                  ("tiff", "image/tiff"))


def figure(ws: Workspace, key: str, fig: Any, static: Callable[[], Any] | None = None,
           section: str = "", title: str = "", caption: str = "", select: bool = False) -> Any:
    """Show an interactive figure with download (SVG/PDF/PNG/TIFF) and 'add to report' controls.

    With ``select=True`` points can be picked by click, box or lasso; the selection event is returned
    (see :func:`labseq.plots.selected_gene_ids`).
    """
    name = slug(title or key)
    config = {"displaylogo": False, "toImageButtonOptions": {"format": "svg", "filename": name}}
    if select:
        event = st.plotly_chart(fig, key=f"plot_{key}", config=config, on_select="rerun",
                                selection_mode=("points", "box", "lasso"))
    else:
        event = None
        st.plotly_chart(fig, key=f"plot_{key}", config=config)
    if caption:
        st.caption(caption)
    cols = st.columns([1, 1, 1, 1, 2, 2])
    if static is not None:
        from labseq.static_plots import to_bytes

        for col, (fmt, mime) in zip(cols[:4], FIGURE_FORMATS, strict=True):
            col.download_button(fmt.upper(), data=lambda f=fmt: to_bytes(static(), f), file_name=f"{name}.{fmt}",
                                mime=mime, key=f"dl_{fmt}_{key}", icon=":material/download:", width="stretch",
                                help="Publication export using the settings on the Figure style page"
                                if fmt == "svg" else None)
    in_report = key in ws.report
    if cols[4].button("In report" if in_report else "Add to report", key=f"rep_{key}", disabled=in_report,
                      icon=":material/check:" if in_report else ":material/add:", width="stretch",
                      help="Also makes the figure available in the Figure builder."):
        ws.add_to_report(key, ReportItem(section=section, title=title or key, figure=fig, static=static,
                                         text=caption))
        st.rerun()
    return event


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


def gene_set_picker(key: str) -> tuple[str, dict[str, list[str]]] | None:
    """Pick gene sets: an Enrichr library (downloaded once, then cached) or a GMT file."""
    from labseq.analysis import enrichment as E
    from labseq.core.io import InputError, read_gmt

    src = st.radio("Gene sets", ["Enrichr library (GO, KEGG, Reactome, Hallmark…)", "My own GMT file"],
                   key=f"{key}_src", horizontal=True)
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
                       help="Downloaded from Enrichr the first time, then kept on this computer.")
    if not st.session_state.get(f"{key}_loaded") == (organism, lib):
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
            picked_sets = gene_set_picker(f"{key}_gs")
            if picked_sets is not None:
                lib, sets = picked_sets
                terms = st.multiselect("Terms", sorted(sets), key=f"{key}_terms",
                                       placeholder="Type to search, e.g. Polycomb, hypoxia, cell cycle")
                for t in terms:
                    ids, _ = match_genes(sets[t], gene_names)
                    out[t[:60]] = ids
    return {k: v for k, v in out.items() if v}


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
