"""Gene lists: paste, view, combine and download the lists used across the app."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import ui
from labseq.analysis.genelists import match_genes, parse_genes, to_symbols
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


class GeneLists(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Gene lists")
        st.write("Lists you make here, or save from a plot selection, heatmap clusters or overlaps, can be "
                 "highlighted on volcano and MA plots, drawn as heatmaps and tested for GO terms.")
        names = ws.counts.gene_names if ws.counts is not None else pd.Series(dtype=str)

        with st.expander("New list from pasted genes", expanded=not ws.has("genelists"), icon=":material/add:"):
            c = st.columns([1, 2])
            name = c[0].text_input("Name", "My genes", key="gl_new_name")
            text = c[1].text_area("Genes", key="gl_new_text", height=120,
                                  placeholder="One per line, or separated by commas / spaces / tabs")
            typed = parse_genes(text)
            if typed:
                if len(names):
                    ids, missing = match_genes(typed, names)
                    st.caption(f"{len(ids)} of {len(typed)} found in the data."
                               + (" Not found: " + ", ".join(missing[:20]) if missing else ""))
                else:
                    ids = typed
                    st.caption("No data loaded: the list is kept as typed and matched when data is loaded.")
                if st.button("Save list", key="gl_new_save", type="primary", icon=":material/bookmark_add:",
                             disabled=not ids):
                    used = ui.save_gene_list(ws, name, ids, "pasted")
                    st.toast(f"Saved '{used}'")
                    st.rerun()

        store = ws.store("genelists")
        if not store:
            return
        st.subheader(f"Saved lists ({len(store)})")
        rows = [{"List": n, "Genes": len(g), "From": g.source, "Created": g.created.strftime("%H:%M")}
                for n, g in store.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        c = st.columns([2, 1])
        pick = c[0].selectbox("Open list", list(store), key="gl_pick")
        if pick:
            g = store[pick]
            syms = to_symbols(g.genes, names) if len(names) else g.genes
            df = pd.DataFrame({"gene_id": g.genes, "gene_name": syms})
            st.dataframe(df, hide_index=True, width="stretch", height=240)
            cc = st.columns([1, 1, 1, 3])
            cc[0].download_button("CSV", data=df.to_csv(index=False).encode(), file_name=f"{ui.slug(pick)}.csv",
                                  mime="text/csv", key="gl_csv", icon=":material/download:", width="stretch")
            cc[1].download_button("Symbols (txt)", data="\n".join(syms).encode(), file_name=f"{ui.slug(pick)}.txt",
                                  mime="text/plain", key="gl_txt", icon=":material/download:", width="stretch")
            if cc[2].button("Delete", key="gl_delete", icon=":material/delete:", width="stretch"):
                del store[pick]
                st.rerun()

        if len(store) >= 2:
            st.subheader("Combine lists")
            c = st.columns([2, 1, 1])
            sel = c[0].multiselect("Lists", list(store), key="gl_comb_lists")
            op = c[1].selectbox("Operation", ["Union (in any)", "Intersection (in all)", "First minus the others"],
                                key="gl_comb_op")
            nm = c[2].text_input("New name", "Combined", key="gl_comb_name")
            if st.button("Make list", key="gl_combine", icon=":material/join:", disabled=len(sel) < 2):
                sets = [list(store[x].genes) for x in sel]
                if op.startswith("Union"):
                    out = list(dict.fromkeys(g for s in sets for g in s))
                elif op.startswith("Intersection"):
                    common = set(sets[0]).intersection(*map(set, sets[1:]))
                    out = [g for g in sets[0] if g in common]
                else:
                    other = set().union(*map(set, sets[1:]))
                    out = [g for g in sets[0] if g not in other]
                used = ui.save_gene_list(ws, nm, out, op.split(" ")[0].lower())
                st.toast(f"Saved '{used}' ({len(out)} genes)")
                st.rerun()


MODULE = GeneLists(
    id="gene_lists",
    name="Gene lists",
    category="Data",
    description="Paste, save, combine and download gene lists; reuse them for highlighting, heatmaps and GO.",
    icon=":material/format_list_bulleted:",
    order=20,
)
