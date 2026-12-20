"""Gene lists: paste, view, combine and download the lists used across the app."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import ui
from labseq.analysis.genelists import match_genes, parse_genes, to_symbols
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


def read_gene_file(data: bytes, name: str) -> list[str]:
    """Genes from an uploaded CSV / TXT / Excel file."""
    import io

    if name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data))
    else:
        text = data.decode("utf-8", errors="replace")
        first = text.splitlines()[0] if text.strip() else ""
        if not any(sep in first for sep in (",", "\t", ";")):
            return parse_genes(text)
        sep = "\t" if "\t" in first else (";" if ";" in first and "," not in first else ",")
        df = pd.read_csv(io.StringIO(text), sep=sep)
    if df.empty:
        raise ValueError("The file is empty.")
    cols = {str(c).lower().strip(): c for c in df.columns}
    col = next((cols[c] for c in ("gene_name", "symbol", "gene", "gene_id", "genes", "name", "id") if c in cols),
               df.columns[0])
    return parse_genes("\n".join(df[col].dropna().astype(str)))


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

        with st.expander("Upload a list (CSV, TXT or Excel)", icon=":material/upload:"):
            up = st.file_uploader("Gene list file", type=["csv", "txt", "tsv", "xlsx", "xls"], key="gl_upload",
                                  help="For example a CSV downloaded from a GO term. The column named gene_name, "
                                       "gene_id, symbol or gene is used, else the first column. One list per file.")
            if up is not None:
                try:
                    genes = read_gene_file(up.getvalue(), up.name)
                except ValueError as e:
                    st.error(str(e))
                    genes = []
                if genes:
                    ids, missing = match_genes(genes, names) if len(names) else (genes, [])
                    st.caption(f"{len(genes)} genes in the file; {len(ids)} found in the data."
                               + (" Not found: " + ", ".join(missing[:20]) if missing else ""))
                    c = st.columns([2, 1])
                    nm = c[0].text_input("Name", up.name.rsplit(".", 1)[0], key="gl_up_name")
                    if c[1].button("Save list", key="gl_up_save", type="primary", icon=":material/bookmark_add:",
                                   disabled=not ids):
                        used = ui.save_gene_list(ws, nm, ids, f"file: {up.name}")
                        st.toast(f"Saved '{used}' ({len(ids)} genes)")
                        st.rerun()

        self._orthologs(ws, names)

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


    @staticmethod
    def _orthologs(ws: Workspace, names: pd.Series) -> None:
        from labseq.analysis import orthologs as OR

        with st.expander("Convert mouse ↔ human", icon=":material/swap_horiz:"):
            st.caption("Orthologs from HCOP (HGNC; pairs supported by at least 3 databases). Downloaded once "
                       "(about 5 MB) and kept on this computer.")
            store = ws.store("genelists")
            de = ws.store("de")
            srcs = ["Pasted genes", *[f"List: {n}" for n in store], *[f"DE table: {n}" for n in de]]
            c = st.columns([2, 1, 1])
            src = c[0].selectbox("Convert", srcs, key="gl_orth_src")
            genes: list[str] = []
            if src == "Pasted genes":
                genes = parse_genes(st.text_area("Genes", key="gl_orth_text", height=100,
                                                 placeholder="Symbols, one per line or separated by commas"))
            elif src.startswith("List: "):
                g = store[src[6:]]
                genes = to_symbols(g.genes, names) if len(names) else list(g.genes)
            else:
                genes = list(de[src[10:]].table["gene_name"].astype(str))
            guess = OR.guess_organism(genes) if genes else "mouse"
            frm = c[1].selectbox("From", list(OR.ORGANISMS), index=list(OR.ORGANISMS).index(guess),
                                 key=f"gl_orth_from_{guess}")
            to = c[2].selectbox("To", [o for o in OR.ORGANISMS if o != frm], key=f"gl_orth_to_{frm}")
            if not genes:
                return
            try:
                tab = ui.long_task("Matching orthologs", OR.convert, genes, frm, to, estimate=5)
            except Exception as e:  # noqa: BLE001 - explained
                ui.problem(e, what="Orthologs could not be matched")
                return
            st.caption(OR.summary(tab))
            if src.startswith("DE table: "):
                t = de[src[10:]].table.copy()
                t.insert(1, f"{to}_ortholog", tab["ortholog"].to_numpy())
                t.insert(2, f"{to}_all_orthologs", tab["all_orthologs"].to_numpy())
                st.dataframe(t.head(200), width="stretch", height=260)
                st.download_button("Download the table with orthologs (CSV)", t.to_csv().encode(),
                                   f"{ui.slug(src[10:])}_{to}_orthologs.csv", "text/csv", key="gl_orth_dl_de",
                                   icon=":material/download:")
                return
            st.dataframe(tab, hide_index=True, width="stretch", height=240)
            cc = st.columns([2, 1, 1])
            nm = cc[0].text_input("Save as", f"{src.split(': ', 1)[-1]} ({to})", key="gl_orth_name")
            out = [g for g in dict.fromkeys(tab["ortholog"]) if g]
            if cc[1].button("Save list", key="gl_orth_save", icon=":material/bookmark_add:", disabled=not out,
                            help="Kept as symbols of the other organism (for example to compare with a human "
                                 "gene set or a published human list)."):
                used = ui.save_gene_list(ws, nm, out, f"orthologs ({frm} -> {to})")
                st.toast(f"Saved '{used}' ({len(out)} genes)")
                st.rerun()
            cc[2].download_button("CSV", tab.to_csv(index=False).encode(), "orthologs.csv", "text/csv",
                                  key="gl_orth_dl", icon=":material/download:", width="stretch")


MODULE = GeneLists(
    id="gene_lists",
    name="Gene lists",
    category="Data",
    description="Paste, save, combine and download gene lists; reuse them for highlighting, heatmaps and GO.",
    icon=":material/format_list_bulleted:",
    order=20,
)
