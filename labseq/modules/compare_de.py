"""Compare DE results: UpSet and Venn overlaps, and fold change vs fold change."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import compare as C
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "Comparisons"


def de_sets(ws: Workspace, names: list[str], direction: str) -> dict[str, set[str]]:
    out = {}
    for n in names:
        sig = ws.store("de")[n].significant()
        if direction == "Up":
            sig = sig[sig["log2FoldChange"] > 0]
        elif direction == "Down":
            sig = sig[sig["log2FoldChange"] < 0]
        label = n if direction == "Up and down" else f"{n} ({direction.lower()})"
        out[label] = set(sig.index)
    return out


class CompareDE(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Compare comparisons")
        if not ui.needs(ws, self):
            return
        store = ws.store("de")
        if len(store) < 2:
            st.info("Run at least two comparisons on the Differential expression page "
                    "(e.g. KO vs WT in untreated and in treated cells).", icon=":material/info:")
            return
        names_all = pd.concat([r.table["gene_name"] for r in store.values()])
        names_all = names_all[~names_all.index.duplicated()]
        tab_o, tab_fc = st.tabs(["Overlaps (UpSet / Venn)", "Fold change vs fold change"])
        with tab_o:
            c = st.columns([3, 1, 1])
            picked = c[0].multiselect("Comparisons", list(store), default=list(store)[:4], key="cmp_sets")
            direction = c[1].selectbox("Genes", ["Up and down", "Up", "Down"], key="cmp_dir")
            split = c[2].toggle("Up and down as separate sets", False, key="cmp_split",
                                disabled=direction != "Up and down")
            if len(picked) < 2:
                st.info("Pick at least two comparisons.")
            else:
                sets = {**de_sets(ws, picked, "Up"), **de_sets(ws, picked, "Down")} if (
                    split and direction == "Up and down") else de_sets(ws, picked, direction)
                inter = C.intersections(sets)
                sizes = {k: len(v) for k, v in sets.items()}
                if inter.empty:
                    st.info("No significant genes in these comparisons.")
                else:
                    ui.figure(ws, f"cmp_upset_{ui.slug('_'.join(sets))[:60]}", P.upset(inter, sizes),
                              lambda: S.upset(inter, sizes), section=SECTION, title="UpSet: " + ", ".join(picked))
                    if 2 <= len(sets) <= 3:
                        vc = C.venn_counts(sets)
                        ui.figure(ws, f"cmp_venn_{ui.slug('_'.join(sets))[:60]}", P.venn(vc, list(sets)),
                                  lambda: S.venn(vc, list(sets)), section=SECTION, title="Venn: " + ", ".join(sets))
                    st.subheader("Genes per intersection")
                    pick = st.selectbox("Intersection", list(range(len(inter))),
                                        format_func=lambda i: f"{inter.loc[i, 'label']} only ({inter.loc[i, 'size']})",
                                        key="cmp_inter")
                    genes = inter.loc[pick, "genes"]
                    tbl = pd.DataFrame({"gene_id": genes, "gene_name": [names_all.get(g, g) for g in genes]})
                    for n in picked:
                        tbl[f"log2FC {n}"] = store[n].table["log2FoldChange"].reindex(genes).values
                    st.dataframe(tbl, hide_index=True, width="stretch", height=260)
                    cc = st.columns([2, 1])
                    nm = cc[0].text_input("Save as", f"{inter.loc[pick, 'label']} only", key="cmp_inter_name",
                                          label_visibility="collapsed")
                    if cc[1].button("Save as gene list", key="cmp_inter_save", icon=":material/bookmark_add:"):
                        used = ui.save_gene_list(ws, nm, genes, "overlap")
                        st.toast(f"Saved '{used}'")
                    full = inter.drop(columns=["genes"]).assign(genes=inter["genes"].map(
                        lambda g: ";".join(str(names_all.get(x, x)) for x in g)))
                    ui.table_download(full, "intersections", "cmp_inter_tbl", index=False)
        with tab_fc:
            c = st.columns(4)
            a = c[0].selectbox("First (x axis)", list(store), 0, key="cmp_fc_a")
            b = c[1].selectbox("Second (y axis)", list(store), 1, key="cmp_fc_b")
            n_lab = c[2].number_input("Label top genes", 0, 100, 10, key="cmp_fc_nlab")
            shr = c[3].toggle("Shrunk fold changes", False, key="cmp_fc_shr",
                              help="Less noisy for low-count genes, if both comparisons have them.")
            lab_key = "cmp_fc_labels"
            st.text_input("Also label (symbols)", key=lab_key)
            ra, rb = store[a], store[b]
            col = "log2FoldChange_shrunk" if (shr and "log2FoldChange_shrunk" in ra.table
                                              and "log2FoldChange_shrunk" in rb.table) else "log2FoldChange"
            m = C.fc_table(ra.table, rb.table, min(ra.settings.alpha, rb.settings.alpha),
                           min(ra.settings.lfc_threshold, rb.settings.lfc_threshold), col)
            r_all, r_sig = C.fc_correlation(m)
            st.caption(f"{len(m):,} genes in both. Pearson r = {r_all:.2f} for all genes, {r_sig:.2f} for genes "
                       "significant in either comparison.")
            labels = ui.parse_list(st.session_state.get(lab_key, ""))
            ev = ui.figure(ws, f"cmp_fc_{ui.slug(a + '_' + b)[:60]}", P.fc_scatter(m, a, b, int(n_lab), labels),
                           lambda: S.fc_scatter(m, a, b, int(n_lab), labels), section=SECTION,
                           title=f"Fold change: {a} vs {b}", select=True)
            ui.selection_actions(ws, P.selected_gene_ids(ev), "cmp_fc", names_all, lab_key)
            with st.expander("Table"):
                st.dataframe(m, width="stretch", height=300)
                ui.table_download(m, f"FC {a} vs {b}", "cmp_fc_tbl")


MODULE = CompareDE(
    id="compare_de",
    name="Compare comparisons",
    category="Bulk RNA-seq",
    description="UpSet and Venn plots of DE genes across comparisons, and fold change vs fold change scatter.",
    icon=":material/join_inner:",
    requires=("de",),
    order=30,
)
