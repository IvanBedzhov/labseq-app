"""Protein interaction network (STRING) of DE genes or a saved list, with hub genes."""

from __future__ import annotations

import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import ppi
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.compare_de import gene_list_buttons

SECTION = "Protein interactions"


class PPINetwork(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Protein interaction network")
        st.write("Known and predicted interactions between your genes' proteins from STRING. Hubs (many partners, "
                 "or bridges between groups) are good candidates for follow-up.")
        if not ui.needs(ws, self):
            return
        names = ws.counts.gene_names
        src = st.radio("Genes from", ["de", "list"], horizontal=True, key="ppi_src",
                       format_func={"de": "A comparison (top DE genes)", "list": "A saved gene list"}.get)
        lfc: dict[str, float] = {}
        if src == "de":
            res = ui.pick_result(ws, "de", "Comparison", "ppi_de")
            if res is None:
                st.info("Run a comparison on the Differential expression page first.")
                return
            c = st.columns(2)
            direction = c[0].radio("Direction", ["both", "up", "down"], horizontal=True, key="ppi_dir")
            top = c[1].slider("Top genes by adjusted p", 20, 500, 150, 10, key="ppi_top")
            sig = res.significant()
            if direction != "both":
                sig = sig[(sig["log2FoldChange"] > 0) == (direction == "up")]
            sig = sig.sort_values("padj").head(int(top))
            genes = [str(g) for g in sig["gene_name"]]
            lfc = dict(zip(res.table["gene_name"].astype(str), res.table["log2FoldChange"], strict=False))
            label = f"{res.name} {direction}"
        else:
            store = ws.store("genelists")
            if not store:
                st.info("Save a gene list first (Gene lists page, or from any plot).")
                return
            nm = st.selectbox("Gene list", list(store), key="ppi_list")
            genes = [str(names.get(g, g)) for g in store[nm].genes]
            label = nm
            de = ws.store("de")
            if de:
                r = list(de.values())[-1]
                lfc = dict(zip(r.table["gene_name"].astype(str), r.table["log2FoldChange"], strict=False))
        if len(genes) < 2:
            st.warning("Fewer than two genes to connect.")
            return
        c = st.columns(3)
        species = c[0].selectbox("Species", list(ppi.SPECIES), key="ppi_species")
        min_score = c[1].select_slider("Minimum confidence", [150, 400, 700, 900], 400, key="ppi_score",
                                       format_func={150: "low (0.15)", 400: "medium (0.4)", 700: "high (0.7)",
                                                    900: "highest (0.9)"}.get)
        n_hubs = c[2].number_input("Hubs to label", 3, 50, 10, key="ppi_hubs")
        upload = st.file_uploader("…or use my own interaction table (two gene columns, optional score)",
                                  type=["csv", "tsv", "txt", "xlsx"], key="ppi_upload")
        key = f"ppi::{species}::{min_score}::{'|'.join(sorted(genes))}::{upload.name if upload else ''}"
        if st.button("Build network", type="primary", icon=":material/play_arrow:", key="ppi_run"):
            try:
                if upload is not None:
                    allowed = {g.upper() for g in genes}
                    edges = ppi.read_edges(upload.getvalue(), upload.name)
                    edges = edges[edges["a"].str.upper().isin(allowed) & edges["b"].str.upper().isin(allowed)]
                else:
                    edges = ui.long_task("Asking STRING", ppi.fetch_string, genes, ppi.SPECIES[species],
                                         int(min_score), estimate=10)
                ws.cache[key] = edges
                ws.put("ppi", label, {"edges": edges, "species": species, "min_score": int(min_score),
                                      "source": "upload" if upload is not None else "string", "n_genes": len(genes)})
            except (RuntimeError, ValueError) as e:
                st.error(str(e))
                return
        edges = ws.cache.get(key)
        if edges is None:
            return
        if edges.empty:
            st.warning("No interactions among these genes at this confidence.")
            return
        h = ppi.hubs(edges)
        nodes = list(h["gene"])
        pos = ppi.layout(edges, nodes)
        tk = f"ppi_tbl_{ui.slug(key)[:40]}"
        picks = ui.table_picks(tk)
        hub_names = list(dict.fromkeys([*picks, *h["gene"].head(int(n_hubs))]))
        deg = dict(zip(h["gene"], h["degree"], strict=True))
        title = f"Interactions: {label}"
        ui.figure(ws, f"ppi_{ui.slug(key)[:40]}_{len(hub_names)}",
                  P.ppi_network(edges, nodes, pos, lfc, deg, hub_names, title),
                  lambda: S.ppi_network(edges, nodes, pos, lfc, deg, hub_names, title), section=SECTION, title=title,
                  caption=f"STRING v12 interactions with confidence ≥ {min_score / 1000:.2f}; {len(nodes)} of "
                          f"{len(genes)} genes have a partner. Size: number of partners; colour: log2 fold change; "
                          "thick outline: hubs.")
        st.markdown("**Save the hubs**")
        id_of = {str(v).upper(): k for k, v in names.items()}
        hub_ids = [id_of.get(g.upper(), g) for g in hub_names]
        gene_list_buttons(ws, hub_ids, f"{label} hubs", f"ppi_save_{ui.slug(key)[:30]}", "STRING hubs")
        ui.gene_table(h.set_index("gene"), tk, title="Genes by number of partners", search_cols=(),
                      what="genes", show_label="Label the genes I click", download_name=f"ppi hubs {label}",
                      column_config={"betweenness": st.column_config.NumberColumn(format="%.3f")})
        ui.table_download(edges, f"ppi edges {label}", f"ppi_dl_{ui.slug(key)[:30]}", index=False)


MODULE = PPINetwork(
    id="ppi_network",
    name="Protein interactions",
    category="Gene sets & pathways",
    description="STRING interaction network of DE genes or a saved list, with hub genes you can save and test.",
    icon=":material/share:",
    requires=("counts",),
    provides=("ppi",),
    order=60,
)
