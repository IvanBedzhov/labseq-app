"""Over-representation analysis (GO / KEGG / Reactome / custom) on DE gene lists."""

from __future__ import annotations

import streamlit as st

from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis.deseq import DEResult
from labseq.analysis.enrichment import ora
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "Gene sets & pathways"


def gene_key(res: DEResult, sets: dict[str, list[str]]) -> str:
    """Use gene IDs when the gene sets are written in IDs (e.g. Ensembl), otherwise symbols."""
    sample = {g.upper() for genes in list(sets.values())[:200] for g in genes}
    ids = sum(i.upper() in sample for i in res.table.index)
    names = sum(n.upper() in sample for n in res.table["gene_name"])
    return "gene_id" if ids > names else "gene_name"


def gene_lists(res: DEResult, key: str) -> tuple[dict[str, list[str]], list[str]]:
    t = res.table
    col = t.index.to_series() if key == "gene_id" else t["gene_name"]
    sig = res.significant()
    up = col[sig[sig["log2FoldChange"] > 0].index].tolist()
    down = col[sig[sig["log2FoldChange"] < 0].index].tolist()
    background = col[t["padj"].notna()].tolist()
    return {f"Up in {res.settings.target}": up, f"Down in {res.settings.target}": down}, background


class EnrichORA(Module):
    def render(self, ws: Workspace) -> None:
        st.title("What do these genes have in common?")
        st.write("Over-representation of GO terms, pathways or your own gene sets among up- and "
                 "down-regulated genes. The background is every gene that was tested.")
        if not ui.needs(ws, self):
            return
        res = ui.pick_result(ws, "de", "Comparison", "ora_de")
        picked = ui.gene_set_picker("ora")
        if picked is None:
            return
        lib, sets = picked
        c = st.columns(3)
        min_size = c[0].number_input("Smallest set", 2, 500, 10, key="ora_min")
        max_size = c[1].number_input("Largest set", 10, 5000, 1000, key="ora_max")
        top = c[2].number_input("Terms to plot", 5, 50, 15, key="ora_top")
        key = gene_key(res, sets)
        lists, background = gene_lists(res, key)
        st.caption(f"{len(lists[next(iter(lists))]):,} up and {len(list(lists.values())[1]):,} down genes "
                   f"(padj < {res.settings.alpha:g}, |log2FC| ≥ {res.settings.lfc_threshold:g}); matching by "
                   f"{'gene ID' if key == 'gene_id' else 'gene symbol'}.")
        if st.button("Run enrichment", type="primary", icon=":material/play_arrow:", key="ora_run"):
            with st.spinner("Testing gene sets…"):
                for direction, genes in lists.items():
                    name = f"{res.name} · {direction} · {lib}"
                    ws.put("ora", name, ora(genes, sets, background, lib, name, int(min_size), int(max_size)))
            st.rerun()

        store = ws.store("ora")
        mine = {n: r for n, r in store.items() if n.startswith(res.name) and n.endswith(lib)}
        for name, r in mine.items():
            st.subheader(name.split(" · ")[1])
            for line in r.log:
                st.caption(line)
            if r.table.empty:
                continue
            sig = r.table[r.table["padj"] < 0.05]
            st.write(f"**{len(sig)}** terms with adjusted p < 0.05.")
            k = ui.slug(name)
            ui.figure(ws, f"ora_{k}", P.ora_dotplot(r.table, int(top), name.split(" · ")[1]),
                      lambda r=r, name=name: S.ora_dotplot(r.table, int(top), name.split(" · ")[1]),
                      section=SECTION, title=name)
            with st.expander("Table"):
                st.dataframe(r.table, width="stretch", height=360, column_config={
                    "pvalue": st.column_config.NumberColumn(format="%.2e"),
                    "padj": st.column_config.NumberColumn(format="%.2e")})
                ui.table_download(r.table, name, f"ora_tbl_{k}", index=False)


MODULE = EnrichORA(
    id="enrich_ora",
    name="GO & pathway enrichment",
    category="Gene sets & pathways",
    description="Over-representation of GO, KEGG, Reactome, Hallmark or custom (GMT) gene sets in up/down genes.",
    icon=":material/hub:",
    requires=("de",),
    provides=("ora",),
    order=10,
)
