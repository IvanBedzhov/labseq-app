"""Over-representation analysis (GO / KEGG / Reactome / custom) on DE gene lists or saved gene lists."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import codegen, history, ui
from labseq import plots as P
from labseq import static_plots as S
from labseq.analysis import terms as T
from labseq.analysis.deseq import DEResult
from labseq.analysis.enrichment import ORAResult, ora
from labseq.analysis.genelists import match_genes
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

SECTION = "Gene sets & pathways"
ORA_PLOTS = ["Dot plot", "Bar plot", "Enrichment map (network)", "Genes in terms (heatmap)"]


def words(kind: str, how: str, caption: str = "") -> dict[str, str]:
    """The text under a plot: "How to read this" on the single-cell page (its results are stored as kind@dataset), so far the old caption on
    the bulk pages."""
    return {"how": how} if "@" in kind else {"caption": caption}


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
    background = col[t["padj"].notna()].tolist() or col.tolist()  # without a test (one sample in a group): every gene with reads
    return {f"Up in {res.settings.target}": up, f"Down in {res.settings.target}": down}, background


def fold_changes(res: DEResult, key: str) -> pd.Series:
    """log2FC keyed by upper-case symbol (or ID) to colour genes in enrichment plots."""
    t = res.table
    idx = t.index if key == "gene_id" else t["gene_name"]
    s = pd.Series(t["log2FoldChange"].values, index=pd.Index(idx).astype(str).str.upper())
    return s[~s.index.duplicated()]


def enrichment_views(ws: Workspace, name: str, table: pd.DataFrame, k: str, label: str, *,
                     lfc: pd.Series | None, kind: str = "ora") -> None:
    """Plot picker shared by ORA results: dot, bar, network, gene-term heatmap, with redundancy removal."""
    pcol = "padj"
    c = st.columns([2, 1, 1, 1])
    plot = c[0].selectbox("Plot", ORA_PLOTS, key=f"{k}_plot")
    top = c[1].number_input("Terms", 3, 60, 15, key=f"{k}_top")
    simplify = c[2].toggle("Merge similar terms", False, key=f"{k}_simp",
                           help="Terms sharing many genes (e.g. several 'cell cycle' GO terms) are merged; "
                                "the most significant one is kept.")
    thr = c[3].slider("Similarity", 0.1, 0.9, 0.4, 0.05, key=f"{k}_thr", disabled=not simplify and
                      not plot.startswith("Enrichment map"),
                      help="Jaccard index of shared genes above which terms are merged / linked.")
    lab_len = 60
    t = table[table[pcol] < 1].copy()
    if simplify:
        t = T.simplify(t, thr, pcol=pcol)
        st.caption(f"{len(table)} terms merged into {len(t)} groups of similar terms.")
    if plot in ("Dot plot", "Bar plot"):
        xs = list(P.ORA_X) if plot == "Dot plot" else ["neg_log10_padj", "gene_ratio", "odds_ratio",
                                                         "combined_score", "n_overlap"]
        x = st.selectbox("X axis", xs, format_func=P.ORA_X.get, key=f"{k}_x_{plot}")
        fi, fs = (P.ora_dotplot, S.ora_dotplot) if plot == "Dot plot" else (P.ora_barplot, S.ora_barplot)
        ui.figure(ws, f"{k}_{ui.slug(plot)}", fi(t, int(top), label, x, lab_len),
                  lambda: fs(t, int(top), label, x, lab_len), section=SECTION, title=f"{name} ({plot.lower()})",
                  **words(kind, f"One {'dot' if plot == 'Dot plot' else 'bar'} per term. "
                          + ("The bigger the dot, the more of your genes are in the term. " if plot == "Dot plot" else "")
                          + "The further right, the stronger by the value under the axis; the colour shows how clear it is (adjusted p). Terms marked n.s. are not "
                            "significant. Terms that share most of their genes are one finding, not several."))
    elif plot.startswith("Enrichment map"):
        sig = t[t[pcol] < 0.25].head(int(top) * 2)
        if len(sig) < 2:
            st.info("Fewer than two terms with adjusted p < 0.25: nothing to connect.")
            return
        sim = T.similarity(T.term_genes(sig))
        pos = T.spring_layout(sim, threshold=thr * 0.5)
        ui.figure(ws, f"{k}_emap", P.term_network(sig, sim, pos, thr * 0.5, "padj", label),
                  lambda: S.term_network(sig, sim, pos, thr * 0.5, "padj", label), section=SECTION,
                  title=f"{name} (enrichment map)",
                  **words(kind, *[f"Each dot is a term (size = genes found, colour = significance); lines join terms that share genes (Jaccard ≥ {thr * 0.5:.2f})."] * 2))
    else:
        m = T.gene_term_matrix(t, lfc, int(top))
        if m.empty:
            st.info("No genes to show: pick a term with genes in your list, or another gene list.")
            return
        ui.figure(ws, f"{k}_heat", P.gene_concept_heatmap(m, label), lambda: S.gene_concept_heatmap(m, label),
                  section=SECTION, title=f"{name} (genes in terms)",
                  **words(kind, *["Coloured cells: the gene belongs to the term; colour = its log2 fold change."] * 2))


class EnrichORA(Module):
    def render(self, ws: Workspace) -> None:
        st.title("GO & pathway enrichment")
        st.write("Over-representation of GO terms, pathways or your own gene sets among up- and "
                 "down-regulated genes, or among any saved gene list (for example heatmap clusters). "
                 "The background is every gene that was tested.")
        if not ui.needs(ws, self):
            return
        res = ui.pick_result(ws, "de", "Comparison (gives the background and fold changes)", "ora_de")
        self.body(ws, res)

    def body(self, ws: Workspace, res, p: str = "ora", kind: str = "ora", names: pd.Series | None = None, organism: str = "") -> None:
        """Everything below the choice of the comparison. The single-cell page uses it too, with its own widget keys (``p``) and result
        store (``kind``); ``names``: the gene names of its file."""
        source = st.radio("Genes to test", ["Up and down genes of this comparison", "Saved gene lists"],
                          horizontal=True, key=f"{p}_source")
        chosen: list[str] = []
        if source == "Saved gene lists":
            saved = ws.store("genelists")
            if not saved:
                ui.note("No saved gene lists yet. Save one from a plot selection, heatmap clusters, an overlap or "
                        "the Gene lists page.")
                return
            chosen = st.multiselect("Lists", list(saved), key=f"{p}_lists", default=list(saved)[-min(3, len(saved)):])
        picked = ui.gene_set_picker(p, ws, names, organism)
        if picked is None:
            return
        lib, sets = picked
        c = st.columns(2)
        min_size = c[0].number_input("Smallest set", 2, 500, 10, key=f"{p}_min")
        max_size = c[1].number_input("Largest set", 10, 5000, 1000, key=f"{p}_max")
        key = gene_key(res, sets)
        de_lists, background = gene_lists(res, key)
        if source.startswith("Up"):
            lists = de_lists
            st.caption(f"{len(lists[next(iter(lists))]):,} up and {len(list(lists.values())[1]):,} down genes "
                       f"(padj < {res.settings.alpha:g}, |log2FC| ≥ {res.settings.lfc_threshold:g}); matching by "
                       f"{'gene ID' if key == 'gene_id' else 'gene symbol'}.")
        else:
            lists = {}
            names = res.table["gene_name"]
            for n in chosen:
                ids, _ = match_genes(ws.store("genelists")[n].genes, names)
                lists[f"list: {n}"] = ids if key == "gene_id" else [names[i] for i in ids]
            st.caption(", ".join(f"{n[6:]}: {len(g)} genes" for n, g in lists.items()))
        if st.button("Run enrichment", type="primary", icon=":material/play_arrow:", key=f"{p}_run",
                     disabled=not lists):
            def job():
                out = {}
                for direction, genes in lists.items():
                    name = f"{res.name} · {direction} · {lib}"
                    out[name] = ora(genes, sets, background, lib, name, int(min_size), int(max_size))
                return out

            for name, r_ in ui.long_task("Testing gene sets", job, estimate=3 * len(lists)).items():
                genes = lists.get(name.split(" · ")[1], []) if name.count(" · ") >= 2 else []
                ws.put(kind, name, r_, settings={
                    "comparison": res.name, "genes tested": source, "gene set library": lib,
                    "gene sets in library": len(sets), "smallest set": int(min_size), "largest set": int(max_size),
                    "genes in list": len(genes) or getattr(r_, "n_genes", None),
                    "background genes": getattr(r_, "n_background", None),
                    "cut-offs": (f"padj < {res.settings.alpha:g}, |log2FC| ≥ {res.settings.lfc_threshold:g}"
                                 if source.startswith("Up") else "saved list"), "test": "hypergeometric"})
            st.rerun()

        store = ws.store(kind)
        mine: dict[str, ORAResult] = {n: r for n, r in store.items() if n.startswith(f"{res.name} · ") and n.endswith(lib)}
        if not mine:
            return
        lfc = fold_changes(res, key)
        nonempty = {n.split(" · ")[1]: r.table for n, r in mine.items() if not r.table.empty}
        if len(nonempty) >= 2:
            with st.container(border=True):
                st.subheader("Side by side")
                pick = st.multiselect("Gene lists", list(nonempty), default=list(nonempty)[:6], key=f"{p}_cmp_pick")
                top = st.slider("Terms per list", 2, 20, 6, key=f"{p}_cmp_top")
                tbls = {p: nonempty[p] for p in pick}
                if tbls:
                    ui.figure(ws, f"{p}_cmp_{ui.slug(res.name + lib)[:50]}_{len(tbls)}",
                              P.ora_compare(tbls, int(top)), lambda: S.ora_compare(tbls, int(top)),
                              section=SECTION, title=f"Enrichment by gene list: {res.name} · {lib}",
                              **words(kind, "One column per gene list, one row per term. The bigger the dot, the larger the share of the list that is in the term; "
                                            "the colour shows how clear it is (adjusted p). No dot: no gene of the list is in the term."))
        for name, r in mine.items():
            label = name.split(" · ")[1]
            st.subheader(label)
            for line in r.log:
                st.caption(line)
            if r.table.empty:
                continue
            sig = r.table[r.table["padj"] < 0.05]
            st.write(f"**{len(sig)}** terms with adjusted p < 0.05.")
            k = ui.slug(name)
            ui.analysis_code(f"{p}_{k}", lambda r=r, name=name, label=label: codegen.ora(
                name, r.genes or lists.get(label, []), background, sets, history.last_params(ws, kind, name)))
            enrichment_views(ws, name, r.table, f"{p}_{k}", label, lfc=lfc, kind=kind)
            tbl = r.table.set_index("term")
            cols = [c for c in ("padj", "pvalue", "overlap", "gene_ratio", "odds_ratio", "combined_score", "genes")
                    if c in tbl.columns]
            picked_terms = ui.gene_table(
                tbl[cols], f"{p}_tbl_{k}", title="Terms (click a term to see, edit and save its genes)",
                search_cols=("genes",), height=300, what="terms or genes", download_name=name,
                show_label="Show the genes of the terms I click",
                column_config={"pvalue": st.column_config.NumberColumn(format="%.2e"),
                               "padj": st.column_config.NumberColumn(format="%.2e"),
                               "gene_ratio": st.column_config.NumberColumn(format="%.3f"),
                               "odds_ratio": st.column_config.NumberColumn(format="%.2f"),
                               "combined_score": st.column_config.NumberColumn(format="%.1f")})
            if picked_terms and st.session_state.get(f"{p}_tbl_{k}_show", True):
                ui.term_genes_editor(ws, f"{p}_te_{k}", [t for t in picked_terms if t in sets], sets,
                                     res.table["gene_name"])


MODULE = EnrichORA(
    id="enrich_ora",
    name="GO & pathway enrichment",
    category="Gene sets & pathways",
    description="Over-representation of GO, KEGG, Reactome, Hallmark or custom (GMT) gene sets in up/down genes or "
                "saved gene lists; dot, bar, side-by-side, enrichment-map and gene-term plots.",
    icon=":material/hub:",
    requires=("de",),
    provides=("ora",),
    order=10,
)
